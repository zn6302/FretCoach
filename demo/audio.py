"""Audio side of FretCoach: detect a strum, then check it string by string against the chord we expect.

Why not plain chroma: chroma folds octaves together, so it cannot say *which string* is missing, and the
harmonics of the low strings leak into other pitch classes. We know which chord the player is trying to
play, so we only need to *verify* it, note by note, at the exact octave:

  1. onset   - spectral flux with an adaptive threshold (causal, ~12 ms hop)
  2. window  - skip the pick noise (first 50 ms), analyse the next 250 ms
  3. notes   - non-negative fit of the magnitude spectrum with a dictionary of harmonic note templates,
               E2..C6 (the NNLS idea from NNLS-Chroma, Mauch & Dixon 2010; solved here with multiplicative
               updates in numpy). Gives one activation per semitone, octave-specific.
  4. verify  - for the expected chord: each string's note present? any strong note that does not belong?
               map an unexpected note back to the string (and fret) that probably made it.

Also: a tuner (one string at a time) and a streaming wrapper around sounddevice for the live app.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from chords import LIBRARY, OPEN_MIDI, midi_hz, midi_name

FS = 22050
HOP = 256
FRAME = 1024
MIDI_LO, MIDI_HI = 40, 84          # E2 .. C6
SKIP_S, WIN_S = 0.05, 0.25         # after the onset: skip pick noise, then analyse this much
NFFT = 16384


# ---------------------------------------------------------------------------------------------- onset
class OnsetDetector:
    """Causal onset detector: rectified flux of log band energies (~20 log-spaced bands, 80-5000 Hz),
    threshold = median + k * MAD of the recent flux. Band energies average out the bin-to-bin randomness of
    background noise, which is what drowned a plain log-magnitude flux at 10 dB SNR."""

    def __init__(self, fs=FS, k=2.0, min_gap_s=0.2, floor=1e-3, jump_db=5.0):
        self.fs, self.k, self.floor, self.jump_db = fs, k, floor, jump_db
        self.min_gap = int(min_gap_s * fs)
        self.win = np.hanning(FRAME).astype(np.float32)
        f = np.fft.rfftfreq(FRAME, 1 / fs)
        edges = np.geomspace(80, 5000, 21)
        self.bands = [(np.searchsorted(f, lo), max(np.searchsorted(f, hi), np.searchsorted(f, lo) + 1))
                      for lo, hi in zip(edges[:-1], edges[1:])]
        self.buf = np.zeros(0, np.float32)
        self.pos = 0
        self.prev = None
        self.hist = []
        self.last_onset = -10 ** 9
        self.etot = []                    # recent total log energy (dB)

    def feed(self, x) -> list[int]:
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)])
        out = []
        while len(self.buf) >= FRAME:
            fr = self.buf[:FRAME]
            P = np.abs(np.fft.rfft(fr * self.win)) ** 2
            e = np.log10(np.array([P[lo:hi].sum() for lo, hi in self.bands]) + 1e-10)
            if self.prev is not None:
                flux = float(np.maximum(e - self.prev, 0).sum())
                h = np.array(self.hist[-60:]) if len(self.hist) >= 8 else np.array([flux])
                med = float(np.median(h)); mad = float(np.median(np.abs(h - med))) + 0.05
                rms = float(np.sqrt(np.mean(fr ** 2)))
                at = self.pos + FRAME // 2
                etot = 10 * np.log10(P[self.bands[0][0]:self.bands[-1][1]].sum() + 1e-10)
                jump = etot - min(self.etot[-5:]) if self.etot else 0.0  # a strum adds energy; reverb tails don't
                self.etot.append(etot)
                if (flux > med + self.k * mad and flux > 1.0 and jump > self.jump_db and rms > self.floor
                        and at - self.last_onset > self.min_gap):
                    out.append(at - FRAME // 4)
                    self.last_onset = at
                self.hist.append(flux)
            self.prev = e
            self.buf = self.buf[HOP:]
            self.pos += HOP
        return out


# ------------------------------------------------------------------------------------------- spectrum
def _dictionary(fs=FS, nfft=NFFT, n_harm=10, decay=0.85, mic_fc=0.0):
    """Note templates over the rfft bins: Gaussian peaks at harmonics with geometrically decaying amplitude."""
    f = np.fft.rfftfreq(nfft, 1 / fs)
    keep = f < 4000
    f = f[keep]
    W = []
    for m in range(MIDI_LO, MIDI_HI + 1):
        f0 = midi_hz(m)
        col = np.zeros_like(f)
        for h in range(1, n_harm + 1):
            fh = h * f0 * np.sqrt(1 + 1.2e-4 * h * h)   # average string stiffness
            if fh > 4000:
                break
            width = max(3.0, 0.010 * fh)                 # Hz
            amp = decay ** (h - 1)
            if mic_fc:
                r = (fh / mic_fc) ** 2
                amp *= r / np.sqrt(1 + r * r)
            col += amp * np.exp(-0.5 * ((f - fh) / width) ** 2)
        W.append(col / (np.linalg.norm(col) + 1e-9))
    return np.array(W).T.astype(np.float32), keep  # (bins, notes)


_DICT = {}


def note_activations(seg, fs=FS, iters=150, mic_fc=0.0, candidates=None):
    """Activation per semitone MIDI_LO..MIDI_HI for one audio segment (non-negative fit).
    candidates: only these MIDI notes may be used in the fit (others stay 0)."""
    key = (fs, mic_fc)
    if key not in _DICT:
        _DICT[key] = _dictionary(fs, mic_fc=mic_fc)
    W, keep = _DICT[key]
    cols = np.arange(W.shape[1]) if candidates is None else np.array(sorted(candidates)) - MIDI_LO
    Wc = W[:, cols]
    seg = np.asarray(seg, np.float32)
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=NFFT))[keep]
    X = np.sqrt(X)                                   # compress dynamics a little
    X /= np.linalg.norm(X) + 1e-9
    hc = np.full(len(cols), 0.1, np.float32)
    WtX = Wc.T @ X
    WtW = Wc.T @ Wc
    for _ in range(iters):
        hc *= WtX / (WtW @ hc + 1e-9)
    h = np.zeros(W.shape[1], np.float32)
    h[cols] = hc
    return h


def plausible_notes(chord: str) -> set[int]:
    """Notes a beginner can physically produce while trying this open chord: every played string at its
    target fret +-2, every string that should be silent ringing open."""
    c = LIBRARY[chord]
    out = set()
    for s in c.played:
        f = c.fret_of(s)
        out |= {OPEN_MIDI[s] + g for g in range(max(0, f - 2), f + 3)}
    out |= {OPEN_MIDI[s] for s in c.muted}
    return {m for m in out if MIDI_LO <= m <= MIDI_HI}


def pitch_class_profile(h):
    pcp = np.zeros(12)
    for i, a in enumerate(h):
        pcp[(MIDI_LO + i) % 12] += a
    return pcp / (pcp.sum() + 1e-9)


# ----------------------------------------------------------------------------------------- verify
@dataclass
class StrumCheck:
    expected: str
    ok: bool
    best_chord: str
    chord_scores: dict
    strings: dict = field(default_factory=dict)     # string -> "ok" | "missing" | ("wrong", midi)
    extras: list = field(default_factory=list)      # (string, fret, midi) strings that should be silent
    unexplained: list = field(default_factory=list) # midi notes we cannot pin on a string
    activations: np.ndarray | None = None

    def message(self) -> str:
        """One short zh-TW sentence, most important problem first."""
        if self.ok:
            return "聲音正確！"
        for s, st in self.strings.items():
            if isinstance(st, tuple):
                return f"第 {s} 弦音不對（聽到 {midi_name(st[1])}），檢查那根手指的格數"
        for s, st in self.strings.items():
            if st == "missing":
                return f"第 {s} 弦沒聲音：手指可能碰到它，或按得不夠緊"
        if self.extras:
            s = self.extras[0][0]
            return f"第 {s} 弦不要刷到"
        if self.best_chord != self.expected and self.best_chord.replace("_easy", "") != self.expected.replace("_easy", ""):
            return f"聽起來像 {LIBRARY[self.best_chord].label}，不是 {LIBRARY[self.expected].label}"
        if self.unexplained:
            return f"有不屬於和弦的音（{'、'.join(midi_name(m) for m in self.unexplained[:2])}）：檢查有沒有手指碰到別的弦"
        return "聲音不太乾淨，再刷一次"


def _chord_score(h, chord):
    """How much of the activation energy the chord's own notes (any octave) explain."""
    pcs = LIBRARY[chord].pitch_classes
    pcp = pitch_class_profile(h)
    return float(sum(pcp[p] for p in pcs)) - 0.15 * len(pcs) / 12


def _spectrum(seg, fs):
    seg = np.asarray(seg, np.float32)
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=NFFT))
    return S, np.fft.rfftfreq(NFFT, 1 / fs)


def _peak_db(S, f, hz, cents=40):
    """Height of a spectral peak within +-cents of hz, in dB relative to the strongest bin.
    The maximum must be a local maximum inside the window; a maximum at the window edge is just the slope of
    a neighbouring note's peak (low notes are only ~7 Hz apart, the analysis window resolves ~8 Hz)."""
    lo, hi = np.searchsorted(f, [hz * 2 ** (-cents / 1200), hz * 2 ** (cents / 1200)])
    lo, hi = max(lo, 1), min(hi, len(S) - 1)
    if hi <= lo:
        return -120.0
    i = lo + int(np.argmax(S[lo:hi]))
    if not (S[i] >= S[i - 1] and S[i] >= S[i + 1]) or i in (lo, hi - 1):
        return -120.0
    return float(20 * np.log10(S[i] / (S.max() + 1e-12) + 1e-12))


def note_evidence_db(S, f, m):
    """A sounding note has its own peaks at f0 AND 3 f0. A ghost one octave below a real note has neither
    (its even harmonics belong to the real note). Returns the weaker of the two peaks in dB."""
    f0 = midi_hz(m)
    return min(_peak_db(S, f, f0), _peak_db(S, f, 3 * f0 * np.sqrt(1 + 1.2e-4 * 9)))


def verify(seg, expected: str, fs=FS, *, miss_ratio=0.15, f0_db=-35.0, extra_ratio=0.5, extra_db=-24.0,
           mic_fc=150.0) -> StrumCheck:
    h = note_activations(seg, fs, mic_fc=mic_fc, candidates=plausible_notes(expected))
    h_all = note_activations(seg, fs, mic_fc=mic_fc)   # open fit, only for 'sounds like chord X'
    S, f = _spectrum(seg, fs)
    c = LIBRARY[expected]
    exp_notes = c.notes                               # string -> midi
    idx = lambda m: m - MIDI_LO
    a = {s: float(h[idx(m)]) for s, m in exp_notes.items()}
    ref = float(np.median(list(a.values())) + 1e-9)
    strings = {}
    for s, m in exp_notes.items():
        r = a[s] / ref
        no_f0 = _peak_db(S, f, midi_hz(m)) < f0_db      # no peak of its own at the fundamental
        if r >= miss_ratio and not (no_f0 and r < 0.6):
            strings[s] = "ok"
        else:  # a note that is also a harmonic of a lower chord note cannot be proven missing by audio
            strings[s] = "unsure" if s in audio_blind_strings(expected) else "missing"

    exp_set = set(exp_notes.values())
    extras, unexplained = [], []
    strong = [m for m in sorted(plausible_notes(expected))
              if m not in exp_set and h[idx(m)] >= extra_ratio * ref
              and not _is_overtone(m, exp_set) and note_evidence_db(S, f, m) >= extra_db]
    for m in strong:
        # 1) a played string at a neighbouring fret, and that string's own note is weak
        cands = [(abs((m - OPEN_MIDI[s]) - c.fret_of(s)), s) for s in c.played
                 if 0 <= m - OPEN_MIDI[s] <= 5 and 1 <= abs((m - OPEN_MIDI[s]) - c.fret_of(s)) <= 2]
        cands = [(d, s) for d, s in cands if a[s] < 0.6 * ref]
        if cands:
            _, s = min(cands)
            strings[s] = ("wrong", m)
            continue
        # 2) a string that should be silent, ringing open
        mut = [s for s in c.muted if m == OPEN_MIDI[s]]
        if mut:
            extras.append((mut[0], 0, m))
            continue
        unexplained.append(m)

    scores = {name: _chord_score(h_all, name) for name in LIBRARY}
    best = max(scores, key=scores.get)
    ok = all(v in ("ok", "unsure") for v in strings.values()) and not extras and not unexplained
    return StrumCheck(expected, ok, best, scores, strings, extras, unexplained, h)


def audio_blind_strings(chord: str) -> list[int]:
    """Strings whose note is a harmonic (2..8) of a lower note in the same chord: audio alone cannot tell
    whether they ring. Vision has to cover these."""
    notes = LIBRARY[chord].notes
    return [s for s, m in notes.items() if any(_is_overtone(m, {e}) for e in notes.values() if e < m)]


def _is_overtone(m, exp_set):
    """True if m sits on a harmonic (2..8) of an expected note, i.e. is not evidence of a separate string."""
    return any(m - e in (12, 19, 24, 28, 31, 34, 36) for e in exp_set)


# ------------------------------------------------------------------------------------------- tuner
def tuner_pitch(seg, fs=FS):
    """Pitch of one plucked string (Hz) via harmonic product spectrum + parabolic refinement."""
    seg = np.asarray(seg, np.float32)
    n = 1 << 15
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n))
    f = np.fft.rfftfreq(n, 1 / fs)
    hps = X.copy()
    for k in (2, 3, 4):
        hps[: len(X[::k])] *= X[::k]
    lo, hi = np.searchsorted(f, [70, 1000])
    i = lo + int(np.argmax(hps[lo:hi]))
    if 0 < i < len(X) - 1:   # refine on the raw spectrum around the fundamental
        a, b, c = np.log(X[i - 1:i + 2] + 1e-12)
        i = i + 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    return float(i * fs / n)


def nearest_string(hz):
    m = 69 + 12 * np.log2(hz / 440.0)
    s = min(OPEN_MIDI, key=lambda s: abs(OPEN_MIDI[s] - m))
    return s, float((m - OPEN_MIDI[s]) * 100)   # string, cents off


# ----------------------------------------------------------------------------- one string at a time
PLUCK_PRE_S, PLUCK_WIN_S = 0.15, 0.40      # spectrum before the pluck (to remove), window after it


@dataclass
class PluckCheck:
    """逐弦檢查: one string of a held chord, plucked on its own."""
    expected: str        # "pluck:C:4"  -- matches LiveAudio.expected
    string: int
    status: str          # ok | open (fretted string rang open) | fret (wrong fret) | muted | other (another string) | strum
    heard: float | None  # midi (fractional) of what rang, None if no pitch
    fret_heard: int | None = None     # status fret: the fret it actually sounded at
    other_string: int | None = None   # status other: the string that was plucked instead
    sustain: float = 0.0

    @property
    def ok(self):
        return self.status == "ok"


def _note_score(X, f, midi):
    """Evidence that a note rings: geometric mean of the peaks at f0, 2 f0, 3 f0 (each the local maximum within
    +-35 cents). A note one octave below the real one has no f0 peak; a fifth above has no peak at its 2 f0."""
    f0 = midi_hz(midi)
    v = []
    for h in (1, 2, 3):
        lo, hi = np.searchsorted(f, [h * f0 * 2 ** (-35 / 1200), h * f0 * 2 ** (35 / 1200)])
        v.append(float(X[lo:max(hi, lo + 1)].max()) + 1e-9)
    return float(np.exp(np.mean(np.log(v))))


def check_pluck(seg, chord, string, fs=FS, pre=None, detune_cents=0.0) -> PluckCheck:
    """seg starts at the pluck (pick noise skipped). pre: the audio just before it -- the strings plucked a
    moment ago still ring and would win any pitch estimate, so their spectrum is subtracted first.
    Instead of guessing a free pitch, only the notes this string can make (open .. chord fret + 4) and the
    chord's other strings are scored: a beginner's mistakes are exactly those.
    detune_cents: how far this open string is out of tune (from the tuner), so a flat guitar is not called a
    wrong fret."""
    c = LIBRARY[chord]
    fret = c.fret_of(string)
    key = f"pluck:{chord}:{string}"
    seg = np.asarray(seg, np.float32)
    k = int(0.1 * fs)
    early = float(np.sqrt(np.mean(seg[:k] ** 2)) + 1e-9)
    sustain = float(np.sqrt(np.mean(seg[-int(0.15 * fs):] ** 2))) / early
    n = 1 << 15
    X = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n))
    f = np.fft.rfftfreq(n, 1 / fs)
    if pre is not None and len(pre) > 0:
        pre = np.asarray(pre, np.float32)
        P = np.abs(np.fft.rfft(pre * np.hanning(len(pre)), n=n)) * (len(seg) / len(pre))
        X = np.maximum(X - 0.8 * P, 0.0)
    base = OPEN_MIDI[string] + detune_cents / 100.0
    mine = {fr: _note_score(X, f, base + fr) for fr in range(0, fret + 5)}
    m_exp = OPEN_MIDI[string] + fret
    # other strings whose note is an overtone of this one ring "for free" when this string is plucked: skip them
    others = {s2: _note_score(X, f, OPEN_MIDI[s2] + c.fret_of(s2)) for s2 in c.played
              if s2 != string and not _is_overtone(OPEN_MIDI[s2] + c.fret_of(s2), {m_exp})
              and OPEN_MIDI[s2] + c.fret_of(s2) != m_exp}
    best_fr = max(mine, key=mine.get)
    if mine[fret] >= 0.6 * mine[best_fr]:
        best_fr = fret                 # close call: the earlier strings' overtones also sit on neighbouring notes
    out = lambda st, **kw: PluckCheck(key, string, st, round(float(base + best_fr), 2), sustain=round(sustain, 3), **kw)
    loud = [x for x in others.values() if x > 0.35 * max(mine.values())]
    if len(loud) >= 2:
        return out("strum")            # several strings at once: a strum would pass every single-string check
    if others:
        s2 = max(others, key=others.get)
        if others[s2] > 2.0 * mine[best_fr] and OPEN_MIDI[s2] + c.fret_of(s2) != OPEN_MIDI[string] + best_fr:
            return out("other", other_string=s2)
    floor = float(np.median(X[np.searchsorted(f, 70):np.searchsorted(f, 2000)])) + 1e-9
    if sustain < 0.15 or mine[best_fr] < 8 * floor:
        return out("muted")            # a thump that dies at once / no clean note: a finger touches the string
    if best_fr == fret:
        return out("ok")
    if fret > 0 and best_fr == 0:
        return out("open", fret_heard=0)
    return out("fret", fret_heard=int(best_fr))


# ------------------------------------------------------------------------------------- live stream
class LiveAudio:
    """Microphone -> onsets -> StrumCheck for the currently expected chord. Results arrive in .results."""

    def __init__(self, fs=FS, device=None, mic_fc=150.0):
        self.fs, self.device, self.mic_fc = fs, device, mic_fc
        self.expected = "C"
        self.blocks = []            # recent block rms -> ambient floor (background music, talking, fans)
        self.floor = 0.0
        self.detune = {}            # string -> cents the open string is off (from the tuner), for 逐弦檢查
        self.results: "queue.Queue[tuple[float, StrumCheck]]" = queue.Queue()
        self.level = 0.0
        self._ring = np.zeros(fs * 3, np.float32)
        self._abs = 0
        self._pending = []
        self._onset = OnsetDetector(fs)
        self._lock = threading.Lock()
        self._stream = None

    def start(self):
        import sounddevice as sd
        self._stream = sd.InputStream(samplerate=self.fs, channels=1, blocksize=HOP * 2, device=self.device,
                                      callback=self._cb)
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop(); self._stream.close()

    def _cb(self, indata, frames, t, status):
        self.push(indata[:, 0].copy())

    def push(self, x):
        """Feed samples (also used by offline simulation)."""
        with self._lock:
            n = len(x)
            self._ring = np.roll(self._ring, -n); self._ring[-n:] = x
            self._abs += n
            self.level = 0.9 * self.level + 0.1 * float(np.sqrt(np.mean(x ** 2)))
            self.blocks.append(float(np.sqrt(np.mean(x ** 2))))
            del self.blocks[:-int(20 * self.fs / max(n, 1))]
            self._nblk = getattr(self, "_nblk", 0) + 1
            if self._nblk % 16 == 0:
                self.floor = float(np.percentile(self.blocks, 5))
            for o in self._onset.feed(x):
                self._pending.append(o)
            pluck = self.expected.startswith("pluck:")
            self._onset.jump_db = 2.5 if pluck else 5.0     # a muted pluck is quiet next to strings still ringing
            win = PLUCK_WIN_S if pluck else WIN_S
            ready = [o for o in self._pending if self._abs >= o + int((SKIP_S + win) * self.fs)]
            for o in ready:
                self._pending.remove(o)
                start = len(self._ring) - (self._abs - o) + int(SKIP_S * self.fs)
                seg = self._ring[start:start + int(win * self.fs)]
                if len(seg) != int(win * self.fs):
                    continue
                if pluck:
                    # a pluck must stand out of the room: background music / a neighbour's guitar keeps the
                    # 20-s floor (5th percentile) up, so their onsets do not count. (Recorded strums: median 3-5x the quiet floor.)
                    if float(np.sqrt(np.mean(seg[:int(0.1 * self.fs)] ** 2))) < 2.5 * max(self.floor, 3e-4):
                        continue
                    _, chord, st = self.expected.split(":")
                    o_i = len(self._ring) - (self._abs - o)
                    pre = self._ring[max(0, o_i - int(PLUCK_PRE_S * self.fs)):o_i]
                    self.results.put((o / self.fs, check_pluck(seg, chord, int(st), self.fs, pre=pre,
                                                               detune_cents=self.detune.get(int(st), 0.0))))
                else:
                    self.results.put((o / self.fs, verify(seg, self.expected, self.fs, mic_fc=self.mic_fc)))

    def tuner(self):
        with self._lock:
            seg = self._ring[-int(0.4 * self.fs):].copy()
        if np.sqrt(np.mean(seg ** 2)) < 0.01:
            return None
        return nearest_string(tuner_pitch(seg, self.fs))


def analyse_file(x, fs, expected):
    """Offline helper: all strums in a recording -> list of (time_s, StrumCheck)."""
    det = OnsetDetector(fs)
    onsets = det.feed(x)
    out = []
    for o in onsets:
        a = o + int(SKIP_S * fs)
        seg = x[a:a + int(WIN_S * fs)]
        if len(seg) == int(WIN_S * fs):
            out.append((o / fs, verify(seg, expected, fs)))
    return out
