"""Synthetic strummed guitar, used to test the audio side before we have recordings of a real guitar.

Additive synthesis of plucked strings with the things that make real audio hard:
  * inharmonic partials (stiff strings: f_n = n f0 sqrt(1 + B n^2)), pluck-position comb, faster decay of high partials
  * strum: strings hit one after another (8-25 ms apart), uneven loudness
  * detuning (a beginner's guitar is rarely in tune), room reverb, background noise
  * laptop microphone: weak below ~150 Hz, so the low E fundamental (82 Hz) is mostly gone
  * player errors: a dead (muted) string, a finger on the wrong fret, a string that should not be played
"""
from __future__ import annotations

import numpy as np

from chords import LIBRARY, OPEN_MIDI, midi_hz

FS = 22050


def pluck(f0, dur, fs=FS, rng=None, B=None, pos=None, dead=False):
    rng = rng or np.random.default_rng()
    n = int(dur * fs)
    t = np.arange(n) / fs
    if dead:  # finger touching the string: short thump, almost no pitch
        y = np.zeros(n)
        k = int(0.04 * fs)
        y[:k] = rng.normal(0, 1, k) * np.exp(-np.arange(k) / (0.006 * fs))
        y = np.convolve(y, np.ones(8) / 8, mode="same")
        for h in (1, 2):
            y += 0.3 / h * np.sin(2 * np.pi * h * f0 * t) * np.exp(-t / 0.025)
        return 0.35 * y
    B = B if B is not None else rng.uniform(5e-5, 2.5e-4)
    pos = pos if pos is not None else rng.uniform(0.12, 0.25)  # pluck position as fraction of the string
    y = np.zeros(n)
    tau0 = rng.uniform(1.2, 2.5) * (110.0 / max(f0, 80.0)) ** 0.3
    for h in range(1, 40):
        fh = h * f0 * np.sqrt(1 + B * h * h)
        if fh > fs / 2.3:
            break
        amp = abs(np.sin(np.pi * h * pos)) / h ** 1.0
        tau = tau0 / (1 + 0.25 * (h - 1) + 2e-4 * fh)
        y += amp * np.sin(2 * np.pi * fh * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / tau)
    att = min(n, int(0.003 * fs))
    y[:att] *= np.linspace(0, 1, att)
    y[: int(0.01 * fs)] += rng.normal(0, 0.05, int(0.01 * fs))  # pick noise
    return y / (np.abs(y).max() + 1e-9)


def fft_filter(x, fs, gain_fn):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return np.fft.irfft(X * gain_fn(f), n=len(x))


def laptop_mic(f, fc=150.0):
    """2nd-order high-pass magnitude + gentle top roll-off."""
    r = (f / fc) ** 2
    return r / np.sqrt(1 + r * r) / np.sqrt(1 + (f / 7000.0) ** 4)


def reverb(x, fs, rt60, rng):
    if rt60 <= 0:
        return x
    n = int(rt60 * fs)
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1.0 / 0.15
    y = np.convolve(x, ir * 0.15)[: len(x)]
    return y


def pink(n, rng):
    X = np.fft.rfft(rng.normal(0, 1, n))
    f = np.arange(len(X)); f[0] = 1
    return np.fft.irfft(X / np.sqrt(f), n=n)


def strum(chord: str, *, dur=2.0, fs=FS, rng=None, direction="down", errors=(), detune_cents=0.0,
          snr_db=None, rt60=0.0, mic=False, lead=0.25):
    """Render one strum. errors: list of tuples
         ("dead", string)              string sounds dead (finger touching it)
         ("fret", string, new_fret)    string fretted at the wrong fret
         ("extra", string, fret)       a string that should be silent is played (open = fret 0)
         ("skip", string)              string not hit at all
    Returns (audio, truth) where truth = {string: midi or 'dead'} for what actually sounded.
    """
    rng = rng or np.random.default_rng()
    c = LIBRARY[chord]
    sounding = {s: c.string_midi(s) for s in c.played}
    dead = set()
    for e in errors:
        if e[0] == "dead":
            dead.add(e[1])
        elif e[0] == "fret":
            sounding[e[1]] = OPEN_MIDI[e[1]] + e[2]
        elif e[0] == "extra":
            sounding[e[1]] = OPEN_MIDI[e[1]] + e[2]
        elif e[0] == "skip":
            sounding.pop(e[1], None)
    order = sorted(sounding, reverse=(direction == "down"))  # down = 6 -> 1
    n = int((dur + lead) * fs)
    out = np.zeros(n)
    t = lead
    for s in order:
        cents = rng.uniform(-detune_cents, detune_cents) if detune_cents else 0.0
        f0 = midi_hz(sounding[s] + cents / 100.0)
        y = pluck(f0, dur, fs, rng, dead=s in dead) * rng.uniform(0.6, 1.0)
        k = int(t * fs)
        out[k:k + len(y)] += y[: n - k]
        t += rng.uniform(0.008, 0.025)
    out = reverb(out, fs, rt60, rng)
    if mic:
        out = fft_filter(out, fs, laptop_mic)
    if snr_db is not None:
        noise = pink(n, rng)
        p_sig = np.mean(out[int(lead * fs): int((lead + 0.5) * fs)] ** 2)
        noise *= np.sqrt(p_sig / (np.mean(noise ** 2) * 10 ** (snr_db / 10)))
        out = out + noise
    out /= np.abs(out).max() + 1e-9
    truth = {s: ("dead" if s in dead else sounding[s]) for s in sounding}
    return (0.8 * out).astype(np.float32), truth


def save_wav(path, x, fs=FS):
    import wave
    x16 = np.clip(x * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs); w.writeframes(x16.tobytes())


def load_wav(path):
    import wave
    with wave.open(str(path), "rb") as w:
        fs, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype={2: "<i2", 4: "<i4"}[sw]).astype(np.float32)
    x = x.reshape(-1, ch).mean(axis=1) / (2 ** (8 * sw - 1))
    return x, fs


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(0)
    seq = [strum(c, dur=1.4, rng=rng, mic=True, rt60=0.3, snr_db=25)[0] for c in ("C", "Am", "F_easy", "G")]
    save_wav(sys.argv[1] if len(sys.argv) > 1 else "demo_strums.wav", np.concatenate(seq))
