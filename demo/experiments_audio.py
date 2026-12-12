"""A1-A3: does the audio check work, before we have a real guitar?

Synthetic strums (synth.py) of the seven shapes the lessons use, in three rooms:
  quiet   laptop mic, small room reverb (RT60 0.3 s), SNR 30 dB
  noisy   laptop mic, RT60 0.5 s, SNR 10 dB (pink noise: fan, traffic, a classmate talking)
  detuned laptop mic, SNR 25 dB, every string up to +-20 cents off (a guitar nobody tuned this week)

A1 clean strums: how often does the check wrongly complain?            (false alarm)
A2 one error per strum: dead string / wrong fret / extra open string:  detected? on the right string?
A3 onset detector: exactly one onset per strum?  + analysis time
A4 voting: the app only reports a problem that shows up in 2 of the last 3 strums (a beginner's mistake
   repeats, a false alarm does not). Measured on groups of 3 strums.
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from audio import FS, analyse_file, audio_blind_strings
from chords import LIBRARY
from synth import strum

OUT = Path(__file__).parent.parent / "results"
SHAPES = ["Em", "Am", "C", "F_easy", "G_easy", "G", "D"]
ROOMS = {
    "quiet": dict(mic=True, rt60=0.3, snr_db=30),
    "noisy": dict(mic=True, rt60=0.5, snr_db=10),
    "detuned": dict(mic=True, rt60=0.3, snr_db=25, detune_cents=20),
}


def error_cases(chord):
    c = LIBRARY[chord]
    cases = []
    for s in c.played:
        cases.append((("dead", s), s, "dead"))
    for s in c.played:
        f = c.fret_of(s)
        if f > 0:  # fretted string: finger one fret off
            for nf in (f - 1, f + 1):
                cases.append((("fret", s, nf), s, "fret"))
    for s in c.muted:
        cases.append((("extra", s, 0), s, "extra"))
    return cases


def flagged(check):
    """string -> kind the check reported."""
    out = {}
    for s, st in check.strings.items():
        if st == "missing":
            out[s] = "dead"
        elif isinstance(st, tuple):
            out[s] = "fret"
    for s, _, _ in check.extras:
        out[s] = "extra"
    return out


def run_one(chord, room, rng, errors=()):
    x, _ = strum(chord, errors=list(errors), rng=rng, dur=1.6, **ROOMS[room])
    t = time.perf_counter()
    res = analyse_file(x, FS, chord)
    dt = (time.perf_counter() - t) * 1000
    return res, dt


def vote(checks, s=None, kind=None):
    """2-of-3 rule. Clean groups: 'complaint' if >=2 strums are not ok. Error groups: detected if >=2 strums
    flag the same string with the same kind."""
    if s is None:
        return sum(1 for c in checks if c is None or not c.ok) >= 2
    return sum(1 for c in checks if c is not None and flagged(c).get(s) == kind) >= 2


def main(reps_clean=25, reps_err=4):
    rng = np.random.default_rng(7)
    summary = {"A1_false_alarm": {}, "A2": {}, "A3": {}, "audio_blind": {c: audio_blind_strings(c) for c in SHAPES}}
    onset_counts, times = defaultdict(list), []
    by_kind = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0]))  # room -> kind -> [n, detected, right, blind, detected&blind]
    chord_id = defaultdict(lambda: [0, 0])
    for room in ROOMS:
        fa = {}
        for chord in SHAPES:
            bad = 0
            for _ in range(reps_clean):
                res, dt = run_one(chord, room, rng)
                onset_counts[room].append(len(res))
                times.append(dt)
                if not res or not res[0][1].ok:
                    bad += 1
                if res:
                    best = res[0][1].best_chord.replace("_easy", "")
                    chord_id[room][0] += 1
                    chord_id[room][1] += best == chord.replace("_easy", "")
            fa[chord] = round(bad / reps_clean, 3)
            for err, s, kind in error_cases(chord):
                blind = kind == "dead" and s in audio_blind_strings(chord)
                for _ in range(reps_err):
                    res, _ = run_one(chord, room, rng, [err])
                    r = by_kind[room][kind]
                    r[0] += 1
                    r[3] += blind
                    if res and not res[0][1].ok:
                        r[1] += 1
                        r[4] += blind
                        r[2] += flagged(res[0][1]).get(s) == kind
        summary["A1_false_alarm"][room] = fa
        # A4: groups of three strums
        v_clean, v_err, v_err_aud = [], [], []
        for chord in SHAPES:
            for _ in range(max(3, reps_clean // 5)):
                v_clean.append(vote([(run_one(chord, room, rng)[0] or [(0, None)])[0][1] for _ in range(3)]))
            for err, s, kind in error_cases(chord):
                checks = [(run_one(chord, room, rng, [err])[0] or [(0, None)])[0][1] for _ in range(3)]
                hit = vote(checks, s, kind)
                v_err.append(hit)
                if not (kind == "dead" and s in audio_blind_strings(chord)):
                    v_err_aud.append(hit)
        summary.setdefault("A4_vote", {})[room] = {
            "false_alarm_groups": round(float(np.mean(v_clean)), 3), "n_clean_groups": len(v_clean),
            "error_found_right_string": round(float(np.mean(v_err)), 3),
            "error_found_right_string_audible_only": round(float(np.mean(v_err_aud)), 3), "n_error_groups": len(v_err)}
        print(room, "vote", summary["A4_vote"][room])
        summary["A2"][room] = {k: {"n": v[0], "detected": round(v[1] / v[0], 3),
                                   "detected_audible_only": round((v[1] - v[4]) / max(1, v[0] - v[3]), 3),
                                   "right_string_and_kind": round(v[2] / v[0], 3),
                                   "share_on_audio_blind_strings": round(v[3] / v[0], 3)}
                               for k, v in by_kind[room].items()}
        oc = np.array(onset_counts[room])
        summary["A3"][room] = {"exactly_one_onset": round(float(np.mean(oc == 1)), 3),
                               "zero": round(float(np.mean(oc == 0)), 3), "two_plus": round(float(np.mean(oc >= 2)), 3),
                               "chord_id_acc": round(chord_id[room][1] / max(1, chord_id[room][0]), 3)}
        print(room, "false alarm", fa)
        print(room, "errors", summary["A2"][room])
        print(room, "onsets/id", summary["A3"][room])
    summary["analysis_ms_mean"] = round(float(np.mean(times)), 1)
    (OUT / "audio_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


if __name__ == "__main__":
    main()
