"""Analyse a record_live.py session: how far the camera's fingertips are from where the fingers really were.

  .venv/bin/python analyze_live.py ../recordings/<folder> [--guitar steel]

Ground truth comes from the ear: right after a strum the audio checker accepted as the expected chord, the
fingers must have been on that chord's targets. For those frames we measure, in fretboard mm,
  contact point - target    (what the app used)        and   raw TIP - target (MediaPipe fingertip)
per finger, along the neck (du) and across the strings (dv), and what a per-session constant offset would leave.
Writes summary.json and a scatter plot next to the recording.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from engine import GUITARS
from fretcoach import Fretboard, fret_distance

TIP_IDX = {"index": 2, "middle": 3, "ring": 4, "pinky": 5}   # positions inside overlay["hand"]


def board_H(grid, size, g):
    """Image(px) -> world(mm) homography from the overlay's string lines (6 strings x nut/fret 5)."""
    fb = Fretboard(corners={"nut_6": (0, 0), "nut_1": (1, 0), "far_6": (0, 1), "far_1": (1, 1)}, **g)
    u5 = float(fret_distance(5, g["scale_mm"]))
    img, wld = [], []
    for i, s in enumerate(range(6, 0, -1)):
        a, b = grid["strings"][i]
        img += [a, b]
        wld += [[0.0, fb.string_v(s, 0.0)], [u5, fb.string_v(s, u5)]]
    img = np.float32(img) * np.float32(size)
    H, _ = cv2.findHomography(img, np.float32(wld))
    return H, fb


def to_w(H, p, size):
    return cv2.perspectiveTransform(np.float32([[np.float32(p) * size]]), H)[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--guitar", default="steel")
    ap.add_argument("--window", type=float, default=0.6, help="s after an accepted strum counted as 'fingers on target'")
    a = ap.parse_args()
    D = Path(a.folder)
    g = GUITARS[a.guitar]
    S = [json.loads(l) for l in open(D / "states.jsonl")]
    S = [s for s in S if "_error" not in s]

    # accepted strums (dedupe the rolling event list)
    ok_ev = {}
    for s in S:
        for e in s.get("audio", {}).get("events", []):
            ok_ev[e["t"]] = e
    accepted = sorted(e["t"] for e in ok_ev.values() if e["ok"])
    rejected = sorted(e["t"] for e in ok_ev.values() if not e["ok"])

    rows = []
    fb_cache = None
    for s in S:
        ov = s.get("overlay") or {}
        if not ov.get("grid") or not ov.get("fingers") or s["lesson"].get("mode") not in ("song", "learn", "drill"):
            continue
        t = s["t"]
        near = [x for x in accepted if 0 <= t - x <= a.window]
        if not near:
            continue
        size = np.float32(s["size"])
        H, fb = board_H(ov["grid"], size, g)
        fb_cache = fb
        hand = ov.get("hand")
        for f in ov["fingers"]:
            tgt = to_w(H, f["target"], size)
            cp = to_w(H, f["p"], size)
            tip = to_w(H, hand[TIP_IDX[f["finger"]]], size) if hand else None
            fret = f["want"][1]
            fw = float(fret_distance(fret, g["scale_mm"]) - fret_distance(fret - 1, g["scale_mm"]))
            rows.append({"t": t, "finger": f["finger"], "chord": s["lesson"].get("expected"), "want": f["want"],
                         "got": f["got"], "du": float(cp[0] - tgt[0]), "dv": float(cp[1] - tgt[1]),
                         "tip_du": None if tip is None else float(tip[0] - tgt[0]),
                         "tip_dv": None if tip is None else float(tip[1] - tgt[1]),
                         "fret_w": fw, "track": ov["tracking"].get("source")})

    out = {"accepted_strums": len(accepted), "rejected_strums": len(rejected), "frames_used": len({r["t"] for r in rows})}
    if not rows:
        print(json.dumps(out, indent=2))
        return
    sp = fb_cache.span_nut_mm / 5
    per = {}
    for f in ("index", "middle", "ring", "pinky"):
        R = [r for r in rows if r["finger"] == f]
        if not R:
            continue
        du = np.array([r["du"] for r in R]); dv = np.array([r["dv"] for r in R])
        tdu = np.array([r["tip_du"] for r in R if r["tip_du"] is not None])
        tdv = np.array([r["tip_dv"] for r in R if r["tip_dv"] is not None])
        hit = np.mean([r["got"] == r["want"] for r in R])
        per[f] = {"n": len(R), "hit_rate": round(float(hit), 3),
                  "du_median_mm": round(float(np.median(du)), 1), "du_iqr_mm": round(float(np.subtract(*np.percentile(du, [75, 25]))), 1),
                  "dv_median_mm": round(float(np.median(dv)), 1), "dv_iqr_mm": round(float(np.subtract(*np.percentile(dv, [75, 25]))), 1),
                  "dv_median_strings": round(float(np.median(dv) / sp), 2),
                  "tip_du_median_mm": round(float(np.median(tdu)), 1) if len(tdu) else None,
                  "tip_dv_median_mm": round(float(np.median(tdv)), 1) if len(tdv) else None}
    out["per_finger"] = per
    du = np.array([r["du"] for r in rows]); dv = np.array([r["dv"] for r in rows])
    med = np.median(du), np.median(dv)
    # what a single per-session offset (= ideal finger calibration) would leave
    fw = np.array([r["fret_w"] for r in rows])
    ok_after = np.mean((np.abs(du - med[0]) < fw / 2) & (np.abs(dv - med[1]) < sp / 2))
    ok_before = np.mean([r["got"] == r["want"] for r in rows])
    # per-finger offsets
    off_f = {f: (np.median([r["du"] for r in rows if r["finger"] == f]), np.median([r["dv"] for r in rows if r["finger"] == f]))
             for f in per}
    ok_pf = np.mean([(abs(r["du"] - off_f[r["finger"]][0]) < r["fret_w"] / 2) and (abs(r["dv"] - off_f[r["finger"]][1]) < sp / 2)
                     for r in rows])
    out["all"] = {"du_median_mm": round(float(med[0]), 1), "dv_median_mm": round(float(med[1]), 1),
                  "cell_hit_rate_as_run": round(float(ok_before), 3),
                  "cell_hit_rate_with_one_offset": round(float(ok_after), 3),
                  "cell_hit_rate_with_per_finger_offset": round(float(ok_pf), 3),
                  "string_spacing_mm": round(sp, 2)}
    by_track = {}
    for src in sorted({r["track"] for r in rows}):
        R = [r for r in rows if r["track"] == src]
        by_track[src] = {"n": len(R), "hit": round(float(np.mean([r["got"] == r["want"] for r in R])), 3)}
    out["by_tracking_source"] = by_track
    (D / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        for f, c in zip(per, ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
            R = [r for r in rows if r["finger"] == f]
            ax.scatter([r["du"] for r in R], [r["dv"] for r in R], s=6, alpha=.4, c=c, label=f)
        ax.axhline(sp / 2, c="k", lw=.5, ls="--"); ax.axhline(-sp / 2, c="k", lw=.5, ls="--")
        ax.axvline(0, c="k", lw=.5)
        ax.set_xlabel("du: along neck, + toward body (mm)"); ax.set_ylabel("dv: across strings, + toward string 1 (mm)")
        ax.legend(); ax.set_title("contact point − target, frames right after an accepted strum")
        fig.tight_layout(); fig.savefig(D / "finger_error.png", dpi=120)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
