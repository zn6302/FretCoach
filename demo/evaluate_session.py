"""Evaluate a recorded session (record_session.py) offline with the same pipeline the app uses.

  .venv/bin/python evaluate_session.py ../recordings/20261212_1400_A [--guitar steel] [--k 0.4]

Per take (chord x condition):
  vision  share of settled frames in which each finger is judged right; for a wrong_string / wrong_fret take,
          whether the system flags THAT finger (detected) and where it thinks the finger is
  audio   per strum: ok? which strings flagged; 2-of-3 vote over the take
  fused   the verdict the app would show (fusion.fuse), share of frames per state
Whole session:
  guitar motion: how far the fretboard really moved (mm at the hand, from the tracker) -> replaces the guessed
  E9 scenarios; tracker lost frames; hand detection rate; strums detected per take.
Writes eval.json and eval.md into the session folder.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from audio import FS as AFS, OnsetDetector, SKIP_S, WIN_S, verify, audio_blind_strings
from chords import LIBRARY
from engine import GUITARS, MODEL, FingerState
from fretcoach import Fretboard, contact_point
from fusion import AudioVote, fuse
from synth import load_wav
from tracker import FretboardTracker


def landmarker():
    o = mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                                              running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
    return mp.tasks.vision.HandLandmarker.create_from_options(o)


def board_with(template, H):
    b = Fretboard.__new__(Fretboard)
    b.__dict__.update(template.__dict__)
    b.H, b.H_inv = H, np.linalg.inv(H)
    return b


def pick_hand(hands, w, h, board):
    best, bd = None, 1e9
    for lm in hands:
        pts = np.array([[p.x * w, p.y * h] for p in lm], np.float32)
        tips = board.to_world(pts[[8, 12, 16, 20]])
        u, v = tips[:, 0], tips[:, 1]
        d = float(np.mean(np.maximum(0, -u) + np.maximum(0, u - 200) + np.maximum(0, -10 - v) + np.maximum(0, v - 55)))
        if d < bd:
            best, bd = pts, d
    return best, bd


def take_chord(take, t, t0):
    c = take["chord"]
    if ">" in c:          # change takes: we cannot know which of the two is meant at each instant
        return None
    return None if c == "none" else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--guitar", choices=list(GUITARS))
    ap.add_argument("--k", type=float, default=0.4)
    ap.add_argument("--dwell", type=float, default=0.5)
    a = ap.parse_args()
    F = Path(a.folder)
    meta = json.loads((F / "meta.json").read_text())
    takes = json.loads((F / "takes.json").read_text())
    calib = json.loads((F / "calib.json").read_text())
    calib = calib[0] if isinstance(calib, list) else {"frame": 0, "corners": calib}
    ftimes = json.loads((F / "frame_times.json").read_text()) if (F / "frame_times.json").exists() else None
    guitar = a.guitar or meta.get("guitar", "steel")
    template = None

    # ---------------- audio: every strum, assigned to a take by time
    x, fs = load_wav(F / "audio.wav")
    if fs != AFS:
        n = int(len(x) * AFS / fs)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    onsets = OnsetDetector(AFS).feed(x)
    off = meta.get("audio_offset_s", 0.0)
    strums = defaultdict(list)                     # take id -> [(t, StrumCheck)]
    for o in onsets:
        t = o / AFS + off
        tk = next((k for k in takes if k["t_start"] <= t <= k.get("t_end", -1)), None)
        if tk is None or take_chord(tk, t, 0) is None:
            continue
        s0 = o + int(SKIP_S * AFS)
        seg = x[s0:s0 + int(WIN_S * AFS)]
        if len(seg) == int(WIN_S * AFS):
            strums[tk["id"]].append((t, verify(seg, tk["chord"], AFS)))

    # ---------------- vision: one pass over the whole video, tracker running continuously
    cap = cv2.VideoCapture(str(F / "video.mp4"))
    lmk = landmarker()
    states = {}
    per_take = defaultdict(lambda: {"frames": 0, "hand": 0, "judged": 0, "finger_ok": Counter(), "finger_wrong": Counter(),
                                    "finger_got": defaultdict(Counter), "fused": Counter(), "all_ok": 0})
    motion, lost, fi, tracker = [], 0, -1, None
    vote_by_take = {}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        h, w = frame.shape[:2]
        t = ftimes[fi] if ftimes and fi < len(ftimes) else fi / 30.0
        res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(t * 1000))
        if fi < calib["frame"]:
            continue
        hands_all = (np.concatenate([[[p.x * w, p.y * h] for p in lm] for lm in res.hand_landmarks])
                     if res.hand_landmarks else None)
        if tracker is None:
            template = Fretboard({k: tuple(v) for k, v in calib["corners"].items()}, **GUITARS[guitar])
            tracker = FretboardTracker(frame, template.H, hands_all, method="hybrid", smooth=False)
            ref_c = template.to_image([[60.0, 20.0]])[0]          # a point near the 2nd fret, mid-neck
            continue
        H, st = tracker.update(frame, hands_all, t=t)
        lost += not st["ok"]
        board = board_with(template, H)
        # motion of the fretboard relative to the calibration frame, in mm at the 2nd fret
        motion.append((t, float(np.linalg.norm(board.to_world([ref_c])[0] - np.array([60.0, 20.0])))))
        tk = next((k for k in takes if k["t_start"] <= t <= k.get("t_end", -1)), None)
        if tk is None:
            continue
        P = per_take[tk["id"]]
        P["frames"] += 1
        chord = take_chord(tk, t, 0)
        if tk["id"] not in vote_by_take:
            vote_by_take[tk["id"]] = AudioVote()
            states = {f: FingerState() for f in ("index", "middle", "ring", "pinky")}
        vote = vote_by_take[tk["id"]]
        for (ts, chk) in strums.get(tk["id"], []):
            if ts <= t and all(ts != q[0] for q in vote.hist):
                vote.add(ts, chk)
        if not res.hand_landmarks:
            if chord is None:
                P["fused"]["no_hand"] += 1
            continue
        lms, d_off = pick_hand(res.hand_landmarks, w, h, board)
        P["hand"] += 1
        vision = {"available": False, "fingers": {}}
        if chord and st["ok"] and d_off <= 25:
            vision["available"] = True
            P["judged"] += 1
            for finger, (ws, wf) in LIBRARY[chord].fingers.items():
                S = states[finger]
                sm = S.update(board.to_world([contact_point(lms, finger, a.k)])[0], t)
                loc = board.locate(board.to_image([sm])[0])
                got = (loc["string"], loc["fret"])
                settled = t - S.still_since >= a.dwell
                status = S.judge(got == (ws, wf), settled)          # the app's asymmetric vote
                vision["fingers"][finger] = {"status": status, "hint": "", "got": got}
                if settled:
                    P["finger_ok" if status == "ok" else "finger_wrong"][finger] += 1
                    P["finger_got"][finger][got] += 1
            P["all_ok"] += all(v["status"] == "ok" for v in vision["fingers"].values())
            P["fused"][fuse(chord, vision, vote, t).state] += 1
        elif chord is None and tk["condition"] == "no_hand":
            P["fused"]["judged_while_no_hand" if d_off <= 25 else "ignored"] += 1
    cap.release()

    # ---------------- per-take verdicts against the labels
    rows = []
    for tk in takes:
        P, S = per_take[tk["id"]], strums.get(tk["id"], [])
        cond, chord = tk["condition"], tk["chord"]
        row = {"id": tk["id"], "chord": chord, "condition": cond, "frames": P["frames"],
               "hand_rate": round(P["hand"] / max(1, P["frames"]), 2), "judged_rate": round(P["judged"] / max(1, P["frames"]), 2),
               "strums": len(S), "audio_ok_rate": round(np.mean([c.ok for _, c in S]), 2) if S else None,
               "fused": dict(P["fused"])}
        settled = {f: P["finger_ok"][f] + P["finger_wrong"][f] for f in set(P["finger_ok"]) | set(P["finger_wrong"])}
        row["finger_ok_rate"] = {f: round(P["finger_ok"][f] / n, 2) for f, n in settled.items() if n}
        row["all3_ok_rate"] = round(P["all_ok"] / max(1, P["judged"]), 2)
        if cond.startswith(("wrong_string", "wrong_fret")):
            _, finger, n = cond.split(":")
            n = int(n)
            s0, f0 = LIBRARY[chord].fingers[finger]
            want_got = (n, f0) if cond.startswith("wrong_string") else (s0, n)
            gotc = P["finger_got"][finger]
            tot = sum(gotc.values())
            row["vision_flagged_rate"] = round(P["finger_wrong"][finger] / max(1, tot), 2)
            row["vision_located_rate"] = round(gotc[want_got] / max(1, tot), 2)
            row["expected"] = f"{finger} wrong, at {want_got}"
        elif cond.startswith(("mute", "extra")):
            kind, s = cond.split(":")
            s = int(s)
            flags = []
            for _, c in S:
                if kind == "mute":
                    flags.append(c.strings.get(s) in ("missing", "unsure"))
                else:
                    flags.append(any(e[0] == s for e in c.extras))
            row["audio_flagged_rate"] = round(float(np.mean(flags)), 2) if flags else None
            row["audio_blind"] = kind == "mute" and s in audio_blind_strings(chord)
            v = AudioVote()
            for tt, c in S:
                v.add(tt, c)
            row["audio_voted"] = [list(p) for p in v.problems(S[-1][0] if S else 0)]
            row["expected"] = f"audio flags string {s} ({kind})"
        rows.append(row)

    m = np.array([d for _, d in motion]) if motion else np.zeros(1)
    vel = np.abs(np.diff(m)) * 30 if len(m) > 1 else np.zeros(1)
    summary = {"session": F.name, "guitar": guitar, "frames": fi + 1, "tracker_lost_frames": int(lost),
               "guitar_motion_mm_at_fret2": {"p50": round(float(np.median(m)), 1), "p95": round(float(np.percentile(m, 95)), 1),
                                              "max": round(float(m.max()), 1), "speed_p95_mm_s": round(float(np.percentile(vel, 95)), 1)},
               "strums_detected": sum(len(v) for v in strums.values()), "takes": rows}
    (F / "eval.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    lines = [f"# {F.name}", "", f"- guitar motion at fret 2 (mm): {summary['guitar_motion_mm_at_fret2']}",
             f"- tracker lost frames: {lost} / {fi + 1}", "",
             "| # | chord | condition | judged | all fingers ok | audio ok | flagged | located/voted |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        flagged = r.get("vision_flagged_rate", r.get("audio_flagged_rate", ""))
        loc = r.get("vision_located_rate", r.get("audio_voted", ""))
        lines.append(f"| {r['id']} | {r['chord']} | {r['condition']} | {r['judged_rate']} | {r['all3_ok_rate']} | "
                     f"{r['audio_ok_rate']} | {flagged} | {loc} |")
    (F / "eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
