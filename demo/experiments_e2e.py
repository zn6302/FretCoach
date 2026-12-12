"""E10: the whole vision pipeline on the synthetic shaking video (E9 scenarios), against ground truth.

E9 measured only the fretboard tracker. Here MediaPipe also runs on every moving, blurred frame, so the error
includes the hand landmarks. Per finger and frame: is the judged (string, fret) the right one?
Variants: raw per-frame judgement vs. the app's smoothing (median of 10 frames in fretboard coordinates).
"""
import json
import sys
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

import experiments_shake as E
from experiments_movement import CHORD, CORNERS, K, OUT, PIVOT_MM, ROOT
from fretcoach import CHORDS, Fretboard, check_chord, contact_point
from probe_hands import make_landmarker
from tracker import FretboardTracker


def video_landmarker():
    o = mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(E.ROOT / "demo" / "models" / "hand_landmarker.task")),
                                              running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1)
    return mp.tasks.vision.HandLandmarker.create_from_options(o)


def main(scens=("static", "calm", "normal", "lively"), ks=(0.4,), stabilize=False, seed=5, pad=0):
    """pad > 0: extend the photo's bottom by `pad` px of background, i.e. the camera framing the app asks for.
    In am.jpg the hand is only 83 px (6.9 % of the width) above the bottom edge even at rest."""
    rng = np.random.default_rng(seed)
    ref = cv2.imread(str(ROOT / "test_images" / "am.jpg"))
    if pad:
        ref = cv2.copyMakeBorder(ref, 0, pad, 0, 0, cv2.BORDER_REPLICATE)
    h, w = ref.shape[:2]
    base = Fretboard(CORNERS, far_fret=5, scale_mm=650.0, span_nut_mm=43.0)
    res = make_landmarker(num_hands=1).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)))
    lms0 = np.array([[p.x * w, p.y * h] for p in res.hand_landmarks[0]], dtype=np.float32)
    fingers = np.float32([r["point"] for r in check_chord(base, lms0, CHORD, K)])
    fg = E.foreground_mask(base, lms0, h, w)
    bg = cv2.inpaint(ref, (fg > 10).astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA).astype(np.float32)
    hand_c = fingers.mean(axis=0).astype(np.float64)
    u, v = base.to_world([hand_c])[0]
    pa = base.to_image([[u, v + 1.0]])[0] - base.to_image([[u, v]])[0]
    pl = base.to_image([[u + 1.0, v]])[0] - base.to_image([[u, v]])[0]
    geo = (pa, pl, hand_c + pl * PIVOT_MM)
    out = {}
    for si, scen in enumerate(scens):
        p = E.SCENARIOS.get(scen, dict(drift=0, swing=0, scale=0, tilt=0, vib=0, shift_rate=0, shift_mm=0, shift_deg=0))
        # the trajectory gets its own generator, so the same seed gives the same motion whatever the frame size
        # (pad) or the scenarios before it: comparisons between variants are then truly paired
        m = E.motion_series(p, np.random.default_rng([seed, si, 7]))
        frames, Ms = E.render_video(ref, fg, bg, m, geo, hand_c, rng)
        for k in ks:
            lm = video_landmarker()
            trk = FretboardTracker(frames[0], base.H @ np.linalg.inv(Ms[0]), None, method="hybrid", smooth=False)
            bufs = {f: deque(maxlen=10) for f in CHORDS[CHORD]}
            votes = {f: deque(maxlen=15) for f in CHORDS[CHORD]}
            vote_state = []   # per frame: any finger declared wrong? all declared ok?
            raw_ok, sm_ok, det, lm_err, guard, speed = [], [], 0, [], [], []
            prev_c = None
            for i, (img, M) in enumerate(zip(frames, Ms)):
                lt = cv2.perspectiveTransform(lms0.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
                Hc, st = trk.update(img, lt, t=i / 30)
                if stabilize:
                    # undo the guitar's motion: warp the frame back into the calibration frame's view, run MediaPipe
                    # there, and map the landmarks forward again (G = calibration image -> current image)
                    G = trk.G
                    stab = cv2.warpPerspective(img, np.linalg.inv(G), (w, h))
                    r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(stab, cv2.COLOR_BGR2RGB)), int(i * 1000 / 30))
                    for hand in r.hand_landmarks:
                        P = cv2.perspectiveTransform(np.float64([[[q.x * w, q.y * h]] for q in hand]), G).reshape(-1, 2)
                        for q, (x, y) in zip(hand, P):
                            q.x, q.y = x / w, y / h
                else:
                    r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), int(i * 1000 / 30))
                c_img = cv2.perspectiveTransform(np.float64([[[60.0, 20.0]]]), np.linalg.inv(Hc)).ravel()   # tracker's view of the neck
                spd = 0.0 if prev_c is None else float(np.linalg.norm(c_img - prev_c))
                prev_c = c_img
                if not r.hand_landmarks:
                    continue
                det += 1
                L = np.array([[q.x * w, q.y * h] for q in r.hand_landmarks[0]], np.float32)
                b = Fretboard.__new__(Fretboard); b.__dict__.update(base.__dict__); b.H, b.H_inv = Hc, np.linalg.inv(Hc)
                # landmark error vs. the still photo's landmarks moved by the true motion (mm, across strings)
                lm_err.append(float(np.median(np.abs(b.to_world(L[[8, 12, 16]]) - b.to_world(lt[[8, 12, 16]]))[:, 1])))
                ro, so = [], []
                for f, (ws, wf) in CHORDS[CHORD].items():
                    wpt = b.to_world([contact_point(L, f, k)])[0]
                    bufs[f].append(wpt)
                    loc = b.locate(b.to_image([wpt])[0]); ro.append((loc["string"], loc["fret"]) == (ws, wf))
                    med = np.median(np.array(bufs[f]), axis=0)
                    loc = b.locate(b.to_image([med])[0]); so.append((loc["string"], loc["fret"]) == (ws, wf))
                    votes[f].append(so[-1])
                raw_ok.append(ro); sm_ok.append(so)
                # asymmetric decision (engine.FingerState): wrong only if >=70% of the last 15 say wrong
                dec = ["ok" if np.mean(q) >= 0.5 else ("wrong" if 1 - np.mean(q) >= 0.7 else "unsure") for q in votes.values()]
                vote_state.append((any(d == "wrong" for d in dec), all(d == "ok" for d in dec)))
                mg = min(L[:, 0].min() / w, 1 - L[:, 0].max() / w, L[:, 1].min() / h, 1 - L[:, 1].max() / h)
                guard.append(mg >= 0.06)                 # the app's framing guard (engine.EDGE_MARGIN)
                speed.append(spd)
            R, Sm = np.array(raw_ok), np.array(sm_ok)
            out[f"{scen}_k{k}"] = {"hand_detected": round(det / len(frames), 3),
                                   "landmark_jitter_across_mm_median": round(float(np.median(lm_err)), 2),
                                   "per_finger_raw": dict(zip(CHORDS[CHORD], R.mean(0).round(3).tolist())),
                                   "per_finger_median10": dict(zip(CHORDS[CHORD], Sm.mean(0).round(3).tolist())),
                                   "all3_raw": round(float(R.all(1).mean()), 3), "all3_median10": round(float(Sm.all(1).mean()), 3),
                                   "judged_share_with_edge_guard": round(float(np.mean(guard)), 3),
                                   "all3_median10_with_edge_guard": round(float(Sm[np.array(guard)].all(1).mean()), 3) if any(guard) else None}
            VS = np.array(vote_state)
            out[f"{scen}_k{k}"]["vote15_false_wrong_rate"] = round(float(VS[:, 0].mean()), 3)
            out[f"{scen}_k{k}"]["vote15_all_ok_rate"] = round(float(VS[:, 1].mean()), 3)
            out[f"{scen}_k{k}"]["median10_false_wrong_rate"] = round(float(1 - Sm.all(1).mean()), 3)
            sp = np.array(speed)
            for thr in (2.0, 4.0):   # px/frame of the neck in the tracker (~0.45 / 0.9 mm per frame here)
                g = np.array(guard) & (sp < thr)
                out[f"{scen}_k{k}"][f"still<{thr}px: judged_share"] = round(float(g.mean()), 3)
                out[f"{scen}_k{k}"][f"still<{thr}px: all3_median10"] = round(float(Sm[g].all(1).mean()), 3) if g.any() else None
            print(scen, k, out[f"{scen}_k{k}"], flush=True)
    return out


def multi_seed(seeds=(1, 2, 3, 4, 5), scens=("calm", "normal", "lively"), pad=0):
    """Results swing a lot with the random trajectory (normal: 53-76 % between two runs), so report mean +- sd."""
    keys = ["all3_median10", "all3_median10_with_edge_guard", "judged_share_with_edge_guard", "vote15_false_wrong_rate",
            "vote15_all_ok_rate", "landmark_jitter_across_mm_median"]
    runs = [main(scens=scens, seed=s, pad=pad) for s in seeds]
    out = {}
    for k in runs[0]:
        out[k] = {m: {"mean": round(float(np.mean([r[k][m] for r in runs if r[k][m] is not None])), 3),
                      "sd": round(float(np.std([r[k][m] for r in runs if r[k][m] is not None])), 3)} for m in keys}
    out["_seeds"] = list(seeds)
    out["_pad_px"] = pad
    return out


if __name__ == "__main__":
    if "--multi" in sys.argv:
        pad = int(sys.argv[sys.argv.index("--pad") + 1]) if "--pad" in sys.argv else 0
        o = multi_seed(pad=pad)
        (OUT / ("e2e_multiseed_summary.json" if not pad else f"e2e_multiseed_pad{pad}_summary.json")).write_text(json.dumps(o, ensure_ascii=False, indent=1))
        print(json.dumps(o, ensure_ascii=False, indent=1))
    else:
        o = main()
        (OUT / "e2e_summary.json").write_text(json.dumps(o, ensure_ascii=False, indent=1))
