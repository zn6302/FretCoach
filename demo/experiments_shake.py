"""E9: tracking a guitar that keeps moving, under conditions closer to a real webcam than E8.

E8 moved the whole photo rigidly, one pose at a time. Here a 15 s, 30 fps video is synthesised from the Am photo:
  * the guitar (neck strip + fretting hand) moves over a STATIC background (background features become outliers)
  * motion is a time series: slow drift (Ornstein-Uhlenbeck), breathing (0.25 Hz), strumming vibration (4.4 Hz =
    8th notes at 131 BPM), sudden posture shifts, neck swing around the body, distance changes, and
    out-of-plane tilt (yaw / pitch -> perspective, which an affine model cannot express)
  * motion blur from each frame's real velocity (exposure = half the frame time), brightness drift,
    sensor noise, JPEG
Three players (amplitudes are assumptions until Saturday's recordings measure them):
  calm    beginner concentrating, sitting still
  normal  ordinary practice
  lively  moving with the music, re-seating the guitar every few seconds
Error = calibration error in mm at the three fingertips (across strings / along the neck), as in E6-E8.
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib
import mediapipe as mp
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments_movement import CHORD, CORNERS, HALF, K, OUT, PIVOT_MM, ROOT, SIGMA_10, p_correct
from fretcoach import Fretboard, check_chord
from probe_hands import make_landmarker
from tracker import FretboardTracker

FPS, SECONDS = 30, 15
SCENARIOS = {  # sigma of drift (mm), neck swing (deg), distance (%), tilt (deg), strum vib (mm), shifts (per s, mm, deg)
    "calm":   dict(drift=1.5, swing=0.3, scale=1.0, tilt=0.5, vib=0.3, shift_rate=0.0, shift_mm=0, shift_deg=0),
    "normal": dict(drift=4.0, swing=1.0, scale=2.0, tilt=1.5, vib=0.8, shift_rate=1 / 6, shift_mm=6, shift_deg=1.0),
    "lively": dict(drift=8.0, swing=2.0, scale=4.0, tilt=3.0, vib=1.5, shift_rate=1 / 3, shift_mm=12, shift_deg=2.0),
}
METHODS = [("none", False), ("orb", False), ("sift", False), ("sift", True), ("klt", False), ("hybrid", False),
           ("hybrid", True)]


def ou(n, sigma, tau_s, rng):
    a = np.exp(-1 / (tau_s * FPS))
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + sigma * np.sqrt(1 - a * a) * rng.normal()
    return x


def steps(n, rate, size, rng):
    """Posture shifts: random jumps, each eased in over 0.3 s."""
    x = np.zeros(n)
    t = 0
    while rate > 0:
        t += int(rng.exponential(1 / rate) * FPS)
        if t >= n:
            break
        ramp = np.clip((np.arange(n) - t) / (0.3 * FPS), 0, 1)
        x += rng.normal(0, size) * (3 * ramp ** 2 - 2 * ramp ** 3)
    return x


def motion_series(p, rng):
    n = FPS * SECONDS
    tt = np.arange(n) / FPS
    return {
        "across": ou(n, p["drift"], 2.0, rng) + 0.4 * p["drift"] * np.sin(2 * np.pi * 0.25 * tt)
                  + p["vib"] * np.sin(2 * np.pi * 4.4 * tt + rng.uniform(0, 6)) + steps(n, p["shift_rate"], p["shift_mm"], rng),
        "along": ou(n, p["drift"], 2.5, rng) + steps(n, p["shift_rate"], p["shift_mm"], rng),
        "swing": ou(n, p["swing"], 1.5, rng) + steps(n, p["shift_rate"], p["shift_deg"], rng),
        "scale": ou(n, p["scale"], 3.0, rng),
        "yaw": ou(n, p["tilt"], 2.0, rng),
        "pitch": ou(n, p["tilt"], 2.0, rng),
        "gain": 1 + ou(n, 0.06, 1.0, rng),
    }


def frame_homography(i, m, geo, w, h):
    """Image-space homography that moves the guitar for frame i."""
    px_across, px_along, pivot = geo
    t = px_across * m["across"][i] + px_along * m["along"][i]
    R = np.vstack([cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), m["swing"][i], 1.0), [0, 0, 1]])
    S = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + m["scale"][i] / 100), [0, 0, 1]])
    T = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]])
    f = 1.1 * w                                          # ~ a 50 deg horizontal field of view
    Kc = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    yaw, pitch = np.radians(m["yaw"][i]), np.radians(m["pitch"][i])
    Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    P = Kc @ Ry @ Rx @ np.linalg.inv(Kc)
    return P @ T @ S @ R


def motion_blur(img, v):
    L = float(np.linalg.norm(v))
    if L < 1.0:
        return img
    k = int(np.ceil(L)) | 1
    ker = np.zeros((k, k), np.float32)
    c = k // 2
    d = v / L
    cv2.line(ker, (int(round(c - d[0] * L / 2)), int(round(c - d[1] * L / 2))),
             (int(round(c + d[0] * L / 2)), int(round(c + d[1] * L / 2))), 1.0, 1)
    return cv2.filter2D(img, -1, ker / ker.sum())


def foreground_mask(base, lms, h, w):
    """What moves with the guitar: the neck strip, the whole hand and the forearm down to the image edge.
    (A first version used only the landmark hull + 20 px: the palm edge and wrist then stayed behind in the
    static background, so every moving frame showed a torn hand and MediaPipe's error was a simulation artefact.)"""
    strip = base.to_image(np.float32([[-120, -12], [400, -14], [400, 57], [-120, 55]])).astype(np.int32)
    fg = np.zeros((h, w), np.uint8)
    cv2.fillPoly(fg, [strip], 255)
    hull = cv2.convexHull(lms.astype(np.int32))
    hand = np.zeros_like(fg)
    cv2.fillConvexPoly(hand, hull, 255)
    hand = cv2.dilate(hand, np.ones((121, 121), np.uint8))
    wrist = lms[0]
    d = lms[0] - lms[9]                                   # palm centre -> wrist: the forearm continues this way
    far = wrist + d / (np.linalg.norm(d) + 1e-9) * 2 * max(h, w)
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * 90
    cv2.fillPoly(hand, [np.int32([wrist + n, wrist - n, far - n * 1.6, far + n * 1.6])], 255)
    fg = cv2.bitwise_or(fg, hand)
    return cv2.GaussianBlur(fg, (21, 21), 0)


def render_video(ref, fg_mask, bg, m, geo, hand_c, rng):
    h, w = ref.shape[:2]
    frames, Ms = [], []
    prev = None
    for i in range(FPS * SECONDS):
        M = frame_homography(i, m, geo, w, h)
        fg = cv2.warpPerspective(ref, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        mk = cv2.warpPerspective(fg_mask, M, (w, h)).astype(np.float32)[..., None] / 255
        if prev is not None:
            v = (cv2.perspectiveTransform(hand_c.reshape(1, 1, 2), M) -
                 cv2.perspectiveTransform(hand_c.reshape(1, 1, 2), prev)).ravel() * 0.5
            fg = motion_blur(fg, v)
            mk = motion_blur(mk[..., 0], v)[..., None]
        img = fg * mk + bg * (1 - mk)
        img = img * m["gain"][i] + rng.normal(0, 5, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1], cv2.IMREAD_COLOR)
        frames.append(img)
        Ms.append(M)
        prev = M
    return frames, Ms


def main(only=None, methods=None):
    rng = np.random.default_rng(31)
    ref = cv2.imread(str(ROOT / "test_images" / "am.jpg"))
    h, w = ref.shape[:2]
    base = Fretboard(CORNERS, far_fret=5, scale_mm=650.0, span_nut_mm=43.0)
    res = make_landmarker(num_hands=1).detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                       data=cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)))
    lms = np.array([[p.x * w, p.y * h] for p in res.hand_landmarks[0]], dtype=np.float32)
    fingers = np.float32([r["point"] for r in check_chord(base, lms, CHORD, K)])
    true_w = base.to_world(fingers)

    # foreground = the whole neck strip (nut side to the image edge) + the hand; background stays still
    fg = foreground_mask(base, lms, h, w)
    bg = cv2.inpaint(ref, (fg > 10).astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
    bg = cv2.addWeighted(bg, 0.7, cv2.GaussianBlur(ref, (0, 0), 15), 0.3, 0)
    # some static clutter (a shelf edge, a poster) so the background has features of its own
    for _ in range(25):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.rectangle(bg, (x0, y0), (x0 + int(rng.integers(10, 80)), y0 + int(rng.integers(10, 80))),
                      tuple(int(c) for c in rng.integers(30, 200, 3)), -1)
    bg = np.where(fg[..., None] > 10, bg, ref).astype(np.float32)

    hand_c = fingers.mean(axis=0).astype(np.float64)
    u, v = base.to_world([hand_c])[0]
    px_across = base.to_image([[u, v + 1.0]])[0] - base.to_image([[u, v]])[0]
    px_along = base.to_image([[u + 1.0, v]])[0] - base.to_image([[u, v]])[0]
    pivot = hand_c + px_along * PIVOT_MM
    geo = (px_across, px_along, pivot)

    summary, series = {}, {}
    for scen, p in SCENARIOS.items():
        m = motion_series(p, rng)
        if only and scen not in only:
            continue
        frames, Ms = render_video(ref, fg, bg, m, geo, hand_c, rng)
        if scen == "normal":
            vw = cv2.VideoWriter(str(OUT / "E9_normal_clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
            for f in frames:
                vw.write(f)
            vw.release()
        # how much the fingertips really move (px and mm-equivalent), to put the scenario in perspective
        disp = np.array([np.linalg.norm(cv2.perspectiveTransform(hand_c.reshape(1, 1, 2), M).ravel() - hand_c)
                         for M in Ms])
        summary[scen] = {"_fingertip_motion_px_p95": round(float(np.percentile(disp, 95)), 1),
                         "_fingertip_motion_mm_p95": round(float(np.percentile(disp, 95) / np.linalg.norm(px_across)), 1)}
        print(scen, summary[scen], flush=True)
        for method, smooth in (methods or METHODS):
            name = method + ("+1€" if smooth else "")
            trk = FretboardTracker(ref, base.H, lms, method=method, smooth=smooth)
            errs, lost, ms, oks = [], 0, [], []
            for i, (img, M) in enumerate(zip(frames, Ms)):
                lm_t = cv2.perspectiveTransform(lms.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
                tic = time.perf_counter()
                H, st = trk.update(img, lm_t, t=i / FPS)
                ms.append((time.perf_counter() - tic) * 1000)
                lost += not st["ok"]
                oks.append(bool(st["ok"]))
                f_t = cv2.perspectiveTransform(fingers.reshape(-1, 1, 2).astype(np.float64), M)
                est = cv2.perspectiveTransform(f_t, H).reshape(-1, 2)
                errs.append(np.abs(est - true_w))                    # (3 fingers, [along u, across v])
            E = np.array(errs)                                        # frames x 3 x 2
            across, along = E[..., 1].max(axis=1), E[..., 0].max(axis=1)
            pc = np.mean([p_correct(a, HALF["steel"]) for a in across])
            summary[scen][name] = {
                "across_p50_mm": round(float(np.median(across)), 2), "across_p95_mm": round(float(np.percentile(across, 95)), 2),
                "along_p95_mm": round(float(np.percentile(along, 95)), 2), "worst_mm": round(float(max(across.max(), along.max())), 1),
                "frames_over_1.5mm": round(float(np.mean(np.maximum(across, along) > 1.5)), 3),
                "lost_frames": int(lost),
                # the dangerous case: tracker says ok but is >1.5 mm off -> the app would give wrong feedback
                "silent_fail_frames": round(float(np.mean((np.maximum(across, along) > 1.5) & np.array(oks))), 3),
                "ms_per_frame": round(float(np.median(ms)), 1),
                "p_string_correct_steel": round(float(pc), 3)}
            series[(scen, name)] = np.maximum(across, along)
            print(scen, name, summary[scen][name], flush=True)
    if only:
        return summary
    (OUT / "shake_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    t = np.arange(FPS * SECONDS) / FPS
    zh = {"calm": "平穩（初學者專心）", "normal": "一般練習", "lively": "隨音樂晃動"}
    styles = (("none", "#d62728", "-", "只校正一次"), ("sift", "#1f77b4", "-", "每格 SIFT"),
              ("hybrid", "#2ca02c", "-", "KLT + SIFT 對齊（採用）"), ("hybrid+1€", "#9467bd", ":", "採用方法 + One Euro 平滑"))
    for ax, scen in zip(axes, SCENARIOS):
        for name, col, ls, lab in styles:
            top = name == "hybrid"     # the adopted method on top, so it is not hidden under the others
            ax.plot(t, np.minimum(series[(scen, name)], 12), color=col, ls=ls, lw=1.6 if top else 0.9, label=lab,
                    zorder=5 if top else 2, alpha=1 if top else 0.75)
        ax.axhline(1.5, color="k", ls=":", lw=0.8)
        ax.set_title(f"{zh[scen]}（指尖移動 p95 {summary[scen]['_fingertip_motion_mm_p95']} mm）")
        ax.set_xlabel("秒")
    axes[0].set_ylabel("三指中最大的校正誤差（mm，上限 12）")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "E9_shake.png", dpi=130)


if __name__ == "__main__":
    main()
