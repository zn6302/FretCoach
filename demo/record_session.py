"""Saturday test: record a labelled session with a real guitar (one continuous video + audio + take labels).

  .venv/bin/python record_session.py --player A --guitar steel            # full protocol (~25 min)
  .venv/bin/python record_session.py --player A --quick                   # short protocol (~8 min)

Keys: c = calibrate (4 clicks: 6th@nut, 1st@nut, 6th@fret 5, 1st@fret 5)   SPACE = start the next take
      r = redo the previous take   s = skip this take   q = quit (everything recorded so far is kept)
Each take: 3 s countdown, then the instruction stays on screen for its duration; strum about once a second.
Output: ../recordings/<date>_<player>/ video.mp4, audio.wav, takes.json, calib.json, meta.json
Then:   .venv/bin/python evaluate_session.py ../recordings/<folder>
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chords import FINGER_ZH, LIBRARY

FS = 22050
FONT = "/System/Library/Fonts/PingFang.ttc"


def protocol(quick=False):
    """List of takes: (chord, condition, seconds, instruction). Conditions are what evaluate_session.py checks."""
    T = []
    chords = ["Em", "Am", "C", "F_easy", "G", "D"] if not quick else ["Am", "C", "F_easy", "G"]
    mistakes = {  # one realistic beginner mistake of each kind per chord: (condition, instruction)
        "Em": [("wrong_string:ring:3", "無名指放到第 3 弦（錯一條弦）")],
        "Am": [("wrong_string:middle:5", "中指放到第 5 弦（錯一條弦）"), ("wrong_fret:index:2", "食指放到第 2 格（錯一格）"),
               ("mute:1", "食指躺平，碰到第 1 弦（第 1 弦悶掉）"), ("mute:2", "食指只輕輕碰著第 2 弦，不要按下去"),
               ("extra:6", "從第 6 弦開始刷（多刷一條）")],
        "C": [("wrong_string:ring:4", "無名指放到第 4 弦"), ("wrong_fret:middle:3", "中指放到第 3 格"),
              ("mute:3", "中指躺平碰到第 3 弦"), ("extra:6", "從第 6 弦開始刷")],
        "F_easy": [("wrong_string:ring:5", "無名指放第 5 弦（變回 C 的位置）"), ("mute:1", "食指碰到第 1 弦"),
                   ("extra:5", "從第 5 弦開始刷")],
        "G": [("wrong_string:ring:2", "無名指放第 2 弦"), ("wrong_fret:middle:2", "中指放第 2 格")],
        "D": [("wrong_string:index:4", "食指放到第 4 弦"), ("extra:5", "從第 5 弦開始刷"), ("mute:1", "無名指躺平碰到第 1 弦")],
    }
    for c in chords:
        lab = LIBRARY[c].label
        T.append((c, "correct", 8, f"{lab}：正確按好，每秒刷一下"))
        for cond, text in mistakes.get(c, []):
            T.append((c, cond, 8, f"{lab}：故意錯 → {text}，每秒刷一下"))
        if not quick:
            T.append((c, "correct", 8, f"{lab}：再一次正確，這次鏡頭稍微換角度也沒關係"))
    T.append(("C", "correct_moving", 12, "C：正確按好，邊刷邊像平常一樣自然晃動身體"))
    T.append(("Am", "correct_moving", 12, "Am：正確按好，身體前後擺、吉他抬起放下"))
    for a, b in [("C", "F_easy"), ("C", "G"), ("Am", "Em")][: 2 if quick else 3]:
        T.append((f"{a}>{b}", "change", 15, f"{LIBRARY[a].label} ⇄ {LIBRARY[b].label}：來回換，每次按好刷一下"))
    T.append(("none", "no_hand", 5, "左手離開指板（測試系統會不會亂判）"))
    return T


class AudioRec:
    def __init__(self, path):
        import sounddevice as sd
        self.w = wave.open(str(path), "wb")
        self.w.setnchannels(1); self.w.setsampwidth(2); self.w.setframerate(FS)
        self.n = 0
        self.lock = threading.Lock()
        self.level = 0.0
        self.t0 = None
        self.stream = sd.InputStream(samplerate=FS, channels=1, blocksize=512, callback=self.cb)
        self.stream.start()

    def cb(self, indata, frames, t, status):
        x = indata[:, 0]
        with self.lock:
            if self.t0 is None:
                self.t0 = time.perf_counter() - frames / FS
            self.w.writeframes(np.clip(x * 32767, -32768, 32767).astype("<i2").tobytes())
            self.n += frames
        self.level = 0.8 * self.level + 0.2 * float(np.sqrt(np.mean(x ** 2)))

    def close(self):
        self.stream.stop(); self.stream.close()
        with self.lock:
            self.w.close()


def put_text(img, lines, org=(16, 14), size=30, color=(255, 255, 255), bg=(0, 0, 0)):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = ImageFont.truetype(FONT, size)
    y = org[1]
    for ln in lines:
        box = d.textbbox((org[0], y), ln, font=f)
        d.rectangle([box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4], fill=bg)
        d.text((org[0], y), ln, font=f, fill=color[::-1])
        y += int(size * 1.45)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def calibrate(frame):
    pts, names = [], ["第 6 弦 × 琴枕", "第 1 弦 × 琴枕", "第 6 弦 × 第 5 條金屬琴格線（點在線上）", "第 1 弦 × 第 5 條金屬琴格線（點在線上）"]
    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", lambda ev, x, y, *_: pts.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4 else None)
    while len(pts) < 4:
        img = frame.copy()
        for p in pts:
            cv2.circle(img, p, 6, (0, 200, 255), -1)
        img = put_text(img, [f"點：{names[len(pts)]}　（Esc 取消）"])
        cv2.imshow("calibrate", img)
        if cv2.waitKey(20) == 27:
            cv2.destroyWindow("calibrate")
            return None
    cv2.destroyWindow("calibrate")
    return dict(zip(["nut_6", "nut_1", "far_6", "far_1"], [list(map(float, p)) for p in pts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True, help="a code, not a name (e.g. A, B)")
    ap.add_argument("--guitar", choices=["steel", "classical"], default="steel")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "recordings"))
    a = ap.parse_args()
    folder = Path(a.out) / f"{time.strftime('%Y%m%d_%H%M')}_{a.player}"
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("cannot open camera (macOS: allow camera access for the terminal app)")
    h, w = frame.shape[:2]
    vw = cv2.VideoWriter(str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    audio = AudioRec(folder / "audio.wav")
    takes, plan = [], protocol(a.quick)
    i, state, t_state, calib = 0, "idle", 0.0, None
    frame_times = []
    t_rec0 = time.perf_counter()
    meta = {"player": a.player, "guitar": a.guitar, "size": [w, h], "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "protocol": "quick" if a.quick else "full"}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.perf_counter()
        vw.write(frame)
        frame_times.append(now - t_rec0)
        view = frame.copy()
        if calib:
            for k in calib.values():
                cv2.circle(view, tuple(map(int, k)), 5, (0, 200, 255), -1)
        if i >= len(plan):
            lines = ["全部完成！按 q 結束"]
        else:
            chord, cond, dur, text = plan[i]
            head = f"第 {i + 1}/{len(plan)} 段"
            if state == "idle":
                lines = [head + ("　（先按 c 校正）" if not calib else "　按空白鍵開始"), text]
            elif state == "count":
                left = 3 - (now - t_state)
                lines = [f"{head}　{int(left) + 1}…", text]
                if left <= 0:
                    state, t_state = "take", now
                    takes.append({"id": i, "chord": chord, "condition": cond, "instruction": text,
                                  "t_start": now - t_rec0, "frame_start": len(frame_times) - 1})
            else:
                left = dur - (now - t_state)
                lines = [f"{head}　錄影中 {left:4.1f} s", text]
                cv2.circle(view, (w - 30, 30), 12, (0, 0, 255), -1)
                if left <= 0:
                    takes[-1].update({"t_end": now - t_rec0, "frame_end": len(frame_times) - 1})
                    (folder / "takes.json").write_text(json.dumps(takes, ensure_ascii=False, indent=1))
                    state, i = "idle", i + 1
        lvl = min(1.0, audio.level * 8)
        cv2.rectangle(view, (16, h - 30), (16 + int(200 * lvl), h - 16), (80, 200, 80), -1)
        cv2.rectangle(view, (16, h - 30), (216, h - 16), (200, 200, 200), 1)
        view = put_text(view, lines)
        cv2.imshow("FretCoach recording", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            c = calibrate(frame)
            if c:
                calib = c
                calib_entry = {"t": now - t_rec0, "frame": len(frame_times) - 1, "corners": c}
                cal = json.loads((folder / "calib.json").read_text()) if (folder / "calib.json").exists() else []
                cal.append(calib_entry)
                (folder / "calib.json").write_text(json.dumps(cal, indent=1))
                cv2.imwrite(str(folder / f"calib_frame_{len(cal)}.jpg"), frame)
        if k == ord(" ") and state == "idle" and calib and i < len(plan):
            state, t_state = "count", now
        if k == ord("s") and state == "idle":
            i += 1
        if k == ord("r") and state == "idle" and takes:
            takes.pop(); i = max(0, i - 1)
    cap.release(); vw.release(); audio.close(); cv2.destroyAllWindows()
    # audio/video alignment: audio sample 0 was captured at audio.t0
    meta.update({"frames": len(frame_times), "fps_measured": round(len(frame_times) / max(1e-3, frame_times[-1]), 2) if frame_times else 0,
                 "audio_offset_s": round((audio.t0 or t_rec0) - t_rec0, 4), "audio_samples": audio.n})
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    (folder / "frame_times.json").write_text(json.dumps([round(t, 4) for t in frame_times]))
    (folder / "takes.json").write_text(json.dumps(takes, ensure_ascii=False, indent=1))
    print("saved", folder, len(takes), "takes")


if __name__ == "__main__":
    main()
