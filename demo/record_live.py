"""Record a real FretCoach session in the background while someone uses the GUI (training / diagnosis material).

  .venv/bin/python record_live.py --player B            # runs until Ctrl-C (or --seconds N)

Needs server.py running. Saves, without touching the GUI:
  video.mp4      raw camera frames (no overlay) from /video.mjpg, at the real frame rate
  frames.jsonl   per video frame: wall time + server frame id
  states.jsonl   /state polled ~15x/s (grid, fingertips, vision/audio verdicts, lesson/song progress)
  audio.wav      microphone, 22.05 kHz mono (the server keeps its own mic stream; macOS shares the input)
  meta.json      player code, start time, frame/state counts
Output: ../recordings/<date-time>_<player>_live/   (recordings/ is gitignored; use a code, never a name)
"""
from __future__ import annotations

import argparse
import signal
import json
import threading
import time
import urllib.request
import wave
from pathlib import Path

import cv2
import numpy as np

FS = 22050
BASE = "http://localhost:8777"


def video_loop(out: Path, stop: threading.Event, stats: dict):
    """Read the MJPEG stream; write frames to mp4 (fps re-estimated after the first 2 s)."""
    r = urllib.request.urlopen(BASE + "/video.mjpg", timeout=5)
    buf, writer, pending, t_first = b"", None, [], None
    flog = open(out / "frames.jsonl", "w")
    while not stop.is_set():
        chunk = r.read(65536)
        if not chunk:
            break
        buf += chunk
        while True:
            a = buf.find(b"\xff\xd8")
            b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
            if a < 0 or b < 0:
                break
            jpg, buf = buf[a:b + 2], buf[b + 2:]
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            now = time.time()
            t_first = t_first or now
            if writer is None:
                pending.append(img)
                if now - t_first >= 2.0 and len(pending) > 5:
                    fps = max(5.0, min(60.0, (len(pending) - 1) / (now - t_first)))
                    h, w = img.shape[:2]
                    writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    stats["fps"] = round(fps, 2)
                    for p in pending:
                        writer.write(p)
                    pending = []
            else:
                writer.write(img)
            flog.write(json.dumps({"n": stats["frames"], "t": now}) + "\n")
            stats["frames"] += 1
    if writer is None and pending:
        h, w = pending[0].shape[:2]
        writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
        for p in pending:
            writer.write(p)
    if writer:
        writer.release()
    flog.close()


def state_loop(out: Path, stop: threading.Event, stats: dict):
    with open(out / "states.jsonl", "w") as f:
        while not stop.is_set():
            t = time.time()
            try:
                st = json.loads(urllib.request.urlopen(BASE + "/state", timeout=2).read())
                st["_wall"] = t
                f.write(json.dumps(st, ensure_ascii=False, default=float) + "\n")
                stats["states"] += 1
            except Exception as e:  # server hiccup: note it and keep going
                f.write(json.dumps({"_wall": t, "_error": str(e)}) + "\n")
            time.sleep(max(0.0, 1 / 15 - (time.time() - t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", required=True, help="a code, not a name (e.g. B)")
    ap.add_argument("--seconds", type=float, default=0, help="0 = until Ctrl-C")
    ap.add_argument("--mic", default=None, help="sounddevice input device (default: system default)")
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "recordings"))
    a = ap.parse_args()

    out = Path(a.out) / (time.strftime("%Y%m%d-%H%M%S") + f"_{a.player}_live")
    out.mkdir(parents=True, exist_ok=True)
    stop, stats = threading.Event(), {"frames": 0, "states": 0, "fps": None}
    t0 = time.time()
    # background jobs ignore SIGINT: stop cleanly on SIGTERM / SIGINT / SIGHUP so the mp4 and meta are finalized
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())

    import sounddevice as sd
    wav = wave.open(str(out / "audio.wav"), "wb")
    wav.setnchannels(1), wav.setsampwidth(2), wav.setframerate(FS)
    audio_t0 = {}

    def on_audio(indata, frames, tinfo, status):
        audio_t0.setdefault("t", time.time() - frames / FS)
        wav.writeframes((np.clip(indata[:, 0], -1, 1) * 32767).astype(np.int16).tobytes())

    mic = sd.InputStream(samplerate=FS, channels=1, device=a.mic, callback=on_audio, blocksize=1024)
    mic.start()
    th = [threading.Thread(target=video_loop, args=(out, stop, stats), daemon=True),
          threading.Thread(target=state_loop, args=(out, stop, stats), daemon=True)]
    for t in th:
        t.start()
    print(f"錄製中 → {out}\n按 Ctrl-C 結束")
    try:
        while not stop.is_set() and (not a.seconds or time.time() - t0 < a.seconds):
            stop.wait(5)
            print(f"  {time.time() - t0:6.0f} s  frames {stats['frames']}  states {stats['states']}", flush=True)
    except KeyboardInterrupt:
        pass
    stop.set()
    for t in th:
        t.join(timeout=5)
    mic.stop(), mic.close(), wav.close()
    meta = {"player": a.player, "start": t0, "end": time.time(), "audio_start": audio_t0.get("t"),
            "fps": stats["fps"], "frames": stats["frames"], "states": stats["states"],
            "note": "raw camera frames; overlay/verdicts are in states.jsonl (align by wall time)"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("完成", meta)


if __name__ == "__main__":
    main()
