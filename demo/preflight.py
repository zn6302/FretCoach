"""Pre-flight check before the real-guitar test (run it the day before AND on site).

  .venv/bin/python preflight.py

Checks: model file, camera (resolution, real fps, a hand in view), microphone (level, a strum detected while you
strum, clipping), the port of the app, free disk space for recordings.
"""
import shutil
import socket
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HERE = Path(__file__).parent
OK, BAD = "\033[32m✓\033[0m", "\033[31m✗\033[0m"


def main():
    model = HERE / "models" / "hand_landmarker.task"
    print(OK if model.exists() else BAD, "MediaPipe model", model)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, f = cap.read()
    if not ok:
        print(BAD, "camera: cannot open (System Settings > Privacy > Camera: allow your terminal / VS Code)")
    else:
        opts = mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                                                     running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2)
        lm = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        t0, n, hands, bright = time.perf_counter(), 0, 0, []
        print("   camera: hold your fretting hand in view for 3 s ...")
        while time.perf_counter() - t0 < 3:
            ok, f = cap.read()
            if not ok:
                break
            n += 1
            bright.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)),
                                    int((time.perf_counter() - t0) * 1000))
            hands += bool(r.hand_landmarks)
        fps = n / 3
        h, w = f.shape[:2]
        print(OK if (w, h) == (1280, 720) else BAD, f"camera resolution {w}x{h} (want 1280x720)")
        print(OK if fps >= 20 else BAD, f"camera + MediaPipe: {fps:.1f} fps (want >= 20)")
        print(OK if hands / max(n, 1) > 0.8 else BAD, f"hand found in {100 * hands / max(n, 1):.0f}% of frames")
        b = np.mean(bright)
        print(OK if 70 < b < 190 else BAD, f"brightness {b:.0f}/255 (too dark -> motion blur; add a front light)")
        cap.release()

    try:
        import sounddevice as sd
        from audio import FS, OnsetDetector
        print("   microphone: strum the guitar 3 times in the next 5 s ...")
        x = sd.rec(int(5 * FS), samplerate=FS, channels=1, dtype="float32")
        sd.wait()
        x = x[:, 0]
        on = OnsetDetector(FS).feed(x)
        peak, floor = float(np.abs(x).max()), float(np.percentile(np.abs(x), 20))
        print(OK if peak > 0.05 else BAD, f"mic peak {peak:.2f} (0 = no permission: System Settings > Privacy > Microphone)")
        print(OK if peak < 0.98 else BAD, "no clipping" if peak < 0.98 else "clipping: move the laptop further away")
        print(OK if 2 <= len(on) <= 4 else BAD, f"strums detected: {len(on)} (expected 3)")
        print(OK if floor < 0.01 else BAD, f"background noise level {floor:.4f}")
    except Exception as e:
        print(BAD, "microphone:", e)

    s = socket.socket()
    free = s.connect_ex(("127.0.0.1", 8777)) != 0
    s.close()
    print(OK if free else BAD, "port 8777 free" if free else "port 8777 in use (stop the old server.py or use --port)")
    gb = shutil.disk_usage(HERE).free / 1e9
    print(OK if gb > 5 else BAD, f"free disk {gb:.0f} GB (a 25 min session is ~1-2 GB)")


if __name__ == "__main__":
    main()
