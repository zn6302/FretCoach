"""FretCoach app: python server.py  ->  open http://localhost:8777

Standard library only (http.server). The browser shows the camera as an MJPEG stream and draws all overlays,
chord diagrams and the song lane itself from /state (JSON, polled ~15x per second).

  .venv/bin/python server.py                       # webcam + microphone
  .venv/bin/python server.py --guitar classical
  .venv/bin/python server.py --record ../recordings   # Saturday: adds a record button (video + audio + log)
  .venv/bin/python server.py --video clip.mp4 --audio sim --corners 790,167,790,347,27,213,39,454   # no guitar
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import Engine

WEB = Path(__file__).parent / "web"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml"}
ENGINE: Engine | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/state":
            return self._send(200, json.dumps(ENGINE.get_state(), ensure_ascii=False, default=float).encode(), "application/json")
        if path == "/frame.jpg":
            jpg, _ = ENGINE.get_jpeg()
            return self._send(200, jpg or b"", "image/jpeg")
        if path == "/video.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = -1
            try:
                while True:
                    jpg, fid = ENGINE.get_jpeg()
                    if jpg is None or fid == last:
                        time.sleep(0.01)
                        continue
                    last = fid
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return
        f = WEB / ("index.html" if path == "/" else path.lstrip("/"))
        if f.is_file() and WEB in f.resolve().parents:
            return self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path == "/cmd":
            n = int(self.headers.get("Content-Length", 0))
            ENGINE.command(json.loads(self.rfile.read(n) or b"{}"))
            return self._send(200, b"{}", "application/json")
        self._send(404, b"", "text/plain")


def main():
    global ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video")
    ap.add_argument("--audio", default="mic", help="mic | sim | off | path/to/file.wav")
    ap.add_argument("--sim-mistakes", type=float, default=0.3)
    ap.add_argument("--guitar", choices=["steel", "classical"], default="steel")
    ap.add_argument("--corners", help="skip calibration: nut6x,nut6y,nut1x,nut1y,far6x,far6y,far1x,far1y (pixels)")
    ap.add_argument("--record", help="folder for session recordings (adds a record button)")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--port", type=int, default=8777)
    a = ap.parse_args()
    corners = None
    if a.corners:
        c = [float(x) for x in a.corners.split(",")]
        corners = {"nut_6": c[0:2], "nut_1": c[2:4], "far_6": c[4:6], "far_1": c[6:8]}
    audio, audio_file = a.audio, None
    if audio not in ("mic", "sim", "off"):
        audio, audio_file = "file", a.audio
    ENGINE = Engine(camera=a.camera, video=a.video, audio=audio, audio_file=audio_file, guitar=a.guitar,
                    record=a.record, mirror=a.mirror, sim_mistakes=a.sim_mistakes, corners=corners)
    ENGINE.start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"FretCoach running: http://localhost:{a.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
