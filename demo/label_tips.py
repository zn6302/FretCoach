"""Ground truth for fingertips: a person clicks where each fingertip really presses, on frames from a recording.

  .venv/bin/python label_tips.py ../recordings/<folder> [--n 24] [--port 8790]    -> open http://localhost:8790

Picks frames where the camera judged the fingers as settled on the fretboard (several chords, spread in time), shows a
crop around the neck, and asks for one click per finger (index -> middle -> ring) on the spot where the fingertip
presses the string; "看不到" skips a finger. Saves labels.json in the recording folder; analyze_labels() then splits
the error into: the grid (where the clicked point lands vs the target), MediaPipe's TIP, and the contact point.
"""
from __future__ import annotations

import argparse
import bisect
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

FINGERS = ["index", "middle", "ring"]
ZH = {"index": "食指", "middle": "中指", "ring": "無名指"}
TIP_IDX = {"index": 2, "middle": 3, "ring": 4}

PAGE = """<!DOCTYPE html><html lang="zh-Hant"><head><meta charset="utf-8"><title>標指尖</title>
<style>body{font-family:-apple-system,"PingFang TC",sans-serif;background:#111;color:#eee;margin:0;padding:16px}
#wrap{position:relative;display:inline-block}img{display:block;max-width:96vw;cursor:crosshair}
.dot{position:absolute;width:12px;height:12px;margin:-6px 0 0 -6px;border-radius:50%;border:2px solid #fff}
button{font-size:16px;padding:8px 14px;margin:6px 6px 0 0;border-radius:8px;border:0;background:#333;color:#eee;cursor:pointer}
#ask{font-size:22px;margin:8px 0}b{color:#ffd54f}</style></head><body>
<div id="top"></div><div id="ask"></div><div id="wrap"><img id="im"></div>
<div><button id="skip">這根手指看不到 / 沒按</button><button id="undo">上一步</button><button id="bad">整張跳過</button></div>
<script>
let L=[],i=0,cur=[];const C=["#4fc3f7","#ffb74d","#81c784"];
const ask=()=>{if(i>=L.length){document.getElementById('ask').innerHTML="完成，謝謝！可以關掉這頁了";document.getElementById('im').src="";return}
 const it=L[i];const f=it.fingers[cur.length];
 document.getElementById('top').textContent=`第 ${i+1} / ${L.length} 張　和弦：${it.chord}`;
 document.getElementById('ask').innerHTML=`點 <b>${f.zh}</b> 的指尖「壓在弦上的那一點」`;}
const show=()=>{document.querySelectorAll('.dot').forEach(d=>d.remove());if(i<L.length){document.getElementById('im').src='/img/'+i+'?'+Date.now()}ask()};
const save=()=>fetch('/label',{method:'POST',body:JSON.stringify({i,clicks:cur})});
const next=()=>{save();i++;cur=[];show()};
const add=(p)=>{cur.push(p);if(p){const d=document.createElement('div');d.className='dot';d.style.left=p[2]+'px';d.style.top=p[3]+'px';
 d.style.background=C[cur.length-1];document.getElementById('wrap').appendChild(d)}
 if(cur.length>=L[i].fingers.length)setTimeout(next,250);else ask()};
document.getElementById('im').onclick=e=>{const r=e.target.getBoundingClientRect();
 add([(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height,e.clientX-r.left,e.clientY-r.top])};
document.getElementById('skip').onclick=()=>add(null);
document.getElementById('bad').onclick=()=>{cur=[];fetch('/label',{method:'POST',body:JSON.stringify({i,clicks:null})});i++;show()};
document.getElementById('undo').onclick=()=>{if(cur.length){cur.pop();const d=document.querySelectorAll('.dot');if(d.length)d[d.length-1].remove();ask()}};
fetch('/items').then(r=>r.json()).then(j=>{L=j;i=L.findIndex(x=>!x.done);if(i<0)i=L.length;show()});
</script></body></html>"""


def pick_frames(D: Path, n: int):
    S = []
    for line in open(D / "states.jsonl"):
        try:
            s = json.loads(line)
        except json.JSONDecodeError:
            continue
        ov = s.get("overlay") or {}
        if "_error" in s or not ov.get("grid") or not ov.get("fingers") or not ov.get("hand"):
            continue
        if any(f["status"] == "moving" for f in ov["fingers"]):
            continue
        S.append(s)
    if not S:
        return []
    by = {}
    for s in S:
        by.setdefault(s["lesson"].get("expected"), []).append(s)
    out, per = [], max(1, n // max(1, len(by)))
    for ch, L in by.items():
        idx = np.linspace(0, len(L) - 1, min(per, len(L))).astype(int)
        out += [L[k] for k in sorted(set(idx))]
    return sorted(out, key=lambda s: s["_wall"])[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    D = Path(a.folder)
    items = pick_frames(D, a.n)
    F = [json.loads(l)["t"] for l in open(D / "frames.jsonl")]
    cap = cv2.VideoCapture(str(D / "video.mp4"))
    nvid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    crops, meta = [], []
    for s in items:
        k = min(bisect.bisect(F, s["_wall"]), nvid - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        g = s["overlay"]["grid"]
        pts = np.array([p for ab in g["frets"] + g["strings"] for p in ab] + s["overlay"]["hand"]) * [w, h]
        x0, y0 = np.maximum(pts.min(0) - 60, 0).astype(int)
        x1, y1 = np.minimum(pts.max(0) + 60, [w, h]).astype(int)
        crop = img[y0:y1, x0:x1]
        scale = 900 / crop.shape[1]
        crops.append(cv2.imencode(".jpg", cv2.resize(crop, None, fx=scale, fy=scale), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        meta.append({"wall": s["_wall"], "chord": s["lesson"].get("expected"), "crop": [int(x0), int(y0), int(x1), int(y1)],
                     "size": [w, h], "fingers": [f["finger"] for f in s["overlay"]["fingers"] if f["finger"] in FINGERS],
                     "state": {"overlay": s["overlay"], "lesson": {"expected": s["lesson"].get("expected")}}})
    out = D / "labels.json"
    labels = json.loads(out.read_text()) if out.exists() else {}
    lock = threading.Lock()

    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self._send(PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/items":
                return self._send(json.dumps([{"chord": m["chord"], "done": str(i) in labels,
                                               "fingers": [{"f": f, "zh": ZH[f]} for f in m["fingers"]]}
                                              for i, m in enumerate(meta)], ensure_ascii=False).encode(), "application/json")
            if self.path.startswith("/img/"):
                return self._send(crops[int(self.path.split("/")[2].split("?")[0])], "image/jpeg")
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            i = int(body["i"])
            m = meta[i]
            rec = None
            if body["clicks"] is not None:
                x0, y0, x1, y1 = m["crop"]
                rec = {}
                for f, c in zip(m["fingers"], body["clicks"]):
                    rec[f] = None if c is None else [x0 + c[0] * (x1 - x0), y0 + c[1] * (y1 - y0)]
            with lock:
                labels[str(i)] = {"meta": m, "tips_px": rec}
                out.write_text(json.dumps(labels, ensure_ascii=False))
            self._send(b"ok", "text/plain")

    print(f"{len(meta)} 張畫面 → 打開 http://localhost:{a.port}   （存到 {out}）")
    ThreadingHTTPServer(("127.0.0.1", a.port), Hd).serve_forever()


if __name__ == "__main__":
    main()
