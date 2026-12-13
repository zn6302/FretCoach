"""The running system: camera -> hand + fretboard tracking -> per-finger check; microphone -> strum check;
fusion + lesson -> UI state. Runs in a background thread; server.py exposes it to the browser.

Sources
  camera index or video file (--video), microphone or wav file (--audio) or a simulated guitar (--sim-audio)
Recording (for Saturday): --record DIR saves the raw video, raw audio and a JSONL log of every judgement, so a
session can be replayed later with --video DIR/video.mp4 --audio DIR/audio.wav and evaluated offline.
"""
from __future__ import annotations

import json
import threading
import time
import wave
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from audio import FS, LiveAudio, PluckCheck
from chords import FINGER_ZH, LIBRARY
import fretfit
from fretcoach import FINGERS, Fretboard, contact_point, fret_distance
from lesson import Lesson
from tracker import FretboardTracker

HERE = Path(__file__).parent
MODEL = HERE / "models" / "hand_landmarker.task"
CALIB = HERE / "calib.json"
GHOST = HERE / "ghost.json"                 # the guitar outline shown during setup (normalised corners)
# Sweet spot found by player A (2026-12-12, laptop camera): headstock toward the camera on the right, left hand in
# the middle of the frame, body cut off on the left. Median grid of the session where camera and ear agreed 75%.
DEFAULT_GHOST = {"nut_6": [0.605, 0.41], "nut_1": [0.624, 0.526], "far_6": [0.344, 0.546], "far_1": [0.365, 0.661]}
TAUGHT = HERE / "taught_offsets.json"       # ear-taught per (chord, finger) offsets, see _teach()
FINGER_CALIB = HERE / "finger_calib.json"   # per-user offset of the contact point (mm, along / across the neck)
EDGE_MARGIN = 0.06   # fraction of the frame; see experiments_e2e.py (E10)
GUITARS = {"steel": dict(scale_mm=645.0, span_nut_mm=36.5), "classical": dict(scale_mm=650.0, span_nut_mm=43.0)}


class FingerState:
    """Robust smoothing in fretboard (mm) coordinates + dwell timer.

    MediaPipe jitters ~3 mm per frame (E2), about the same as the old 3 mm "moved" threshold, so the old
    version kept resetting itself on noise. Now: position = median of the last `window` frames; the finger
    counts as moved only when the median of its last 3 frames is > move_tol_mm (2/3 of a string spacing)
    away from the buffer median."""

    def __init__(self, window=10, move_tol_mm=5.0):
        self.buf = deque(maxlen=window)
        self.votes = deque(maxlen=15)
        self.tol = move_tol_mm
        self.still_since = None

    def update(self, w, now):
        self.buf.append(np.asarray(w, np.float32))
        if self.still_since is None:
            self.still_since = now
        if len(self.buf) >= 6:
            arr = np.array(self.buf)
            recent, older = np.median(arr[-3:], axis=0), np.median(arr[:-3], axis=0)
            if np.linalg.norm(recent - older) > self.tol:       # a real move: keep only the new position
                for _ in range(len(self.buf) - 3):
                    self.buf.popleft()
                self.still_since = now
        return np.median(np.array(self.buf), axis=0)

    def judge(self, correct: bool, settled: bool) -> str:
        """Asymmetric vote over the last 15 frames: telling a beginner "wrong" when they are right is worse than
        saying "right" a little late, so wrong needs >= 70 % agreement, ok only >= 50 %."""
        self.votes.append(bool(correct))
        share = sum(self.votes) / len(self.votes)
        if share >= 0.5:
            return "ok"
        if settled and len(self.votes) >= 8 and 1 - share >= 0.7:
            return "wrong"
        return "moving"

    def reset(self):
        self.buf.clear()
        self.votes.clear()
        self.still_since = None


def target_world(board, string, fret):
    lo, hi = fret_distance(fret - 1, board.scale_mm), fret_distance(fret, board.scale_mm)
    u = float(lo + 0.7 * (hi - lo))
    return np.array([u, board.string_v(string, u)], dtype=np.float32)


class WavSource(threading.Thread):
    """Plays a wav file into LiveAudio at real-time speed (offline replay)."""

    def __init__(self, live: LiveAudio, path, loop=True):
        super().__init__(daemon=True)
        from synth import load_wav
        x, fs = load_wav(path)
        if fs != live.fs:
            n = int(len(x) * live.fs / fs)
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        self.x, self.live, self.loop = x, live, loop

    def run(self):
        blk = 512
        while True:
            t0 = time.perf_counter()
            for i in range(0, len(self.x) - blk, blk):
                self.live.push(self.x[i:i + blk])
                lag = t0 + (i + blk) / self.live.fs - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
            if not self.loop:
                break


class SimGuitar(threading.Thread):
    """A pretend player for testing without a guitar: strums whatever chord the lesson expects every ~2 s.
    `mistakes` = probability that a strum has a beginner error."""

    def __init__(self, live: LiveAudio, engine, mistakes=0.3, seed=0):
        super().__init__(daemon=True)
        self.live, self.engine, self.p = live, engine, mistakes
        self.rng = np.random.default_rng(seed)

    def run(self):
        from synth import strum
        from experiments_audio import error_cases
        silence = np.zeros(512, np.float32)
        while True:
            chord = self.engine.expected or "C"
            errs = []
            if self.rng.random() < self.p:
                cases = error_cases(chord)
                errs = [cases[self.rng.integers(len(cases))][0]]
            x, _ = strum(chord, dur=1.8, rng=self.rng, errors=errs, mic=True, rt60=0.3, snr_db=30, lead=0.05)
            t0 = time.perf_counter()
            for i in range(0, len(x) - 512, 512):
                self.live.push(x[i:i + 512])
                lag = t0 + (i + 512) / self.live.fs - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
            for _ in range(int(self.rng.uniform(0.2, 0.6) * self.live.fs / 512)):
                self.live.push(silence)
                time.sleep(512 / self.live.fs)


class Recorder:
    def __init__(self, folder: Path, fps, size):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.vw = cv2.VideoWriter(str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.log = open(folder / "log.jsonl", "w")
        self.wav = wave.open(str(folder / "audio.wav"), "wb")
        self.wav.setnchannels(1); self.wav.setsampwidth(2); self.wav.setframerate(FS)
        self.lock = threading.Lock()
        self.marks = 0

    def frame(self, img):
        self.vw.write(img)

    def audio(self, x):
        with self.lock:
            self.wav.writeframes(np.clip(x * 32767, -32768, 32767).astype("<i2").tobytes())

    def event(self, d):
        self.log.write(json.dumps(d, ensure_ascii=False, default=float) + "\n")

    def close(self):
        self.vw.release(); self.log.close()
        with self.lock:
            self.wav.close()


class Engine:
    # k: contact point = TIP + k (TIP - DIP). 0.4 came from synthetic tests; 57 hand-clicked fingertips of player A
    # (laptop camera, 2026-12-12) put the raw TIP in the clicked cell 38/57 times vs 28/57 at k=0.4 (k=0.1: 38, -0.2: 32)
    def __init__(self, camera=0, video=None, audio="mic", audio_file=None, guitar="steel", k=0.0, dwell=0.5,
                 record=None, mirror=False, sim_mistakes=0.3, corners=None, loop_video=True):
        self.camera, self.video, self.guitar, self.k, self.dwell = camera, video, guitar, k, dwell
        self.mirror, self.loop_video = mirror, loop_video
        self.lesson = Lesson()
        self.lock = threading.Lock()
        self.jpeg = None
        self.frame_id = 0
        self.state = {}
        self.commands = deque()
        self.board_template = None
        self.tracker = None
        self.calib_frame = None
        self.fingers = {f: FingerState() for f in FINGERS}
        self.expected = None
        self.fps = 0.0
        self.size = (1280, 720)
        self.audio_mode = audio
        self.live = LiveAudio()
        self.audio_events = deque(maxlen=8)
        self.tuner = None
        self.record_dir = Path(record) if record else None
        self.recorder = None
        self.hand_seen = deque(maxlen=30)
        # finger calibration: hold a known chord for a few seconds; the median gap between where the camera puts
        # each fingertip and where the chord says it must be becomes a constant correction. It absorbs what four
        # clicks cannot: the camera angle (MediaPipe's tip is not where the flesh touches the string), a slightly
        # misplaced click, the player's finger shape.
        self.finger_offset = np.zeros(2)          # depends on the camera angle too: measured fresh each session
        # the ear teaches the eye: real-guitar session B showed the camera's error is NOT random (within one strum
        # it moves 0.3 mm) but a fixed bias per (chord, finger) -- the fingertip landmark sits above the board, so
        # its parallax depends on how that finger is bent for that chord (e.g. C index -14 mm across, C ring +8).
        # Each strum the microphone accepts tells us where that chord's fingers really were, so we store
        # (seen - target) per (chord, finger) and subtract the median. Leave-one-strum-out on session B:
        # finger-in-right-cell 37% -> 71% (one global offset: 25%).
        self.taught: dict[str, list] = {}
        # tuning watch: player A's guitar was badly out of tune (string 2 about -170 cents, string 3 +55) and the
        # audio check then rejects almost every strum, which looks to a beginner like "I can't play this chord".
        self.tuning: dict[int, list] = {}         # string -> recent tuner readings (cents)
        self.fail_streak, self._streak_chord = 0, None
        self._seen = {}            # finger -> (raw smoothed world pt, target world pt, still_s, t) for the last frame
        # "我按對了": the learner tells us the chord is right now (works with a detuned guitar / no mic). Player A,
        # phone camera: fingers on Am, every mark drawn about one string toward string 6.
        self.user_taught: dict[str, list] = {}
        # occlusion hold: once a finger is judged ok, keep it ok while the hand itself (knuckles) stays put. After
        # a chord is formed the index is often hidden behind the other fingers and its landmark jumps.
        self._hold = {}            # finger -> knuckle anchor (world mm) when it was last ok
        self.align = {"running": False, "ok": None, "msg": ""}   # automatic snap onto the real frets / strings
        self._aligned = None      # (frame, H, hand, auto) from the background thread, applied in the main loop
        self._last_auto = 0.0
        self.auto_align = {"n_ok": 0, "last_ok_t": None, "last_why": ""}
        self.fcal = None          # {"chord", "t0", "dur", "samples": []} while collecting
        self.fcal_result = None
        # Calibrate fresh every session: a calib.json from last time describes where the guitar was in the old
        # camera view; loading it after the camera moved gives a wrong grid and a tracker anchored to the wrong
        # reference image. (The file is still written, for the record.)
        self._pending_corners = corners if corners else None
        if audio == "mic":
            try:
                self.live.start()
            except Exception as e:  # no microphone permission / device
                print("audio disabled:", e)
                self.audio_mode = "off"
        elif audio == "file" and audio_file:
            WavSource(self.live, audio_file).start()
        elif audio == "sim":
            SimGuitar(self.live, self, mistakes=sim_mistakes).start()
        if self.record_dir and self.audio_mode == "mic":
            orig = self.live._cb
            def cb(indata, frames, t, status):
                if self.recorder:
                    self.recorder.audio(indata[:, 0].copy())
                orig(indata, frames, t, status)
            self.live._cb = cb  # the stream calls the bound method captured at start, so restart it
            self.live.stop(); self.live.start()

    # ------------------------------------------------------------------ public API (thread safe)
    def command(self, cmd: dict):
        self.commands.append(cmd)

    def get_jpeg(self):
        with self.lock:
            return self.jpeg, self.frame_id

    def get_state(self):
        with self.lock:
            return self.state

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    # ------------------------------------------------------------------ internals
    def _landmarker(self):
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        return mp.tasks.vision.HandLandmarker.create_from_options(opts)

    def _corners_from_H(self, H):
        """The four calibration points (image px) implied by an image->world homography."""
        g = GUITARS[self.guitar]
        u5 = float(fret_distance(5, g["scale_mm"]))
        tmp = Fretboard.__new__(Fretboard)
        tmp.scale_mm, tmp.span_nut_mm, tmp.span_per_fret_mm, tmp.far_fret = g["scale_mm"], g["span_nut_mm"], 0.35, 5
        sp = tmp.span(u5)
        world = np.float32([[0, 0], [0, g["span_nut_mm"]], [u5, -(sp - g["span_nut_mm"]) / 2],
                            [u5, g["span_nut_mm"] + (sp - g["span_nut_mm"]) / 2]])
        img = cv2.perspectiveTransform(world.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        return {k: (float(x), float(y)) for k, (x, y) in zip(["nut_6", "nut_1", "far_6", "far_1"], img)}

    def _start_align(self, H, frame, lms, auto=False):
        """Snap the grid onto the real nut / wires / strings in a background thread. auto=True: the periodic
        drift correction, which only nudges (a big change there means it saw the wrong lines) and stays quiet."""
        if self.align["running"] or getattr(self, "_auto_running", False):
            return
        if auto:
            self._auto_running = True
        else:
            self.align = {"running": True, "ok": None, "msg": "正在自動對齊琴格線…"}
        g = GUITARS[self.guitar]
        frame = frame.copy()
        hand = None if lms is None else np.array(lms, np.float32)

        def job():
            try:
                Hn, info = fretfit.refine(frame, H, g["scale_mm"], g["span_nut_mm"], hand_pts=hand,
                                          passes=1 if auto else 2)
            except Exception as e:      # never let the snap take the app down
                Hn, info = None, {"why": f"自動對齊失敗：{e}"}
            if auto:
                self._auto_running = False
                if Hn is not None and info.get("moved_mm_at_fret2", 99) < 12:
                    self._aligned = (frame, Hn, hand, True)
                    self._big = []
                elif Hn is not None:
                    # a big correction is usually a misread -- unless it keeps coming back the same. Player A's
                    # four clicks were half a fret off at fret 5 and the auto snap saw it ~3600 times, but the
                    # 12 mm guard threw it away every time. Three agreeing big corrections in a row are trusted.
                    d = self._correction(H, Hn)
                    self._big = [b for b in getattr(self, "_big", []) if time.perf_counter() - b[0] < 12]
                    if self._big and np.abs(d - self._big[-1][1]).max() > 4:
                        self._big = []
                    self._big.append((time.perf_counter(), d))
                    if len(self._big) >= 3:
                        self._aligned = (frame, Hn, hand, True)
                        self._big = []
                        self.auto_align["last_why"] = f"指板差了 {info['moved_mm_at_fret2']:.0f} mm，已自動修正"
                    else:
                        self.auto_align["last_why"] = f"偵測到指板偏了 {info['moved_mm_at_fret2']:.0f} mm，確認中（{len(self._big)}/3）"
                else:
                    self.auto_align["last_why"] = info.get("why", "修正量太大，略過")
                return
            if Hn is not None:
                self._aligned = (frame, Hn, hand, False)
                w = info["passes"][-1].get("wires", 0)
                self.align = {"running": False, "ok": True,
                              "msg": f"已自動對齊琴枕和 {w} 條琴格線（修正了 {info['moved_mm_at_fret2']:.0f} mm）"}
            else:
                gp = getattr(self, "_ghost_pending", None)
                if gp is not None:
                    self._pending_corners = gp
                    self.align = {"running": False, "ok": False,
                                  "msg": "照輪廓校正了，但沒找到琴格線自動對齊：" + info.get("why", "") + "。格線不準的話改用「開始校正」點四下"}
                else:
                    self.align = {"running": False, "ok": False, "msg": "沒有自動對齊：" + info.get("why", "")}
            self._ghost_pending = None
        threading.Thread(target=job, daemon=True).start()

    def _correction(self, H, Hn):
        """Where the grid points of H land in Hn's world, minus where they were (mm), at frets 0.5..4.5, strings 6/1."""
        g = GUITARS[self.guitar]
        fb = self.board_template
        us = [float(fret_distance(f, g["scale_mm"])) for f in (0.5, 2.5, 4.5)]
        probe = np.float32([[u, fb.string_v(st, u)] for u in us for st in (6, 1)])
        img = cv2.perspectiveTransform(probe.reshape(-1, 1, 2), np.linalg.inv(H))
        return (cv2.perspectiveTransform(img, Hn).reshape(-1, 2) - probe).ravel()

    def _calibrate(self, corners, frame, lms):
        self.board_template = Fretboard({k: tuple(v) for k, v in corners.items()}, **GUITARS[self.guitar])
        self.tracker = FretboardTracker(frame, self.board_template.H, lms, method="hybrid", smooth=False)
        if not self.video:
            CALIB.write_text(json.dumps({k: list(map(float, v)) for k, v in corners.items()}))
        for s in self.fingers.values():
            s.reset()

    def _board(self, H):
        b = Fretboard.__new__(Fretboard)
        b.__dict__.update(self.board_template.__dict__)
        b.H, b.H_inv = H, np.linalg.inv(H)
        return b

    def _pick_fretting_hand(self, hands, w, h, board):
        """With two hands in view, the fretting hand is the one whose fingertips lie on the fretboard."""
        best, best_d = None, 1e9
        for lm in hands:
            pts = np.array([[p.x * w, p.y * h] for p in lm], np.float32)
            if board is None:
                d = 0.0
            else:
                tips = board.to_world(pts[[8, 12, 16, 20]])
                u, v = tips[:, 0], tips[:, 1]
                d = float(np.mean(np.maximum(0, -u) + np.maximum(0, u - 200) + np.maximum(0, -10 - v) + np.maximum(0, v - 55)))
            if d < best_d:
                best, best_d = pts, d
        return best, best_d

    def _handle_commands(self, frame, lms, now):
        while self.commands:
            cmd = self.commands.popleft()
            a = cmd.get("action")
            h, w = frame.shape[:2]
            if a == "calibrate":
                c = cmd["corners"]   # normalised 0..1 from the browser, in this order
                h, w = (self.calib_frame if self.calib_frame is not None else frame).shape[:2]
                corners = {k: (c[i][0] * w, c[i][1] * h) for i, k in enumerate(["nut_6", "nut_1", "far_6", "far_1"])}
                cf = self.calib_frame if self.calib_frame is not None else frame   # the frame that was clicked
                self._calibrate(corners, cf, lms)
                self.calib_frame = None
                # a new board model: the old finger correction partly compensated the old clicks, so drop it
                self.finger_offset = np.zeros(2)
                if FINGER_CALIB.exists():
                    FINGER_CALIB.unlink()
                self.fcal_result = {"ok": False, "msg": "指板校正完成。下一步：按住 Am 做手指校正"}
                self._start_align(self.board_template.H, cf, lms)
            elif a == "realign" and self.tracker is not None:
                H_now = self._last_H if getattr(self, "_last_H", None) is not None else self.board_template.H
                self._start_align(H_now, frame, lms)
            elif a == "freeze":
                self.calib_frame = frame.copy()
            elif a == "unfreeze":
                self.calib_frame = None
            elif a == "finger_calib":
                self.fcal = {"chord": cmd.get("chord", "Am"), "t0": now, "dur": float(cmd.get("seconds", 3.0)),
                             "samples": []}
                self.fcal_result = None
            elif a == "ghost_align":     # the guitar was lined up with the outline: snap from there, no clicks
                if self.align["running"]:
                    continue
                self._ghost_align(frame, lms, fallback=True)
            elif a == "ghost_save" and self._last_H is not None:
                c = self._corners_from_H(self._last_H)
                n = {k: [round(float(v[0]) / w, 4), round(float(v[1]) / h, 4)] for k, v in c.items()}
                xy = np.array(list(n.values()))
                neck = np.linalg.norm(xy[2] - xy[0])
                # 20:58 a grid that had drifted off the frame was saved and every outline after it was off-screen
                if (xy.min() < 0.02 or xy.max() > 0.98 or neck < 0.12 or self.tracker is None or self.tracker.lost):
                    self.lesson.toast = ("沒有記住：格線不在畫面裡或沒對準。先把格線對好（琴枕、琴格線都對上）再按", now + 4)
                else:
                    GHOST.write_text(json.dumps(n))
                    self.lesson.toast = ("已記住這個擺法，之後的輪廓就照這樣", now + 2.5)
            elif a == "ghost_reset":
                if GHOST.exists():
                    GHOST.unlink()
            elif a == "teach_chord":
                self._teach_user(self.expected)
            elif a == "taught_reset":
                self.taught, self.user_taught = {}, {}
                if TAUGHT.exists():
                    TAUGHT.unlink()
            elif a == "finger_calib_reset":
                self.finger_offset = np.zeros(2)
                self.fcal_result = {"ok": True, "msg": "已清除手指校正", "offset_mm": [0.0, 0.0]}
                if FINGER_CALIB.exists():
                    FINGER_CALIB.unlink()
            elif a == "mirror":
                self.mirror = not self.mirror
            elif a == "mark" and self.recorder:   # Saturday: key press = "I am now making mistake X"
                self.recorder.event({"t": now, "mark": cmd.get("label", "")})
            elif a == "record":
                if self.recorder:
                    self.recorder.close(); self.recorder = None
                elif self.record_dir:
                    self.recorder = Recorder(self.record_dir / time.strftime("%Y%m%d_%H%M%S"), 30, self.size)
            else:
                self.lesson.command(cmd, now)

    def _camera_reader(self):
        """Live camera in its own thread. When an iPhone (Continuity Camera) disconnects, cap.read() can block
        for good and the whole app froze (2026-12-12, three times). Here only this thread waits; the main loop
        sees the frame age, keeps the page alive, and after 4 s without frames the camera is reopened."""
        cap = None
        while True:
            if cap is None:
                cap = cv2.VideoCapture(self.camera)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self._cam_opened = time.perf_counter()
            ok, frame = cap.read()
            if ok:
                with self.lock:
                    self._cam_frame, self._cam_t = frame, time.perf_counter()
                    self._cam_n += 1
            else:
                time.sleep(0.05)
            if time.perf_counter() - max(self._cam_t, self._cam_opened) > 4.0:
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None

    def _watch_reopen(self):
        """If the reader thread is stuck inside cap.read(), start a fresh one (the stuck one is abandoned)."""
        while True:
            time.sleep(2.0)
            if time.perf_counter() - max(self._cam_t, self._cam_opened) > 8.0:
                self._cam_opened = time.perf_counter()
                threading.Thread(target=self._camera_reader, daemon=True).start()

    def run(self):
        if self.video:
            cap = cv2.VideoCapture(self.video)
        else:
            cap = None
            self._cam_frame, self._cam_t, self._cam_n, self._cam_opened = None, 0.0, 0, time.perf_counter()
            threading.Thread(target=self._camera_reader, daemon=True).start()
            threading.Thread(target=self._watch_reopen, daemon=True).start()
            last_n = 0
        lmk = self._landmarker()
        t0 = time.perf_counter()
        n, last_fps_t = 0, t0
        vid_fps = (cap.get(cv2.CAP_PROP_FPS) or 30) if cap is not None else 30
        while True:
            if cap is None:     # live camera: newest frame from the reader thread
                waited = time.perf_counter()
                while self._cam_n == last_n and time.perf_counter() - waited < 0.5:
                    time.sleep(0.005)
                with self.lock:
                    frame, fresh = self._cam_frame, self._cam_n != last_n
                    last_n = self._cam_n
                self.camera_stalled = 0.0 if fresh else time.perf_counter() - self._cam_t
                ok = frame is not None
                if not ok:
                    time.sleep(0.05)
                    continue
                frame = frame.copy()
            else:
                ok, frame = cap.read()
            if not ok:
                if self.video and self.loop_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    lmk = self._landmarker(); t0 = time.perf_counter(); n = 0
                    continue
                time.sleep(0.05)
                continue
            if self.video:  # pace a file like a camera
                lag = t0 + n / vid_fps - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
            if self.mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            self.size = (w, h)
            now = time.perf_counter()
            n += 1
            res = lmk.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int((now - t0) * 1000))
            board = None
            if self.tracker is not None:
                all_hands = (np.concatenate([[[p.x * w, p.y * h] for p in lm] for lm in res.hand_landmarks])
                             if res.hand_landmarks else None)   # mask every hand out of the tracked texture
                H, tstat = self.tracker.update(frame, all_hands, t=now)
                board = self._board(H)
            else:
                tstat = {"ok": False, "source": "uncalibrated"}
            lms, off = (self._pick_fretting_hand(res.hand_landmarks, w, h, board) if res.hand_landmarks else (None, 1e9))
            if self._pending_corners is not None:
                self._calibrate(self._pending_corners, frame, lms)
                self._pending_corners = None
            if board is not None:
                self._last_H = board.H
            if self._aligned is not None:          # the snap finished: it becomes the calibration
                a_frame, a_H, a_hand, a_auto = self._aligned
                self._aligned = None
                if a_auto:
                    # drift correction: new reference for the tracker, but keep the fingers' smoothing going
                    self.board_template = Fretboard(self._corners_from_H(a_H), **GUITARS[self.guitar])
                    self.tracker = FretboardTracker(a_frame, self.board_template.H, a_hand, method="hybrid", smooth=False)
                    self.auto_align["n_ok"] += 1
                    self.auto_align["last_ok_t"] = now
                else:
                    self._calibrate(self._corners_from_H(a_H), a_frame, a_hand)
            # every 2 s, snap the tracked grid back onto the real wires (corrects tracking drift on its own)
            if (board is not None and self.calib_frame is None and not self.align["running"]
                    and now - self._last_auto > 2.0 and self.align.get("ok") is not None):
                self._last_auto = now
                self._start_align(board.H, frame, lms, auto=True)
            self._handle_commands(frame, lms, now)
            if self.recorder:
                self.recorder.frame(frame)
            self.expected = self.lesson.expected(now)
            self.live.expected = self.lesson.pluck_key() or self.expected or "C"
            self.live.detune = {int(k): float(np.median(v)) for k, v in self.tuning.items() if len(v) >= 3}
            # ---- audio results -> vote (only strums made while this chord was expected)
            while not self.live.results.empty():
                t_on, chk = self.live.results.get()
                if isinstance(chk, PluckCheck):      # 逐弦檢查: one string
                    self.lesson.on_pluck(chk, now)
                    word = {"ok": "乾淨", "open": "空弦（沒按到）", "fret": f"按到第 {chk.fret_heard} 格",
                            "muted": "悶掉", "other": f"撥到第 {chk.other_string} 弦",
                            "strum": "刷了好幾條（只要撥一條）"}[chk.status]
                    self.audio_events.append({"t": now, "ok": chk.ok, "accepted": chk.ok, "strings": {}, "extras": [],
                                              "msg": f"第 {chk.string} 弦：{word}", "best": ""})
                    if self.recorder:
                        self.recorder.event({"t": now, "pluck": vars(chk)})
                    continue
                accepted = False
                if self._streak_chord != chk.expected:
                    self.fail_streak, self._streak_chord = 0, chk.expected
                if chk.expected == self.expected:
                    self.lesson.vote.add(now, chk)
                    accepted = self.lesson.vote.ok(chk)
                    if chk.ok:      # teach only from strums where every string checked out: a chord-level
                        self._teach(chk.expected, now)   # match also passes with fingers off (Em ~ open strings)
                    self.fail_streak = 0 if accepted else self.fail_streak + 1
                self.audio_events.append({"t": now, "ok": chk.ok, "accepted": accepted, "msg": chk.message(),
                                          "strings": {str(s): (v if isinstance(v, str) else "wrong") for s, v in chk.strings.items()},
                                          "extras": [e[0] for e in chk.extras], "best": chk.best_chord})
                if self.recorder:
                    self.recorder.event({"t": now, "audio": self.audio_events[-1], "expected": self.expected})

            # ---- vision per finger
            vision = {"available": False, "fingers": {}, "audio": self.audio_mode != "off"}
            overlay = {"grid": None, "fingers": [], "hand": None, "tracking": tstat}
            # E10: MediaPipe's error doubles when the hand is within ~30 px of the frame edge -> do not judge there
            hand_margin = 1.0
            if lms is not None:
                hand_margin = float(min(lms[:, 0].min() / w, 1 - lms[:, 0].max() / w, lms[:, 1].min() / h, 1 - lms[:, 1].max() / h))
            if board is None:
                vision["why"] = "先校正指板（點四下）"
            elif self.tracker.lost:
                vision["why"] = "指板追蹤失敗：請重新校正"
            elif not tstat.get("ok", False):
                vision["why"] = "指板移動太快，追蹤中…"
            elif lms is None:
                vision["why"] = "看不到左手：把手掌和手腕放進畫面"
                vision["hand_away"] = True        # the lesson may count this as "fingers lifted"
                self._hold = {}
                for s in self.fingers.values():
                    s.reset()
            elif off > 25:
                vision["why"] = "左手不在指板上"
                vision["hand_away"] = True
            elif hand_margin < EDGE_MARGIN:
                vision["why"] = "手太靠近畫面邊緣：鏡頭拉遠一點，讓手和手腕在畫面中間"
            overlay["hand_margin"] = round(hand_margin, 3)
            if board is not None:
                overlay["grid"] = self._grid(board, w, h)
            if lms is not None:
                overlay["hand"] = (lms[[0, 4, 8, 12, 16, 20, 5, 9, 13, 17]] / [w, h]).round(4).tolist()
            if (board is not None and self.expected and not self.tracker.lost and tstat.get("ok", False)
                    and lms is not None and off <= 25 and hand_margin >= EDGE_MARGIN):
                vision["available"] = True
                chord = LIBRARY[self.expected]
                anchor = board.to_world(lms[[5, 9, 13, 17]]).mean(axis=0)     # knuckles: visible, move with the hand
                if getattr(self, "_hold_chord", None) != self.expected:
                    self._hold, self._hold_chord = {}, self.expected
                for finger, (want_s, want_f) in chord.fingers.items():
                    st = self.fingers[finger]
                    t_off = self._taught_offset(self.expected, finger)
                    wpt = board.to_world([contact_point(lms, finger, self.k)])[0] + self.finger_offset + t_off
                    sm = st.update(wpt, now)
                    self._seen[finger] = (sm - t_off, target_world(board, want_s, want_f), now - st.still_since, now,
                                          self.expected)
                    loc = board.locate(board.to_image([sm])[0])
                    correct = (loc["string"], loc["fret"]) == (want_s, want_f)
                    settled = now - st.still_since >= self.dwell
                    status = st.judge(correct, settled)
                    held = False
                    if status == "ok":
                        self._hold[finger] = anchor
                    elif finger in self._hold and np.linalg.norm(anchor - self._hold[finger]) < 6.0:
                        status, held = "ok", True       # hand did not move: the finger is most likely still there
                    else:
                        self._hold.pop(finger, None)
                    hint = ""
                    if status == "wrong":
                        if loc["fret"] != want_f:
                            hint = f"移到第 {want_f} 格" + ("（往琴身方向）" if want_f > loc["fret"] else "（往琴頭方向）")
                        else:
                            hint = f"移到第 {want_s} 弦（" + ("往上，粗弦那邊" if want_s > loc["string"] else "往下，細弦那邊") + "）"
                    vision["fingers"][finger] = {"status": status, "hint": hint, "got": [loc["string"], loc["fret"]],
                                                 "since": st.still_since}
                    p = board.to_image([sm])[0]
                    tgt = board.to_image([target_world(board, want_s, want_f)])[0]
                    overlay["fingers"].append({"finger": finger, "name": FINGER_ZH[finger], "status": status,
                                               "p": (p / [w, h]).round(4).tolist(), "target": (tgt / [w, h]).round(4).tolist(),
                                               "want": [want_s, want_f], "got": [loc["string"], loc["fret"]],
                                               "held": held})
            self._finger_calib_step(board, lms, tstat, off, hand_margin, now)
            ui = self.lesson.update(now, vision)
            L = self.lesson.learn if self.lesson.mode == "learn" else None
            if L is not None:
                key = (L["chord"], L["rep"])
                if (getattr(self, "_last_rep", None) is not None and self._last_rep[0] == L["chord"]
                        and L["rep"] == self._last_rep[1] + 1
                        and not any(k.startswith(L["chord"] + "|") for k in self.user_taught)):
                    # first success of this chord: where the fingers are now is where this player's fingers look
                    # like on camera for it -> personal model, built while learning (no separate calibration step)
                    before = self.lesson.toast
                    self._teach_user(L["chord"])
                    if self.lesson.toast and self.lesson.toast[0].startswith("已記住"):
                        self.lesson.toast = (f"第 1 次成功！已依你的手指調整 {LIBRARY[L['chord']].label} 的判斷", now + 2.5)
                    else:
                        self.lesson.toast = before     # could not see the fingers: keep the normal message
                self._last_rep = key
            if self.recorder and ui["verdict"]["state"] in ("correct", "wrong"):
                self.recorder.event({"t": now, "expected": self.expected, "verdict": ui["verdict"],
                                     "fingers": vision["fingers"]})
            tuner = self.live.tuner() if self.lesson.mode in ("setup", "home") and self.audio_mode != "off" else None
            if tuner and abs(tuner[1]) < 400:
                lst = self.tuning.setdefault(int(tuner[0]), [])
                lst.append(float(tuner[1]))
                del lst[:-15]
            tip = self._tuning_tip()
            if getattr(self, "camera_stalled", 0.0) > 1.5:
                tip = "📷 鏡頭沒有新畫面：iPhone 可能斷線了。把 iPhone 放回去（或用線接上 Mac），程式會自己重新連線"

            if now - last_fps_t > 1.0:
                self.fps = n / (now - t0) if n else 0
                last_fps_t = now
            show = self.calib_frame if self.calib_frame is not None else frame
            ok_j, jpg = cv2.imencode(".jpg", show, [cv2.IMWRITE_JPEG_QUALITY, 80])
            state = {"t": now, "size": [w, h], "fps": round(self.fps, 1), "mirror": self.mirror,
                     "calibrated": board is not None, "frozen": self.calib_frame is not None,
                     "overlay": overlay, "vision": vision, "ui": ui, "lesson": self.lesson.snapshot(now), "tip": tip,
                     "ghost": (self._ghost_lines() if self.lesson.mode in ("setup", "home")
                               else None),
                     "tuning": {str(k): round(float(np.median(v)), 0) for k, v in self.tuning.items() if len(v) >= 3},
                     "audio": {"mode": self.audio_mode, "level": round(float(self.live.level), 4),
                               "events": list(self.audio_events)[-4:], "tuner": tuner},
                     "chords": {k: {"label": c.label, "frets": list(c.frets), "fingers": {f: list(v) for f, v in c.fingers.items()},
                                    "tip": c.tip} for k, c in LIBRARY.items()},
                     "recording": self.recorder is not None, "can_record": self.record_dir is not None,
                     "align": dict(self.align, auto_ok=self.auto_align["n_ok"],
                                   auto_age=(round(now - self.auto_align["last_ok_t"], 1)
                                             if self.auto_align["last_ok_t"] else None),
                                   auto_why=self.auto_align["last_why"]),
                     "finger_calib": {"active": self.fcal is not None,
                                      "progress": (round(min(1.0, (now - self.fcal["t0"]) / self.fcal["dur"]), 2)
                                                   if self.fcal else None),
                                      "chord": self.fcal["chord"] if self.fcal else None,
                                      "result": self.fcal_result,
                                      "offset_mm": [round(float(x), 1) for x in self.finger_offset]},
                     "taught": {k: len(v) for k, v in self.taught.items()}}
            with self.lock:
                self.jpeg = jpg.tobytes() if ok_j else self.jpeg
                self.frame_id += 1
                self.state = state

    def _finger_calib_step(self, board, lms, tstat, off, hand_margin, now):
        """Collect raw contact points while the learner holds the chord, then fit the offset."""
        F = self.fcal
        if F is None:
            return
        usable = (board is not None and lms is not None and tstat.get("ok", False) and not self.tracker.lost
                  and off <= 25 and hand_margin >= EDGE_MARGIN)
        if usable:
            chord = LIBRARY[F["chord"]]
            for finger, (ws, wf) in chord.fingers.items():
                raw = board.to_world([contact_point(lms, finger, self.k)])[0]
                F["samples"].append(target_world(board, ws, wf) - raw)
        if now - F["t0"] < F["dur"]:
            return
        self.fcal = None
        n_need = 3 * len(LIBRARY[F["chord"]].fingers)
        if len(F["samples"]) < n_need:
            self.fcal_result = {"ok": False, "msg": "鏡頭看不清楚手（或指板追蹤失敗），沒辦法校正。確認手在畫面中間、指板格線對齊後再試一次"}
            return
        d = np.array(F["samples"])
        med = np.median(d, axis=0)
        spread = np.median(np.abs(d - med), axis=0)        # do the fingers agree on one correction?
        # sanity: more than ~1.5 frets along the neck or ~2 strings across means the chord was not the one asked
        # for, or the four clicks are badly off -> do not silently "fix" it
        if abs(med[0]) > 45 or abs(med[1]) > 16:
            self.fcal_result = {"ok": False, "offset_mm": med.round(1).tolist(),
                                "msg": f"偏差太大（沿琴頸 {med[0]:+.0f} mm、跨弦 {med[1]:+.0f} mm）：確認按的是 {LIBRARY[F['chord']].label}，"
                                       "或重新點四下校正（後兩點要點在第 5 條金屬線上）"}
            return
        if spread.max() > 6:
            # the fingers disagree: no single shift explains them (fingers not on the chord, hand moving, a finger
            # MediaPipe mixes up). Applying the median would move every finger by a wrong amount.
            self.fcal_result = {"ok": False, "offset_mm": med.round(1).tolist(), "spread_mm": spread.round(1).tolist(),
                                "msg": f"三根手指的偏差不一致（差到 {spread.max():.0f} mm），沒有套用。確認 Am 按好、手不要動，再試一次"}
            return
        self.finger_offset = med
        FINGER_CALIB.write_text(json.dumps({"offset_mm": med.tolist(), "chord": F["chord"], "spread_mm": spread.tolist(),
                                            "k": self.k}))
        for s in self.fingers.values():
            s.reset()
        self.fcal_result = {"ok": True, "offset_mm": med.round(1).tolist(), "spread_mm": spread.round(1).tolist(),
                            "msg": f"完成：沿琴頸修正 {med[0]:+.0f} mm、跨弦修正 {med[1]:+.0f} mm"}

    def _tuning_tip(self):
        """A line for the learner when the guitar (probably) is out of tune; '' otherwise."""
        if self.lesson.mode not in ("learn", "drill", "song") or self.audio_mode == "off":
            return ""
        med = {k: float(np.median(v)) for k, v in self.tuning.items() if len(v) >= 3}
        bad = sorted((k for k, c in med.items() if abs(c) > 30), key=lambda k: -abs(med[k]))
        if bad:
            k = bad[0]
            word = "低" if med[k] < 0 else "高"
            more = f"（還有 {len(bad) - 1} 條也不準）" if len(bad) > 1 else ""
            return f"🎵 吉他走音：第 {k} 弦{word}了 {abs(med[k]):.0f} 音分{more}，先到「① 準備」用調音器調好"
        if self.fail_streak >= 8 and len(med) < 6:
            return "🎵 一直沒過？吉他可能走音了：先到「① 準備」把 6 條空弦都調準"
        return ""

    def _ghost_align(self, frame, lms, fallback):
        h, w = frame.shape[:2]
        corners = {k: (v[0] * w, v[1] * h) for k, v in self._ghost().items()}
        tmp = Fretboard(corners, **GUITARS[self.guitar])
        self.finger_offset = np.zeros(2)
        self._start_align(tmp.H, frame, lms)
        self._ghost_pending = corners if fallback else None   # use the outline itself if the snap fails

    def _ghost(self):
        try:
            g = json.loads(GHOST.read_text()) if GHOST.exists() else DEFAULT_GHOST
            xy = np.array(list(g.values()), float)
            return g if xy.min() >= 0 and xy.max() <= 1 else DEFAULT_GHOST     # never an off-screen outline
        except (OSError, ValueError):
            return DEFAULT_GHOST

    def _ghost_lines(self):
        """Outline of the neck + headstock + frets 0..7 for the setup screen, normalised image coords."""
        w, h = self.size
        g = GUITARS[self.guitar]
        fb = Fretboard({k: (v[0] * w, v[1] * h) for k, v in self._ghost().items()}, **g)
        sp = g["span_nut_mm"]
        uf = [float(fret_distance(n, g["scale_mm"])) for n in range(0, 8)]
        U = np.linspace(0, uf[-1], 12)
        top = fb.to_image([[u, -4 - 0.02 * u] for u in U]) / [w, h]
        bot = fb.to_image([[u, sp + 4 + 0.02 * u] for u in U]) / [w, h]
        head = fb.to_image([[0, -12], [-60, -18], [-175, -16], [-175, sp + 16], [-60, sp + 18], [0, sp + 12]]) / [w, h]
        frets = [(fb.to_image([[u, -3], [u, sp + 3]]) / [w, h]).round(4).tolist() for u in uf]
        return {"neck": [top.round(4).tolist(), bot.round(4).tolist()], "head": head.round(4).tolist(), "frets": frets}

    def _teach_user(self, chord):
        now = time.perf_counter()
        n = 0
        for finger, (raw, tgt, still, t, ch) in list(self._seen.items()):
            if ch != chord or now - t > 0.5:
                continue
            d = raw - tgt
            if abs(d[0]) <= 40 and abs(d[1]) <= 25:
                self.user_taught[f"{chord}|{finger}"] = [round(float(x), 2) for x in d]
                self.fingers[finger].reset()
                n += 1
        self.lesson.toast = (f"已記住你的 {LIBRARY[chord].label}（{n} 根手指）" if n else
                          "沒有記到：手要在畫面裡、按著和弦再按一次", now + 2.5)
        try:
            TAUGHT.write_text(json.dumps({"strum": self.taught, "user": self.user_taught}))
        except OSError:
            pass

    def _taught_offset(self, chord, finger):
        u = self.user_taught.get(f"{chord}|{finger}")
        if u is not None:                     # the learner said so: trust it over the ear's statistics
            return -np.array(u, float)
        smp = self.taught.get(f"{chord}|{finger}", [])
        if len(smp) < 2:                     # one strum could be a fluke; two agreeing strums are not
            return np.zeros(2)
        arr = np.array(smp)
        med = np.median(arr, axis=0)
        mad = np.median(np.abs(arr - med), axis=0)
        # the strums must agree with each other (player A, detuned guitar: Em samples spread 20 mm -> not a bias)
        ok = abs(med[0]) <= 25 and abs(med[1]) <= 20 and mad[0] <= 6 and mad[1] <= 6
        return -med if ok else np.zeros(2)

    def _teach(self, chord, now):
        changed = False
        for finger, (raw, tgt, still, t, ch) in list(self._seen.items()):
            if ch != chord or now - t > 0.3 or still < 0.3:     # stale, another chord, or the finger was moving
                continue
            lst = self.taught.setdefault(f"{chord}|{finger}", [])
            lst.append([round(float(x), 2) for x in (raw - tgt)])
            del lst[:-8]                                      # recent strums only: the camera may have moved
            changed = True
        if changed:
            try:
                TAUGHT.write_text(json.dumps({"strum": self.taught, "user": self.user_taught}))
            except OSError:
                pass

    def _grid(self, board, w, h):
        frets = []
        for n in range(0, 6):
            u = float(fret_distance(n, board.scale_mm))
            a = board.to_image([[u, board.string_v(6, u) - 2], [u, board.string_v(1, u) + 2]])
            frets.append((a / [w, h]).round(4).tolist())
        u_end = float(fret_distance(5, board.scale_mm))
        strings = []
        for s in range(6, 0, -1):
            a = board.to_image([[0, board.string_v(s, 0)], [u_end, board.string_v(s, u_end)]])
            strings.append((a / [w, h]).round(4).tolist())
        # cell centres for highlighting a string / labelling
        return {"frets": frets, "strings": strings}
