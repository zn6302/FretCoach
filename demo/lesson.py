"""Teaching flow: what the learner is asked to do, and how much help the screen gives.

Modes
  setup  camera placement check -> tuner -> four-click calibration
  learn  one chord at a time (order in chords.LESSONS). Each chord = 3 reps of: place fingers -> strum -> lift.
         Feedback fades across the reps (guidance hypothesis: constant feedback helps now but hurts retention):
           rep 1  targets on the neck + hints immediately (knowledge of performance)
           rep 2  targets on the neck, hints only after 2 s (give the learner a chance to self-correct)
           rep 3  no targets; they appear after 4 s if the chord is still wrong
  drill  one-minute changes between two chords (JustinGuitar's exercise); counts changes the camera confirms
  song   play-along with 小手拉大手: chord lane, beat, tempo 50-100 %, "wait mode" stops at each new chord until
         the fingers are right; "flow mode" keeps going and scores each chord
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import os

from chords import DRILLS, FINGER_ZH, LESSONS, LIBRARY, OPEN_MIDI, SONG, midi_name, song_timeline
from fusion import AudioVote, Verdict, fuse

PROGRESS = Path(__file__).parent / "progress.json"
REPS = 3
FADE = [  # per rep: show targets, hint delay (s), targets appear after (s) when hidden
    {"targets": True, "hint_delay": 0.0},
    {"targets": True, "hint_delay": 2.0},
    {"targets": False, "hint_delay": 3.0, "targets_after": 4.0},
]


def load_progress():
    try:
        return json.loads(PROGRESS.read_text())
    except Exception:
        return {"learned": [], "drill_best": {}, "song_best": {}}


def save_progress(p):
    PROGRESS.write_text(json.dumps(p, ensure_ascii=False, indent=1))


class Lesson:
    def __init__(self):
        self.mode = "home"
        self.progress = load_progress()
        self.vote = AudioVote()
        self.verdict = Verdict("unknown", "")
        self.shown = Verdict("unknown", "")      # what the screen shows (state, message, focus, source together)
        self.cand, self.cand_since = None, 0.0   # a different verdict waiting to replace it
        self.toast = None                     # (text, until)
        self._enter_learn(0)
        self.drill = None
        self.song = None
        self.pluck = None                     # 逐弦檢查 state (inside learn mode)
        # audio-only judging (real-guitar test 2026-12-12: fingertip tracking was too unreliable to gate on);
        # the camera still runs and is logged, it just does not decide. Toggle: {"action": "audio_only", "on": bool}
        self.audio_only = os.environ.get("FRETCOACH_AUDIO_ONLY", "1") == "1"

    # ---------------------------------------------------------------- commands from the UI
    def command(self, cmd: dict, now: float):
        a = cmd.get("action")
        if a == "audio_only":
            self.audio_only = bool(cmd.get("on", True))
            return
        if a == "pluck_start" and self.mode == "learn":
            self._enter_pluck(self.learn["chord"], now)
            return
        if a == "pluck_stop":
            self.pluck = None
            return
        if a == "pluck_retry" and self.pluck:          # check only the strings that failed, again
            P = self.pluck
            bad = [x for x in P["order"] if P["res"].get(x) != "ok"]
            self._enter_pluck(P["chord"], now, only=bad or None)
            return
        if a == "pluck_dead" and self.pluck and self._pluck_string() is not None:
            # plucked, nothing was detected: the string is dead quiet -> muted
            self._pluck_result(self._pluck_string(), "muted", None, now)
            return
        if a == "pluck_skip" and self.pluck and self._pluck_string() is not None:
            P = self.pluck
            P["i"] += 1; P["msg"], P["focus_finger"], P["since"] = None, None, now
            return
        if a == "mode":
            self.pluck = None
            self.mode = cmd["mode"]
            if self.mode == "learn":
                self._enter_learn(int(cmd.get("index", self.learn["index"])))
            elif self.mode == "drill":
                self._enter_drill(int(cmd.get("index", 0)), now)
            elif self.mode == "song":
                self._enter_song(cmd, now)
        elif a == "learn_goto":
            self.pluck = None
            self._enter_learn(int(cmd["index"]))
        elif a == "drill_start":
            self._enter_drill(self.drill["index"] if self.drill else 0, now)
            self.drill["running"], self.drill["t0"] = True, now
        elif a == "song_start":
            self._enter_song(cmd, now)
            self.song["running"], self.song["t_wall"] = True, now
        elif a == "song_pause":
            if self.song:
                self.song["running"] = not self.song["running"]
                self.song["t_wall"] = now
        elif a == "song_set":
            if self.song:
                for k in ("wait", "tempo", "easy_g", "section"):
                    if k in cmd:
                        self.song[k] = cmd[k]
                if "tempo" in cmd or "easy_g" in cmd or "section" in cmd:
                    self._enter_song(self.song, now)

    # ---------------------------------------------------------------- 逐弦檢查: one string at a time
    # Hold the chord, pluck the strings one by one (6 -> 1, muted strings skipped). One note at a time is what the
    # ear can judge reliably (synthetic: 95/96 right when the pluck is heard), and it answers the question a
    # beginner cannot answer alone: which string is dead, and which finger kills it.
    def _enter_pluck(self, chord, now, only=None):
        order = [x for x in LIBRARY[chord].played if only is None or x in only]
        self.pluck = {"chord": chord, "order": order, "i": 0, "res": {}, "first": {}, "msg": None,
                      "focus_finger": None, "since": now, "t0": now}

    def _pluck_string(self):
        P = self.pluck
        return P["order"][P["i"]] if P and P["i"] < len(P["order"]) else None

    def pluck_key(self):
        st = self._pluck_string()
        return None if st is None or self.mode != "learn" else f"pluck:{self.pluck['chord']}:{st}"

    @staticmethod
    def _finger_on(chord, string):
        return next((f for f, (st, _) in LIBRARY[chord].fingers.items() if st == string), None)

    def _pluck_hint(self, chord, string, status, fret_heard):
        """What to fix, in words, and which finger to highlight."""
        c = LIBRARY[chord]
        fret = c.fret_of(string)
        fg = self._finger_on(chord, string)
        # a finger lying flat touches the next thinner string: blame the finger on the thicker neighbour first
        nb = self._finger_on(chord, string + 1) or self._finger_on(chord, string - 1)
        zh = FINGER_ZH.get(fg, "") if fg else ""
        nzh = FINGER_ZH.get(nb, "") if nb else "旁邊的手指"
        if status == "open":
            return f"第 {string} 弦是空弦的聲音：{zh}沒按到，用指尖按緊第 {fret} 格，靠近琴格（金屬條）", fg
        if status == "fret" and fret > 0:
            way = "往琴身方向" if fret_heard < fret else "往琴頭方向"
            return f"第 {string} 弦按到第 {fret_heard} 格了：{zh}{way}移到第 {fret} 格", fg
        if status == "fret":
            return f"第 {string} 弦要空弦，但被按住了：{nzh}立起來，別壓到第 {string} 弦", nb
        if fret == 0:
            return f"第 {string} 弦要空弦，但悶掉了：多半是{nzh}躺下去碰到它，把{nzh}立起來用指尖按", nb
        return f"第 {string} 弦悶掉了：{zh}再按緊一點、靠近琴格；手指立起來，別碰到旁邊的弦", fg

    def _pluck_result(self, string, status, fret_heard, now):
        P = self.pluck
        P["first"].setdefault(string, status)
        P["res"][string] = status
        if status == "ok":
            P["i"] += 1
            P["msg"], P["focus_finger"], P["since"] = None, None, now
            if P["i"] >= len(P["order"]):
                self._pluck_done(now)
            return
        P["msg"], P["focus_finger"] = self._pluck_hint(P["chord"], string, status, fret_heard)
        P["since"] = now

    def _pluck_done(self, now):
        P = self.pluck
        n, n1 = len(P["order"]), sum(v == "ok" for v in P["first"].values())
        P["done"] = True
        self.toast = ((f"{n} 條弦第一次就全部乾淨！" if n1 == n else
                       f"檢查完了：第一次 {n1} / {n} 條乾淨，修正後全部都響了"), now + 3)

    def on_pluck(self, chk, now):
        if chk.expected != self.pluck_key():
            return
        P = self.pluck
        if chk.status == "strum":
            P["msg"] = f"聽到好幾條弦一起響：一次只撥第 {chk.string} 弦就好"
            P["focus_finger"], P["since"] = None, now
            return
        if chk.status == "other":
            P["msg"] = f"聽起來是第 {chk.other_string} 弦：這次只撥第 {chk.string} 弦"
            P["focus_finger"], P["since"] = None, now
            return
        self._pluck_result(chk.string, chk.status, chk.fret_heard, now)

    def _update_pluck(self, now):
        P = self.pluck
        c = LIBRARY[P["chord"]]
        st = self._pluck_string()
        if st is None:
            bad = [x for x in P["order"] if P["first"].get(x) != "ok"]
            if not bad:
                return Verdict("correct", f"{c.label}：每一條弦都乾淨！", source="audio")
            return Verdict("correct", f"{c.label} 檢查完了。第一次沒過：" + "、".join(f"第 {x} 弦" for x in bad)
                           + "，下次按的時候特別注意", source="audio")
        note = midi_name(OPEN_MIDI[st] + c.fret_of(st))
        what = "空弦" if c.fret_of(st) == 0 else f"第 {c.fret_of(st)} 格"
        if P["msg"]:
            more = f"。改好再撥一次第 {st} 弦" if P["focus_finger"] else ""
            return Verdict("wrong", P["msg"] + more, P["focus_finger"], st, "audio")
        wait = "（撥了沒反應？可能完全悶掉了，按「這條沒聲音」）" if now - P["since"] > 5 else ""
        return Verdict("strum", f"按好 {c.label}，只撥第 {st} 弦（{what}，{note}）" + wait, None, st, "")

    # ---------------------------------------------------------------- expected chord right now
    def expected(self, now) -> str | None:
        if self.mode == "learn":
            return self.learn["chord"]
        if self.mode == "drill" and self.drill:
            return self.drill["pair"][self.drill["which"]]
        if self.mode == "song" and self.song:
            ev = self._song_event()
            return ev["shape"] if ev else None
        return None

    # ---------------------------------------------------------------- learn
    def _enter_learn(self, i):
        i = max(0, min(i, len(LESSONS) - 1))
        self.learn = {"index": i, "chord": LESSONS[i]["chord"], "rep": 0, "phase": "place",
                      "phase_since": time.perf_counter(), "wrong_since": None}
        self.vote.reset()

    def _update_learn(self, now, vision):
        L = self.learn
        v = fuse(L["chord"], vision, self.vote, now)
        fade = FADE[min(L["rep"], len(FADE) - 1)]
        if L["phase"] == "release":
            # wait until the hand lifts (fingers move away) or 2.5 s pass, then the next rep
            # a real lift: the hand leaves, or at least half of the fingers are off their targets (one finger
            # flickering is camera noise). Without a microphone the next rep would be "correct" at once if we let
            # a timeout move on, so the timeout only applies when a fresh strum is needed anyway.
            # "Cannot see" (hand at the frame edge, tracking lost) is not a lift: only a hand that left the neck
            # or the frame is; otherwise fall back to the timeout below.
            fs = vision.get("fingers", {}).values()
            off = sum(f["status"] != "ok" for f in fs)
            lifted = vision.get("hand_away", False) or (vision.get("available") and len(fs) and off >= max(1, len(fs) / 2))
            if lifted or (vision.get("audio", True) and now - L["phase_since"] > 2.5):
                L["phase"], L["phase_since"] = "place", now
                self.vote.reset()
            return Verdict("placing", "放開手指，再按一次", source=""), fade
        if L["phase"] == "done":
            return Verdict("correct", f"{LIBRARY[L['chord']].label} 學會了！", source=""), fade
        if v.state == "correct":
            L["rep"] += 1
            self.toast = (f"第 {L['rep']} / {REPS} 次成功", now + 1.5)
            if L["rep"] >= REPS:
                L["phase"], L["phase_since"] = "done", now
                if L["chord"] not in self.progress["learned"]:
                    self.progress["learned"].append(L["chord"])
                    save_progress(self.progress)
            else:
                L["phase"], L["phase_since"] = "release", now
            return v, fade
        # faded hints: wrong answers are only spoken after hint_delay
        if v.state == "wrong":
            L["wrong_since"] = L["wrong_since"] or now
            if now - L["wrong_since"] < fade["hint_delay"]:
                v = Verdict("placing", "再調整一下…", source=v.source)
        else:
            L["wrong_since"] = None
        return v, fade

    # ---------------------------------------------------------------- drill
    def _enter_drill(self, i, now):
        i = i % len(DRILLS)
        self.drill = {"index": i, "pair": DRILLS[i], "which": 0, "count": 0, "running": False, "t0": now,
                      "duration": 60.0, "ok_since": None, "last_change": now}
        self.vote.reset()

    def _update_drill(self, now, vision):
        D = self.drill
        chord = D["pair"][D["which"]]
        v = fuse(chord, vision, self.vote, now)
        if D["running"]:
            if now - D["t0"] >= D["duration"]:
                D["running"] = False
                key = "-".join(D["pair"])
                best = self.progress["drill_best"].get(key, 0)
                if D["count"] > best:
                    self.progress["drill_best"][key] = D["count"]
                    save_progress(self.progress)
                    self.toast = (f"新紀錄！{D['count']} 次", now + 3)
                else:
                    self.toast = (f"{D['count']} 次（最佳 {best}）", now + 3)
            else:
                fingers_ok = vision.get("available") and all(f["status"] == "ok" for f in vision["fingers"].values())
                if fingers_ok or v.state == "correct":
                    D["ok_since"] = D["ok_since"] or now
                    if now - D["ok_since"] >= 0.25:             # held briefly: count it, switch target
                        D["count"] += 1
                        D["which"] = 1 - D["which"]
                        D["ok_since"] = None
                        D["last_change"] = now
                        self.vote.reset()
                else:
                    D["ok_since"] = None
        return v

    # ---------------------------------------------------------------- song
    def _enter_song(self, cfg, now):
        cfg = cfg or {}
        prev = self.song or {}
        tempo = float(cfg.get("tempo", prev.get("tempo", 0.6)))
        section = cfg.get("section", prev.get("section", "all"))
        easy_g = bool(cfg.get("easy_g", prev.get("easy_g", True)))
        sections = None if section == "all" else [section]
        tl = song_timeline(SONG, sections=sections, bpm=SONG["bpm"] * tempo, easy_g=easy_g)
        self.song = {"tempo": tempo, "section": section, "easy_g": easy_g, "wait": bool(cfg.get("wait", prev.get("wait", True))),
                     "timeline": tl, "t": -2 * 60 / (SONG["bpm"] * tempo) * 2, "running": False, "t_wall": now,
                     "idx": 0, "hits": [None] * len(tl), "waiting": False, "spb": 60 / (SONG["bpm"] * tempo)}
        self.vote.reset()

    def _song_event(self):
        S = self.song
        if not S or not S["timeline"]:
            return None
        return S["timeline"][min(S["idx"], len(S["timeline"]) - 1)]

    def _update_song(self, now, vision):
        S = self.song
        tl = S["timeline"]
        dt = now - S["t_wall"]
        S["t_wall"] = now
        ev = self._song_event()
        v = fuse(ev["shape"], vision, self.vote, now)
        if not S["wait"] and v.state == "wrong":
            # flow mode: the music does not stop, so keep it short (knowledge of results, not a lecture);
            # the overlay still marks the finger. Detailed guidance lives in wait mode and in the lessons.
            v = Verdict("wrong", f"{LIBRARY[ev['shape']].label}：還沒按對", v.focus_finger, v.focus_string, v.source)
        fingers_ok = vision.get("available") and all(f["status"] == "ok" for f in vision["fingers"].values())
        good = fingers_ok or v.state == "correct"
        if S["running"] and S["idx"] < len(tl):
            if S["wait"] and S["t"] >= ev["t"] and S["hits"][S["idx"]] is None and not good:
                S["waiting"] = True                    # hold the song at the start of this chord
                S["t"] = ev["t"]
            else:
                S["waiting"] = False
                S["t"] += dt
            if S["t"] >= ev["t"] and good and S["hits"][S["idx"]] is None:
                S["hits"][S["idx"]] = True
            if S["t"] >= ev["t"] + ev["dur"]:
                if S["hits"][S["idx"]] is None:
                    S["hits"][S["idx"]] = False
                S["idx"] += 1
                self.vote.reset()
                if S["idx"] >= len(tl):
                    S["running"] = False
                    score = round(100 * sum(1 for h in S["hits"] if h) / len(tl))
                    key = f"{S['section']}@{int(S['tempo'] * 100)}"
                    if score > self.progress["song_best"].get(key, -1):
                        self.progress["song_best"][key] = score
                        save_progress(self.progress)
                    self.toast = (f"完成！命中率 {score}%", now + 5)
        return v

    def song_report(self):
        S = self.song
        if not S:
            return None
        per = {}
        for ev, h in zip(S["timeline"], S["hits"]):
            if h is None:
                continue
            a = per.setdefault(ev["shape"], [0, 0])
            a[0] += 1
            a[1] += bool(h)
        return {k: round(100 * b / a) for k, (a, b) in per.items()}

    # ---------------------------------------------------------------- per frame
    def update(self, now, vision) -> dict:
        fade = FADE[0]
        self.vote.accept = "chord" if self.audio_only else "strict"
        if self.audio_only:   # hide the camera's finger verdicts; keep hand_away / why
            vision = {**vision, "available": False, "fingers": {}, "why": "按好和弦後刷一下（只用聲音判斷）"}
        if self.mode == "learn" and self.pluck:
            v = self._update_pluck(now)
        elif self.mode == "learn":
            v, fade = self._update_learn(now, vision)
        elif self.mode == "drill" and self.drill:
            v = self._update_drill(now, vision)
        elif self.mode == "song" and self.song:
            v = self._update_song(now, vision)
        else:
            v = Verdict("unknown", "")
        if self.audio_only and ("鏡頭" in v.message or "只用聲音" in v.message):   # the camera is not consulted at all in this mode
            v = Verdict(v.state, v.message.replace("（鏡頭這時判斷不了，只用聲音）", "").replace("（鏡頭判斷不穩，以聲音為準）", "")
                        .replace("（只用聲音判斷）", ""),
                        v.focus_finger, v.focus_string, v.source)
        # message hysteresis: a different message must be produced continuously for 0.6 s before it replaces the
        # shown one (no flicker); "correct" is shown at once. The whole verdict changes together, so the colour,
        # the highlighted finger and the text always agree.
        if v.message == self.shown.message:
            self.shown, self.cand = v, None
        else:
            if self.cand is None or v.message != self.cand.message:
                self.cand, self.cand_since = v, now
            if v.state == "correct" or not self.shown.message or now - self.cand_since >= 0.6:
                self.shown, self.cand = v, None
        self.verdict = v
        sv = self.shown
        targets = fade.get("targets", True)
        if self.mode == "learn" and not targets and self.learn["phase"] == "place" \
                and now - self.learn["phase_since"] > fade.get("targets_after", 99):
            targets = True
        return {"verdict": {"state": sv.state, "message": sv.message, "focus_finger": sv.focus_finger,
                            "focus_string": sv.focus_string, "source": sv.source},
                "show_targets": (targets if self.mode == "learn" else (self.mode != "song" or self.song["wait"])),
                "toast": self.toast[0] if self.toast and now < self.toast[1] else None}

    def snapshot(self, now) -> dict:
        out = {"mode": self.mode, "progress": self.progress, "expected": self.expected(now), "audio_only": self.audio_only}
        if self.pluck and self.mode == "learn":
            P = self.pluck
            out["pluck"] = {"chord": P["chord"], "order": P["order"], "i": P["i"], "res": P["res"],
                            "first": P["first"], "done": P["i"] >= len(P["order"]),
                            "next": P["order"][P["i"] + 1] if P["i"] + 1 < len(P["order"]) else None}
        if self.mode == "learn":
            L = self.learn
            out["learn"] = {"index": L["index"], "chord": L["chord"], "rep": L["rep"], "reps": REPS,
                            "phase": L["phase"], "why": LESSONS[L["index"]]["why"],
                            "lessons": [x["chord"] for x in LESSONS]}
        elif self.mode == "drill" and self.drill:
            D = self.drill
            out["drill"] = {"index": D["index"], "pair": D["pair"], "which": D["which"], "count": D["count"],
                            "running": D["running"], "remaining": max(0.0, D["duration"] - (now - D["t0"])) if D["running"] else D["duration"],
                            "best": self.progress["drill_best"].get("-".join(D["pair"]), 0),
                            "pairs": ["-".join(p) for p in DRILLS]}
        elif self.mode == "song" and self.song:
            S = self.song
            i = S["idx"]
            tl = S["timeline"]
            lane = [{"shape": e["shape"], "sheet": e["sheet"], "t": e["t"] - S["t"], "dur": e["dur"],
                     "hit": S["hits"][j], "section": e["section"]}
                    for j, e in enumerate(tl[max(0, i - 2): i + 10], start=max(0, i - 2))]
            beat = S["t"] / S["spb"]
            out["song"] = {"title": SONG["title"], "artist": SONG["artist"], "tempo": S["tempo"],
                           "bpm": round(SONG["bpm"] * S["tempo"]), "wait": S["wait"], "easy_g": S["easy_g"],
                           "section": S["section"], "running": S["running"], "waiting": S["waiting"],
                           "idx": i, "n": len(tl), "lane": lane, "beat": beat, "spb": S["spb"],
                           "strum": SONG["strum"], "sections": SONG["section_zh"],
                           "score": round(100 * sum(1 for h in S["hits"] if h) / max(1, sum(1 for h in S["hits"] if h is not None))),
                           "report": self.song_report()}
        return out
