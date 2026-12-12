"""Combine what the camera sees (where each finger is) with what the microphone hears (how each string sounds).

The two senses fail in different places, which is the point of using both:
  vision  knows WHICH FINGER is where, but not whether the string actually rings (pressure, a finger touching
          the next string, strumming strings that should be silent)
  audio   knows whether each string rings at the right pitch, but cannot say which finger caused it, and some
          strings are "audio-blind" (their note is an overtone of a lower string in the chord)

Rules, most important first (one message at a time, KP early / faded later is handled by lesson.py):
  0. vision says wrong, but the last 2 strums sound clean  -> trust the ear (camera shake causes false alarms)
  1. a settled finger in the wrong place (vision)          -> say which finger, where to move it
  2. all fingers right, a string is dead (audio, voted)    -> name the finger that is probably touching it
  3. all fingers right, a silent string rings (audio)      -> "start the strum from string N"
  4. vision ok but audio hears a wrong note on a string    -> trust the ear, ask to check that finger's fret
  5. no hand / tracking lost: audio alone decides
  6. vision ok, no strum yet -> "strum now"; vision ok + audio ok -> correct
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from audio import StrumCheck, audio_blind_strings
from chords import FINGER_ZH, LIBRARY


@dataclass
class Verdict:
    state: str            # "correct" | "wrong" | "placing" | "strum" | "unknown"
    message: str
    focus_finger: str | None = None
    focus_string: int | None = None
    source: str = ""      # "vision" | "audio" | "both"


class AudioVote:
    """Keeps the last strums of the current chord; a problem counts once it appears in 2 of the last 3."""

    def __init__(self, n=3, k=2, max_age_s=6.0):
        self.n, self.k, self.max_age = n, k, max_age_s
        self.hist: deque[tuple[float, StrumCheck]] = deque(maxlen=n)
        # "strict": every string checked (StrumCheck.ok). "chord": also accept a strum whose overall sound is
        # the expected chord. Real-guitar session B (2026-12-12, laptop mic): strict accepted 11% of song strums
        # and accepted a wrong chord 6% of the time (barely better than chance); chord identity accepted 53% and a
        # wrong chord 11%. Per-string results stay available as hints.
        self.accept = "strict"

    def ok(self, c: StrumCheck) -> bool:
        return c.ok or (self.accept == "chord" and c.best_chord == c.expected)

    def reset(self):
        self.hist.clear()

    def add(self, t, chk: StrumCheck):
        self.hist.append((t, chk))

    def recent(self, now):
        return [c for t, c in self.hist if now - t <= self.max_age]

    def recent_clean(self, now, n=2, within=4.0, since=None):
        """The last n strums (all within `within` s, and after `since` if given) were all ok."""
        rec = [c for t, c in self.hist if now - t <= within and (since is None or t >= since)]
        return len(rec) >= n and all(self.ok(c) for c in rec[-n:])

    def last_ok(self, now, within=2.5):
        return bool(self.hist) and now - self.hist[-1][0] <= within and self.ok(self.hist[-1][1])

    def problems(self, now):
        """Voted problems: list of (kind, string, extra) seen in >= k of the recent strums."""
        rec = self.recent(now)
        if not rec:
            return []
        count = {}
        for c in rec:
            seen = set()
            for s, st in c.strings.items():
                if st == "missing":
                    seen.add(("dead", s, None))
                elif isinstance(st, tuple):
                    seen.add(("wrong", s, st[1]))
            for s, _, m in c.extras:
                seen.add(("extra", s, m))
            for p in seen:
                key = p[:2]
                count[key] = count.get(key, 0) + 1
        need = min(self.k, len(rec)) if len(rec) >= self.k else self.k
        return [key for key, n in count.items() if n >= need]


def finger_touching(chord: str, string: int) -> str | None:
    """Which fretting finger most likely mutes `string`: the one on the neighbouring thicker string
    (fingers lean toward the thinner strings when they are not on their tips), else the nearest one."""
    c = LIBRARY[chord]
    by_string = {s: f for f, (s, _) in c.fingers.items()}
    if string in by_string:
        return by_string[string]            # its own finger: not pressing hard enough / not behind the fret
    for s in (string + 1, string - 1, string + 2):
        if s in by_string:
            return by_string[s]
    return None


def fuse(chord: str, vision: dict, vote: AudioVote, now: float) -> Verdict:
    """vision = {"available": bool, "fingers": {finger: {"status": ok|wrong|moving, "hint": str}}}"""
    c = LIBRARY[chord]
    problems = vote.problems(now)
    if vision.get("available"):
        fingers = vision["fingers"]
        wrong = [f for f, v in fingers.items() if v["status"] == "wrong"]
        moving = [f for f, v in fingers.items() if v["status"] == "moving"]
        # 0. the ear overrules a camera false alarm: every finger error vision can see (wrong string / wrong
        #    fret) also produces a wrong note, and audio does not care how much the guitar shakes (E10)
        #    Only strums made after the "wrong" fingers last moved count: an old clean strum says nothing about
        #    a finger that has since moved somewhere else.
        since = max((fingers[f].get("since") or 0.0) for f in wrong) if wrong else None
        if wrong and vote.recent_clean(now, since=since) and not problems:
            return Verdict("correct", "聲音正確！（鏡頭判斷不穩，以聲音為準）", source="audio")
        # 1. vision: a finger is clearly in the wrong place
        if wrong:
            f = wrong[0]
            return Verdict("wrong", f"{FINGER_ZH[f]}：{fingers[f]['hint']}", focus_finger=f, source="vision")
        if moving:
            return Verdict("placing", "把手指放好，停一下…", source="vision")
        # all fingers in place
        for kind, s in problems:
            if kind == "dead" and s not in audio_blind_strings(chord):
                f = finger_touching(chord, s)
                own = f is not None and c.fingers[f][0] == s
                if own:
                    msg = f"第 {s} 弦悶掉了：{FINGER_ZH[f]}再按緊一點，靠近琴格"
                elif f:
                    msg = f"第 {s} 弦悶掉了：{FINGER_ZH[f]}立起來，用指尖按，別碰到第 {s} 弦"
                else:
                    msg = f"第 {s} 弦沒有聲音，確認有刷到"
                return Verdict("wrong", msg, focus_finger=f, focus_string=s, source="both")
        for kind, s in problems:
            if kind == "extra":
                return Verdict("wrong", f"第 {s} 弦不要刷：從第 {c.top_string} 弦開始刷", focus_string=s, source="audio")
        for kind, s in problems:
            if kind == "wrong":
                f = finger_touching(chord, s)
                tail = f"，看看{FINGER_ZH[f]}是不是在第 {c.fingers[f][1]} 格" if f and c.fingers[f][0] == s else ""
                return Verdict("wrong", f"第 {s} 弦的音不對{tail}", focus_finger=f, focus_string=s, source="audio")
        if not vision.get("audio", True):     # no microphone: the camera has to decide alone
            return Verdict("correct", "手指位置正確！（沒有麥克風，只用鏡頭判斷）", source="vision")
        if vote.last_ok(now):
            return Verdict("correct", "很好！手指和聲音都對", source="both")
        if vote.recent(now):        # strummed, something sounded off once, not confirmed yet
            return Verdict("strum", "再刷一次確認", source="audio")
        return Verdict("strum", "手指位置正確！刷一下聽聽看", source="vision")

    # 5. no usable vision (no hand, hand at the frame edge, tracking lost): the ear decides alone. The message
    #    does not claim "no hand": the reason is shown next to the video (vision["why"])
    if vote.last_ok(now):
        return Verdict("correct", "聲音正確！（鏡頭這時判斷不了，只用聲音）", source="audio")
    if problems:
        # say what to do, not only which string: a beginner cannot turn "string 4 is wrong" into a finger move
        kind, s = problems[0]
        f = finger_touching(chord, s)
        own = f is not None and c.fingers[f][0] == s
        if kind == "extra":
            msg = f"第 {s} 弦不要刷：從第 {c.top_string} 弦開始刷"
        elif kind == "dead" and own:
            msg = f"第 {s} 弦沒有聲音：{FINGER_ZH[f]}按緊一點，靠近琴格"
        elif kind == "dead" and f:
            msg = f"第 {s} 弦沒有聲音：{FINGER_ZH[f]}立起來，用指尖按，別碰到第 {s} 弦"
        elif kind == "dead":
            msg = f"第 {s} 弦沒有聲音：確認有刷到，也沒有手指碰到它"
        elif own:
            msg = f"第 {s} 弦音不對：{FINGER_ZH[f]}要按在第 {s} 弦、第 {c.fingers[f][1]} 格"
        else:
            msg = f"第 {s} 弦音不對：這條弦應該{'空著不按' if c.fret_of(s) == 0 else '按第 %d 格' % c.fret_of(s)}"
        return Verdict("wrong", msg + "（只用聲音判斷）", focus_finger=f, focus_string=s, source="audio")
    return Verdict("unknown", vision.get("why", "把左手和琴頸放進畫面裡"), source="")
