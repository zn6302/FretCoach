"""Chord shapes and the play-along song.

One source of truth for both the vision side (which finger goes to which string/fret) and the audio side
(which note each string should sound, which strings must stay silent).

Strings are numbered like guitarists do: 6 = low E ... 1 = high E.
`frets` lists strings 6..1: an int is the fret (0 = open), None = do not play / mute.
"""
from __future__ import annotations

from dataclasses import dataclass

OPEN_MIDI = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}   # E2 A2 D3 G3 B3 E4 (standard tuning)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FINGER_ZH = {"index": "食指", "middle": "中指", "ring": "無名指", "pinky": "小指"}
FINGER_NUM = {"index": 1, "middle": 2, "ring": 3, "pinky": 4}


def midi_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def midi_hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


@dataclass(frozen=True)
class Chord:
    name: str                 # key used everywhere, e.g. "F_easy"
    label: str                # what the player sees, e.g. "F"
    frets: tuple              # strings 6..1
    fingers: dict             # finger -> (string, fret)
    tip: str = ""             # one-line teaching tip (zh-TW)

    def fret_of(self, string: int):
        return self.frets[6 - string]

    @property
    def played(self) -> list[int]:
        """Strings that should ring, 6..1."""
        return [s for s in range(6, 0, -1) if self.fret_of(s) is not None]

    @property
    def muted(self) -> list[int]:
        return [s for s in range(6, 0, -1) if self.fret_of(s) is None]

    def string_midi(self, string: int):
        f = self.fret_of(string)
        return None if f is None else OPEN_MIDI[string] + f

    @property
    def notes(self) -> dict[int, int]:
        """string -> MIDI note that string should sound."""
        return {s: self.string_midi(s) for s in self.played}

    @property
    def pitch_classes(self) -> set[int]:
        return {m % 12 for m in self.notes.values()}

    @property
    def top_string(self) -> int:
        """Lowest-numbered... i.e. the thickest string to start the strum from."""
        return max(self.played)


def _c(name, label, frets, fingers, tip=""):
    return Chord(name, label, tuple(frets), fingers, tip)


X = None
LIBRARY: dict[str, Chord] = {c.name: c for c in [
    _c("Em", "Em", (0, 2, 2, 0, 0, 0), {"middle": (5, 2), "ring": (4, 2)},
       "中指、無名指並排放在第 2 格，六條弦全刷"),
    _c("Am", "Am", (X, 0, 2, 2, 1, 0), {"index": (2, 1), "middle": (4, 2), "ring": (3, 2)},
       "跟 Em 同一個形狀往下移一條弦，再加食指；從第 5 弦開始刷"),
    _c("C", "C", (X, 3, 2, 0, 1, 0), {"index": (2, 1), "middle": (4, 2), "ring": (5, 3)},
       "從 Am 只要把無名指移到第 5 弦第 3 格；第 6 弦不要刷"),
    _c("G_easy", "G（簡易）", (X, X, 0, 0, 0, 3), {"ring": (1, 3)},
       "只用無名指按第 1 弦第 3 格，只刷細的四條弦"),
    _c("G", "G", (3, 2, 0, 0, 0, 3), {"index": (5, 2), "middle": (6, 3), "ring": (1, 3)},
       "中指第 6 弦、食指第 5 弦、無名指第 1 弦，六條弦全刷"),
    _c("D", "D", (X, X, 0, 2, 3, 2), {"index": (3, 2), "middle": (1, 2), "ring": (2, 3)},
       "三根手指排成小三角形；只刷細的四條弦"),
    _c("F_easy", "F（簡易）", (X, X, 3, 2, 1, 0), {"index": (2, 1), "middle": (3, 2), "ring": (4, 3)},
       "其實是 Fmaj7：從 C 把中指和無名指各往細弦移一條，只刷細的四條弦"),
    _c("A", "A", (X, 0, 2, 2, 2, 0), {"index": (4, 2), "middle": (3, 2), "ring": (2, 2)}),
    _c("E", "E", (0, 2, 2, 1, 0, 0), {"index": (3, 1), "middle": (5, 2), "ring": (4, 2)}),
    _c("Dm", "Dm", (X, X, 0, 2, 3, 1), {"index": (1, 1), "middle": (3, 2), "ring": (2, 3)}),
]}

# Chord symbols in the song sheet -> the beginner shape we teach.
SHEET_TO_SHAPE = {"C": "C", "Am": "Am", "Em": "Em", "F": "F_easy", "G": "G", "D": "D",
                  "Fm": "F_easy", "D7": "D"}  # Fm / D7 only appear in the non-simplified sheet

# ---------------------------------------------------------------------------------------------
# Lesson plan: learn the six chords of the song in an order where each new chord reuses fingers.
LESSONS = [
    {"chord": "Em", "why": "兩根手指、六弦全刷，最容易先聽到好聲音"},
    {"chord": "Am", "why": "Em 的形狀往下一條弦，再加食指"},
    {"chord": "C", "why": "從 Am 只動無名指"},
    {"chord": "F_easy", "why": "從 C 食指不動，中指和無名指各往細弦移一條"},
    {"chord": "G_easy", "why": "先用一根手指的 G，跟上歌曲；之後換完整 G"},
    {"chord": "G", "why": "完整的 G，聲音比較飽滿"},
    {"chord": "D", "why": "最後一個：只出現在 A 段結尾和間奏"},
]

# Chord-change drills, ordered by how often the change occurs in the song (counted by `python chords.py`):
# C-F 23, C-G 19, F-G 15, Am-Em 12, Am-F 9, Em-F 8, Am-C 6, D-G 6.
DRILLS = [("C", "F_easy"), ("C", "G"), ("F_easy", "G"), ("Em", "Am"), ("Am", "F_easy"),
          ("Em", "F_easy"), ("Am", "C"), ("D", "G")]

# ---------------------------------------------------------------------------------------------
# 小手拉大手（梁靜茹）— kanpu8 簡化版. Each bar = 4 beats; a bar with two chords = 2 beats each.
SONG = {
    "title": "小手拉大手",
    "artist": "梁靜茹",
    "source": "https://kanpu8.com/chords/xiao-shou-la-da-shou/ （和弦簡化）",
    "bpm": 131,
    "beats_per_bar": 4,
    "strum": "下　下上　－上　下上",
    "sections": {
        "intro":   ["F", "C", "F G", "C", "C"],
        "verse":   ["C", "Am", "F", "G", "Em", "Am", "F", "G",
                    "C", "Am", "F", "G", "Em", "Am", "F G", "C",
                    "F", "F", "C", "Am", "D", "D", "G", "G"],
        "chorus":  ["C", "G", "Am", "Em", "F", "C", "D", "G",
                    "C", "G", "Am", "Em", "F", "C", "F G"],
        "end1":    ["C", "C"],
        "end2":    ["F", "Em Am", "F", "Em Am", "D", "D", "G", "G"],
        "end3":    ["C", "F", "C", "F G"],
        "outro":   ["F", "F", "C", "C", "F", "F", "C", "C", "F", "F", "F", "F", "C", "C"],
    },
    # Reading of the repeat signs: verse+chorus, repeat; second time take ending 2 and go back to ※ chorus.
    "form": ["intro", "verse", "chorus", "end1", "verse", "chorus", "end2", "chorus", "end3", "outro"],
    "section_zh": {"intro": "前奏", "verse": "主歌", "chorus": "副歌", "end1": "結尾①", "end2": "間奏②",
                   "end3": "結尾③", "outro": "尾奏"},
}


def song_timeline(song=SONG, sections=None, bpm=None, easy_g=False):
    """Flatten the song into events: [{t (s), beats, shape, sheet, section, bar}]."""
    bpm = bpm or song["bpm"]
    spb = 60.0 / bpm
    t, bar_no, out = 0.0, 0, []
    for sec in (sections or song["form"]):
        for bar in song["sections"][sec]:
            parts = bar.split()
            beats = song["beats_per_bar"] / len(parts)
            for sym in parts:
                shape = SHEET_TO_SHAPE[sym]
                if easy_g and shape == "G":
                    shape = "G_easy"
                out.append({"t": t, "beats": beats, "dur": beats * spb, "shape": shape, "sheet": sym,
                            "section": sec, "bar": bar_no})
                t += beats * spb
            bar_no += 1
    return out


def legacy_chords() -> dict:
    """finger -> (string, fret) dicts keyed by chord name (the format fretcoach.check_chord uses)."""
    return {name: dict(c.fingers) for name, c in LIBRARY.items()}


if __name__ == "__main__":
    for c in LIBRARY.values():
        print(f"{c.name:7s} play {c.played}  notes {[midi_name(m) for m in c.notes.values()]}")
    tl = song_timeline()
    print(len(tl), "chord events,", round(tl[-1]["t"] + tl[-1]["dur"], 1), "s at", SONG["bpm"], "BPM")
    from collections import Counter
    print(Counter(e["shape"] for e in tl))
    changes = Counter(tuple(sorted((a["shape"], b["shape"]))) for a, b in zip(tl, tl[1:]) if a["shape"] != b["shape"])
    print("most frequent changes:", changes.most_common(8))
