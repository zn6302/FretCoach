"""FretCoach phase-2 architecture: camera + microphone -> fusion -> lesson -> feedback (16:9, report and slides).

  .venv/bin/python make_architecture_v2.py            -> results/architecture_v2.png
  .venv/bin/python make_architecture_v2.py --slide    -> results/architecture_v2_slide.png (no title)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

font_manager.fontManager.addfont("/Library/Fonts/Arial Unicode.ttf")
plt.rcParams["font.family"] = "Arial Unicode MS"
BOLD = font_manager.FontProperties(fname="/System/Library/Fonts/STHeiti Medium.ttc")
SLIDE = "--slide" in sys.argv
OUT = Path(__file__).resolve().parent.parent / "results" / ("architecture_v2_slide.png" if SLIDE else "architecture_v2.png")
RED, BLUE, INK, GREY, TINT, BTINT, LANE = "#7A1C20", "#1F4E79", "#2B2B2B", "#6B6B6B", "#F6E9EA", "#E8F0F8", "#FAF7F7"
W, H = 2.25, 1.3

fig, ax = plt.subplots(figsize=(16, 8.8) if SLIDE else (16, 10.0), dpi=150)
ax.set_xlim(0, 16)
ax.set_ylim(0, 8.8 if SLIDE else 10.0)
ax.axis("off")


def box(cx, cy, title, body, color=RED, accent=False, w=W, h=H, top=False):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                facecolor=(TINT if color == RED else BTINT) if accent else "white", edgecolor=color,
                                linewidth=3 if accent else 1.8, zorder=3))
    ty, by = (cy + h / 2 - 0.32, cy - 0.22) if top else (cy + 0.24, cy - 0.26)
    ax.text(cx, ty, title, ha="center", va="center", fontsize=16, fontproperties=BOLD, color=color, zorder=4)
    ax.text(cx, by, body, ha="center", va="center", fontsize=11.5, color=INK, zorder=4, linespacing=1.35)


def arrow(p, q, color=RED, rad=0.0, lw=2.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20, color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=0, shrinkB=0))


def lane(y0, h, label):
    ax.add_patch(FancyBboxPatch((0.2, y0), 11.0, h, boxstyle="round,pad=0,rounding_size=0.2", facecolor=LANE,
                                edgecolor="none", zorder=0))
    ax.text(0.4, y0 + h - 0.2, label, fontsize=11.5, color=GREY, va="center")


if not SLIDE:
    ax.text(0.4, 9.6, "FretCoach 系統架構（第二階段：鏡頭＋聲音）", fontsize=24, fontproperties=BOLD, color=RED, va="center")
    ax.text(0.4, 9.12, "鏡頭說「哪根手指在哪裡」，聲音說「哪條弦有沒有響、音對不對」；兩者在融合規則匯合", fontsize=13.5, color=GREY, va="center")

Y_BOARD, Y_HAND, Y_AUDIO = 6.95, 4.55, 2.0
lane(Y_BOARD - 0.8, 2.0, "每個畫面：找指板")
lane(Y_HAND - 1.05, 2.15, "每個畫面：找手指")
lane(Y_AUDIO - 1.05, 2.15, "每次刷弦：聽聲音")
xs = [1.5, 4.0, 6.5, 9.0]

box(xs[0], Y_BOARD, "點四下校正", "只做一次")
box(xs[1] + 1.25, Y_BOARD, "指板追蹤", "KLT 光流每格 + 每 15 格\nSIFT 對回校正畫面", accent=True, w=3.2)
ax.text(xs[2] + 1.35, Y_BOARD, "一般晃動模擬：誤差 p95 0.2 mm、\n不跟丟、不用貼標記", fontsize=11.5, color=GREY, va="center", style="italic")

box(xs[0], Y_HAND, "鏡頭", "webcam 30 fps")
box(xs[1], Y_HAND, "手部追蹤", "MediaPipe\n選在指板上的那隻手")
box(xs[2], Y_HAND, "接觸點 → 弦格", "TIP + 0.4(TIP−DIP)\n指板座標（mm）")
box(xs[3], Y_HAND, "每指判斷", "10 格中位數\n錯要 70% 同意", accent=True)

box(xs[0], Y_AUDIO, "麥克風", "筆電內建")
box(xs[1], Y_AUDIO, "刷弦偵測", "頻帶能量 flux\n+ 能量跳升 5 dB")
box(xs[2], Y_AUDIO, "逐弦檢查", "只用物理上可能的音\n做 NNLS 分解", color=BLUE, accent=True)
box(xs[3], Y_AUDIO, "刷弦投票", "3 次中 2 次\n同樣問題才算", color=BLUE)

FX, LX = 12.6, 14.75
box(FX, Y_HAND, "融合規則", "手指錯 → 說哪根手指\n弦悶掉 → 推測哪根手指碰到\n聲音對 → 推翻鏡頭誤判", accent=True, h=1.9, w=2.75, top=True)
box(FX, Y_AUDIO - 0.2, "教學流程", "學和弦 → 換和弦\n→ 跟彈《小手拉大手》", w=2.6)
box(LX + 0.0, Y_BOARD, "回饋介面", "綠勾／紅叉＋目標圈\n一次一句・逐次淡出", w=2.2)

arrow((xs[0] + W / 2, Y_BOARD), (xs[1] + 1.25 - 1.6, Y_BOARD))
arrow((xs[1] + 1.25, Y_BOARD - H / 2), (xs[2], Y_HAND + H / 2), rad=0.15)
for a, b in zip(xs[:-1], xs[1:]):
    arrow((a + W / 2, Y_HAND), (b - W / 2, Y_HAND))
    arrow((a + W / 2, Y_AUDIO), (b - W / 2, Y_AUDIO), color=BLUE)
arrow((xs[3] + W / 2, Y_HAND), (FX - 1.3, Y_HAND))
arrow((xs[3] + W / 2, Y_AUDIO), (FX - 1.3, Y_HAND - 0.6), color=BLUE, rad=0.2)
arrow((FX, Y_HAND - 0.95), (FX, Y_AUDIO - 0.2 + H / 2))
arrow((FX + 1.3, Y_AUDIO - 0.2), (LX, Y_BOARD - H / 2), rad=0.35)
LOOP = Y_BOARD + 1.5
ax.plot([LX, LX, 0.35], [Y_BOARD + H / 2, LOOP, LOOP], color=GREY, linewidth=1.6, linestyle=(0, (4, 3)), zorder=1)
ax.add_patch(FancyArrowPatch((0.35, LOOP), (0.35, Y_BOARD + 1.2), arrowstyle="-|>", mutation_scale=18, color=GREY,
                             linewidth=1.6, zorder=1, shrinkA=0, shrinkB=0))
ax.text(8.2, LOOP + 0.08, "使用者看提示調整手指、再刷一次（鏡頭和麥克風重新接收）", fontsize=12.5, color=GREY, ha="center", va="bottom")
ax.text(xs[2], Y_AUDIO - 0.92, "聲音盲區：某些弦的音是更低弦的泛音 → 交給鏡頭", fontsize=11, color=BLUE, ha="center", va="top")
ax.text(xs[2], Y_HAND - 0.92, "手靠近畫面邊緣時不判斷（誤差會變兩倍）", fontsize=11, color=GREY, ha="center", va="top")

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.25, facecolor="white")
print(OUT)
