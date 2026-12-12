# FretCoach：吉他和弦指法即時矯正系統

政大 115-1 人機互動（HCI）期末專題。

FretCoach 用一台 webcam 看吉他初學者的左手、用麥克風聽刷弦的聲音，即時判斷「哪一根手指按錯了、哪一條弦沒響」，並在畫面上標出該移到哪裡。教學流程：先學幾個簡單和弦，再跟著系統彈《小手拉大手》（簡化版）。

- 手部追蹤：MediaPipe Hand Landmarker（21 個關節點）
- 指板定位：點四下校正一次，之後每個畫面自動追蹤指板（KLT 光流 + 定期 SIFT 對齊，不用貼標記）
- 聲音：偵測刷弦，逐弦檢查音高（悶弦、按錯格、多刷了不該刷的弦）
- 融合與回饋：鏡頭說「哪根手指」、聲音說「哪條弦沒響」；一次一句提示，回饋隨練習次數淡出

## 目前進度

**第二階段（2026-12-09）**：完整的 app（瀏覽器介面、四個模式）、聲音辨識、晃動實驗、週六實測工具。數字與設計理由見[技術研究報告第 13 節](技術研究報告.md#13-第二階段完整系統聲音辨識晃動實驗)，週六流程見 [週六實測準備.md](週六實測準備.md)。**所有數字都還來自模擬**（一張照片做成的晃動影片、合成吉他聲），真吉他實測排在週六。

**第一階段（proposal）**：用一張真實的 Am 和弦照片測試：

| 做法 | 三指全部判斷正確 |
| --- | --- |
| 直接用 MediaPipe 的指尖點 | 0 / 3（每根手指都偏到隔壁弦） |
| 接觸點修正（k = 0.4） | 3 / 3 |
| 加入影像擾動後，單一畫面 | 58% |
| 加入影像擾動後，平均 10 個畫面 | 94% |

MediaPipe 每格處理時間約 3 ms。完整數據、方法和限制請看 [技術研究報告](技術研究報告.md)。

| 不修正 | 修正後 |
| --- | --- |
| ![](results/am_k0.0.png) | ![](results/am_k0.4.png) |

## 內容

| 位置 | 內容 |
| --- | --- |
| [`技術研究報告.md`](技術研究報告.md) | 技術研究：誤差預算、E1–E10 與 A1–A4 實驗、設計決策、方法與函式庫 |
| [`週六實測準備.md`](週六實測準備.md) | 真吉他實測：要回答的問題、器材、擺位、流程、備案 |
| [`FretCoach_Proposal.docx`](FretCoach_Proposal.docx) | 專題 proposal |
| [`demo/`](demo/) | 程式碼與 webcam 即時 demo，安裝與執行方式見 [demo/README.md](demo/README.md) |
| [`results/`](results/) | 實驗圖表與疊圖、`summary.json` |
| [`test_images/`](test_images/) | 測試照片（Wikimedia Commons，授權見 [ATTRIBUTION.md](test_images/ATTRIBUTION.md)） |

## 快速開始

```bash
cd demo
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p models && curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
.venv/bin/python server.py --guitar steel      # 打開 http://localhost:8777
```

在「① 準備」按「開始校正」，依序點：第 6 弦×琴枕、第 1 弦×琴枕、第 6 弦×第 5 格、第 1 弦×第 5 格。沒有吉他也能用模擬影片和合成聲音試，見 [demo/README.md](demo/README.md)。

## 限制

所有數字都來自模擬：視覺用一張照片做成的晃動影片，聲音用合成的吉他聲。app 還沒有用真實吉他和真的使用者測過。詳見[技術研究報告第 13.9 節](技術研究報告.md#139-限制)。
