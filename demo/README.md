# FretCoach demo

## 安裝（第一次）

實驗都在 Python 3.11 跑過。用 uv 建立獨立環境，不會動到系統的 Python：

```bash
cd demo
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p models && curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## FretCoach app（鏡頭＋麥克風，瀏覽器介面）

```bash
.venv/bin/python preflight.py                     # 先檢查鏡頭、麥克風、權限
.venv/bin/python server.py                        # 民謠吉他；古典吉他加 --guitar classical
# 打開 http://localhost:8777
```

四個模式（上方分頁，或按 `1`–`4`）：

| 模式 | 內容 |
| --- | --- |
| ① 準備 | 鏡頭擺位檢查（看得到手、手不要靠近畫面邊緣）、調音器、點四下校正指板 |
| ② 學和弦 | Em → Am → C → 簡易 F → 簡易 G → G → D。每個和弦做 3 次「按好 → 刷 → 放開」，提示一次比一次少 |
| ③ 換和弦 | 一分鐘換和弦：兩個和弦來回換，計算換對的次數，記錄最佳成績 |
| ④ 跟彈歌曲 | 《小手拉大手》簡化版：和弦捲軸、拍子、速度 50–100%、等待模式（按對才往下）、段落選擇 |

校正：按「開始校正」，畫面定格後依序點 **第 6 弦×琴枕 → 第 1 弦×琴枕 → 第 6 弦×第 5 格 → 第 1 弦×第 5 格**。之後吉他移動時系統會自己追蹤指板，不用重新點。其他按鍵：`m` 鏡像、`c` 重新校正、`Esc` 取消校正、空白鍵 播放／暫停歌曲。

### 沒有吉他也能試（模擬）

```bash
.venv/bin/python experiments_shake.py             # 第一次：產生 ../results/E9_normal_clip.mp4（晃動中的 Am 和弦影片）
.venv/bin/python server.py --video ../results/E9_normal_clip.mp4 --audio sim --guitar classical \
  --corners 790,167,790,347,27,213,39,454
```

`--audio sim` 會用合成吉他聲，每 2 秒刷一次 app 正在等的和弦，30% 的機率故意犯錯（`--sim-mistakes` 調整）。也可以給一個 wav 檔：`--audio 錄音.wav`。

## 週六實測（真吉他）

詳細流程見 [`../週六實測準備.md`](../週六實測準備.md)。

```bash
.venv/bin/python record_session.py --player A --guitar steel     # 引導錄製 35 段有標籤的片段（--quick：22 段）
.venv/bin/python evaluate_session.py ../recordings/<資料夾>      # 離線評估，輸出 eval.md / eval.json
```

## 重現實驗

```bash
.venv/bin/python experiments.py            # E1–E3（第一階段）
.venv/bin/python experiments_movement.py   # E6–E7
.venv/bin/python experiments_tracking.py   # E8
.venv/bin/python experiments_audio.py      # A1–A4：聲音辨識（合成吉他聲）       → ../results/audio_summary.json
.venv/bin/python experiments_shake.py      # E9：晃動中的指板追蹤               → shake_summary.json、E9_shake.png
.venv/bin/python experiments_e2e.py        # E10：MediaPipe + 追蹤，端對端      → e2e_summary.json
.venv/bin/python experiments_e2e.py --multi   # E10 五個亂數種子的平均與標準差 → e2e_multiseed_summary.json
.venv/bin/python experiments_e2e.py --multi --pad 60   # 同樣 5 條晃動軌跡，手離畫面邊緣較遠的構圖 → e2e_multiseed_pad60_summary.json
```

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `server.py` | app 入口：HTTP 伺服器（只用標準函式庫）、MJPEG 影像串流、`/state` JSON、`/cmd` 指令 |
| `engine.py` | 主迴圈：鏡頭 → MediaPipe → 指板追蹤 → 每根手指判斷；麥克風 → 刷弦檢查；融合 → 教學狀態；錄影 |
| `lesson.py` | 教學流程：學和弦（回饋逐次淡出）、換和弦、跟彈歌曲（等待／流動模式） |
| `fusion.py` | 鏡頭＋聲音的融合規則、刷弦投票（3 次中 2 次） |
| `audio.py` | 刷弦偵測、逐弦檢查（受限 NNLS 音符分解）、聲音盲區、調音器、即時麥克風 |
| `tracker.py` | 不貼標記的指板追蹤：KLT + 每 15 格 SIFT 對齊（採用）、SIFT、ORB、One Euro 濾波 |
| `chords.py` | 和弦庫（含簡易 F、簡易 G）、教學順序、換和弦練習、《小手拉大手》和弦進行 |
| `synth.py` | 合成吉他聲（非諧波、刷弦時間差、筆電麥克風、殘響、噪音、悶弦／按錯格／多刷） |
| `web/` | 瀏覽器介面：`index.html`、`style.css`、`app.js` |
| `record_session.py` | 週六用：引導錄製有標籤的片段（連續影片＋聲音＋標籤） |
| `evaluate_session.py` | 週六用：離線評估錄好的 session，並量測吉他實際晃動多少 |
| `preflight.py` | 鏡頭、麥克風、權限、硬碟空間檢查 |
| `fretcoach.py` | 核心：指板模型（homography + 十二平均律）、指尖 → （弦, 格） |
| `webcam_demo.py` | 第一階段的 OpenCV 視窗 demo（只校正一次、沒有追蹤；已由 `server.py` 取代） |
| `experiments*.py` | 各實驗，見上方 |
