// FretCoach browser UI: polls /state, draws overlays on the camera image, renders the panels.
const $ = (id) => document.getElementById(id);
const post = (cmd) => fetch("/cmd", { method: "POST", body: JSON.stringify(cmd) });
let S = null, recvAt = 0, lastPanelKey = "";
let calib = null; // {pts: []} while calibrating
const CALIB_STEPS = [
  ["第 6 弦（最粗）× 琴枕", "最粗的弦和琴枕（白色那條）交叉的地方"],
  ["第 1 弦（最細）× 琴枕", "最細的弦和琴枕交叉的地方"],
  ["第 6 弦 × 第 5 條金屬琴格線", "最粗的弦和第 5 條金屬線交叉的地方（點在金屬線上，不是第 5 格的中間；從琴枕往琴身數第 5 條）"],
  ["第 1 弦 × 第 5 條金屬琴格線", "最細的弦和第 5 條金屬線交叉的地方（點在金屬線上，不是第 5 格的中間）"],
];
const FINGER_NUM = { index: 1, middle: 2, ring: 3, pinky: 4 };

// ---------------------------------------------------------------- polling
async function poll() {
  try {
    const r = await fetch("/state", { cache: "no-store" });
    const s = await r.json();
    if (s && s.lesson) { S = s; recvAt = performance.now(); renderPanels(); }
  } catch (e) { $("fb-text").textContent = "連不到程式，請確認 server.py 還在執行"; }
  setTimeout(poll, 66);
}

// ---------------------------------------------------------------- chord diagram (SVG)
// opts.res: {string: status} from 逐弦檢查 (green ok / red not), opts.nextString: the string after the current
// one (drawn faintly, so the eye is already there), opts.next: the chord coming next -- hollow rings where its
// fingers go (a filled ring = that finger stays), bright when the change is close (opts.nextHot).
const RES_COL = { ok: "#3ccf7a", open: "#ff5d5d", fret: "#ff5d5d", muted: "#ff5d5d" };
function chordSVG(c, focus, opts = {}) {
  if (!c) return "";
  const W = 180, H = 216, x0 = 30, y0 = 40, dx = 24, dy = 34, nf = 4;
  const fretted = c.frets.filter((f) => f !== null && f > 0);
  let s = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  s += `<rect x="${x0}" y="${y0 - 4}" width="${dx * 5}" height="5" fill="#eef0f3"/>`;
  for (let i = 0; i <= nf; i++) s += `<line x1="${x0}" y1="${y0 + i * dy}" x2="${x0 + 5 * dx}" y2="${y0 + i * dy}" stroke="#6b7480" stroke-width="1.5"/>`;
  for (let i = 0; i < 6; i++) {
    const string = 6 - i, x = x0 + i * dx, f = c.frets[i];
    const hot = focus && focus.string === string, res = opts.res && opts.res[string];
    const nxt = opts.nextString === string;
    const col = hot ? "#ffb547" : res ? RES_COL[res] : "#aab2bd";
    s += `<line x1="${x}" y1="${y0}" x2="${x}" y2="${y0 + nf * dy}" stroke="${col}" stroke-width="${hot ? 3.5 : res ? 2.5 : 1.2 + (5 - i) * 0.25}"/>`;
    if (nxt && !hot) s += `<line x1="${x}" y1="${y0}" x2="${x}" y2="${y0 + nf * dy}" stroke="#ffb547" stroke-opacity=".45" stroke-width="3" stroke-dasharray="5 5"/>`;
    if (res) s += `<text x="${x}" y="${y0 + nf * dy + 32}" text-anchor="middle" fill="${RES_COL[res]}" font-size="12" font-weight="700">${res === "ok" ? "✓" : "✕"}</text>`;
    if (f === null) s += `<text x="${x}" y="${y0 - 14}" text-anchor="middle" fill="#ff7b7b" font-size="16" font-weight="700">×</text>`;
    else if (f === 0) s += `<circle cx="${x}" cy="${y0 - 19}" r="6" fill="none" stroke="#3ccf7a" stroke-width="2"/>`;
  }
  for (const [finger, [string, fret]] of Object.entries(c.fingers)) {
    const x = x0 + (6 - string) * dx, y = y0 + (fret - 0.5) * dy;
    const hot = focus && focus.finger === finger;
    s += `<circle cx="${x}" cy="${y}" r="11" fill="${hot ? "#ff5d5d" : "#7ab8ff"}"/>`;
    s += `<text x="${x}" y="${y + 5}" text-anchor="middle" fill="#0d1117" font-size="14" font-weight="700">${FINGER_NUM[finger]}</text>`;
  }
  if (opts.next) {
    const a = opts.nextHot ? 1 : 0.45;
    for (const [finger, [string, fret]] of Object.entries(opts.next.fingers)) {
      const x = x0 + (6 - string) * dx, y = y0 + (fret - 0.5) * dy;
      const stays = c.fingers[finger] && c.fingers[finger][0] === string && c.fingers[finger][1] === fret;
      s += `<circle cx="${x}" cy="${y}" r="${stays ? 14 : 11}" fill="none" stroke="#ffb547" stroke-opacity="${a}" stroke-width="2.5" ${stays ? "" : 'stroke-dasharray="4 3"'}/>`;
      if (!stays) s += `<text x="${x}" y="${y + 5}" text-anchor="middle" fill="#ffb547" fill-opacity="${a}" font-size="13" font-weight="700">${FINGER_NUM[finger]}</text>`;
    }
  }
  ["6", "5", "4", "3", "2", "1"].forEach((n, i) => (s += `<text x="${x0 + i * dx}" y="${y0 + nf * dy + 18}" text-anchor="middle" fill="#6b7480" font-size="11">${n}</text>`));
  return s + `</svg>`;
}

// ---------------------------------------------------------------- panels
function setMode(mode) { post({ action: "mode", mode }); }
function renderPanels() {
  const L = S.lesson, mode = L.mode === "home" ? "setup" : L.mode;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  ["setup", "learn", "drill", "song"].forEach((m) => $("mode-" + m).classList.toggle("hidden", m !== mode));

  // status pills
  $("pill-cam").textContent = `鏡頭 ${S.fps} fps`;
  $("pill-cam").className = "pill " + (S.fps > 12 ? "ok" : "bad");
  const tr = S.overlay.tracking || {};
  const aa = (S.align || {}).auto_age;
  $("pill-track").textContent = !S.calibrated ? "指板：未校正" : !tr.ok ? "指板：找不到"
    : aa != null && aa < 5 ? "指板：已對齊" : "指板：追蹤中";
  $("pill-track").className = "pill " + (S.calibrated && tr.ok ? "ok" : "bad");
  $("pill-mic").className = "pill " + (S.audio.mode === "off" ? "bad" : "ok");
  $("mic-level").style.width = Math.min(100, Math.sqrt(S.audio.level) * 400) + "%";
  $("btn-rec").classList.toggle("hidden", !S.can_record);
  $("btn-rec").classList.toggle("on", S.recording);
  $("btn-rec").textContent = S.recording ? "■ 停止錄影" : "● 錄影";

  // feedback bar
  const v = S.ui.verdict, fb = $("feedback");
  fb.className = "feedback " + v.state;
  const icon = { correct: "✓", wrong: "✕", strum: "♪", placing: "…", unknown: "?" }[v.state] || "";
  $("fb-icon").textContent = icon;
  $("fb-icon").style.color = { correct: "var(--ok)", wrong: "var(--bad)", strum: "var(--accent)" }[v.state] || "var(--muted)";
  let msg = v.message || (S.vision.why ?? "");
  if (calib) msg = `點：${CALIB_STEPS[calib.pts.length][0]}（${CALIB_STEPS[calib.pts.length][1]}）`;
  else if (mode === "setup") msg = !S.calibrated ? "先完成右邊的準備步驟" : "準備好了！到「② 學和弦」開始";
  $("fb-text").textContent = msg;
  // judged by ear alone: say why the camera could not help, so the learner knows what to fix
  const camWhy = !calib && mode !== "setup" && !S.vision.available && S.vision.why && S.vision.why !== msg ? "📷 " + S.vision.why : "";
  $("fb-sub").textContent = (!calib && S.tip) ? S.tip : camWhy;
  $("fb-src").textContent = calib || mode === "setup" ? "" : { vision: "📷 鏡頭", audio: "🎤 聲音", both: "📷+🎤" }[v.source] || "";
  const toast = $("toast");
  toast.classList.toggle("hidden", !S.ui.toast);
  if (S.ui.toast) toast.textContent = S.ui.toast;

  // heard strums
  $("heard-list").innerHTML = (S.audio.events || []).slice().reverse().map((e) =>
    `<div class="ev ${e.ok ? "ok" : "bad"}"><span>${e.ok ? "✓" : "✕"}</span><span>${e.msg}</span></div>`).join("") ||
    `<span class="muted small">${S.audio.mode === "off" ? "麥克風沒有開（只用鏡頭判斷）" : "還沒聽到刷弦"}</span>`;

  const focus = { finger: v.focus_finger, string: v.focus_string };
  if (mode === "setup") renderSetup();
  if (mode === "learn" && L.learn) renderLearn(L.learn, focus);
  if (mode === "drill" && L.drill) renderDrill(L.drill);
  if (mode === "song" && L.song) renderSong(L.song, focus);
  $("lane").classList.toggle("hidden", mode !== "song");
}

function renderSetup() {
  const handOk = !!S.overlay.hand, centred = handOk && S.overlay.hand_margin >= 0.06;
  $("chk-cam").textContent = !handOk ? "還沒看到手" : centred ? "✓ 手在畫面中間" : "手太靠近邊緣";
  $("chk-cam").className = "check " + (centred ? "ok" : "");
  $("chk-calib").textContent = S.calibrated ? "✓ 已校正" : "";
  $("chk-calib").className = "check " + (S.calibrated ? "ok" : "");
  $("btn-calib").textContent = S.calibrated ? "重新校正" : "開始校正";
  const A = S.align || {};
  const autoTxt = A.auto_age != null ? `｜背景自動對齊：最近一次 ${Math.round(A.auto_age)} 秒前` : "";
  $("align-msg").textContent = (A.msg || "") + autoTxt;
  $("ghost-msg").textContent = A.running ? "正在找琴枕和琴格線…" : (A.msg || "");
  $("btn-ghost").disabled = !!A.running;
  $("btn-ghost-save").disabled = !S.calibrated;
  $("btn-realign").disabled = !S.calibrated || A.running;
  const F = S.finger_calib || {};
  $("btn-fcal").disabled = !S.calibrated || F.active;
  $("btn-fcal").textContent = F.active ? `保持不動… ${Math.round((F.progress || 0) * 100)}%` : "開始（按住 Am）";
  const fok = F.result && F.result.ok && (F.offset_mm[0] !== 0 || F.offset_mm[1] !== 0);
  $("chk-fcal").textContent = fok ? "✓ 已校正" : "";
  $("chk-fcal").className = "check " + (fok ? "ok" : "");
  $("fcal-msg").textContent = F.active ? "" : (F.result ? F.result.msg : (!S.calibrated ? "先完成上一步" : ""));
  const t = S.audio.tuner;
  if (t && Math.abs(t[1]) > 100) {          // a chord, talking or noise: no single string to tune
    $("tuner-string").textContent = "–";
    $("tuner-needle").style.left = "calc(50% - 2px)";
    $("tuner-cents").textContent = "聽不清楚：一次只撥一條空弦";
  } else if (t) {
    const [string, cents] = t, c = Math.max(-50, Math.min(50, cents));
    $("tuner-string").textContent = `${string}`;
    $("tuner-needle").style.left = `calc(${50 + c}% - 2px)`;
    $("tuner-cents").textContent = Math.abs(cents) < 6 ? "✓ 準了" : cents > 0 ? `高了 ${Math.round(cents)} cents，旋鬆一點` : `低了 ${Math.round(-cents)} cents，旋緊一點`;
  }
}

function renderLearn(L, focus) {
  const c = S.chords[L.chord];
  const P = S.lesson.pluck;
  const key = `learn|${L.chord}|${focus.finger}|${focus.string}|${P ? JSON.stringify([P.res, P.i]) : ""}`;
  $("pluck-box").classList.toggle("hidden", !P);
  $("pluck-start").classList.toggle("hidden", !!P);
  if (P) {
    $("pluck-dead").classList.toggle("hidden", P.done); $("pluck-skip").classList.toggle("hidden", P.done);
    $("pluck-retry").classList.toggle("hidden", !P.done || P.order.every((x) => P.res[x] === "ok" && P.first[x] === "ok"));
    $("pluck-prog").textContent = P.done ? "檢查完了" : `第 ${P.i + 1} / ${P.order.length} 條`;
  }
  if (key !== lastPanelKey) {
    lastPanelKey = key;
    $("learn-name").textContent = c.label;
    $("learn-diagram").innerHTML = chordSVG(c, focus, P ? { res: P.res, nextString: P.next } : {});
    $("learn-tip").textContent = c.tip;
    $("learn-why").textContent = "為什麼學這個：" + L.why;
    $("lesson-list").innerHTML = L.lessons.map((ch, i) =>
      `<button class="${i === L.index ? "cur" : ""} ${S.lesson.progress.learned.includes(ch) ? "learned" : ""}" data-i="${i}">${S.chords[ch].label}</button>`).join("");
    $("lesson-list").querySelectorAll("button").forEach((b) => (b.onclick = () => post({ action: "learn_goto", index: +b.dataset.i })));
  }
  $("learn-reps").innerHTML = Array.from({ length: L.reps }, (_, i) => `<i class="${i < L.rep ? "done" : ""}"></i>`).join("");
  $("learn-fade").textContent = L.phase === "done" ? "這個和弦完成了，按「下一個」繼續。"
    : ["第 1 次：畫面會標出每根手指的位置。", "第 2 次：提示會晚 2 秒出現，先自己試試。", "第 3 次：不顯示目標，4 秒後才提示。"][Math.min(L.rep, 2)];
}

function renderDrill(D) {
  const sel = $("drill-pair");
  if (sel.options.length !== D.pairs.length) {
    sel.innerHTML = D.pairs.map((p, i) => `<option value="${i}">${p.split("-").map((k) => S.chords[k].label).join(" ⇄ ")}</option>`).join("");
    sel.onchange = () => post({ action: "mode", mode: "drill", index: +sel.value });
  }
  sel.value = D.index;
  const key = `drill|${D.pair.join()}|${D.which}`;
  if (key !== lastPanelKey) {
    lastPanelKey = key;
    [["drill-a", 0], ["drill-b", 1]].forEach(([id, i]) => {
      const c = S.chords[D.pair[i]];
      const isCur = D.running && D.which === i;
      $(id).innerHTML = `<div class="nm">${c.label}</div><div class="diagram small">${chordSVG(c, null, isCur ? { next: S.chords[D.pair[1 - i]], nextHot: true } : {})}</div>`;
      $(id).classList.toggle("cur", D.running && D.which === i);
    });
  }
  $("drill-count").textContent = D.count;
  $("drill-time").textContent = Math.ceil(D.remaining);
  $("drill-best").textContent = D.best;
  $("drill-start").textContent = D.running ? "進行中…" : "開始 60 秒";
}

function renderSong(G, focus) {
  $("song-title").textContent = `${G.title}　${G.artist}`;
  const cur = G.lane.find((e) => e.t <= 0.001 && e.t + e.dur > 0) || G.lane[0];
  const next = G.lane.find((e) => e.t > 0.001);
  const soon = !!next && next.shape !== (cur && cur.shape) && next.t < 2 * G.spb;   // last two beats before the change
  const key = `song|${cur && cur.shape}|${next && next.shape}|${focus.finger}|${focus.string}|${soon}`;
  if (key !== lastPanelKey) {
    lastPanelKey = key;
    const nx = next && next.shape !== (cur && cur.shape) ? S.chords[next.shape] : null;
    $("song-cur").innerHTML = cur ? `<b>${S.chords[cur.shape].label}</b>` + (nx ? `<span class="muted small">　虛線圈 → 下一個 ${nx.label}</span>` : "")
      + chordSVG(S.chords[cur.shape], focus, { next: nx, nextHot: soon }) : "";
    $("song-next").innerHTML = next ? `<b>${S.chords[next.shape].label}</b>` + chordSVG(S.chords[next.shape]) : "";
  }
  document.querySelectorAll("#tempo-seg button").forEach((b) => b.classList.toggle("on", Math.abs(+b.dataset.v - G.tempo) < 0.01));
  const sec = $("song-section");
  if (!sec.options.length) {
    sec.innerHTML = `<option value="all">全曲</option>` + Object.entries(G.sections).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
    sec.onchange = () => post({ action: "song_set", section: sec.value });
  }
  if (document.activeElement !== sec) sec.value = G.section;
  $("song-wait").checked = G.wait;
  $("song-easyg").checked = G.easy_g;
  $("song-play").textContent = G.running ? "❚❚ 暫停" : G.idx >= G.n ? "↻ 再一次" : "▶ 開始";
  $("song-pos").textContent = `${Math.min(G.idx + 1, G.n)} / ${G.n} 個和弦　${G.bpm} BPM`;
  $("song-score").textContent = `命中 ${G.score}%`;
  $("song-strum").textContent = `刷法：${G.strum}　（等待模式下，按對了歌曲才會繼續）`;
  const rep = G.report || {};
  const weak = Object.entries(rep).sort((a, b) => a[1] - b[1]);
  $("song-report").classList.toggle("hidden", !weak.length || G.running);
  $("song-report").innerHTML = weak.length ? "各和弦命中率：" + weak.map(([k, v]) => `${S.chords[k].label} ${v}%`).join("、") +
    (weak[0][1] < 70 ? `<br>建議：到「③ 換和弦」多練 ${S.chords[weak[0][0]].label}。` : "") : "";
  $("lane").classList.toggle("waiting", G.waiting);
}

// ---------------------------------------------------------------- overlay drawing
const cv = $("overlay"), ctx = cv.getContext("2d");
function imgRect() {
  const img = $("video"), wrap = $("video-wrap");
  const a = img.getBoundingClientRect(), b = wrap.getBoundingClientRect();
  return { x: a.left - b.left, y: a.top - b.top, w: a.width, h: a.height };
}
function draw() {
  requestAnimationFrame(draw);
  const wrap = $("video-wrap"), dpr = window.devicePixelRatio || 1;
  if (cv.width !== wrap.clientWidth * dpr || cv.height !== wrap.clientHeight * dpr) {
    cv.width = wrap.clientWidth * dpr; cv.height = wrap.clientHeight * dpr;
    cv.style.width = wrap.clientWidth + "px"; cv.style.height = wrap.clientHeight + "px";
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!S) return;
  const R = imgRect(), P = (p) => [R.x + p[0] * R.w, R.y + p[1] * R.h];
  const O = S.overlay, v = S.ui.verdict;
  if (calib) {
    calib.pts.forEach((p, i) => { const [x, y] = P(p); ctx.fillStyle = "#ffb547"; ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.font = "bold 13px sans-serif"; ctx.fillText(String(i + 1), x + 9, y - 7); });
    return;
  }
  if (S.ghost) {       // the outline to line the real guitar up with
    const G = S.ghost;
    ctx.save(); ctx.setLineDash([8, 6]); ctx.lineWidth = 2; ctx.strokeStyle = "rgba(255,255,255,.45)";
    const poly = (pts, close) => { ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p)))); if (close) ctx.closePath(); ctx.stroke(); };
    poly(G.neck[0]); poly(G.neck[1]); poly(G.head, false);
    ctx.setLineDash([]); ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,255,255,.25)";
    G.frets.forEach((ln, i) => { ctx.lineWidth = i === 0 ? 4 : 1; poly(ln); });
    ctx.fillStyle = "rgba(255,255,255,.12)"; ctx.beginPath();
    [...G.neck[0], ...G.neck[1].slice().reverse()].forEach((p, i) => (i ? ctx.lineTo(...P(p)) : ctx.moveTo(...P(p))));
    ctx.fill(); ctx.restore();
  }
  if (O.grid) {
    ctx.lineWidth = 1;
    O.grid.strings.forEach((ln, i) => {
      const string = 6 - i, hot = v.focus_string === string && v.state === "wrong";
      ctx.strokeStyle = hot ? "rgba(255,181,71,.95)" : "rgba(122,184,255,.35)"; ctx.lineWidth = hot ? 4 : 1;
      const [a, b] = [P(ln[0]), P(ln[1])]; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    });
    ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,255,255,.28)";
    O.grid.frets.forEach((ln) => { const [a, b] = [P(ln[0]), P(ln[1])]; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); });
  }
  const showT = S.ui.show_targets;
  // the chord diagram drawn onto the real guitar: x / o past the nut for muted / open strings
  const ch = S.chords && S.lesson.expected && S.chords[S.lesson.expected];
  if (showT && O.grid && ch) {
    O.grid.strings.forEach((ln, i) => {
      const fr = ch.frets[i];                      // frets[] runs string 6 -> 1, like grid.strings
      if (fr !== null && fr !== 0) return;
      const [a, b] = [P(ln[0]), P(ln[1])], L = Math.hypot(a[0] - b[0], a[1] - b[1]) || 1;
      const x = a[0] + (a[0] - b[0]) / L * 16, y = a[1] + (a[1] - b[1]) / L * 16;
      ctx.lineWidth = 2.5;
      if (fr === 0) { ctx.strokeStyle = "rgba(60,207,122,.95)"; ctx.beginPath(); ctx.arc(x, y, 5.5, 0, 7); ctx.stroke(); }
      else { ctx.strokeStyle = "rgba(255,93,93,.95)"; ctx.beginPath(); ctx.moveTo(x - 5, y - 5); ctx.lineTo(x + 5, y + 5); ctx.moveTo(x + 5, y - 5); ctx.lineTo(x - 5, y + 5); ctx.stroke(); }
    });
  }
  for (const f of O.fingers || []) {
    const [px, py] = P(f.p), [tx, ty] = P(f.target), n = FINGER_NUM[f.finger];
    if (showT && f.status !== "ok") {   // same look as the diagram: numbered dot, the finger to fix in red
      const hot = v.focus_finger === f.finger && v.state === "wrong";
      ctx.setLineDash([]);
      ctx.fillStyle = hot ? "rgba(255,93,93,.85)" : "rgba(122,170,255,.78)";
      ctx.beginPath(); ctx.arc(tx, ty, 12, 0, 7); ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = "#0d1117"; ctx.font = "bold 14px sans-serif"; ctx.textAlign = "center"; ctx.fillText(String(n), tx, ty + 5);
    }
    if (f.status === "ok") {
      ctx.fillStyle = "rgba(60,207,122,.95)"; ctx.beginPath(); ctx.arc(px, py, 12, 0, 7); ctx.fill();
      ctx.strokeStyle = "#0d1117"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(px - 5, py); ctx.lineTo(px - 1, py + 4); ctx.lineTo(px + 6, py - 4); ctx.stroke();
    } else if (f.status === "wrong" && (showT || v.focus_finger === f.finger)) {
      if (showT) { ctx.strokeStyle = "rgba(255,93,93,.9)"; ctx.lineWidth = 2; ctx.setLineDash([6, 5]);
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(tx, ty); ctx.stroke(); ctx.setLineDash([]); }
      ctx.strokeStyle = "#ff5d5d"; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(px - 8, py - 8); ctx.lineTo(px + 8, py + 8); ctx.moveTo(px + 8, py - 8); ctx.lineTo(px - 8, py + 8); ctx.stroke();
      ctx.fillStyle = "#ff5d5d"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "left"; ctx.fillText(f.name, px + 11, py - 9);
    } else {
      ctx.fillStyle = "rgba(170,170,170,.85)"; ctx.beginPath(); ctx.arc(px, py, 6, 0, 7); ctx.fill();
    }
  }
  if (S.lesson.mode === "song" && S.lesson.song) drawLane(S.lesson.song);
}

function drawLane(G) {
  const track = $("lane-track"), W = track.clientWidth, head = 0.22 * W;
  const dt = G.running && !G.waiting ? (performance.now() - recvAt) / 1000 : 0;
  const pps = (W * 0.74) / (16 * G.spb); // four bars visible after the playhead
  const html = G.lane.map((e) => {
    const x = head + (e.t - dt) * pps, w = Math.max(30, e.dur * pps - 4);
    if (x + w < 0 || x > W) return "";
    const isNow = e.t - dt <= 0 && e.t + e.dur - dt > 0;
    const cls = e.hit === true ? "hit" : e.hit === false ? "miss" : isNow ? "now" : "";
    const easy = e.shape.endsWith("_easy") ? `<sup class="easy">易</sup>` : "";
    return `<div class="chip ${cls}" style="left:${x}px;width:${w}px"><span class="sec">${G.sections[e.section] || ""}</span>${e.shape.replace("_easy", "")}${easy}</div>`;
  }).join("");
  if (track._html !== html) { track.innerHTML = html; track._html = html; }
  const beat = Math.floor(G.beat + dt / G.spb);
  document.querySelectorAll("#beats i").forEach((b, i) => b.classList.toggle("on", G.running && ((beat % 4) + 4) % 4 === i));
}

// ---------------------------------------------------------------- calibration
function startCalib() {
  calib = { pts: [] };
  post({ action: "freeze" });
  $("video-wrap").classList.add("calibrating");
  showCalibGuide();
}
function showCalibGuide() {
  const g = $("calib-guide");
  g.classList.toggle("hidden", !calib);
  if (!calib) return;
  const i = calib.pts.length;
  g.innerHTML = `<div class="small muted">校正 ${i + 1} / 4　（Esc 取消）</div><div><b>${CALIB_STEPS[i][0]}</b></div><div class="small">${CALIB_STEPS[i][1]}</div>`;
}
$("video-wrap").addEventListener("click", (ev) => {
  if (!calib) return;
  const R = imgRect(), b = $("video-wrap").getBoundingClientRect();
  const x = (ev.clientX - b.left - R.x) / R.w, y = (ev.clientY - b.top - R.y) / R.h;
  if (x < 0 || x > 1 || y < 0 || y > 1) return;
  calib.pts.push([x, y]);
  if (calib.pts.length === 4) {
    post({ action: "calibrate", corners: calib.pts });
    calib = null;
    $("video-wrap").classList.remove("calibrating");
  }
  showCalibGuide();
});
function cancelCalib() { if (calib) { calib = null; post({ action: "unfreeze" }); $("video-wrap").classList.remove("calibrating"); showCalibGuide(); } }

// ---------------------------------------------------------------- controls
document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
$("btn-calib").onclick = startCalib;
$("btn-realign").onclick = () => post({ action: "realign" });
$("btn-ghost").onclick = () => post({ action: "ghost_align" });
$("btn-ghost-save").onclick = () => post({ action: "ghost_save" });
$("btn-fcal").onclick = () => post({ action: "finger_calib", chord: "Am", seconds: 3 });
$("btn-fcal-reset").onclick = () => post({ action: "finger_calib_reset" });
$("btn-rec").onclick = () => post({ action: "record" });
$("learn-prev").onclick = () => post({ action: "learn_goto", index: S.lesson.learn.index - 1 });
$("learn-next").onclick = () => post({ action: "learn_goto", index: S.lesson.learn.index + 1 });
$("learn-teach").onclick = () => post({ action: "teach_chord" });
$("pluck-start").onclick = () => post({ action: "pluck_start" });
$("pluck-stop").onclick = () => post({ action: "pluck_stop" });
$("pluck-dead").onclick = () => post({ action: "pluck_dead" });
$("pluck-skip").onclick = () => post({ action: "pluck_skip" });
$("pluck-retry").onclick = () => post({ action: "pluck_retry" });
$("drill-start").onclick = () => post({ action: "drill_start" });
$("song-play").onclick = () => {
  const G = S.lesson.song;
  if (!G.running && (G.idx === 0 || G.idx >= G.n)) post({ action: "song_start" }); else post({ action: "song_pause" });
};
document.querySelectorAll("#tempo-seg button").forEach((b) => (b.onclick = () => post({ action: "song_set", tempo: +b.dataset.v })));
$("song-wait").onchange = (e) => post({ action: "song_set", wait: e.target.checked });
$("song-easyg").onchange = (e) => post({ action: "song_set", easy_g: e.target.checked });
document.addEventListener("keydown", (e) => {
  if (["SELECT", "TEXTAREA", "INPUT"].includes(e.target.tagName)) return;
  if (e.key === "Escape") cancelCalib();
  if (e.key === "m") post({ action: "mirror" });
  if (e.key === "c") startCalib();
  if (["1", "2", "3", "4"].includes(e.key)) setMode(["setup", "learn", "drill", "song"][+e.key - 1]);
  if (e.key === " " && S && S.lesson.mode === "song") { e.preventDefault(); $("song-play").click(); }
  if (S && S.recording && (e.key === "z" || e.key === "x")) post({ action: "mark", label: e.key === "z" ? "attempt_correct" : "attempt_mistake" });
});
poll();
draw();
