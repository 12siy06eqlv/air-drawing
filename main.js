// =============================================================
//  空中お絵描き  main.js（第1版：ルールでジェスチャーを判定）
//
//  処理の流れ（1フレームごと）
//   1. カメラ映像から MediaPipe で手の関節21点を取得
//   2. 指の伸び具合からジェスチャーを判定（描く／移動／選択／消す／グー）
//   3. 判定のブレを抑える（数フレーム連続で同じなら確定）
//   4. 指先の座標を平滑化フィルタに通す
//   5. 状態に応じて線を描く・消す・色を選ぶ
// =============================================================

// MediaPipe（手の検出ライブラリ）をインターネット上から読み込む
import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
// 図形の自動補正（自作）
import { recognizeShape } from "./shape.js";

// ---------- HTMLの部品を取得 ----------
const video = document.getElementById("video");
const drawCanvas = document.getElementById("drawCanvas");
const overlayCanvas = document.getElementById("overlayCanvas");
const drawCtx = drawCanvas.getContext("2d");
const overlayCtx = overlayCanvas.getContext("2d");
const stage = document.getElementById("stage");
const statusEl = document.getElementById("status");
const startBtn = document.getElementById("startBtn");
const clearBtn = document.getElementById("clearBtn");
const saveBtn = document.getElementById("saveBtn");
const showSkeletonEl = document.getElementById("showSkeleton");
const showVideoEl = document.getElementById("showVideo");
const filterSelect = document.getElementById("filterSelect");
const euroParamsEl = document.getElementById("euroParams");
const minCutoffEl = document.getElementById("minCutoff");
const betaEl = document.getElementById("beta");
const autoShapeEl = document.getElementById("autoShape");

// ---------- 設定 ----------
const COLORS = ["#ff4d4d", "#ffb020", "#ffee44", "#44dd66", "#3fa9ff", "#c070ff", "#ffffff"];
const SIZES = [4, 10, 20];      // ペンの太さ（px）
const STABLE_FRAMES = 3;        // 何フレーム連続で同じ判定なら状態を切り替えるか
const FIST_CLEAR_MS = 1000;     // グーを何ミリ秒続けたら全消去するか

// 手の関節番号（MediaPipeの決まり）
const WRIST = 0;
const THUMB_TIP = 4;
const INDEX_PIP = 6, INDEX_TIP = 8;
const MIDDLE_MCP = 9, MIDDLE_PIP = 10, MIDDLE_TIP = 12;
const RING_PIP = 14, RING_TIP = 16;
const PINKY_PIP = 18, PINKY_TIP = 20;

// 骨格を線で結ぶ組み合わせ
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],          // 親指
  [0, 5], [5, 6], [6, 7], [7, 8],          // 人差し指
  [5, 9], [9, 10], [10, 11], [11, 12],     // 中指
  [9, 13], [13, 14], [14, 15], [15, 16],   // 薬指
  [13, 17], [17, 18], [18, 19], [19, 20],  // 小指
  [0, 17],
];

// 状態ごとの表示名
const STATE_LABEL = {
  NONE: "待機",
  DRAW: "描く",
  MOVE: "移動",
  SELECT: "選択",
  ERASE: "消しゴム",
  FIST: "グー",
};

// ---------- 変数 ----------
let handLandmarker = null;
let W = 640, H = 480;           // キャンバスの大きさ（カメラ映像と同じにする）
let currentColor = COLORS[0];
let currentSize = SIZES[1];

let state = "NONE";             // 確定した状態
let candidate = "NONE";         // 切り替え候補
let candidateCount = 0;
let lastPoint = null;           // 直前に描いた点（線をつなぐため）
let fistStartTime = null;
let fistCleared = false;

// 図形の自動補正用
let currentStroke = [];         // 描いている最中の1本の線の点
let strokeSnapshot = null;      // 線を描き始める前のキャンバスの状態（補正時に元に戻すため）
let shapeMessage = null;        // 「円に補正」などの表示 { text, x, y, until }

let lastVideoTime = -1;
let fps = 0, frameCount = 0, fpsTimer = performance.now();
let inferenceMs = 0;

// =============================================================
//  平滑化フィルタ
// =============================================================

// 1€（ワンユーロ）フィルタ：止まっているときは強く平滑化してブレを消し、
// 速く動いているときは平滑化を弱めて遅れを減らす
class LowPass {
  constructor() { this.y = null; }
  filter(x, alpha) {
    this.y = this.y === null ? x : alpha * x + (1 - alpha) * this.y;
    return this.y;
  }
  reset() { this.y = null; }
}

class OneEuro1D {
  constructor() {
    this.x = new LowPass();
    this.dx = new LowPass();
    this.lastT = null;
  }
  alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }
  filter(value, t, minCutoff, beta, dCutoff = 1.0) {
    if (this.lastT === null) {
      this.lastT = t;
      this.dx.filter(0, 1);
      return this.x.filter(value, 1);
    }
    const dt = Math.max(t - this.lastT, 1e-3);
    this.lastT = t;
    const velocity = (value - this.x.y) / dt;                      // 速さ
    const smoothVel = this.dx.filter(velocity, this.alpha(dCutoff, dt));
    const cutoff = minCutoff + beta * Math.abs(smoothVel);          // 速いほど遮断周波数を上げる
    return this.x.filter(value, this.alpha(cutoff, dt));
  }
  reset() { this.x.reset(); this.dx.reset(); this.lastT = null; }
}

// 移動平均：直近N個の平均をとる
class MovingAverage1D {
  constructor(n = 5) { this.n = n; this.buf = []; }
  filter(value) {
    this.buf.push(value);
    if (this.buf.length > this.n) this.buf.shift();
    return this.buf.reduce((a, b) => a + b, 0) / this.buf.length;
  }
  reset() { this.buf = []; }
}

// x, y の2次元をまとめて扱うフィルタ（種類を切り替えられる）
class PointFilter {
  constructor() {
    this.euroX = new OneEuro1D(); this.euroY = new OneEuro1D();
    this.maX = new MovingAverage1D(); this.maY = new MovingAverage1D();
  }
  filter(p, tSec) {
    const mode = filterSelect.value;
    if (mode === "euro") {
      const mc = parseFloat(minCutoffEl.value);
      const b = parseFloat(betaEl.value);
      return { x: this.euroX.filter(p.x, tSec, mc, b), y: this.euroY.filter(p.y, tSec, mc, b) };
    }
    if (mode === "ma") {
      return { x: this.maX.filter(p.x), y: this.maY.filter(p.y) };
    }
    return { x: p.x, y: p.y };
  }
  reset() {
    this.euroX.reset(); this.euroY.reset();
    this.maX.reset(); this.maY.reset();
  }
}

const tipFilter = new PointFilter();   // 人差し指の先（ペン）用
const palmFilter = new PointFilter();  // 手のひら（消しゴム）用

// =============================================================
//  準備：MediaPipe とカメラ
// =============================================================

async function initHandLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  const options = (delegate) => ({
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate,
    },
    runningMode: "VIDEO",
    numHands: 1,
  });
  try {
    // GPUが使えれば速い
    handLandmarker = await HandLandmarker.createFromOptions(vision, options("GPU"));
  } catch (e) {
    console.warn("GPUが使えないのでCPUで動かします", e);
    handLandmarker = await HandLandmarker.createFromOptions(vision, options("CPU"));
  }
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => (video.onloadedmetadata = resolve));
  await video.play();

  // キャンバスの大きさをカメラ映像に合わせる
  W = video.videoWidth;
  H = video.videoHeight;
  for (const c of [drawCanvas, overlayCanvas]) {
    c.width = W;
    c.height = H;
  }
  stage.style.aspectRatio = `${W} / ${H}`;
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    statusEl.textContent = "手の検出モデルを読み込み中…";
    await initHandLandmarker();
    statusEl.textContent = "カメラを起動中…";
    await startCamera();
    statusEl.textContent = "準備完了！手をカメラに映してください";
    requestAnimationFrame(loop);
  } catch (e) {
    console.error(e);
    statusEl.textContent =
      "起動に失敗しました：" + e.message + "（カメラの許可、https で開いているかを確認してください）";
    startBtn.disabled = false;
  }
});

// =============================================================
//  メインループ（画面の更新ごとに呼ばれる）
// =============================================================

function loop() {
  // カメラの新しいフレームが来たときだけ処理する
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const result = handLandmarker.detectForVideo(video, now);
    inferenceMs = performance.now() - now;
    processFrame(result, now);
    updateFps(now);
  }
  requestAnimationFrame(loop);
}

function updateFps(now) {
  frameCount++;
  if (now - fpsTimer >= 1000) {
    fps = frameCount;
    frameCount = 0;
    fpsTimer = now;
  }
}

// =============================================================
//  1フレーム分の処理
// =============================================================

function processFrame(result, now) {
  overlayCtx.clearRect(0, 0, W, H);
  drawPalette(null);

  // 手が映っていないとき：すべてリセット
  if (!result.landmarks || result.landmarks.length === 0) {
    endStroke(now);
    state = "NONE";
    candidate = "NONE";
    candidateCount = 0;
    lastPoint = null;
    fistStartTime = null;
    tipFilter.reset();
    palmFilter.reset();
    drawShapeMessage(now);
    showStatus("手が見つかりません");
    return;
  }

  // MediaPipe の座標（0〜1）を、左右反転したピクセル座標に変換
  const lm = result.landmarks[0].map((p) => ({ x: (1 - p.x) * W, y: p.y * H }));

  // ① ジェスチャーを判定し、② 判定のブレを抑えて状態を確定
  const raw = classifyGesture(lm);
  updateState(raw, now);

  // ③ 指先と手のひらの座標を平滑化（状態に関係なく毎フレーム更新して、切り替え時の飛びを防ぐ）
  const tSec = now / 1000;
  const tip = tipFilter.filter(lm[INDEX_TIP], tSec);
  const palm = palmFilter.filter(lm[MIDDLE_MCP], tSec);
  const handSize = dist(lm[WRIST], lm[MIDDLE_MCP]);

  // ④ 状態ごとの動作
  switch (state) {
    case "DRAW":
      drawLine(tip);
      drawCursor(tip, currentColor, currentSize / 2 + 3);
      break;

    case "MOVE":
      lastPoint = null;
      drawCursor(tip, currentColor, currentSize / 2 + 3, true);
      break;

    case "SELECT": {
      lastPoint = null;
      // 親指と人差し指の間の点で選ぶ
      const pinchPt = mid(lm[THUMB_TIP], lm[INDEX_TIP]);
      const item = paletteItemAt(pinchPt);
      if (item) {
        if (item.type === "color") currentColor = item.value;
        else currentSize = item.value;
      }
      drawPalette(pinchPt);
      drawCursor(pinchPt, "#fff", 8, true);
      break;
    }

    case "ERASE": {
      lastPoint = null;
      const r = handSize * 0.7;
      erase(palm, r);
      drawEraserCursor(palm, r);
      break;
    }

    case "FIST":
      lastPoint = null;
      drawFistProgress(palm, now);
      break;

    default:
      lastPoint = null;
  }

  if (showSkeletonEl.checked) drawSkeleton(lm);
  drawShapeMessage(now);
  showStatus(`状態：${STATE_LABEL[state]}`);
}

// =============================================================
//  ジェスチャー判定（ルールベース）
//  ※第2段階で、ここを自作のMLPに置き換える予定
// =============================================================

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}
function mid(a, b) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

// 指が伸びているか：指先が第2関節より手首から遠ければ「伸びている」
function isExtended(lm, tip, pip) {
  return dist(lm[tip], lm[WRIST]) > dist(lm[pip], lm[WRIST]) * 1.05;
}

function classifyGesture(lm) {
  const handSize = dist(lm[WRIST], lm[MIDDLE_MCP]);
  const index = isExtended(lm, INDEX_TIP, INDEX_PIP);
  const middle = isExtended(lm, MIDDLE_TIP, MIDDLE_PIP);
  const ring = isExtended(lm, RING_TIP, RING_PIP);
  const pinky = isExtended(lm, PINKY_TIP, PINKY_PIP);
  const pinch = dist(lm[THUMB_TIP], lm[INDEX_TIP]) < handSize * 0.35;

  if (pinch && !ring && !pinky) return "SELECT";
  if (index && !middle && !ring && !pinky) return "DRAW";
  if (index && middle && !ring && !pinky) return "MOVE";
  if (index && middle && ring && pinky) return "ERASE";
  if (!index && !middle && !ring && !pinky) return "FIST";
  return "NONE";
}

// 同じ判定が STABLE_FRAMES 回続いたら状態を切り替える（チャタリング対策）
function updateState(raw, now) {
  if (raw === candidate) {
    candidateCount++;
  } else {
    candidate = raw;
    candidateCount = 1;
  }
  if (candidateCount >= STABLE_FRAMES && state !== candidate) {
    if (state === "DRAW") endStroke(now);   // 描くのをやめた＝1本の線が終わった
    state = candidate;
    lastPoint = null;
    if (state === "FIST") {
      fistStartTime = now;
      fistCleared = false;
    }
  }
}

// =============================================================
//  描く・消す
// =============================================================

function drawLine(p) {
  // パレットの上には描かない
  if (p.y < paletteHeight()) {
    endStroke(performance.now());
    lastPoint = null;
    return;
  }
  // 線の描き始め：補正で元に戻せるように、今のキャンバスを保存しておく
  if (currentStroke.length === 0) {
    strokeSnapshot = drawCtx.getImageData(0, 0, W, H);
  }
  currentStroke.push({ x: p.x, y: p.y });
  if (lastPoint) {
    drawCtx.globalCompositeOperation = "source-over";
    drawCtx.strokeStyle = currentColor;
    drawCtx.lineWidth = currentSize;
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";
    drawCtx.beginPath();
    drawCtx.moveTo(lastPoint.x, lastPoint.y);
    drawCtx.lineTo(p.x, p.y);
    drawCtx.stroke();
  }
  lastPoint = { x: p.x, y: p.y };
}

function erase(p, r) {
  drawCtx.globalCompositeOperation = "destination-out"; // 描いた部分を透明にする
  drawCtx.beginPath();
  drawCtx.arc(p.x, p.y, r, 0, Math.PI * 2);
  drawCtx.fill();
  drawCtx.globalCompositeOperation = "source-over";
}

function clearAll() {
  drawCtx.clearRect(0, 0, W, H);
  currentStroke = [];
  strokeSnapshot = null;
}

// =============================================================
//  図形の自動補正
//  1本の線を描き終わったら形を判定し、図形に近ければ描き直す
// =============================================================

function endStroke(now) {
  const stroke = currentStroke;
  const snapshot = strokeSnapshot;
  currentStroke = [];
  strokeSnapshot = null;
  if (!autoShapeEl.checked || stroke.length === 0 || !snapshot) return;

  const shape = recognizeShape(stroke);
  if (!shape) return;                       // どの図形にも似ていなければそのまま

  drawCtx.putImageData(snapshot, 0, 0);     // 手描きの線を消して描き始める前に戻す
  drawShape(shape);                         // きれいな図形を描く

  const last = stroke[stroke.length - 1];
  shapeMessage = { text: `${shape.label}に補正`, x: last.x, y: last.y, until: now + 1200 };
}

function drawShape(shape) {
  const ctx = drawCtx;
  ctx.globalCompositeOperation = "source-over";
  ctx.strokeStyle = currentColor;
  ctx.lineWidth = currentSize;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  switch (shape.type) {
    case "line":
      ctx.moveTo(shape.x1, shape.y1);
      ctx.lineTo(shape.x2, shape.y2);
      break;
    case "circle":
      ctx.arc(shape.cx, shape.cy, shape.r, 0, Math.PI * 2);
      break;
    case "ellipse":
      ctx.ellipse(shape.cx, shape.cy, shape.rx, shape.ry, 0, 0, Math.PI * 2);
      break;
    case "rect":
      ctx.rect(shape.x, shape.y, shape.w, shape.h);
      break;
    case "polygon":
      ctx.moveTo(shape.verts[0].x, shape.verts[0].y);
      for (const v of shape.verts.slice(1)) ctx.lineTo(v.x, v.y);
      ctx.closePath();
      break;
  }
  ctx.stroke();
}

function drawShapeMessage(now) {
  if (!shapeMessage || now > shapeMessage.until) return;
  const ctx = overlayCtx;
  const alpha = Math.min(1, (shapeMessage.until - now) / 400);   // 最後はふわっと消える
  ctx.font = "bold 22px sans-serif";
  ctx.textAlign = "center";
  ctx.lineWidth = 4;
  ctx.strokeStyle = `rgba(0,0,0,${0.6 * alpha})`;
  ctx.fillStyle = `rgba(255,255,255,${alpha})`;
  const y = Math.max(shapeMessage.y - 20, paletteHeight() + 24);
  ctx.strokeText(shapeMessage.text, shapeMessage.x, y);
  ctx.fillText(shapeMessage.text, shapeMessage.x, y);
}

// =============================================================
//  パレット（画面上部の色・太さ選択）
// =============================================================

function paletteHeight() {
  return H * 0.12;
}

function paletteItems() {
  const items = [
    ...COLORS.map((c) => ({ type: "color", value: c })),
    ...SIZES.map((s) => ({ type: "size", value: s })),
  ];
  const cellW = W / items.length;
  return items.map((it, i) => ({ ...it, x: i * cellW, y: 0, w: cellW, h: paletteHeight() }));
}

function paletteItemAt(p) {
  return paletteItems().find((it) => p.x >= it.x && p.x < it.x + it.w && p.y >= it.y && p.y < it.y + it.h);
}

function drawPalette(hoverPt) {
  const ctx = overlayCtx;
  ctx.fillStyle = "rgba(0,0,0,0.45)";
  ctx.fillRect(0, 0, W, paletteHeight());
  for (const it of paletteItems()) {
    const cx = it.x + it.w / 2;
    const cy = it.h / 2;
    const selected =
      (it.type === "color" && it.value === currentColor) || (it.type === "size" && it.value === currentSize);
    const hovered =
      hoverPt !== null && hoverPt.x >= it.x && hoverPt.x < it.x + it.w && hoverPt.y < it.h;

    if (it.type === "color") {
      ctx.fillStyle = it.value;
      ctx.beginPath();
      ctx.arc(cx, cy, it.h * 0.3, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = "#ddd";
      ctx.beginPath();
      ctx.arc(cx, cy, it.value / 2 + 1, 0, Math.PI * 2);
      ctx.fill();
    }
    if (selected || hovered) {
      ctx.strokeStyle = selected ? "#fff" : "#9fd3ff";
      ctx.lineWidth = 3;
      ctx.strokeRect(it.x + 3, 3, it.w - 6, it.h - 6);
    }
  }
}

// =============================================================
//  表示（カーソル・骨格・状態）
// =============================================================

function drawCursor(p, color, r, hollow = false) {
  const ctx = overlayCtx;
  ctx.beginPath();
  ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
  if (hollow) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
  } else {
    ctx.fillStyle = color;
    ctx.fill();
  }
}

function drawEraserCursor(p, r) {
  const ctx = overlayCtx;
  ctx.beginPath();
  ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
  ctx.strokeStyle = "#fff";
  ctx.setLineDash([6, 4]);
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.setLineDash([]);
}

// グーを続けている間、円が少しずつ埋まっていく。1秒で全消去
function drawFistProgress(p, now) {
  if (fistStartTime === null) return;
  const progress = Math.min((now - fistStartTime) / FIST_CLEAR_MS, 1);
  const ctx = overlayCtx;
  ctx.beginPath();
  ctx.arc(p.x, p.y, 30, -Math.PI / 2, -Math.PI / 2 + progress * Math.PI * 2);
  ctx.strokeStyle = "#ff6666";
  ctx.lineWidth = 6;
  ctx.stroke();
  if (progress >= 1 && !fistCleared) {
    clearAll();
    fistCleared = true;
  }
}

function drawSkeleton(lm) {
  const ctx = overlayCtx;
  ctx.strokeStyle = "rgba(0,255,180,0.8)";
  ctx.lineWidth = 2;
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(lm[a].x, lm[a].y);
    ctx.lineTo(lm[b].x, lm[b].y);
    ctx.stroke();
  }
  ctx.fillStyle = "#ff3366";
  for (const p of lm) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function showStatus(text) {
  statusEl.textContent = `${text}　|　${fps} fps　|　推論 ${inferenceMs.toFixed(1)} ms`;
}

// =============================================================
//  ボタン・設定の操作
// =============================================================

clearBtn.addEventListener("click", clearAll);

saveBtn.addEventListener("click", () => {
  // カメラ映像（表示中なら）と描いた線を1枚の画像にまとめて保存
  const out = document.createElement("canvas");
  out.width = W;
  out.height = H;
  const ctx = out.getContext("2d");
  if (showVideoEl.checked && video.videoWidth) {
    ctx.save();
    ctx.translate(W, 0);
    ctx.scale(-1, 1); // 画面と同じく左右反転
    ctx.drawImage(video, 0, 0, W, H);
    ctx.restore();
  } else {
    ctx.fillStyle = "#1e1e24";
    ctx.fillRect(0, 0, W, H);
  }
  ctx.drawImage(drawCanvas, 0, 0);
  const a = document.createElement("a");
  a.href = out.toDataURL("image/png");
  a.download = "air-drawing.png";
  a.click();
});

showVideoEl.addEventListener("change", () => {
  video.style.visibility = showVideoEl.checked ? "visible" : "hidden";
});

filterSelect.addEventListener("change", () => {
  tipFilter.reset();
  palmFilter.reset();
  euroParamsEl.style.display = filterSelect.value === "euro" ? "inline" : "none";
});

for (const [input, label] of [[minCutoffEl, "minCutoffVal"], [betaEl, "betaVal"]]) {
  input.addEventListener("input", () => {
    document.getElementById(label).textContent = input.value;
  });
}
