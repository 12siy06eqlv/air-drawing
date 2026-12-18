// =============================================================
//  shape.js  図形の自動補正（認識部分）
//
//  描き終わった1本の線（点の列）を受け取り、
//  直線・円・楕円・三角形・四角形のどれに近いかを判定する。
//  どれにも当てはまらなければ null を返す（そのまま残す）。
//
//  考え方
//   1. 点の間隔をそろえる（手の速さで点の密度がばらつくため）
//   2. 始点と終点が離れていれば「開いた線」→ 直線かどうか調べる
//   3. 始点と終点が近ければ「閉じた図形」→ 円・楕円・多角形それぞれに
//      当てはめたときの誤差を計算し、一番誤差が小さいものを選ぶ
// =============================================================

const RESAMPLE_N = 64;          // 点をそろえる個数
const LINE_MAX_DEV = 0.08;      // 直線判定：線の長さに対する最大のはみ出し量
const CLOSED_GAP = 0.3;         // 閉じた図形判定：始点と終点の距離 / 図形の大きさ
const FIT_THRESHOLD = 0.12;     // この誤差より大きければ補正しない
const SNAP_DEG = 8;             // 直線を水平・垂直・45°にそろえる角度の幅

// ---------- 基本の計算 ----------
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function pathLength(pts) {
  let L = 0;
  for (let i = 1; i < pts.length; i++) L += dist(pts[i - 1], pts[i]);
  return L;
}

function boundingBox(pts) {
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  return { minX, maxX, minY, maxY, w: maxX - minX, h: maxY - minY };
}

// 点から線分までの距離
function distToSegment(p, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return dist(p, a);
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

// 線に沿って等間隔に n 個の点を取り直す
function resample(pts, n) {
  const interval = pathLength(pts) / (n - 1);
  const out = [{ ...pts[0] }];
  let acc = 0;
  let prev = pts[0];
  for (let i = 1; i < pts.length; i++) {
    let cur = pts[i];
    let d = dist(prev, cur);
    while (acc + d >= interval && out.length < n) {
      const t = (interval - acc) / d;
      const q = { x: prev.x + t * (cur.x - prev.x), y: prev.y + t * (cur.y - prev.y) };
      out.push(q);
      prev = q;
      d = dist(prev, cur);
      acc = 0;
    }
    acc += d;
    prev = cur;
  }
  while (out.length < n) out.push({ ...pts[pts.length - 1] });
  return out;
}

// Ramer-Douglas-Peucker 法：大事な角の点だけを残して線を単純にする
function rdp(pts, eps) {
  if (pts.length < 3) return pts.slice();
  let maxD = 0, idx = 0;
  for (let i = 1; i < pts.length - 1; i++) {
    const d = distToSegment(pts[i], pts[0], pts[pts.length - 1]);
    if (d > maxD) { maxD = d; idx = i; }
  }
  if (maxD <= eps) return [pts[0], pts[pts.length - 1]];
  const left = rdp(pts.slice(0, idx + 1), eps);
  const right = rdp(pts.slice(idx), eps);
  return left.slice(0, -1).concat(right);
}

// 角度がほぼ180°の頂点（まっすぐな辺の途中の点）を取り除く
function removeFlatVertices(verts, minTurnDeg = 25) {
  let v = verts.slice();
  let changed = true;
  while (changed && v.length > 3) {
    changed = false;
    for (let i = 0; i < v.length; i++) {
      const a = v[(i - 1 + v.length) % v.length], b = v[i], c = v[(i + 1) % v.length];
      const a1 = Math.atan2(b.y - a.y, b.x - a.x);
      const a2 = Math.atan2(c.y - b.y, c.x - b.x);
      let turn = Math.abs(a2 - a1) * 180 / Math.PI;
      if (turn > 180) turn = 360 - turn;
      if (turn < minTurnDeg) {
        v.splice(i, 1);
        changed = true;
        break;
      }
    }
  }
  return v;
}

// 近すぎる頂点（丸まった角が2点に分かれたもの）を1つにまとめる
function mergeCloseVertices(verts, minDist) {
  let v = verts.slice();
  let changed = true;
  while (changed && v.length > 3) {
    changed = false;
    for (let i = 0; i < v.length; i++) {
      const j = (i + 1) % v.length;
      if (dist(v[i], v[j]) < minDist) {
        const m = { x: (v[i].x + v[j].x) / 2, y: (v[i].y + v[j].y) / 2 };
        v.splice(i, 1, m);
        v.splice(j > i ? j : 0, 1);
        changed = true;
        break;
      }
    }
  }
  return v;
}

// 多角形の辺までの平均距離
function polygonError(pts, verts) {
  let sum = 0;
  for (const p of pts) {
    let best = Infinity;
    for (let i = 0; i < verts.length; i++) {
      best = Math.min(best, distToSegment(p, verts[i], verts[(i + 1) % verts.length]));
    }
    sum += best;
  }
  return sum / pts.length;
}

// 角度を水平・垂直・45°に近ければそろえる
function snapAngle(rad) {
  const deg = rad * 180 / Math.PI;
  const snapped = Math.round(deg / 45) * 45;
  return Math.abs(deg - snapped) < SNAP_DEG ? snapped * Math.PI / 180 : rad;
}

// 辺が水平か垂直に近いか
function isAxisAligned(a, b, tolDeg = 15) {
  const deg = Math.abs(Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI) % 90;
  return deg < tolDeg || deg > 90 - tolDeg;
}

// =============================================================
//  メインの判定関数
// =============================================================
export function recognizeShape(rawPoints) {
  if (rawPoints.length < 8) return null;
  const L = pathLength(rawPoints);
  if (L < 40) return null;                                  // 短すぎる線は対象外

  const pts = resample(rawPoints, RESAMPLE_N);
  const box = boundingBox(pts);
  const size = Math.hypot(box.w, box.h);
  const start = pts[0], end = pts[pts.length - 1];
  const gap = dist(start, end);

  // ---------- 開いた線 → 直線か？ ----------
  if (gap > CLOSED_GAP * size) {
    let maxDev = 0;
    for (const p of pts) maxDev = Math.max(maxDev, distToSegment(p, start, end));
    if (maxDev < LINE_MAX_DEV * gap && gap / L > 0.85) {
      const ang = snapAngle(Math.atan2(end.y - start.y, end.x - start.x));
      return {
        type: "line",
        label: "直線",
        x1: start.x, y1: start.y,
        x2: start.x + gap * Math.cos(ang),
        y2: start.y + gap * Math.sin(ang),
      };
    }
    return null;
  }

  // ---------- 閉じた図形 ----------
  const closedPts = pts.slice(0, -1);
  const cx = closedPts.reduce((s, p) => s + p.x, 0) / closedPts.length;
  const cy = closedPts.reduce((s, p) => s + p.y, 0) / closedPts.length;
  const radii = closedPts.map((p) => Math.hypot(p.x - cx, p.y - cy));
  const r = radii.reduce((a, b) => a + b, 0) / radii.length;
  if (r < 10) return null;

  const candidates = [];

  // 円：中心からの距離がどれだけ一定か
  const aspect = box.w / box.h;
  const circleErr = radii.reduce((s, d) => s + Math.abs(d - r), 0) / radii.length / r;
  if (aspect > 0.8 && aspect < 1.25) {
    candidates.push({ err: circleErr, shape: { type: "circle", label: "円", cx, cy, r } });
  }

  // 楕円：外接する長方形に内接する楕円にどれだけ近いか
  const ex = box.minX + box.w / 2, ey = box.minY + box.h / 2;
  const rx = box.w / 2, ry = box.h / 2;
  if (rx > 5 && ry > 5) {
    const ellipseErr = closedPts.reduce((s, p) => {
      const k = Math.hypot((p.x - ex) / rx, (p.y - ey) / ry);
      return s + Math.abs(k - 1);
    }, 0) / closedPts.length;
    if (!(aspect > 0.8 && aspect < 1.25)) {
      candidates.push({ err: ellipseErr, shape: { type: "ellipse", label: "楕円", cx: ex, cy: ey, rx, ry } });
    }
  }

  // 長方形：外枠の長方形にどれだけ近いか（角が丸まっていても拾えるように、頂点の数に関係なく試す）
  {
    let { minX: x, minY: y, w, h } = box;
    const outline = [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }];
    const err = polygonError(closedPts, outline) / r;       // 誤差は外枠で測り、正方形へのそろえは後で行う
    let label = "長方形";
    if (w / h > 0.88 && w / h < 1.14) {
      const s = (w + h) / 2;
      x += (w - s) / 2; y += (h - s) / 2; w = s; h = s;
      label = "正方形";
    }
    candidates.push({ err, shape: { type: "rect", label, x, y, w, h } });
  }

  // 多角形：角を見つけて三角形・四角形に当てはめる
  let verts = rdp(pts, 0.05 * size).slice(0, -1);         // 最後の点は始点とほぼ同じなので除く
  verts = mergeCloseVertices(verts, 0.15 * size);
  verts = removeFlatVertices(verts);
  if (verts.length === 3 || verts.length === 4) {
    let shape, outline;
    if (verts.length === 3) {
      shape = { type: "polygon", label: "三角形", verts };
      outline = verts;
    } else {
      const aligned = verts.every((v, i) => isAxisAligned(v, verts[(i + 1) % 4]));
      if (aligned) {
        // 辺が水平・垂直なら、描いた線全体の外枠を長方形（正方形）にする
        let { minX: x, minY: y, w, h } = box;
        let label = "長方形";
        if (w / h > 0.88 && w / h < 1.14) {
          const s = (w + h) / 2;
          x += (w - s) / 2; y += (h - s) / 2; w = s; h = s;
          label = "正方形";
        }
        shape = { type: "rect", label, x, y, w, h };
        outline = [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }];
      } else {
        shape = { type: "polygon", label: "四角形", verts };
        outline = verts;
      }
    }
    // 実際に描き直す図形との誤差で比べる
    candidates.push({ err: polygonError(closedPts, outline) / r, shape });
  }

  if (candidates.length === 0) return null;
  candidates.sort((a, b) => a.err - b.err);
  const best = candidates[0];
  if (best.err > FIT_THRESHOLD) return null;               // どれにも似ていない
  return { ...best.shape, error: best.err };
}
