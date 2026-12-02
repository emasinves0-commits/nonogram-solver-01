// Nonogram solver for make.fun nonogram-solver-01.
//
// Strategy: exact line solving (DP) with dirty-line propagation, belief
// propagation over line marginals to guide batch decimation, probing
// (both-values trials) when decimation stalls, and a complete endgame
// (probing passes + placement branching on the most constrained line).
// All search limits are work budgets (line-solver calls), never the clock,
// so two executions produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------- puzzle parsing ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    W, H,
    rows: lines.slice(1, 1 + H).map(clue),
    cols: lines.slice(1 + H, 1 + H + W).map(clue),
  };
}

// ---------- line DP solvers ----------
// cells: Int8Array, 0 unknown, 1 filled, 2 empty. Only first L entries used.
function makeScratch(L, K) {
  return {
    wf: new Float64Array(L), we: new Float64Array(L),
    zE: new Int32Array(L + 1), zF: new Int32Array(L + 1),
    pE: new Float64Array(L + 1), pF: new Float64Array(L + 1), iF: new Float64Array(L + 1),
    fwd: new Float64Array((K + 1) * (L + 2)), bwd: new Float64Array((K + 1) * (L + 3)),
    diff: new Float64Array(L + 1),
    eB: new Int32Array(L + 1), fB: new Int32Array(L + 1),
    fwdB: new Uint8Array((K + 1) * (L + 2)), bwdB: new Uint8Array((K + 1) * (L + 3)),
    canE: new Uint8Array(L), mark: new Int32Array(L + 1),
    cntF: new Float64Array((K + 1) * (L + 2)),
  };
}

// Exact line solve: out[c] = 1 filled in every placement, 2 empty in every
// placement, 0 otherwise. Returns false when no placement fits.
function lineExact(S, cells, L, clue, out) {
  const k = clue.length;
  const { eB, fB, fwdB, bwdB, canE, mark } = S;
  eB[0] = 0; fB[0] = 0;
  for (let i = 0; i < L; i++) {
    eB[i + 1] = eB[i] + (cells[i] === 2 ? 1 : 0);
    fB[i + 1] = fB[i] + (cells[i] === 1 ? 1 : 0);
  }
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwdB[i] = fB[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, pb = (j - 1) * W1;
    fwdB[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwdB[base + i - 1] === 1 && cells[i - 1] !== 1;
      const s = i - len;
      if (!ok && s >= 0 && eB[i] - eB[s] === 0) {
        if (j === 1) ok = fwdB[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== 1 && fwdB[pb + s - 1] === 1;
      }
      fwdB[base + i] = ok ? 1 : 0;
    }
  }
  if (fwdB[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwdB[k * W2 + i] = fB[L] - fB[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, nb = (j + 1) * W2;
    bwdB[base + L] = 0; bwdB[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== 1 && bwdB[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && eB[e] - eB[i] === 0) {
        if (j === k - 1) ok = bwdB[k * W2 + e] === 1;
        else ok = e < L && cells[e] !== 1 && bwdB[nb + e + 1] === 1;
      }
      bwdB[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (cells[c] === 1) continue;
    for (let j = 0; j <= k; j++) {
      if (fwdB[j * W1 + c] === 1 && bwdB[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  for (let i = 0; i <= L; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W1, nb = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (eB[s + len] - eB[s] > 0) continue;
      const left = j === 0 ? fwdB[s] === 1 : (s >= 1 && cells[s - 1] !== 1 && fwdB[base + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwdB[k * W2 + e] === 1 : (e < L && cells[e] !== 1 && bwdB[nb + e + 1] === 1);
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? 1 : 2;
  }
  return true;
}

// Weighted line marginals: out[c] = probability cell c is filled under the
// per-cell weights wF (filled) / wE (empty). Returns false if infeasible.
function lineMarginal(S, cells, L, clue, wF, wE, out) {
  const k = clue.length;
  const { wf, we, zE, zF, pE, pF, iF, fwd, bwd, diff } = S;
  for (let i = 0; i < L; i++) {
    wf[i] = cells[i] === 2 ? 0 : wF[i];
    we[i] = cells[i] === 1 ? 0 : wE[i];
  }
  pE[0] = 1; pF[0] = 1; zE[0] = 0; zF[0] = 0;
  for (let i = 0; i < L; i++) {
    zE[i + 1] = zE[i] + (we[i] === 0 ? 1 : 0);
    zF[i + 1] = zF[i] + (wf[i] === 0 ? 1 : 0);
    pE[i + 1] = pE[i] * (we[i] || 1);
    pF[i + 1] = pF[i] * (wf[i] || 1);
  }
  for (let i = 0; i <= L; i++) iF[i] = 1 / pF[i];
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = zE[i] === 0 ? pE[i] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, pb = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * we[i - 1];
      const s = i - len;
      if (s >= 0 && zF[i] - zF[s] === 0) {
        const seg = pF[i] * iF[s];
        if (j === 1) v += fwd[s] * seg;
        else if (s >= 1 && cells[s - 1] !== 1) v += fwd[pb + s - 1] * we[s - 1] * seg;
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (!(total > 0)) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = zE[L] - zE[i] === 0 ? pE[L] / pE[i] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * W2, nb = (j + 1) * W2;
    bwd[base + L] = 0; bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = we[i] * bwd[base + i + 1];
      const e = i + len;
      if (e <= L && zF[e] - zF[i] === 0) {
        const seg = pF[e] * iF[i];
        if (j === k - 1) v += seg * bwd[k * W2 + e];
        else if (e < L && cells[e] !== 1) v += seg * we[e] * bwd[nb + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  for (let i = 0; i <= L; i++) diff[i] = 0;
  const invT = 1 / total;
  for (let j = 0; j < k; j++) {
    const len = clue[j], base = j * W1, nb = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (zF[s + len] - zF[s] > 0) continue;
      let left;
      if (j === 0) left = fwd[s];
      else {
        if (s < 1 || cells[s - 1] === 1) continue;
        left = fwd[base + s - 1] * we[s - 1];
      }
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else {
        if (e >= L || cells[e] === 1) continue;
        right = we[e] * bwd[nb + e + 1];
      }
      if (right === 0) continue;
      const w = left * (pF[e] * iF[s]) * right * invT;
      if (w > 0) { diff[s] += w; diff[e] -= w; }
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    out[c] = cells[c] === 1 ? 1 : cells[c] === 2 ? 0 : run < 0 ? 0 : run > 1 ? 1 : run;
  }
  return true;
}

// Number of placements of a line, capped at cap.
function countPlacements(S, cells, L, clue, cap) {
  const k = clue.length, W1 = L + 1;
  const { eB, fB, cntF } = S;
  eB[0] = 0; fB[0] = 0;
  for (let i = 0; i < L; i++) {
    eB[i + 1] = eB[i] + (cells[i] === 2 ? 1 : 0);
    fB[i + 1] = fB[i] + (cells[i] === 1 ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) cntF[i] = fB[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * W1, pb = (j - 1) * W1;
    cntF[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = cells[i - 1] !== 1 ? cntF[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && eB[i] - eB[s] === 0) {
        if (j === 1) v += cntF[s];
        else if (s >= 1 && cells[s - 1] !== 1) v += cntF[pb + s - 1];
      }
      cntF[base + i] = v > cap ? cap : v;
    }
  }
  return cntF[k * W1 + L];
}

// ---------- solver ----------
function solvePuzzle(p, budget, attemptOffset) {
  const { W, H } = p;
  const maxK = Math.max(...p.rows.map((c) => c.length), ...p.cols.map((c) => c.length), 1);
  const S = makeScratch(Math.max(W, H), maxK);
  const line = new Int8Array(Math.max(W, H));
  const eo = new Int8Array(Math.max(W, H));
  const mo = new Float64Array(Math.max(W, H));
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const g = new Int8Array(W * H);
  const trail = [];
  let work = 0, limit = budget;
  const BUDGET = Symbol('budget');
  function undo(m) { while (trail.length > m) g[trail.pop()] = 0; }
  function setCell(i, v) { g[i] = v; trail.push(i); }

  // per-line exact-solve cache (last input -> output)
  const rIn = Array.from({ length: H }, () => new Int8Array(W).fill(9));
  const cIn = Array.from({ length: W }, () => new Int8Array(H).fill(9));
  const rOut = Array.from({ length: H }, () => new Int8Array(W));
  const cOut = Array.from({ length: W }, () => new Int8Array(H));
  const rOk = new Uint8Array(H), cOk = new Uint8Array(W);
  function lineExactC(isRow, idx, L, clue) {
    const cache = isRow ? rIn[idx] : cIn[idx];
    let same = true;
    for (let t = 0; t < L; t++) if (cache[t] !== line[t]) { same = false; break; }
    if (same) {
      eo.set((isRow ? rOut[idx] : cOut[idx]).subarray(0, L));
      return (isRow ? rOk[idx] : cOk[idx]) === 1;
    }
    const ok = lineExact(S, line, L, clue, eo);
    cache.set(line.subarray(0, L));
    (isRow ? rOut[idx] : cOut[idx]).set(eo.subarray(0, L));
    if (isRow) rOk[idx] = ok ? 1 : 0; else cOk[idx] = ok ? 1 : 0;
    return ok;
  }

  const rdB = new Uint8Array(H), cdB = new Uint8Array(W);
  function propagate(cells) {
    const rd = rdB, cd = cdB;
    rd.fill(0); cd.fill(0);
    if (cells) {
      for (const c of cells) { rd[(c / W) | 0] = 1; cd[c % W] = 1; }
    } else { rd.fill(1); cd.fill(1); }
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        for (let x = 0; x < W; x++) line[x] = g[y * W + x];
        if (++work > limit) throw BUDGET;
        if (!lineExactC(true, y, W, p.rows[y])) return 'contra';
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (g[i] === 0 && eo[x] !== 0) { setCell(i, eo[x]); cd[x] = 1; more = true; }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        for (let y = 0; y < H; y++) line[y] = g[y * W + x];
        if (++work > limit) throw BUDGET;
        if (!lineExactC(false, x, H, p.cols[x])) return 'contra';
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (g[i] === 0 && eo[y] !== 0) { setCell(i, eo[y]); rd[y] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === 0) return 'stuck';
    return 'solved';
  }

  // belief propagation over line marginals (warm-started, early stop)
  const CL = 1e-4;
  const mR = new Float64Array(W * H).fill(0.5);
  const mC = new Float64Array(W * H).fill(0.5);
  const rowDirty = new Uint8Array(H), colDirty = new Uint8Array(W);
  let bpMark = -1;
  function bp(iters, damp) {
    if (bpMark < 0 || trail.length < bpMark) { rowDirty.fill(1); colDirty.fill(1); }
    else {
      for (let t = bpMark; t < trail.length; t++) {
        const c = trail[t];
        rowDirty[(c / W) | 0] = 1; colDirty[c % W] = 1;
      }
    }
    for (let it = 0; it < iters; it++) {
      let any = false, maxDelta = 0;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = false;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          line[x] = g[i];
          if (line[x] === 0) unk = true;
          wF[x] = mC[i]; wE[x] = 1 - mC[i];
        }
        if (!unk) continue;
        any = true;
        if (++work > limit) throw BUDGET;
        if (!lineMarginal(S, line, W, p.rows[y], wF, wE, mo)) return false;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (g[i] !== 0) continue;
          const m = Math.min(1 - CL, Math.max(CL, mo[x]));
          const pr = Math.min(1 - CL, Math.max(CL, mC[i]));
          const odds = (m / (1 - m)) / (pr / (1 - pr));
          let nm = odds / (1 + odds);
          nm = mR[i] * damp + nm * (1 - damp);
          nm = Math.min(1 - CL, Math.max(CL, nm));
          const d = Math.abs(nm - mR[i]);
          if (d > maxDelta) maxDelta = d;
          if (d > 0.002) colDirty[x] = 1;
          mR[i] = nm;
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = false;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          line[y] = g[i];
          if (line[y] === 0) unk = true;
          wF[y] = mR[i]; wE[y] = 1 - mR[i];
        }
        if (!unk) continue;
        any = true;
        if (++work > limit) throw BUDGET;
        if (!lineMarginal(S, line, H, p.cols[x], wF, wE, mo)) return false;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (g[i] !== 0) continue;
          const m = Math.min(1 - CL, Math.max(CL, mo[y]));
          const pr = Math.min(1 - CL, Math.max(CL, mR[i]));
          const odds = (m / (1 - m)) / (pr / (1 - pr));
          let nm = odds / (1 + odds);
          nm = mC[i] * damp + nm * (1 - damp);
          nm = Math.min(1 - CL, Math.max(CL, nm));
          const d = Math.abs(nm - mC[i]);
          if (d > maxDelta) maxDelta = d;
          if (d > 0.002) rowDirty[y] = 1;
          mC[i] = nm;
        }
      }
      if (!any || maxDelta < 0.0015) break;
    }
    bpMark = trail.length;
    return true;
  }
  const bel = (i) => {
    const o = (mR[i] / (1 - mR[i])) * (mC[i] / (1 - mC[i]));
    return o / (1 + o);
  };

  // placement-count cache
  const rCntIn = Array.from({ length: H }, () => new Int8Array(W).fill(9));
  const cCntIn = Array.from({ length: W }, () => new Int8Array(H).fill(9));
  const rCnt = new Float64Array(H), cCnt = new Float64Array(W);
  function lineCount(isRow, idx) {
    const L = isRow ? W : H;
    for (let t = 0; t < L; t++) line[t] = isRow ? g[idx * W + t] : g[t * W + idx];
    const cache = isRow ? rCntIn[idx] : cCntIn[idx];
    let same = true;
    for (let t = 0; t < L; t++) if (cache[t] !== line[t]) { same = false; break; }
    if (same) return isRow ? rCnt[idx] : cCnt[idx];
    if (++work > limit) throw BUDGET;
    const c = countPlacements(S, line, L, isRow ? p.rows[idx] : p.cols[idx], 301);
    cache.set(line.subarray(0, L));
    if (isRow) rCnt[idx] = c; else cCnt[idx] = c;
    return c;
  }

  // probing: try both values of a cell; apply forced/agreement cells
  const chA = new Int32Array(W * H), chB = new Int32Array(W * H);
  const valA = new Int8Array(W * H), valB = new Int8Array(W * H);
  const stampB = new Int32Array(W * H), valBArr = new Int8Array(W * H);
  let curStamp = 0;
  const act = new Float64Array(W * H);
  function probeCell(cell) {
    const mA = trail.length;
    setCell(cell, 1);
    const ra = propagate([cell]);
    if (ra === 'solved') return 'solved';
    const nA = trail.length - mA;
    for (let q = 0; q < nA; q++) { chA[q] = trail[mA + q]; valA[q] = g[chA[q]]; }
    undo(mA);
    const mB = trail.length;
    setCell(cell, 2);
    const rb = propagate([cell]);
    if (rb === 'solved') return 'solved';
    const nB = trail.length - mB;
    for (let q = 0; q < nB; q++) { chB[q] = trail[mB + q]; valB[q] = g[chB[q]]; }
    undo(mB);
    if (ra === 'contra' && rb === 'contra') return 'contra';
    if (ra === 'contra') {
      for (let q = 0; q < nB; q++) setCell(chB[q], valB[q]);
      act[cell] += 1;
      return 'ok';
    }
    if (rb === 'contra') {
      for (let q = 0; q < nA; q++) setCell(chA[q], valA[q]);
      act[cell] += 1;
      return 'ok';
    }
    curStamp++;
    for (let q = 0; q < nB; q++) { stampB[chB[q]] = curStamp; valBArr[chB[q]] = valB[q]; }
    const acells = [];
    for (let q = 0; q < nA; q++) {
      const i = chA[q];
      if (stampB[i] === curStamp && valBArr[i] === valA[q] && g[i] === 0) {
        setCell(i, valA[q]);
        acells.push(i);
      }
    }
    if (acells.length) {
      const rr = propagate(acells);
      if (rr === 'solved') return 'solved';
      if (rr === 'contra') return 'contra';
    }
    return 'ok';
  }

  function probingCapped(workCap) {
    const w0 = work;
    const rowCnt = new Float64Array(H).fill(999), colCnt = new Float64Array(W).fill(999);
    for (let y = 0; y < H; y++) {
      let has = false;
      for (let x = 0; x < W; x++) if (g[y * W + x] === 0) { has = true; break; }
      if (has) rowCnt[y] = lineCount(true, y);
    }
    for (let x = 0; x < W; x++) {
      let has = false;
      for (let y = 0; y < H; y++) if (g[y * W + x] === 0) { has = true; break; }
      if (has) colCnt[x] = lineCount(false, x);
    }
    for (let pass = 0; pass < 10; pass++) {
      const cells = [];
      for (let i = 0; i < g.length; i++) if (g[i] === 0) cells.push(i);
      cells.sort((a, b) =>
        Math.min(rowCnt[(a / W) | 0], colCnt[a % W]) - Math.min(rowCnt[(b / W) | 0], colCnt[b % W]));
      const before = trail.length;
      for (const cell of cells) {
        if (g[cell] !== 0) continue;
        if (work - w0 > workCap) return 'ok';
        const pr = probeCell(cell);
        if (pr === 'solved') return 'solved';
        if (pr === 'contra') return 'contra';
      }
      if (trail.length === before) return 'ok';
      const rr = propagate(null);
      if (rr === 'solved') return 'solved';
      if (rr === 'contra') return 'contra';
    }
    return 'ok';
  }

  // enumerate placements of one line (capped), in generation order
  function genPlacements(cells, L, clue, cap) {
    const k = clue.length;
    const out = [];
    const cur = new Int8Array(L);
    for (let i = 0; i < L; i++) cur[i] = cells[i] === 1 ? 1 : 2;
    const suf = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
    function rec(pos, j) {
      if (out.length >= cap) return;
      if (j === k) {
        for (let i = pos; i < L; i++) if (cells[i] === 1) return;
        out.push(cur.slice());
        return;
      }
      const len = clue[j], latest = L - suf[j];
      for (let s = pos; s <= latest; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) if (cells[i] === 1) { ok = false; break; }
        if (!ok) break;
        for (let i = s; i < s + len; i++) if (cells[i] === 2) { ok = false; break; }
        if (!ok) continue;
        for (let i = s; i < s + len; i++) cur[i] = 1;
        rec(s + len + (j < k - 1 ? 1 : 0), j + 1);
        for (let i = s; i < s + len; i++) cur[i] = cells[i] === 1 ? 1 : 2;
        if (out.length >= cap) return;
      }
    }
    rec(0, 0);
    return out;
  }

  const lcBuf = new Int8Array(Math.max(W, H));
  let endNodes = 0;
  // complete endgame: probing passes + branching on the tightest line
  function endgame() {
    endNodes++;
    limit = budget;
    const mark = trail.length;
    let r = propagate(null);
    if (r === 'solved') return true;
    if (r === 'contra') { undo(mark); return false; }
    for (let pass = 0; pass < 20; pass++) {
      const rowCnt = new Float64Array(H).fill(999), colCnt = new Float64Array(W).fill(999);
      for (let y = 0; y < H; y++) {
        let has = false;
        for (let x = 0; x < W; x++) if (g[y * W + x] === 0) { has = true; break; }
        if (has) rowCnt[y] = lineCount(true, y);
      }
      for (let x = 0; x < W; x++) {
        let has = false;
        for (let y = 0; y < H; y++) if (g[y * W + x] === 0) { has = true; break; }
        if (has) colCnt[x] = lineCount(false, x);
      }
      const cells = [];
      for (let i = 0; i < g.length; i++) if (g[i] === 0) cells.push(i);
      if (cells.length === 0) return true;
      cells.sort((a, b) =>
        Math.min(rowCnt[(a / W) | 0], colCnt[a % W]) - Math.min(rowCnt[(b / W) | 0], colCnt[b % W]));
      const before = trail.length;
      for (const cell of cells) {
        if (g[cell] !== 0) continue;
        const pr = probeCell(cell);
        if (pr === 'solved') return true;
        if (pr === 'contra') { undo(mark); return false; }
      }
      if (trail.length === before) break;
      r = propagate(null);
      if (r === 'solved') return true;
      if (r === 'contra') { undo(mark); return false; }
    }
    let bestIsRow = true, bestIdx = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let has = false;
      for (let x = 0; x < W; x++) if (g[y * W + x] === 0) { has = true; break; }
      if (!has) continue;
      const c = lineCount(true, y);
      if (c < bestCount) { bestCount = c; bestIsRow = true; bestIdx = y; }
    }
    for (let x = 0; x < W; x++) {
      let has = false;
      for (let y = 0; y < H; y++) if (g[y * W + x] === 0) { has = true; break; }
      if (!has) continue;
      const c = lineCount(false, x);
      if (c < bestCount) { bestCount = c; bestIsRow = false; bestIdx = x; }
    }
    if (bestIdx < 0 || bestCount === 0) { undo(mark); return false; }
    if (endNodes % 8 === 0) bp(6, 0.2);
    const L = bestIsRow ? W : H;
    for (let t = 0; t < L; t++) lcBuf[t] = bestIsRow ? g[bestIdx * W + t] : g[t * W + bestIdx];
    const cellsL = lcBuf.slice(0, L);
    const clue = bestIsRow ? p.rows[bestIdx] : p.cols[bestIdx];
    if (bestCount <= 200) {
      const pls = genPlacements(cellsL, L, clue, 200);
      const scored = pls.map((pl) => {
        let sc = 0;
        for (let t = 0; t < L; t++) {
          const cell = bestIsRow ? bestIdx * W + t : t * W + bestIdx;
          if (g[cell] !== 0) continue;
          const q = Math.min(0.9999, Math.max(0.0001, bel(cell)));
          sc += pl[t] === 1 ? Math.log(q / (1 - q)) : Math.log((1 - q) / q);
        }
        return [sc, pl];
      }).sort((a, b) => b[0] - a[0]);
      for (const [, pl] of scored) {
        const mb = trail.length;
        for (let tt = 0; tt < L; tt++) {
          const cell = bestIsRow ? bestIdx * W + tt : tt * W + bestIdx;
          if (g[cell] === 0) setCell(cell, pl[tt]);
        }
        if (endgame()) return true;
        undo(mb);
      }
      undo(mark);
      return false;
    }
    let cell = -1, ba = -1;
    for (let t = 0; t < L; t++) {
      const c = bestIsRow ? bestIdx * W + t : t * W + bestIdx;
      if (g[c] !== 0) continue;
      const a = act[c] + Math.abs(bel(c) - 0.5);
      if (a > ba) { ba = a; cell = c; }
    }
    const bv = bel(cell) > 0.5 ? 1 : 2;
    for (const v of [bv, bv === 1 ? 2 : 1]) {
      const mb = trail.length;
      setCell(cell, v);
      if (endgame()) return true;
      undo(mb);
      act[cell] += 2;
    }
    undo(mark);
    return false;
  }

  // Fix batch cells one at a time (favored value first), propagating after
  // each; on contradiction flip the cell, and backtrack chronologically
  // when both values fail. Explicit stack; a frame undoes its own fix
  // before trying the opposite value.
  function fixBatch(batch) {
    const stack = [{ idx: 0, stage: 0, mark: trail.length, v0: 0 }];
    while (stack.length) {
      const fr = stack[stack.length - 1];
      if (fr.idx >= batch.length) {
        if (search()) return true;
        undo(fr.mark);
        stack.pop();
        continue;
      }
      const cell = batch[fr.idx][1];
      if (fr.stage === 0) {
        if (g[cell] !== 0) { fr.idx++; continue; }
        fr.stage = 1;
        fr.mark = trail.length;
        fr.v0 = batch[fr.idx][2];
        setCell(cell, fr.v0);
        const r = propagate([cell]);
        if (r === 'solved') return true;
        if (r !== 'contra') {
          stack.push({ idx: fr.idx + 1, stage: 0, mark: trail.length, v0: 0 });
          continue;
        }
        undo(fr.mark);
      }
      if (fr.stage === 1) {
        fr.stage = 2;
        undo(fr.mark);
        setCell(cell, fr.v0 === 1 ? 2 : 1);
        const r = propagate([cell]);
        if (r === 'solved') return true;
        if (r !== 'contra') {
          stack.push({ idx: fr.idx + 1, stage: 0, mark: trail.length, v0: 0 });
          continue;
        }
        undo(fr.mark);
      }
      stack.pop();
    }
    return false;
  }

  let P = { damp: 0.2, bpIters: 25, confTh: 0.45, batchMax: 200, batchMinFrac: 0.02, endAt: 350 };
  function search() {
    const mark = trail.length;
    let r = propagate(null);
    if (r === 'solved') return true;
    if (r === 'contra') { undo(mark); return false; }
    let unk = 0;
    for (const v of g) if (v === 0) unk++;
    if (unk <= P.endAt) {
      const ok = endgame();
      if (!ok) undo(mark);
      return ok;
    }
    if (!bp(bpMark < 0 ? P.bpIters : Math.min(P.bpIters, 14), P.damp)) { undo(mark); return false; }
    const cand = [];
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== 0) continue;
      const b = bel(i);
      cand.push([Math.abs(b - 0.5), i, b > 0.5 ? 1 : 2]);
    }
    cand.sort((a, b) => b[0] - a[0]);
    let batchSize = 0;
    while (batchSize < cand.length && batchSize < P.batchMax && cand[batchSize][0] >= P.confTh) batchSize++;
    batchSize = Math.max(batchSize, Math.max(1, Math.floor(unk * P.batchMinFrac)));
    batchSize = Math.min(batchSize, P.batchMax, cand.length);
    const batch = cand.slice(0, batchSize);
    if (fixBatch(batch)) return true;
    // stall: probe to force cells, then retry once with a fresh batch
    const pr = probingCapped(15000);
    if (pr === 'solved') return true;
    if (pr === 'ok' && trail.length > mark) {
      let unk2 = 0;
      for (const v of g) if (v === 0) unk2++;
      if (unk2 <= P.endAt) {
        const ok2 = endgame();
        if (!ok2) undo(mark);
        return ok2;
      }
      if (bp(10, P.damp)) {
        const cand2 = [];
        for (let i = 0; i < g.length; i++) {
          if (g[i] !== 0) continue;
          const b = bel(i);
          cand2.push([Math.abs(b - 0.5), i, b > 0.5 ? 1 : 2]);
        }
        cand2.sort((a, b) => b[0] - a[0]);
        let bs = 0;
        while (bs < cand2.length && bs < P.batchMax && cand2[bs][0] >= P.confTh) bs++;
        bs = Math.max(bs, Math.max(1, Math.floor(unk2 * P.batchMinFrac)));
        bs = Math.min(bs, P.batchMax, cand2.length);
        const batch2 = cand2.slice(0, bs);
        const m3 = trail.length;
        const cells2 = [];
        for (let i = 0; i < batch2.length; i++) {
          setCell(batch2[i][1], batch2[i][2]);
          cells2.push(batch2[i][1]);
        }
        const rr2 = propagate(cells2);
        if (rr2 === 'solved') return true;
        if (rr2 !== 'contra' && search()) return true;
        undo(m3);
      }
    }
    undo(mark);
    return false;
  }

  const attempts = [
    { damp: 0.2, bpIters: 25, confTh: 0.45, batchMax: 200, batchMinFrac: 0.02, endAt: 350, frac: 0.55 },
    { damp: 0.3, bpIters: 30, confTh: 0.47, batchMax: 120, batchMinFrac: 0.01, endAt: 450, frac: 0.2 },
    { damp: 0.12, bpIters: 20, confTh: 0.42, batchMax: 260, batchMinFrac: 0.03, endAt: 250, frac: 0.1 },
    { damp: 0.25, bpIters: 30, confTh: 0.48, batchMax: 90, batchMinFrac: 0.008, endAt: 600, frac: 0.15 },
  ];
  let bestGrid = null;
  for (let ai = attemptOffset; ai < attempts.length; ai++) {
    const at = attempts[ai];
    P = at;
    limit = Math.min(budget, work + Math.floor(budget * at.frac));
    g.fill(0); trail.length = 0;
    mR.fill(0.5); mC.fill(0.5); act.fill(0);
    bpMark = -1; endNodes = 0;
    try {
      if (search()) return { ok: true, grid: g.slice(), work };
    } catch (e) {
      if (e !== BUDGET) throw e;
      if (work >= budget) break;
    }
    // remember a best-effort grid from beliefs for the fallback answer
    if (!bestGrid) {
      try { bp(10, 0.2); } catch (e) { if (e !== BUDGET) throw e; }
      const bg = new Int8Array(W * H);
      for (let i = 0; i < W * H; i++) bg[i] = g[i] !== 0 ? g[i] : bel(i) > 0.5 ? 1 : 2;
      bestGrid = bg;
    }
  }
  return { ok: false, grid: bestGrid, work };
}

// ---------- main ----------
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const TOTAL_BUDGET = 230000;
// pass-1 cap scales with puzzle area: big puzzles legitimately need more
const pass1Cap = (p) => Math.min(80000, Math.max(6000, 14 * p.W * p.H));

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({
  id,
  p: readPuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')),
}));
const answers = new Map();
let spent = 0;
// pass 1: moderate cap per puzzle
for (const { id, p } of puzzles) {
  const cap = Math.min(pass1Cap(p), TOTAL_BUDGET - spent);
  if (cap <= 0) break;
  const r = solvePuzzle(p, cap, 0);
  spent += r.work;
  answers.set(id, r);
}
// pass 2: retry failures with the remaining budget (full attempt ladder)
const failed = puzzles.filter(({ id }) => !answers.get(id)?.ok);
for (let i = 0; i < failed.length; i++) {
  const remaining = TOTAL_BUDGET - spent;
  if (remaining <= 0) break;
  const cap = Math.min(remaining, Math.max(Math.floor(remaining / (failed.length - i)), 55000));
  const r = solvePuzzle(failed[i].p, cap, 0);
  spent += r.work;
  if (r.ok || !answers.get(failed[i].id)) answers.set(failed[i].id, r);
}
for (const { id, p } of puzzles) {
  const r = answers.get(id);
  const grid = r && r.grid ? r.grid : new Int8Array(p.W * p.H).fill(2);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(p, grid));
}
