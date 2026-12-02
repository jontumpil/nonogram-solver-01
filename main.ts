// Nonogram solver — entry for nonogram-solver-01-run-20261202.
// Deterministic: no Math.random, no wall-clock in the solving logic; all budgets
// count line solves, so two runs write identical bytes. Any grid satisfying every
// clue counts, so the search stops at the first solution found.
//
// Pipeline per puzzle: exact line-DP propagation to a fixed point -> probing
// (try one cell both ways, keep forced values and agreements) -> BP-guided DFS
// (belief-propagation marginals pick the most uncertain cell, likelier value first).
// Work budget is per puzzle, sized by area, with a global cap.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const DEBUG = process.env.MAKEFUN_DEBUG === '1';
const T0 = Date.now(); // instrumentation only (never used by solving logic)
const BP_HI = Number(process.env.SOLVER_BP_HI ?? '0.99'); // decimation threshold
const BP_BATCH = Number(process.env.SOLVER_BP_BATCH ?? '200'); // max batch size
const log = (...a) => { if (DEBUG) console.error(...a); };

// ---------------- exact line DP ----------------
// solveLine(line, clue, out, s): every placement of the blocks consistent with the
// known cells; out[c] gets the value every placement agrees on (UNKNOWN when the
// placements disagree). Returns false when no placement fits (contradiction).
// s is scratch: {ep, fp, fwd, bwd, fm, ce} sized for the longest line.
function solveLine(line, clue, out, s) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const ep = s.ep, fp = s.fp;
  for (let i = 0; i < L; i++) {
    ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
    fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ep[b] - ep[a] === 0;
  const noFilled = (a, b) => fp[b] - fp[a] === 0;
  const fwd = s.fwd, bwd = s.bwd;
  // fwd[j*W+i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W, prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED ? 1 : 0;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && noEmpty(st, i)) {
          if (j === 1) ok = fwd[st] === 1 ? 1 : 0;
          else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1 ? 1 : 0;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  // bwd[j*W+i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W, next = (j + 1) * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1 ? 1 : 0;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1 ? 1 : 0;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1 ? 1 : 0;
        }
      }
      bwd[base + i] = ok;
    }
  }
  // canEmpty[c]: some placement leaves c empty.
  const ce = s.ce;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { ce[c] = 0; continue; } // a filled cell can never be empty
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) { e = 1; break; }
    }
    ce[c] = e;
  }
  // canFill[c]: some placement covers c with a block; difference array over starts.
  const fm = s.fm;
  fm.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const fbase = j * W, bbase = (j + 1) * W;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[fbase + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[bbase + e + 1] === 1;
      if (!right) continue;
      fm[st]++; fm[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fm[c];
    const f = run > 0;
    const e = ce[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Check a fully-known line (FILLED/EMPTY only) against its clue in O(L).
// Used by propagate: a wrong guess can make a line inconsistent, and once
// the line is fully known the DP must still verify it — otherwise the
// contradiction stays invisible and the search wanders on a doomed grid.
function lineKnownOk(cells, clue) {
  let j = 0, run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { if (j >= clue.length || clue[j] !== run) return false; j++; run = 0; }
  }
  if (run > 0) { if (j >= clue.length || clue[j] !== run) return false; j++; }
  return j === clue.length;
}
class Ctx {
  constructor(puzzle, budget, seed) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.budget = budget;
    this.seed = seed || 0; // deterministic-restart attempt id (tie-break seed)
    this.probeTriedUnk = Infinity; // tail probing guard: last unk probed
    this.exactTriedUnk = Infinity; // exact-tail guard: last unk exact-searched
    this.work = 0; // line solves spent
    this.nodes = 0; // DFS nodes visited
    this.out = false; // budget exhausted
    const maxL = Math.max(this.W, this.H);
    const maxK = 40; // dense 70-line: at most ~35 blocks
    this.s = {
      ep: new Int32Array(maxL + 1),
      fp: new Int32Array(maxL + 1),
      fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      fm: new Int32Array(maxL + 1),
      ce: new Uint8Array(maxL),
    };
    this.rowBuf = new Int8Array(this.W);
    this.rowOut = new Int8Array(this.W);
    this.colBuf = new Int8Array(this.H);
    this.colOut = new Int8Array(this.H);
    this.rowDirty = new Uint8Array(this.H);
    this.colDirty = new Uint8Array(this.W);
    this.changed = []; // cells set by the last propagate call
    // Scratch for BP marginals (reused, never allocated in the search loop).
    this.mFwd = new Float64Array(41 * 71);
    this.mBwd = new Float64Array(41 * 71);
    this.mEp = new Int32Array(71);
    this.mFp = new Int32Array(71);
    this.mLine = new Int8Array(Math.max(this.W, this.H));
    // Belief-propagation state (warm-started across decimation rounds).
    const N = this.W * this.H;
    this.f2r = new Float64Array(N).fill(0.5); // row factor -> cell
    this.f2c = new Float64Array(N).fill(0.5); // col factor -> cell
    this.v2r = new Float64Array(N).fill(0.5); // cell -> row factor
    this.v2c = new Float64Array(N).fill(0.5); // cell -> col factor
    this.mg = new Float64Array(N); // marginals
    this.bpWork = 0; // weighted line DPs spent
    // Scratch for the weighted line DP.
    this.bpFwd = new Float64Array(41 * 71);
    this.bpBwd = new Float64Array(41 * 71);
    this.bpDiff = new Float64Array(71);
    this.bpW = new Float64Array(Math.max(this.W, this.H));
    this.bpMsg = new Float64Array(Math.max(this.W, this.H));
  }

  // Propagate to a fixed point. initRow/initCol: only that row/col dirty (-1 = all).
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, initRow, initCol) {
    const { W, H, p } = this;
    const { rowDirty, colDirty } = this;
    this.changed.length = 0;
    if (initRow === -1) { rowDirty.fill(1); colDirty.fill(1); }
    else { rowDirty[initRow] = 1; colDirty[initCol] = 1; }
    for (;;) {
      let more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) { this.rowBuf[x] = grid[base + x]; if (grid[base + x] === UNKNOWN) unk++; }
        if (unk === 0) { if (!lineKnownOk(this.rowBuf, p.rows[y])) return 'contradiction'; continue; }
        if (++this.work > this.budget) { this.out = true; return 'budget'; }
        if (!solveLine(this.rowBuf, p.rows[y], this.rowOut, this.s)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[base + x] = this.rowOut[x];
            colDirty[x] = 1;
            this.changed.push(base + x);
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { this.colBuf[y] = grid[y * W + x]; if (grid[y * W + x] === UNKNOWN) unk++; }
        if (unk === 0) { if (!lineKnownOk(this.colBuf, p.cols[x])) return 'contradiction'; continue; }
        if (++this.work > this.budget) { this.out = true; return 'budget'; }
        if (!solveLine(this.colBuf, p.cols[x], this.colOut, this.s)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            this.changed.push(y * W + x);
            more = true;
          }
        }
      }
      if (!more) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(this.p, grid) ? 'solved' : 'contradiction';
  }
}

function verify(p, grid) {
  const { width: W, height: H } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

// ---------------- probing ----------------
// One pass over the unknown cells (ascending index): try each both ways with
// propagation on a copy. A value that contradicts is ruled out; cells both trials
// agree on are set (agreement decimation). Stops when ctx.work passes probeCap.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget' | 'progress'.
function probePass(ctx, grid, probeCap) {
  const { W, H } = ctx;
  let changedAny = false;
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    if (ctx.out) return 'budget';
    if (ctx.work > probeCap) return 'cap';
    const y = (cell / W) | 0, x = cell % W;
    // Trial FILLED.
    const g = grid.slice();
    g[cell] = FILLED;
    let st = ctx.propagate(g, y, x);
    if (st === 'solved') { grid.set(g); return 'solved'; }
    if (st === 'budget') return 'budget';
    const gChanged = ctx.changed.slice();
    if (st === 'contradiction') {
      grid[cell] = EMPTY;
      const r = ctx.propagate(grid, y, x);
      if (r === 'solved') return 'solved';
      if (r === 'contradiction') return 'contradiction';
      if (r === 'budget') return 'budget';
      changedAny = true;
      continue;
    }
    // Trial EMPTY.
    const h = grid.slice();
    h[cell] = EMPTY;
    st = ctx.propagate(h, y, x);
    if (st === 'solved') { grid.set(h); return 'solved'; }
    if (st === 'budget') return 'budget';
    if (st === 'contradiction') {
      grid[cell] = FILLED;
      const r = ctx.propagate(grid, y, x);
      if (r === 'solved') return 'solved';
      if (r === 'contradiction') return 'contradiction';
      if (r === 'budget') return 'budget';
      changedAny = true;
      continue;
    }
    const hChanged = ctx.changed.slice();
    // Agreement: cells both trials set to the same value.
    if (gChanged.length > 0 && hChanged.length > 0) {
      const small = gChanged.length <= hChanged.length ? gChanged : hChanged;
      const big = small === gChanged ? h : g;
      const other = small === gChanged ? g : h;
      let merged = false;
      for (const i of small) {
        if (grid[i] === UNKNOWN && big[i] !== UNKNOWN && big[i] === other[i]) {
          grid[i] = big[i];
          merged = true;
        }
      }
      if (merged) {
        changedAny = true;
        const r = ctx.propagate(grid, -1, -1);
        if (r === 'solved') return 'solved';
        if (r === 'contradiction') return 'contradiction';
        if (r === 'budget') return 'budget';
      }
    }
  }
  return changedAny ? 'progress' : 'stuck';
}

// ---------------- belief-propagation marginals ----------------
// For one line, count placements (floats) consistent with the known cells and
// return P(cell filled) per cell. Counts use the same DP shape as solveLine.
// fwd/bwd are caller-owned scratch (Float64Array, (maxK+1)*(maxL+1)); ep/fp are
// caller-owned Int32Array scratch of length maxL+1.
function lineMarginals(line, clue, fwd, bwd, ep, fp) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  for (let i = 0; i < L; i++) {
    ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
    fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => ep[b] - ep[a] === 0;
  const noFilled = (a, b) => fp[b] - fp[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W, prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = (fwd[base + i - 1] && line[i - 1] !== FILLED) ? fwd[base + i - 1] : 0;
      const st = i - len;
      if (st >= 0 && noEmpty(st, i)) {
        if (j === 1) v += fwd[st];
        else if (st >= 1 && line[st - 1] !== FILLED) v += fwd[prev + st - 1];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W + L];
  if (total === 0) return null;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W, next = (j + 1) * W;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = (line[i] !== FILLED) ? bwd[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W + e];
        else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
      }
      bwd[base + i] = v;
    }
  }
  const prob = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const fbase = j * W, bbase = (j + 1) * W;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] : (st >= 1 && line[st - 1] !== FILLED ? fwd[fbase + st - 1] : 0);
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W + e] : (e < L && line[e] !== FILLED ? bwd[bbase + e + 1] : 0);
      if (!right) continue;
      const w = left * right;
      for (let c = st; c < e; c++) prob[c] += w;
    }
  }
  for (let c = 0; c < L; c++) prob[c] /= total;
  return prob;
}

// Branch cell (cheap): first unknown cell of the line (row or column) with the
// fewest unknown cells. Value order comes from BP marginals of that one cell.
function branchCell(ctx, grid) {
  const { W, H } = ctx;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// P(cell filled) for one cell, from its row and column placement counts.
function cellMarginal(ctx, grid, cell) {
  const { W, H, p } = ctx;
  const y = (cell / W) | 0, x = cell % W;
  let pr = 0.5, pc = 0.5;
  for (let i = 0; i < W; i++) ctx.mLine[i] = grid[y * W + i];
  const mr = lineMarginals(ctx.mLine.subarray(0, W), p.rows[y], ctx.mFwd, ctx.mBwd, ctx.mEp, ctx.mFp);
  if (mr) pr = mr[x];
  for (let i = 0; i < H; i++) ctx.mLine[i] = grid[i * W + x];
  const mc = lineMarginals(ctx.mLine.subarray(0, H), p.cols[x], ctx.mFwd, ctx.mBwd, ctx.mEp, ctx.mFp);
  if (mc) pc = mc[y];
  const a = Math.min(Math.max(pr, 1e-9), 1 - 1e-9);
  const b = Math.min(Math.max(pc, 1e-9), 1 - 1e-9);
  return (a * b) / (a * b + (1 - a) * (1 - b));
}

// ---------------- DFS (fallback) ----------------
// Grid on entry is already propagated to a fixed point. Branch on the most
// constrained line's first unknown cell, likelier BP value first; each child only
// re-propagates the branch cell's row and column.
function dfs(ctx, grid) {
  ctx.nodes++;
  const b = branchCell(ctx, grid);
  if (b < 0) return verify(ctx.p, grid) ? grid : null;
  const W = ctx.W;
  const y = (b / W) | 0, x = b % W;
  const pp = cellMarginal(ctx, grid, b);
  const first = pp >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  for (const v of [first, second]) {
    const g = grid.slice();
    g[b] = v;
    const st = ctx.propagate(g, y, x);
    if (st === 'solved') return g;
    if (st === 'stuck') {
      const r = dfs(ctx, g);
      if (r) return r;
    }
    if (ctx.out) return null;
  }
  return null;
}

// ---------------- belief propagation + decimation ----------------
// Weighted line DP: w[i] = P(cell i filled) as seen by this factor (the variable's
// message to the factor). Returns the factor's message P(cell filled | clue,
// other cells' messages) in msg, or null when no placement has positive weight.
// Cavity correction: a cell's own weight must not feed its own message, so the
// message uses A/w_c and B/(1-w_c) where A = weight of placements covering the
// cell and B = total - A.
function weightedLine(ctx, w, clue, msg) {
  const L = w.length, k = clue.length, Wd = L + 1;
  const fwd = ctx.bpFwd, bwd = ctx.bpBwd, diff = ctx.bpDiff;
  const prod = (a, b) => { let r = 1; for (let i = a; i < b; i++) r *= w[i]; return r; };
  let acc = 1;
  fwd[0] = 1;
  for (let i = 0; i < L; i++) { acc *= (1 - w[i]); fwd[i + 1] = acc; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], base = j * Wd, prev = (j - 1) * Wd;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * (1 - w[i - 1]);
      const s = i - len;
      if (s >= 0) {
        const bw = prod(s, i);
        if (bw > 0) {
          if (j === 1) v += fwd[s] * bw;
          else if (s >= 1) v += fwd[prev + s - 1] * (1 - w[s - 1]) * bw;
        }
      }
      fwd[base + i] = v;
    }
  }
  const Z = fwd[k * Wd + L];
  if (Z === 0) {
    if (DEBUG) {
      let ws = '';
      for (let i = 0; i < L; i++) ws += w[i] === 1 ? '#' : w[i] === 0 ? '.' : (w[i] > 0.5 ? 'f' : 'e');
      log(`  BP-FAIL weightedLine L=${L} clue=[${clue.join(',')}] w=${ws}`);
    }
    return false;
  }
  acc = 1;
  bwd[k * Wd + L] = 1;
  for (let i = L - 1; i >= 0; i--) { acc *= (1 - w[i]); bwd[k * Wd + i] = acc; }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j], base = j * Wd, next = (j + 1) * Wd;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * (1 - w[i]);
      const e = i + len;
      if (e <= L) {
        const bw = prod(i, e);
        if (bw > 0) {
          if (j === k - 1) v += bwd[k * Wd + e] * bw;
          else if (e < L) v += bwd[next + e + 1] * (1 - w[e]) * bw;
        }
      }
      bwd[base + i] = v;
    }
  }
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j], fbase = j * Wd, bbase = (j + 1) * Wd;
    for (let s = 0; s + len <= L; s++) {
      const bw = prod(s, s + len);
      if (bw === 0) continue;
      const left = j === 0 ? fwd[s] : (s >= 1 ? fwd[fbase + s - 1] * (1 - w[s - 1]) : 0);
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * Wd + e] : (e < L ? bwd[bbase + e + 1] * (1 - w[e]) : 0);
      if (right === 0) continue;
      const wt = left * bw * right;
      diff[s] += wt; diff[e] -= wt;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const A = run, B = Z - A, wc = w[c];
    if (wc === 1) msg[c] = A > 0 ? 1 : 0;
    else if (wc === 0) msg[c] = B > 0 ? 0 : 1;
    else {
      const num = A / wc, den = B / (1 - wc);
      msg[c] = num + den === 0 ? 0.5 : Math.min(Math.max(num / (num + den), 0), 1);
    }
  }
  return true;
}

const clampP = (v) => Math.min(Math.max(v, 1e-4), 1 - 1e-4);

// One BP run (damped sum-product, warm-started from ctx messages).
// Returns {ok, maxDelta}: ok=false when a factor's total weight is 0
// (the clamped cells contradict a clue) or the work budget is exhausted.
function runBP(ctx, grid, maxIter, tol) {
  const { W, H, p } = ctx;
  let maxDelta = Infinity;
  for (let it = 0; it < maxIter; it++) {
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        ctx.bpW[x] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : ctx.v2r[i];
      }
      if (!weightedLine(ctx, ctx.bpW.subarray(0, W), p.rows[y], ctx.bpMsg)) return { ok: false, maxDelta };
      ctx.bpWork++;
      if (ctx.work + 4 * ctx.bpWork > ctx.budget) { ctx.out = true; return { ok: false, budget: true, maxDelta }; }
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const nv = 0.5 * ctx.f2r[i] + 0.5 * ctx.bpMsg[x];
        maxDelta = Math.max(maxDelta, Math.abs(nv - ctx.f2r[i]));
        ctx.f2r[i] = clampP(nv);
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        ctx.bpW[y] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : ctx.v2c[i];
      }
      if (!weightedLine(ctx, ctx.bpW.subarray(0, H), p.cols[x], ctx.bpMsg)) return { ok: false, maxDelta };
      ctx.bpWork++;
      if (ctx.work + 4 * ctx.bpWork > ctx.budget) { ctx.out = true; return { ok: false, budget: true, maxDelta }; }
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        const nv = 0.5 * ctx.f2c[i] + 0.5 * ctx.bpMsg[y];
        maxDelta = Math.max(maxDelta, Math.abs(nv - ctx.f2c[i]));
        ctx.f2c[i] = clampP(nv);
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) { ctx.v2r[i] = ctx.f2c[i]; ctx.v2c[i] = ctx.f2r[i]; }
    }
    if (maxDelta < tol) break;
  }
  return { ok: true, maxDelta };
}

function marginals(ctx, grid) {
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) { ctx.mg[i] = grid[i] === FILLED ? 1 : 0; continue; }
    const a = ctx.f2r[i], b = ctx.f2c[i];
    ctx.mg[i] = (a * b) / (a * b + (1 - a) * (1 - b));
  }
  return ctx.mg;
}

function snapshot(ctx, grid) {
  return {
    grid: grid.slice(),
    f2r: ctx.f2r.slice(), f2c: ctx.f2c.slice(),
    v2r: ctx.v2r.slice(), v2c: ctx.v2c.slice(),
  };
}
function restore(ctx, grid, snap) {
  grid.set(snap.grid);
  ctx.f2r.set(snap.f2r); ctx.f2c.set(snap.f2c);
  ctx.v2r.set(snap.v2r); ctx.v2c.set(snap.v2c);
}
function clampCell(ctx, i, v) {
  ctx.v2r[i] = v === FILLED ? 1 : 0;
  ctx.v2c[i] = v === FILLED ? 1 : 0;
}

// BP decimation search with backtracking. Grid on entry is propagated to a
// fixed point. Each level fixes a batch of the most extreme cells (largest first,
// halved on failure down to a single cell tried both ways) — full DFS over
// decimation decisions. When few unknowns remain, plain cell DFS is cheaper
// than another BP round.
function bpSolve(ctx, grid, depth) {
  const st = ctx.propagate(grid, -1, -1);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
  log(`  bpSolve d=${depth} t=${Date.now() - T0}ms unk=${unk} work=${ctx.work} bpWork=${ctx.bpWork}`);
  // Tail first: DPLL search with probing at every node. BP decimation is
  // blind here (marginals ~0.5) and each BP run costs ~10k weighted DPs,
  // while probing is sound, cheap (~3k work) and detects a poisoned prefix
  // immediately. 'abort' falls through to BP decimation below.
  if (unk <= TAIL_UNK && unk < ctx.exactTriedUnk - 20) {
    ctx.exactTriedUnk = unk;
    const r = probeDfs(ctx, grid, 0, ctx.work + TAIL_WORK);
    if (r !== 'abort') return r;
    log(`  probe tail aborted at work=${ctx.work}; continuing BP decimation`);
    if (ctx.out) return null;
  }
  // NOTE: blind cell DFS used to wander on these random puzzles — but that
  // was before the fully-known-line fix (invisible contradictions) and
  // before probing at every node. The tail below is DPLL-style: probe to a
  // fixpoint, then branch one cell with BP value order.
  const bp = runBP(ctx, grid, 80, 5e-3);
  if (!bp.ok) return null;
  const mg = marginals(ctx, grid);
  const hi = BP_HI_ATTEMPT[ctx.seed] ?? BP_HI;
  const cands = [];
  const all = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const u = Math.abs(mg[i] - 0.5);
    all.push({ i, u, v: mg[i] >= 0.5 ? FILLED : EMPTY });
    if (mg[i] >= hi) cands.push({ i, u, v: FILLED });
    else if (mg[i] <= 1 - hi) cands.push({ i, u, v: EMPTY });
  }
  if (cands.length === 0 && all.length > 0) {
    // Tail: no cell is extreme, but the most extreme ones are still the best
    // guesses. Fix the top 10 at once; the halving loop below retries smaller
    // batches (down to one cell tried both ways) if the batch fails.
    all.sort((a, b) => (b.u + tieKey(ctx, b.i)) - (a.u + tieKey(ctx, a.i)) || a.i - b.i);
    for (const c of all.slice(0, 10)) cands.push(c);
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => (b.u + tieKey(ctx, b.i)) - (a.u + tieKey(ctx, a.i)) || a.i - b.i);
  const reliable = bp.maxDelta < 0.02;
  let size = reliable ? Math.min(BP_BATCH, cands.length) : Math.min(25, cands.length);
  while (size >= 1) {
    const batch = cands.slice(0, size);
    const snap = snapshot(ctx, grid);
    for (const c of batch) { grid[c.i] = c.v; clampCell(ctx, c.i, c.v); }
    const r = bpSolve(ctx, grid, depth + 1);
    if (r) return r;
    restore(ctx, grid, snap);
    if (ctx.out) return null;
    if (size === 1) {
      // Single cell: also try the opposite value before giving up.
      const c = batch[0];
      const ov = c.v === FILLED ? EMPTY : FILLED;
      const snap2 = snapshot(ctx, grid);
      grid[c.i] = ov;
      clampCell(ctx, c.i, ov);
      const r2 = bpSolve(ctx, grid, depth + 1);
      if (r2) return r2;
      restore(ctx, grid, snap2);
      if (ctx.out) return null;
    }
    size = size >> 1;
  }
  return null;
}

// Deterministic tie-break for decimation candidates: attempt 0 keeps the
// original order; later attempts add a small hash jitter (±0.02) to the
// extremeness score, so the restart explores a genuinely different path
// (a pure tie-break never fires — float scores almost never tie exactly).
function tieKey(ctx, i) {
  if (ctx.seed === 0) return 0;
  return ((((i * 2654435761) ^ (ctx.seed * 40503)) >>> 0) / 4294967296 - 0.5) * 0.04;
}

// Per-attempt decimation thresholds: attempt 0 is the careful original
// (0.99); attempt 1 is bolder (0.97, bigger batches, faster descent);
// attempt 2 is stricter (0.995, smaller batches). Different candidate
// SETS, so restarts explore genuinely different paths.
const BP_HI_ATTEMPT = [0.99, 0.97, 0.995];

// ---------------- probing tail: DPLL search ----------------
// DPLL-style exact search for the tail: probe to a fixpoint at every node
// (sound forced-value detection — the line-DP fixpoint alone cannot move
// this glassy core), then branch one cell from the most constrained line
// with BP value order. Returns a solved grid, null (proven unsatisfiable
// within the work limit), or 'abort' (work limit hit; caller falls back to
// BP decimation rather than backtracking on an unproven failure).
const TAIL_UNK = Number(process.env.SOLVER_TAIL_UNK ?? '300');
const TAIL_WORK = Number(process.env.SOLVER_TAIL_WORK ?? '150000');
const PROBE_CAP = Number(process.env.SOLVER_PROBE_CAP ?? '120000');
const PROBE_NODE_CAP = Number(process.env.SOLVER_PROBE_NODE_CAP ?? '25000');

function probeDfs(ctx, grid, depth, workLimit) {
  if (ctx.out || ctx.work > workLimit) return 'abort';
  // Probe to a fixpoint first: each pass is cheap relative to a BP round
  // and often halves the unknowns or proves the branch dead.
  for (;;) {
    const pr = probePass(ctx, grid, ctx.work + PROBE_NODE_CAP);
    if (pr === 'solved') return grid;
    if (pr === 'contradiction') return null;
    if (pr === 'budget') return 'abort';
    if (pr === 'stuck' || pr === 'cap') break;
    if (ctx.out || ctx.work > workLimit) return 'abort';
    // 'progress' -> probe again until no more forced cells appear.
  }
  const st = ctx.propagate(grid, -1, -1);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  const b = branchCell(ctx, grid);
  if (b < 0) return verify(ctx.p, grid) ? grid : null;
  const W = ctx.W;
  const y = (b / W) | 0, x = b % W;
  const pp = cellMarginal(ctx, grid, b);
  const first = pp >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  if (depth <= 2) log(`  probeDfs d=${depth} cell=(${x},${y}) p=${pp.toFixed(3)} work=${ctx.work}`);
  for (const v of [first, second]) {
    const g = grid.slice();
    g[b] = v;
    const st2 = ctx.propagate(g, y, x);
    if (st2 === 'solved') return g;
    if (st2 === 'stuck') {
      const r = probeDfs(ctx, g, depth + 1, workLimit);
      if (r === 'abort') return 'abort';
      if (r) return r;
    }
    if (ctx.out || ctx.work > workLimit) return 'abort';
  }
  return null;
}

// ---------------- per-puzzle solve ----------------
function solvePuzzle(p, budget) {
  // Deterministic restarts: BP is nearly blind in the tail (marginals ~0.5),
  // so decimation is a coin-flip walk — a fresh attempt with a rotated
  // tie-break order explores a different part of the tree. Attempt 0 keeps
  // the original order (and solves the 9 easy puzzles on its own); attempts
  // 1-2 only run when attempt 0 fails, each with its own budget slice.
  const shares = [0.6, 0.2, 0.2];
  for (let attempt = 0; attempt < shares.length; attempt++) {
    const ab = Math.floor(budget * shares[attempt]);
    const ctx = new Ctx(p, ab, attempt);
    const grid = new Int8Array(p.width * p.height);
    const r = bpSolve(ctx, grid, 0);
    log(`  bp attempt=${attempt}: solved=${r !== null} work=${ctx.work} bpWork=${ctx.bpWork} out=${ctx.out}`);
    if (r) return { grid: r, solved: true, work: ctx.work, bpWork: ctx.bpWork, phase: 'bp' };
    if (attempt === shares.length - 1) {
      if (ctx.out) return { grid, solved: false, work: ctx.work, bpWork: ctx.bpWork, phase: 'bp-budget' };
      // Fallback on the last attempt's grid: probing, then plain DFS.
      const probeCap = ctx.work + Math.floor((ab - ctx.work) * 0.3);
      for (let pass = 0; pass < 4; pass++) {
        const pr = probePass(ctx, grid, probeCap);
        log(`  probe pass ${pass}: work=${ctx.work} status=${pr}`);
        if (pr === 'solved') return { grid, solved: true, work: ctx.work, bpWork: ctx.bpWork, phase: 'probe' };
        if (pr === 'budget' || pr === 'contradiction') return { grid, solved: false, work: ctx.work, bpWork: ctx.bpWork, phase: 'probe-' + pr };
        if (pr === 'stuck' || pr === 'cap') break;
      }
      const nodes0 = ctx.nodes;
      const d = dfs(ctx, grid);
      log(`  dfs: work=${ctx.work} nodes=${ctx.nodes - nodes0}`);
      if (d) return { grid: d, solved: true, work: ctx.work, bpWork: ctx.bpWork, phase: 'dfs' };
      return { grid, solved: false, work: ctx.work, bpWork: ctx.bpWork, phase: ctx.out ? 'dfs-budget' : 'dfs-exhausted' };
    }
  }
  return { grid: new Int8Array(p.width * p.height), solved: false, work: 0, bpWork: 0, phase: 'unreachable' };
}

// ---------------- driver ----------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  // Format guard: the checker only counts a grid of exactly height rows of
  // width cells. If anything above ever produced a malformed row, fall back
  // to a blank grid of the right shape so the instance stays answered.
  if (rows.length !== p.height || rows.some((s) => s.length !== p.width)) {
    return Array.from({ length: p.height }, () => '.'.repeat(p.width)).join('\n') + '\n';
  }
  return rows.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
// Work budget: line solves. Split by area so no puzzle can starve the rest;
// the big 60-70 tier gets the largest share. (Deterministic: work-counted.)
const puzzles = ids.map((id) => ({ id, p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
const totalArea = puzzles.reduce((a, x) => a + x.p.width * x.p.height, 0);
const TOTAL_WORK = Number(process.env.SOLVER_WORK_BUDGET ?? 4000000);
for (const { id, p } of puzzles) {
  const share = Math.max(20000, Math.floor(TOTAL_WORK * (p.width * p.height / totalArea) * 1.6));
  const t0 = DEBUG ? Date.now() : 0;
  const r = solvePuzzle(p, share);
  if (DEBUG) log(`${id} ${p.width}x${p.height} solved=${r.solved} phase=${r.phase} work=${r.work} bpWork=${r.bpWork}/${share} ms=${Date.now() - t0}`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
}
