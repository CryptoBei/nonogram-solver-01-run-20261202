// Nonogram solver: line constraint propagation (automaton DP per row/column),
// probing (try each candidate cell both ways; a contradiction forces the
// other value, and cells forced in both branches are applied), and
// depth-first search branching on the most constrained probed cell.
// Work is budgeted by counted units, never by the clock, so two runs on
// the same set write byte-identical answers.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = process.env.NONOGRAM_DEBUG === '1';

// ---------- puzzle parsing ----------
function parseClue(line) {
  const t = (line ?? '').trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number).filter((n) => n > 0);
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const rowClues = [];
  const colClues = [];
  for (let r = 0; r < h; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < w; c++) colClues.push(parseClue(lines[1 + h + c]));
  return { w, h, rowClues, colClues };
}

// ---------- line automaton (cached per clue list) ----------
// States (b, r): b = block index, r = current run length inside block b
// (r = 0 means between blocks). Transitions: on empty / on filled.
const autoCache = new Map();
function automaton(clues) {
  const key = clues.join(',');
  let a = autoCache.get(key);
  if (a) return a;
  const B = clues.length;
  const idx = new Map();
  const states = [];
  const id = (b, r) => {
    const k = b * 256 + r;
    let i = idx.get(k);
    if (i === undefined) { i = states.length; idx.set(k, i); states.push([b, r]); }
    return i;
  };
  const start = id(0, 0);
  const transE = [];
  const transF = [];
  for (let i = 0; i < states.length; i++) {
    const [b, r] = states[i];
    let e = -1;
    let f = -1;
    if (r === 0) {
      e = id(b, 0);
      if (b < B) f = id(b, 1);
    } else {
      if (r < clues[b]) f = id(b, r + 1);
      if (r === clues[b]) e = id(b + 1, 0);
    }
    transE[i] = e;
    transF[i] = f;
  }
  const S = states.length;
  const accept = new Uint8Array(S);
  accept[id(B, 0)] = 1;
  if (B > 0) accept[id(B - 1, clues[B - 1])] = 1;
  a = { S, start, transE: Int16Array.from(transE), transF: Int16Array.from(transF), accept };
  autoCache.set(key, a);
  return a;
}

// ---------- line DP with reusable scratch buffers ----------
// Scratch is module-level and lineSolve is never re-entered while its
// result is being read, so one set of buffers serves every call.
let scrN = 0;
let scrS = 0;
let fwdSet;
let fwdCnt;
let bwdSet;
let bwdCnt;
let forcedOut;
let pFillOut;
let fwdAct;
let fwdActN;
function ensureScratch(n, S) {
  if (n <= scrN && S <= scrS) return;
  scrN = Math.max(n, scrN);
  scrS = Math.max(S, scrS);
  fwdSet = new Uint8Array((scrN + 1) * scrS);
  fwdCnt = new Float64Array((scrN + 1) * scrS);
  bwdSet = new Uint8Array((scrN + 1) * scrS);
  bwdCnt = new Float64Array((scrN + 1) * scrS);
  forcedOut = new Int8Array(scrN);
  pFillOut = new Float64Array(scrN);
  fwdAct = new Int16Array((scrN + 1) * scrS);
  fwdActN = new Int32Array(scrN + 1);
}

// Forward/backward DP over one line, iterating only reachable states.
// Fills forcedOut/pFillOut for [0, n) and returns the capped placement
// count, or -1 on contradiction.
function lineSolve(cells, n, auto) {
  const { S, start, transE, transF, accept } = auto;
  ensureScratch(n, S);
  const CAP = 1e12;
  fwdSet.fill(0, 0, (n + 1) * S);
  fwdCnt.fill(0, 0, (n + 1) * S);
  fwdSet[start] = 1;
  fwdCnt[start] = 1;
  fwdAct[0] = start;
  fwdActN[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    let na = 0;
    for (let k = 0; k < fwdActN[i]; k++) {
      const s = fwdAct[base + k];
      const c = fwdCnt[base + s];
      if (cv !== 1) { const t = transE[s]; if (t !== -1) { if (!fwdSet[nb + t]) { fwdSet[nb + t] = 1; fwdAct[nb + na++] = t; } fwdCnt[nb + t] = Math.min(CAP, fwdCnt[nb + t] + c); } }
      if (cv !== -1) { const t = transF[s]; if (t !== -1) { if (!fwdSet[nb + t]) { fwdSet[nb + t] = 1; fwdAct[nb + na++] = t; } fwdCnt[nb + t] = Math.min(CAP, fwdCnt[nb + t] + c); } }
    }
    if (na === 0) return -1;
    fwdActN[i + 1] = na;
  }
  bwdSet.fill(0, 0, (n + 1) * S);
  bwdCnt.fill(0, 0, (n + 1) * S);
  const lb = n * S;
  let anyAcc = 0;
  for (let k = 0; k < fwdActN[n]; k++) {
    const s = fwdAct[lb + k];
    if (accept[s]) { bwdSet[lb + s] = 1; bwdCnt[lb + s] = 1; anyAcc = 1; }
  }
  if (!anyAcc) return -1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    let any = 0;
    for (let k = 0; k < fwdActN[i]; k++) {
      const s = fwdAct[base + k];
      let ways = 0;
      if (cv !== 1) { const t = transE[s]; if (t !== -1 && bwdSet[nb + t]) ways += bwdCnt[nb + t]; }
      if (cv !== -1) { const t = transF[s]; if (t !== -1 && bwdSet[nb + t]) ways += bwdCnt[nb + t]; }
      if (ways > 0) { bwdSet[base + s] = 1; bwdCnt[base + s] = Math.min(CAP, ways); any = 1; }
    }
    if (!any) return -1;
  }
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    let fillWays = 0;
    let emptyWays = 0;
    for (let k = 0; k < fwdActN[i]; k++) {
      const s = fwdAct[base + k];
      if (!bwdSet[base + s]) continue;
      const c = fwdCnt[base + s];
      if (cv !== 1) { const t = transE[s]; if (t !== -1 && bwdSet[nb + t]) emptyWays += c * bwdCnt[nb + t]; }
      if (cv !== -1) { const t = transF[s]; if (t !== -1 && bwdSet[nb + t]) fillWays += c * bwdCnt[nb + t]; }
    }
    if (fillWays === 0 && emptyWays === 0) return -1;
    pFillOut[i] = fillWays / (fillWays + emptyWays);
    forcedOut[i] = emptyWays === 0 ? 1 : fillWays === 0 ? -1 : 0;
  }
  return bwdCnt[start];
}

// Line results repeat heavily across probe branches (most lines are
// unchanged), so cache them by automaton + line bytes. The cache is
// cleared at a fixed size; the sequence of calls is deterministic, so
// clearing never changes results, only speed.
const lineCache = new Map();
let autoSeq = 0;
function lineSolveCached(cells, n, auto) {
  if (auto.id === undefined) auto.id = autoSeq++;
  let key = auto.id + ':';
  for (let i = 0; i < n; i++) key += cells[i] + 1;
  const hit = lineCache.get(key);
  if (hit !== undefined) {
    if (hit === -1) return -1;
    forcedOut.set(hit.forced);
    pFillOut.set(hit.pFill);
    return hit.placements;
  }
  const placements = lineSolve(cells, n, auto);
  if (lineCache.size > 300000) lineCache.clear();
  lineCache.set(key, placements < 0 ? -1 : { forced: Int8Array.from(forcedOut.subarray(0, n)), pFill: Float64Array.from(pFillOut.subarray(0, n)), placements });
  return placements;
}

// ---------- propagation (only the queued lines are re-solved) ----------
function propagate(grid, w, h, rowAutos, colAutos, initRows, initCols) {
  const rowQ = [...initRows];
  const colQ = [...initCols];
  const rowIn = new Uint8Array(h);
  const colIn = new Uint8Array(w);
  for (const r of rowQ) rowIn[r] = 1;
  for (const c of colQ) colIn[c] = 1;
  const line = new Int8Array(Math.max(w, h));
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop();
      rowIn[r] = 0;
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
      if (lineSolveCached(line, w, rowAutos[r]) < 0) return false;
      for (let c = 0; c < w; c++) {
        const v = forcedOut[c];
        if (v !== 0 && grid[r * w + c] === 0) {
          grid[r * w + c] = v;
          if (!colIn[c]) { colIn[c] = 1; colQ.push(c); }
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop();
      colIn[c] = 0;
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
      if (lineSolveCached(line, h, colAutos[c]) < 0) return false;
      for (let r = 0; r < h; r++) {
        const v = forcedOut[r];
        if (v !== 0 && grid[r * w + c] === 0) {
          grid[r * w + c] = v;
          if (!rowIn[r]) { rowIn[r] = 1; rowQ.push(r); }
        }
      }
    }
  }
  return true;
}

// ---------- probing ----------
// Grid must already be propagated. Repeatedly probes candidate cells:
// a branch that contradicts forces the other value; cells forced to the
// same value in both branches are applied. Returns false on contradiction,
// else { branch } where branch (maybe null) is the most constrained probed
// cell with its value order. work.units counts probe branches.
function probe(grid, w, h, rowAutos, colAutos, work) {
  let branch = null;
  for (;;) {
    const rowU = new Int32Array(h);
    const colU = new Int32Array(w);
    let unknowns = 0;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] === 0) { rowU[r]++; colU[c]++; unknowns++; }
      }
    }
    if (unknowns === 0) return { ok: true, branch: null };
    // Score candidates by fill-probability entropy and by how few
    // placements their row/column still have, so probing spends its
    // budget on cells that can actually force deductions.
    const line = new Int8Array(Math.max(w, h));
    const rowPl = new Float64Array(h);
    const colPl = new Float64Array(w);
    const rowP = [];
    const colP = [];
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
      rowPl[r] = lineSolveCached(line, w, rowAutos[r]);
      rowP.push(Float64Array.from(pFillOut.subarray(0, w)));
    }
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
      colPl[c] = lineSolveCached(line, h, colAutos[c]);
      colP.push(Float64Array.from(pFillOut.subarray(0, h)));
    }
    const cands = [];
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] !== 0) continue;
        const p = (rowP[r][c] + colP[c][r]) / 2;
        const entropy = 1 - Math.abs(2 * p - 1);
        const constraint = 1 / (Math.log2(rowPl[r] + 1) + Math.log2(colPl[c] + 1));
        cands.push([entropy * constraint, r, c]);
      }
    }
    cands.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]) || (a[2] - b[2]));
    // One pass probes every candidate against the same grid and collects
    // all forced deductions; they stay valid when applied together, so
    // the pass applies them once instead of restarting per deduction.
    branch = null;
    const deductions = new Map();
    for (const [, r, c] of cands.slice(0, 240)) {
      const pos = r * w + c;
      if (grid[pos] !== 0 || deductions.has(pos)) continue;
      if (work.units > work.budget) break;
      work.units += 2;
      const g1 = Int8Array.from(grid);
      g1[pos] = 1;
      const ok1 = propagate(g1, w, h, rowAutos, colAutos, [r], [c]);
      if (!ok1) { deductions.set(pos, -1); continue; }
      const g2 = Int8Array.from(grid);
      g2[pos] = -1;
      const ok2 = propagate(g2, w, h, rowAutos, colAutos, [r], [c]);
      if (!ok2) { deductions.set(pos, 1); continue; }
      let d1 = 0;
      let d2 = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== 0) continue;
        if (g1[i] !== 0) d1++;
        if (g2[i] !== 0) d2++;
        if (g1[i] !== 0 && g1[i] === g2[i] && !deductions.has(i)) deductions.set(i, g1[i]);
      }
      const key = Math.min(d1, d2) * 100000 + d1 + d2;
      if (branch === null || key > branch.key) {
        branch = { pos, r, c, key, order: d1 >= d2 ? [1, -1] : [-1, 1] };
      }
    }
    if (deductions.size === 0) { if (DEBUG) console.error(`probe unknowns=${unknowns} branch=${branch === null ? -1 : branch.pos}`); return { ok: true, branch }; }
    const rows = new Set();
    const cols = new Set();
    for (const [i, v] of deductions) {
      if (grid[i] === 0) {
        grid[i] = v;
        rows.add(Math.floor(i / w));
        cols.add(i % w);
      } else if (grid[i] !== v) {
        return { ok: false, branch: null };
      }
    }
    if (!propagate(grid, w, h, rowAutos, colAutos, [...rows], [...cols])) return { ok: false, branch: null };
  }
}

// ---------- local search (for puzzles where propagation is weak) ----------
// Min-conflicts over complete grids. A line's cost is the minimum number
// of cell flips that would make it satisfy its clue (DP over the line
// automaton); total cost is the sum over lines, and 0 means solved.
// Forward/backward DP tables per line give every cell's flip delta in
// O(S), so an iteration costs O(n*S). All randomness comes from a seeded
// PRNG and the budget counts iterations, so runs are byte-identical.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function lineTables(cells, n, auto, reuse) {
  const { S, start, transE, transF, accept } = auto;
  const INF = 1e9;
  const fwd = reuse ? reuse.fwd.fill(INF) : new Float64Array((n + 1) * S).fill(INF);
  const bwd = reuse ? reuse.bwd.fill(INF) : new Float64Array((n + 1) * S).fill(INF);
  fwd[start] = 0;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c >= INF) continue;
      const te = transE[s];
      if (te !== -1) { const v = c + (cv !== -1 ? 1 : 0); if (v < fwd[nb + te]) fwd[nb + te] = v; }
      const tf = transF[s];
      if (tf !== -1) { const v = c + (cv !== 1 ? 1 : 0); if (v < fwd[nb + tf]) fwd[nb + tf] = v; }
    }
  }
  for (let s = 0; s < S; s++) if (accept[s]) bwd[n * S + s] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    for (let s = 0; s < S; s++) {
      let best = INF;
      const te = transE[s];
      if (te !== -1 && bwd[nb + te] < INF) best = Math.min(best, (cv !== -1 ? 1 : 0) + bwd[nb + te]);
      const tf = transF[s];
      if (tf !== -1 && bwd[nb + tf] < INF) best = Math.min(best, (cv !== 1 ? 1 : 0) + bwd[nb + tf]);
      bwd[base + s] = best;
    }
  }
  return { fwd, bwd, cost: bwd[start] };
}

// Cost of this line if cell i were forced to value v (1 filled, -1 empty).
function lineCostWith(tables, cells, n, auto, i, v) {
  const { S, transE, transF } = auto;
  const base = i * S;
  const nb = (i + 1) * S;
  const add = cells[i] !== v ? 1 : 0;
  let best = 1e9;
  for (let s = 0; s < S; s++) {
    const c = tables.fwd[base + s];
    if (c >= 1e9) continue;
    const t = v === 1 ? transF[s] : transE[s];
    if (t !== -1 && tables.bwd[nb + t] < 1e9) best = Math.min(best, c + add + tables.bwd[nb + t]);
  }
  return best;
}

// Change in this line's cost when cell i (currently cur) is flipped:
// placements keeping cur gain one flip, placements with -cur lose one.
function lineFlipDelta(tables, cells, n, auto, i, cur) {
  const keep = lineCostWith(tables, cells, n, auto, i, cur) + 1;
  const flip = lineCostWith(tables, cells, n, auto, i, -cur) - 1;
  return Math.min(keep, flip) - tables.cost;
}

function localSearch(puzzle, rowAutos, colAutos, iterBudget) {
  const { w, h } = puzzle;
  const line = new Int8Array(Math.max(w, h));
  // Initial grid: each row gets the placement that best matches the
  // columns' fill probabilities on an empty grid.
  const colP = [];
  for (let c = 0; c < w; c++) {
    line.fill(0, 0, h);
    lineSolve(line, h, colAutos[c]);
    colP.push(Float64Array.from(pFillOut.subarray(0, h)));
  }
  const initGrid = () => {
    const g = new Int8Array(w * h).fill(-1);
    for (let r = 0; r < h; r++) {
      const auto = rowAutos[r];
      const { S, start, transE, transF, accept } = auto;
      const INF = 1e18;
      const dp = new Float64Array((w + 1) * S).fill(INF);
      const par = new Int16Array((w + 1) * S).fill(-1);
      dp[start] = 0;
      for (let i = 0; i < w; i++) {
        const p = colP[i][r];
        for (let s = 0; s < S; s++) {
          const cst = dp[i * S + s];
          if (cst >= INF) continue;
          const te = transE[s];
          if (te !== -1 && cst + p < dp[(i + 1) * S + te]) { dp[(i + 1) * S + te] = cst + p; par[(i + 1) * S + te] = s; }
          const tf = transF[s];
          if (tf !== -1 && cst + (1 - p) < dp[(i + 1) * S + tf]) { dp[(i + 1) * S + tf] = cst + (1 - p); par[(i + 1) * S + tf] = s; }
        }
      }
      let s = -1;
      let best = INF;
      for (let k = 0; k < S; k++) if (accept[k] && dp[w * S + k] < best) { best = dp[w * S + k]; s = k; }
      for (let i = w - 1; i >= 0 && s !== -1; i--) {
        const p = par[(i + 1) * S + s];
        g[r * w + i] = transF[p] === s && transE[p] !== s ? 1 : transE[p] === s && transF[p] !== s ? -1 : (colP[i][r] >= 0.5 ? 1 : -1);
        s = p;
      }
    }
    return g;
  };

  let iters = 0;
  let restart = 0;
  let bestGrid = null;
  let bestCost = Infinity;
  while (iters < iterBudget) {
    const rand = mulberry32(0x9e3779b9 ^ (w * 65536 + h) ^ Math.imul(restart + 1, 7919));
    const grid = restart === 0 ? initGrid() : Int8Array.from(bestGrid);
    if (restart > 0) {
      // Perturb the best grid found so far.
      const flips = Math.max(4, Math.floor(w * h * 0.06));
      for (let k = 0; k < flips; k++) {
        const pos = Math.floor(rand() * w * h);
        grid[pos] = -grid[pos];
      }
    }
    const rowTab = [];
    const colTab = [];
    const rowCost = new Float64Array(h);
    const colCost = new Float64Array(w);
    let total = 0;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
      rowTab[r] = lineTables(line, w, rowAutos[r], rowTab[r]);
      rowCost[r] = rowTab[r].cost;
      total += rowCost[r];
    }
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
      colTab[c] = lineTables(line, h, colAutos[c], colTab[c]);
      colCost[c] = colTab[c].cost;
      total += colCost[c];
    }
    // Block moves: re-choose a whole row/column placement by DP, costing
    // each cell by the exact flip delta of the perpendicular line. This
    // makes the line valid while disturbing the crossing lines least.
    const flipDelta = (tab, auto, i, cur) => {
      const { S, transE, transF } = auto;
      const base = i * S;
      const nb = (i + 1) * S;
      const costWith = (v) => {
        const add = cur !== v ? 1 : 0;
        let best = 1e9;
        for (let s = 0; s < S; s++) {
          const c = tab.fwd[base + s];
          if (c >= 1e9) continue;
          const t = v === 1 ? transF[s] : transE[s];
          if (t !== -1 && tab.bwd[nb + t] < 1e9) best = Math.min(best, c + add + tab.bwd[nb + t]);
        }
        return best;
      };
      return Math.min(costWith(cur) + 1, costWith(-cur) - 1) - tab.cost;
    };
    const improveLine = (isRow, idx) => {
      const n = isRow ? w : h;
      const auto = isRow ? rowAutos[idx] : colAutos[idx];
      const { S, start, transE, transF, accept } = auto;
      const curVal = (i) => (isRow ? grid[idx * w + i] : grid[i * w + idx]);
      const flipCost = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const cur = curVal(i);
        flipCost[i] = isRow
          ? flipDelta(colTab[i], colAutos[i], idx, cur)
          : flipDelta(rowTab[i], rowAutos[i], idx, cur);
      }
      const INF = 1e18;
      const dp = new Float64Array((n + 1) * S).fill(INF);
      const par = new Int16Array((n + 1) * S).fill(-1);
      dp[start] = 0;
      for (let i = 0; i < n; i++) {
        const cur = curVal(i);
        for (let s = 0; s < S; s++) {
          const cst = dp[i * S + s];
          if (cst >= INF) continue;
          const te = transE[s];
          if (te !== -1) { const v = cst + (cur === -1 ? 0 : flipCost[i]); if (v < dp[(i + 1) * S + te]) { dp[(i + 1) * S + te] = v; par[(i + 1) * S + te] = s; } }
          const tf = transF[s];
          if (tf !== -1) { const v = cst + (cur === 1 ? 0 : flipCost[i]); if (v < dp[(i + 1) * S + tf]) { dp[(i + 1) * S + tf] = v; par[(i + 1) * S + tf] = s; } }
        }
      }
      let s = -1;
      let best = INF;
      for (let k = 0; k < S; k++) if (accept[k] && dp[n * S + k] < best) { best = dp[n * S + k]; s = k; }
      if (s === -1) return false;
      const lineCost = isRow ? rowCost[idx] : colCost[idx];
      if (best - lineCost >= -1e-9) return false;
      const placement = new Int8Array(n);
      for (let i = n - 1; i >= 0; i--) {
        const p = par[(i + 1) * S + s];
        placement[i] = transF[p] === s ? 1 : -1;
        s = p;
      }
      const changed = [];
      for (let i = 0; i < n; i++) {
        const pos = isRow ? idx * w + i : i * w + idx;
        if (grid[pos] !== placement[i]) { grid[pos] = placement[i]; changed.push(i); }
      }
      if (isRow) {
        for (let c = 0; c < w; c++) line[c] = grid[idx * w + c];
        rowTab[idx] = lineTables(line, w, rowAutos[idx], rowTab[idx]);
        rowCost[idx] = rowTab[idx].cost;
        for (const c of changed) {
          for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
          colTab[c] = lineTables(line, h, colAutos[c], colTab[c]);
          colCost[c] = colTab[c].cost;
        }
      } else {
        for (let r = 0; r < h; r++) line[r] = grid[r * w + idx];
        colTab[idx] = lineTables(line, h, colAutos[idx], colTab[idx]);
        colCost[idx] = colTab[idx].cost;
        for (const r of changed) {
          for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
          rowTab[r] = lineTables(line, w, rowAutos[r], rowTab[r]);
          rowCost[r] = rowTab[r].cost;
        }
      }
      total = 0;
      for (let r = 0; r < h; r++) total += rowCost[r];
      for (let c = 0; c < w; c++) total += colCost[c];
      return true;
    };
    const improveSweep = () => {
      let any = false;
      for (let r = 0; r < h && total > 0; r++) if (improveLine(true, r)) any = true;
      for (let c = 0; c < w && total > 0; c++) if (improveLine(false, c)) any = true;
      return any;
    };
    while (total > 0 && iters < iterBudget && improveSweep()) iters += w + h;
    const tabu = new Int32Array(w * h).fill(-1e9);
    const pLine = new Int8Array(Math.max(w, h));
    let sinceImprove = 0;
    let localBest = total;
    let localBestGrid = Int8Array.from(grid);
    // Annealing over single flips: exact per-cell flip deltas are
    // maintained incrementally, so proposals are cheap and only accepted
    // flips pay for refreshing the two crossing lines.
    const rowDelta = new Float64Array(w * h);
    const colDelta = new Float64Array(w * h);
    const refreshRowDelta = (r) => {
      for (let c = 0; c < w; c++) rowDelta[r * w + c] = flipDelta(rowTab[r], rowAutos[r], c, grid[r * w + c]);
    };
    const refreshColDelta = (c) => {
      for (let r = 0; r < h; r++) colDelta[r * w + c] = flipDelta(colTab[c], colAutos[c], r, grid[r * w + c]);
    };
    for (let r = 0; r < h; r++) refreshRowDelta(r);
    for (let c = 0; c < w; c++) refreshColDelta(c);
    while (iters < iterBudget && total > 0 && sinceImprove < 60000) {
      iters++;
      sinceImprove++;
      const temp = 1.6 * Math.pow(0.02 / 1.6, iters / iterBudget);
      let pickRow = true;
      let pickIdx = 0;
      let draw = rand() * total;
      let picked = false;
      for (let r = 0; r < h; r++) {
        if (draw < rowCost[r]) { pickRow = true; pickIdx = r; picked = true; break; }
        draw -= rowCost[r];
      }
      if (!picked) {
        for (let c = 0; c < w; c++) {
          if (draw < colCost[c]) { pickRow = false; pickIdx = c; picked = true; break; }
          draw -= colCost[c];
        }
      }
      if (!picked) continue;
      const n = pickRow ? w : h;
      let bestCell = -1;
      let bestDelta = Infinity;
      const samples = Math.min(n, 16);
      for (let s = 0; s < samples; s++) {
        const i = Math.floor(rand() * n);
        const r = pickRow ? pickIdx : i;
        const c = pickRow ? i : pickIdx;
        const pos = r * w + c;
        const delta = rowDelta[pos] + colDelta[pos];
        if (delta < bestDelta) { bestDelta = delta; bestCell = i; }
      }
      if (bestCell === -1) continue;
      if (bestDelta > 0 && rand() >= Math.exp(-bestDelta / temp)) continue;
      const r = pickRow ? pickIdx : bestCell;
      const c = pickRow ? bestCell : pickIdx;
      grid[r * w + c] = -grid[r * w + c];
      total += bestDelta;
      for (let k = 0; k < w; k++) line[k] = grid[r * w + k];
      rowTab[r] = lineTables(line, w, rowAutos[r], rowTab[r]);
      rowCost[r] = rowTab[r].cost;
      for (let k = 0; k < h; k++) line[k] = grid[k * w + c];
      colTab[c] = lineTables(line, h, colAutos[c], colTab[c]);
      colCost[c] = colTab[c].cost;
      refreshRowDelta(r);
      refreshColDelta(c);
      if (iters % 5000 === 0) {
        total = 0;
        for (let rr = 0; rr < h; rr++) total += rowCost[rr];
        for (let cc = 0; cc < w; cc++) total += colCost[cc];
      }
      if (total < localBest) { localBest = total; localBestGrid = Int8Array.from(grid); sinceImprove = 0; }
    }
    if (localBest < total) { grid.set(localBestGrid); total = localBest; }
    while (total > 0 && iters < iterBudget && improveSweep()) iters += w + h;
    if (total === 0) return { grid, bestGrid: grid, bestCost: 0, iters };
    if (total < bestCost) { bestCost = total; bestGrid = Int8Array.from(grid); }
    restart++;
  }
  return { grid: null, bestGrid, bestCost, iters };
}

// ---------- placement branching ----------
// Enumerate up to `cap` placements of a line consistent with its cells.
function enumeratePlacements(cells, n, auto, cap) {
  const { start, transE, transF, accept } = auto;
  const out = [];
  const cur = new Int8Array(n);
  const rec = (i, s) => {
    if (out.length > cap) return;
    if (i === n) {
      if (accept[s]) out.push(Int8Array.from(cur));
      return;
    }
    const cv = cells[i];
    if (cv !== 1) { const t = transE[s]; if (t !== -1) { cur[i] = -1; rec(i + 1, t); } }
    if (cv !== -1) { const t = transF[s]; if (t !== -1) { cur[i] = 1; rec(i + 1, t); } }
  };
  rec(0, start);
  return out;
}

// Pick the line with the fewest placements among the most constrained
// lines; branch over its placements when there are few enough.
function pickPlacementBranch(grid, w, h, rowAutos, colAutos, guide) {
  const cands = [];
  for (let r = 0; r < h; r++) {
    let u = 0;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === 0) u++;
    if (u > 0) cands.push({ isRow: true, idx: r, u });
  }
  for (let c = 0; c < w; c++) {
    let u = 0;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === 0) u++;
    if (u > 0) cands.push({ isRow: false, idx: c, u });
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => (a.u - b.u) || ((a.isRow ? 0 : 1) - (b.isRow ? 0 : 1)) || (a.idx - b.idx));
  const line = new Int8Array(Math.max(w, h));
  let best = null;
  for (const cand of cands) {
    const n = cand.isRow ? w : h;
    const auto = cand.isRow ? rowAutos[cand.idx] : colAutos[cand.idx];
    for (let i = 0; i < n; i++) line[i] = cand.isRow ? grid[cand.idx * w + i] : grid[i * w + cand.idx];
    const placements = lineSolveCached(line, n, auto);
    if (placements < 0) continue;
    if (best === null || placements < best.placements) {
      best = {
        ...cand, n, auto, placements,
        cells: Int8Array.from(line.subarray(0, n)),
        pFill: Float64Array.from(pFillOut.subarray(0, n)),
      };
    }
  }
  if (best === null || best.placements > 256) return null;
  const list = enumeratePlacements(best.cells, best.n, best.auto, 256);
  if (list.length === 0 || list.length > 256) return null;
  const scored = list.map((p) => {
    let s = 0;
    for (let i = 0; i < best.n; i++) {
      if (guide !== null) {
        const gv = best.isRow ? guide[best.idx * w + i] : guide[i * w + best.idx];
        s += p[i] === gv ? 1 : 0;
      } else {
        s += p[i] === 1 ? best.pFill[i] : 1 - best.pFill[i];
      }
    }
    return { p, s };
  });
  scored.sort((a, b) => (b.s - a.s) || (a.p.join(',') < b.p.join(',') ? -1 : 1));
  return { isRow: best.isRow, idx: best.idx, n: best.n, placements: scored.map((x) => x.p) };
}

// ---------- belief-propagation decimation ----------
// Repeatedly fix the cell whose row/column placement probabilities agree
// most strongly, propagate, and restart with different tie-breaking on
// contradiction. Counted restarts keep the run deterministic.
function decimate(puzzle, rowAutos, colAutos, root, restarts) {
  const { w, h } = puzzle;
  const line = new Int8Array(Math.max(w, h));
  const rowP = new Float64Array(w * h);
  const colP = new Float64Array(w * h);
  for (let restart = 0; restart < restarts; restart++) {
    const rand = mulberry32(0x51ed ^ (w * 65536 + h) ^ Math.imul(restart + 1, 2654435761));
    const grid = Int8Array.from(root);
    let ok = true;
    for (let iter = 0; iter <= w * h; iter++) {
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
        if (lineSolveCached(line, w, rowAutos[r]) < 0) { ok = false; break; }
        rowP.set(pFillOut.subarray(0, w), r * w);
      }
      if (!ok) break;
      for (let c = 0; c < w; c++) {
        for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
        if (lineSolveCached(line, h, colAutos[c]) < 0) { ok = false; break; }
        for (let r = 0; r < h; r++) colP[c * h + r] = pFillOut[r];
      }
      if (!ok) break;
      const cands = [];
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          const pos = r * w + c;
          if (grid[pos] !== 0) continue;
          const pr = Math.min(1 - 1e-6, Math.max(1e-6, rowP[pos]));
          const pc = Math.min(1 - 1e-6, Math.max(1e-6, colP[c * h + r]));
          const odds = (pr / (1 - pr)) * (pc / (1 - pc));
          const p = odds / (1 + odds);
          cands.push([Math.abs(2 * p - 1), pos, p]);
        }
      }
      if (cands.length === 0) return grid;
      cands.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
      const top = Math.min(30, cands.length);
      const [, pos, p] = cands[Math.floor(Math.pow(rand(), 2) * top)];
      grid[pos] = p >= 0.5 ? 1 : -1;
      if (!propagate(grid, w, h, rowAutos, colAutos, [Math.floor(pos / w)], [pos % w])) break;
    }
  }
  return null;
}

// Best-first search over propagated partial grids, scored by remaining
// unknowns plus disagreement with the local-search guide.
function bestFirst(puzzle, rowAutos, colAutos, root, guide, maxExpansions) {
  const { w, h } = puzzle;
  const line = new Int8Array(Math.max(w, h));
  const scoreOf = (grid) => {
    let unknowns = 0;
    let disagree = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === 0) unknowns++;
      else if (guide !== null && grid[i] !== guide[i]) disagree++;
    }
    return unknowns + 5 * disagree;
  };
  const heap = [{ grid: Int8Array.from(root), score: scoreOf(root) }];
  const push = (node) => {
    heap.push(node);
    let i = heap.length - 1;
    while (i > 0) {
      const p = Math.floor((i - 1) / 2);
      if (heap[p].score <= heap[i].score) break;
      [heap[p], heap[i]] = [heap[i], heap[p]];
      i = p;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && heap[l].score < heap[m].score) m = l;
        if (r < heap.length && heap[r].score < heap[m].score) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]];
        i = m;
      }
    }
    return top;
  };
  let expansions = 0;
  while (heap.length > 0 && expansions < maxExpansions) {
    const { grid } = pop();
    expansions++;
    const rowPl = new Float64Array(h);
    const colPl = new Float64Array(w);
    const rowP = [];
    const colP = [];
    let bad = false;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
      rowPl[r] = lineSolveCached(line, w, rowAutos[r]);
      if (rowPl[r] < 0) { bad = true; break; }
      rowP.push(Float64Array.from(pFillOut.subarray(0, w)));
    }
    if (bad) continue;
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
      colPl[c] = lineSolveCached(line, h, colAutos[c]);
      if (colPl[c] < 0) { bad = true; break; }
      colP.push(Float64Array.from(pFillOut.subarray(0, h)));
    }
    if (bad) continue;
    let pos = -1;
    let bestScore = -1;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] !== 0) continue;
        const p = (rowP[r][c] + colP[c][r]) / 2;
        const entropy = 1 - Math.abs(2 * p - 1);
        const score = entropy / (Math.log2(rowPl[r] + 1) + Math.log2(colPl[c] + 1));
        if (score > bestScore) { bestScore = score; pos = r * w + c; }
      }
    }
    if (pos === -1) return grid;
    const r = Math.floor(pos / w);
    const c = pos % w;
    const order = guide !== null ? [guide[pos], -guide[pos]] : [1, -1];
    for (const v of order) {
      const child = Int8Array.from(grid);
      child[pos] = v;
      if (propagate(child, w, h, rowAutos, colAutos, [r], [c])) push({ grid: child, score: scoreOf(child) });
    }
  }
  return null;
}

// Weighted line marginals: placement weights come from per-cell logits.
function weightedMarginals(cells, logits, n, auto, outP) {
  const { S, start, transE, transF, accept } = auto;
  const fwd = new Float64Array((n + 1) * S);
  const bwd = new Float64Array((n + 1) * S);
  fwd[start] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    const wE = cv === 1 ? 0 : 1;
    const wF = cv === -1 ? 0 : Math.exp(Math.max(-8, Math.min(8, logits[i])));
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c === 0) continue;
      const te = transE[s];
      if (te !== -1 && wE > 0) { fwd[nb + te] += c * wE; sum += c * wE; }
      const tf = transF[s];
      if (tf !== -1 && wF > 0) { fwd[nb + tf] += c * wF; sum += c * wF; }
    }
    if (sum === 0) return false;
    for (let s = 0; s < S; s++) fwd[nb + s] /= sum;
  }
  let bsum = 0;
  for (let s = 0; s < S; s++) if (accept[s]) { bwd[n * S + s] = 1; bsum += 1; }
  if (bsum === 0) return false;
  for (let s = 0; s < S; s++) bwd[n * S + s] /= bsum;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    const wE = cv === 1 ? 0 : 1;
    const wF = cv === -1 ? 0 : Math.exp(Math.max(-8, Math.min(8, logits[i])));
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const te = transE[s];
      if (te !== -1 && wE > 0) v += wE * bwd[nb + te];
      const tf = transF[s];
      if (tf !== -1 && wF > 0) v += wF * bwd[nb + tf];
      bwd[base + s] = v;
      sum += v;
    }
    if (sum === 0) return false;
    for (let s = 0; s < S; s++) bwd[base + s] /= sum;
  }
  for (let i = 0; i < n; i++) {
    const base = i * S;
    const nb = (i + 1) * S;
    const cv = cells[i];
    if (cv !== 0) { outP[i] = cv === 1 ? 1 : 0; continue; }
    const wF = Math.exp(Math.max(-8, Math.min(8, logits[i])));
    let fill = 0;
    let empty = 0;
    for (let s = 0; s < S; s++) {
      const c = fwd[base + s];
      if (c === 0) continue;
      const te = transE[s];
      if (te !== -1) empty += c * bwd[nb + te];
      const tf = transF[s];
      if (tf !== -1) fill += c * wF * bwd[nb + tf];
    }
    outP[i] = fill + empty === 0 ? 0.5 : fill / (fill + empty);
  }
  return true;
}

function bpDecimate(puzzle, rowAutos, colAutos, root, restarts) {
  const { w, h } = puzzle;
  const line = new Int8Array(Math.max(w, h));
  const logits = new Float64Array(Math.max(w, h));
  const tmpP = new Float64Array(Math.max(w, h));
  const solvedByP = (grid, p) => {
    const g = new Int8Array(w * h);
    for (let i = 0; i < g.length; i++) g[i] = grid[i] !== 0 ? grid[i] : (p[i] >= 0.5 ? 1 : -1);
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) line[c] = g[r * w + c];
      if (lineTables(line, w, rowAutos[r]).cost !== 0) return null;
    }
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) line[r] = g[r * w + c];
      if (lineTables(line, h, colAutos[c]).cost !== 0) return null;
    }
    return g;
  };
  for (let restart = 0; restart < restarts; restart++) {
    const rand = mulberry32(0xbeef ^ (w * 65536 + h) ^ Math.imul(restart + 1, 2246822519));
    const grid = Int8Array.from(root);
    const p = new Float64Array(w * h).fill(0.5);
    let ok = true;
    for (let batch = 0; batch < 200 && ok; batch++) {
      for (let it = 0; it < 30; it++) {
        for (let r = 0; r < h; r++) {
          for (let c = 0; c < w; c++) {
            line[c] = grid[r * w + c];
            const pp = Math.min(1 - 1e-6, Math.max(1e-6, p[r * w + c]));
            logits[c] = Math.log(pp / (1 - pp)) + (restart === 0 ? 0 : (rand() - 0.5) * 0.02);
          }
          if (!weightedMarginals(line, logits, w, rowAutos[r], tmpP)) { ok = false; break; }
          for (let c = 0; c < w; c++) {
            const pos = r * w + c;
            p[pos] = grid[pos] !== 0 ? (grid[pos] === 1 ? 1 : 0) : 0.7 * tmpP[c] + 0.3 * p[pos];
          }
        }
        if (!ok) break;
        for (let c = 0; c < w; c++) {
          for (let r = 0; r < h; r++) {
            line[r] = grid[r * w + c];
            const pp = Math.min(1 - 1e-6, Math.max(1e-6, p[r * w + c]));
            logits[r] = Math.log(pp / (1 - pp));
          }
          if (!weightedMarginals(line, logits, h, colAutos[c], tmpP)) { ok = false; break; }
          for (let r = 0; r < h; r++) {
            const pos = r * w + c;
            p[pos] = grid[pos] !== 0 ? (grid[pos] === 1 ? 1 : 0) : 0.7 * tmpP[r] + 0.3 * p[pos];
          }
        }
        if (!ok) break;
      }
      if (!ok) break;
      const sol = solvedByP(grid, p);
      if (sol !== null) return sol;
      const cands = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === 0) cands.push([Math.abs(2 * p[i] - 1), i]);
      if (cands.length === 0) return grid;
      cands.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
      let fixCount = cands.filter(([conf]) => conf > 0.96).length;
      fixCount = Math.max(1, Math.min(50, fixCount === 0 ? 10 : fixCount));
      const rows = new Set();
      const cols = new Set();
      for (let k = 0; k < fixCount; k++) {
        const pos = cands[k][1];
        grid[pos] = p[pos] >= 0.5 ? 1 : -1;
        rows.add(Math.floor(pos / w));
        cols.add(pos % w);
      }
      if (!propagate(grid, w, h, rowAutos, colAutos, [...rows], [...cols])) break;
    }
  }
  return null;
}

function bpProbabilities(puzzle, rowAutos, colAutos, root, iterations) {
  const { w, h } = puzzle;
  const line = new Int8Array(Math.max(w, h));
  const logits = new Float64Array(Math.max(w, h));
  const tmpP = new Float64Array(Math.max(w, h));
  const p = new Float64Array(w * h).fill(0.5);
  for (let i = 0; i < p.length; i++) if (root[i] !== 0) p[i] = root[i] === 1 ? 1 : 0;
  for (let it = 0; it < iterations; it++) {
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        line[c] = root[r * w + c];
        const pp = Math.min(1 - 1e-6, Math.max(1e-6, p[r * w + c]));
        logits[c] = Math.log(pp / (1 - pp));
      }
      if (!weightedMarginals(line, logits, w, rowAutos[r], tmpP)) return p;
      for (let c = 0; c < w; c++) {
        const pos = r * w + c;
        p[pos] = root[pos] !== 0 ? (root[pos] === 1 ? 1 : 0) : 0.7 * tmpP[c] + 0.3 * p[pos];
      }
    }
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) {
        line[r] = root[r * w + c];
        const pp = Math.min(1 - 1e-6, Math.max(1e-6, p[r * w + c]));
        logits[r] = Math.log(pp / (1 - pp));
      }
      if (!weightedMarginals(line, logits, h, colAutos[c], tmpP)) return p;
      for (let r = 0; r < h; r++) {
        const pos = r * w + c;
        p[pos] = root[pos] !== 0 ? (root[pos] === 1 ? 1 : 0) : 0.7 * tmpP[r] + 0.3 * p[pos];
      }
    }
  }
  return p;
}

// Beam search assigning rows top to bottom. Column automaton forward
// distributions are carried in each state; row placements are sampled
// from the column marginals and states are scored by column likelihood.
function beamSearch(puzzle, rowAutos, colAutos, beamWidth, samplesPerState) {
  const { w, h } = puzzle;
  const rand = mulberry32(0xbe57 ^ (w * 65536 + h));
  const colBwd = colAutos.map((auto) => {
    const { S, transE, transF, accept } = auto;
    const bwd = new Float64Array((h + 1) * S);
    for (let s = 0; s < S; s++) if (accept[s]) bwd[h * S + s] = 1;
    for (let r = h - 1; r >= 0; r--) {
      for (let s = 0; s < S; s++) {
        let v = 0;
        const te = transE[s];
        if (te !== -1) v += bwd[(r + 1) * S + te];
        const tf = transF[s];
        if (tf !== -1) v += bwd[(r + 1) * S + tf];
        bwd[r * S + s] = v;
      }
    }
    return bwd;
  });
  const colScore = (fwd, r) => {
    let score = 0;
    for (let c = 0; c < w; c++) {
      const auto = colAutos[c];
      const bwd = colBwd[c];
      let total = 0;
      for (let s = 0; s < auto.S; s++) total += fwd[c][s] * bwd[r * auto.S + s];
      if (total <= 0) return -Infinity;
      score += Math.log(total);
    }
    return score;
  };
  const sampleRow = (r, p) => {
    const auto = rowAutos[r];
    const { S, start, transE, transF, accept } = auto;
    const bwd = new Float64Array((w + 1) * S);
    for (let s = 0; s < S; s++) if (accept[s]) bwd[w * S + s] = 1;
    for (let i = w - 1; i >= 0; i--) {
      const pc = Math.min(1 - 1e-6, Math.max(1e-6, p[i]));
      for (let s = 0; s < S; s++) {
        let v = 0;
        const te = transE[s];
        if (te !== -1) v += (1 - pc) * bwd[(i + 1) * S + te];
        const tf = transF[s];
        if (tf !== -1) v += pc * bwd[(i + 1) * S + tf];
        bwd[i * S + s] = v;
      }
    }
    if (bwd[start] <= 0) return null;
    const placement = new Int8Array(w);
    let s = start;
    for (let i = 0; i < w; i++) {
      const pc = Math.min(1 - 1e-6, Math.max(1e-6, p[i]));
      const te = transE[s];
      const tf = transF[s];
      const we = te === -1 ? 0 : (1 - pc) * bwd[(i + 1) * S + te];
      const wf = tf === -1 ? 0 : pc * bwd[(i + 1) * S + tf];
      if (we + wf <= 0) return null;
      if (rand() * (we + wf) < wf) { placement[i] = 1; s = tf; } else { placement[i] = -1; s = te; }
    }
    return accept[s] ? placement : null;
  };
  let beam = [{
    grid: new Int8Array(w * h),
    fwd: colAutos.map((auto) => { const f = new Float64Array(auto.S); f[auto.start] = 1; return f; }),
    score: 0,
  }];
  beam[0].score = colScore(beam[0].fwd, 0);
  for (let r = 0; r < h; r++) {
    const next = [];
    let sampleNull = 0;
    let invalidCol = 0;
    let scoreBad = 0;
    for (const state of beam) {
      const p = new Float64Array(w);
      let bad = false;
      for (let c = 0; c < w; c++) {
        const auto = colAutos[c];
        const bwd = colBwd[c];
        let total = 0;
        let fill = 0;
        for (let s = 0; s < auto.S; s++) {
          const f = state.fwd[c][s];
          if (f === 0) continue;
          total += f * bwd[r * auto.S + s];
          const tf = auto.transF[s];
          if (tf !== -1) fill += f * bwd[(r + 1) * auto.S + tf];
        }
        if (total <= 0) { bad = true; break; }
        p[c] = fill / total;
      }
      if (bad) continue;
      const seen = new Set();
      for (let k = 0; k < samplesPerState; k++) {
        const placement = sampleRow(r, p);
        if (placement === null) { sampleNull++; continue; }
        const key = placement.join(',');
        if (seen.has(key)) continue;
        seen.add(key);
        const fwd = [];
        let valid = true;
        for (let c = 0; c < w; c++) {
          const auto = colAutos[c];
          const nf = new Float64Array(auto.S);
          let sum = 0;
          for (let s = 0; s < auto.S; s++) {
            const f = state.fwd[c][s];
            if (f === 0) continue;
            const t = placement[c] === 1 ? auto.transF[s] : auto.transE[s];
            if (t !== -1) { nf[t] += f; sum += f; }
          }
          if (sum <= 0) { valid = false; break; }
          fwd.push(nf);
        }
        if (!valid) { invalidCol++; continue; }
        const score = colScore(fwd, r + 1);
        if (!Number.isFinite(score)) { scoreBad++; continue; }
        const grid = Int8Array.from(state.grid);
        for (let c = 0; c < w; c++) grid[r * w + c] = placement[c];
        next.push({ grid, fwd, score });
      }
    }
    if (next.length === 0) { if (DEBUG) console.error(`beam died row=${r} sampleNull=${sampleNull} invalidCol=${invalidCol} scoreBad=${scoreBad}`); return null; }
    next.sort((a, b) => b.score - a.score);
    beam = next.slice(0, beamWidth);
    if (DEBUG) console.error(`beam row=${r} candidates=${next.length} beam=${beam.length} best=${beam[0].score}`);
  }
  for (const state of beam) {
    let ok = true;
    const line = new Int8Array(Math.max(w, h));
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) line[r] = state.grid[r * w + c];
      if (lineTables(line, h, colAutos[c]).cost !== 0) { ok = false; break; }
    }
    if (ok) return state.grid;
  }
  return null;
}

// ---------- search ----------
function solve(puzzle, workBudget) {
  const { w, h, rowClues, colClues } = puzzle;
  const rowAutos = rowClues.map(automaton);
  const colAutos = colClues.map(automaton);
  const allRows = Array.from({ length: h }, (_, i) => i);
  const allCols = Array.from({ length: w }, (_, i) => i);
  const root = new Int8Array(w * h);
  if (!propagate(root, w, h, rowAutos, colAutos, allRows, allCols)) {
    return { grid: root, units: 0, solved: false };
  }
  // When line propagation leaves most cells unknown, probing deduces
  // almost nothing and search explodes; local search handles those
  // puzzles far better. Try it first there, search as the fallback.
  let rootUnknown = 0;
  for (const v of root) if (v === 0) rootUnknown++;
  if (DEBUG) console.error(`root ${w}x${h} unknown=${rootUnknown}/${w * h} budget=${workBudget}`);
  let guide = null;
  let bpGuide = null;
  let bpCost = Infinity;
  let seed = root;
  if (rootUnknown > w * h * 0.5) {
    const localBudget = w * h > 3000 ? Math.floor(workBudget / 6) : Math.floor(workBudget / 3);
    const ls = localSearch(puzzle, rowAutos, colAutos, localBudget);
    if (DEBUG) console.error(`local solved=${ls.grid !== null} bestCost=${ls.bestCost} iters=${ls.iters}`);
    if (ls.grid !== null) return { grid: ls.grid, units: ls.iters, solved: true };
    if (ls.bestGrid !== null) {
      // Fix the cells of lines the local search already satisfies, then
      // let search finish the rest, trying the guide's values first.
      guide = bpGuide !== null && bpCost < ls.bestCost ? bpGuide : ls.bestGrid;
      const line = new Int8Array(Math.max(w, h));
      const rowOk = new Uint8Array(h);
      const colOk = new Uint8Array(w);
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) line[c] = guide[r * w + c];
        rowOk[r] = lineTables(line, w, rowAutos[r]).cost === 0 ? 1 : 0;
      }
      for (let c = 0; c < w; c++) {
        for (let r = 0; r < h; r++) line[r] = guide[r * w + c];
        colOk[c] = lineTables(line, h, colAutos[c]).cost === 0 ? 1 : 0;
      }
      const seeded = Int8Array.from(root);
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          if (rowOk[r] && colOk[c]) seeded[r * w + c] = guide[r * w + c];
        }
      }
      if (w * h <= 3000 && propagate(seeded, w, h, rowAutos, colAutos, allRows, allCols)) seed = seeded;
    }
  }
  const work = { units: 0, budget: w * h > 3000 ? 32000 : workBudget };
  let exhausted = false;
  let dfsRand = mulberry32(12345);
  const dfs = (grid, initRows, initCols, depth) => {
    if (exhausted) return null;
    work.units++;
    if (work.units > work.budget || depth > 4000) { exhausted = true; return null; }
    if (!propagate(grid, w, h, rowAutos, colAutos, initRows, initCols)) return null;
    const pr = probe(grid, w, h, rowAutos, colAutos, work);
    if (!pr.ok) return null;
    const pb = pickPlacementBranch(grid, w, h, rowAutos, colAutos, guide);
    if (pb !== null) {
      for (const p of pb.placements) {
        const next = Int8Array.from(grid);
        const rows = [];
        const cols = [];
        for (let i = 0; i < pb.n; i++) {
          const pos = pb.isRow ? pb.idx * w + i : i * w + pb.idx;
          if (next[pos] === 0) {
            next[pos] = p[i];
            if (pb.isRow) cols.push(i); else rows.push(i);
          }
        }
        const out = dfs(next, rows, cols, depth + 1);
        if (out !== null) return out;
        if (exhausted) return null;
      }
      return null;
    }
    let branch = pr.branch;
    if (branch === null) {
      // Branch on the cell whose row/column placement probabilities are
      // most uncertain in the most constrained lines.
      const line = new Int8Array(Math.max(w, h));
      const rowPl = new Float64Array(h);
      const colPl = new Float64Array(w);
      const rowP = [];
      const colP = [];
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) line[c] = grid[r * w + c];
        rowPl[r] = lineSolveCached(line, w, rowAutos[r]);
        rowP.push(Float64Array.from(pFillOut.subarray(0, w)));
      }
      for (let c = 0; c < w; c++) {
        for (let r = 0; r < h; r++) line[r] = grid[r * w + c];
        colPl[c] = lineSolveCached(line, h, colAutos[c]);
        colP.push(Float64Array.from(pFillOut.subarray(0, h)));
      }
      let pos = -1;
      if (w * h > 3000) {
        const cands = [];
        for (let r = 0; r < h; r++) {
          for (let c = 0; c < w; c++) {
            if (grid[r * w + c] !== 0) continue;
            const p = (rowP[r][c] + colP[c][r]) / 2;
            const entropy = 1 - Math.abs(2 * p - 1);
            const score = entropy / (Math.log2(rowPl[r] + 1) + Math.log2(colPl[c] + 1));
            cands.push([score, r * w + c]);
          }
        }
        if (cands.length === 0) return grid; // solved
        cands.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
        const top = Math.min(20, cands.length);
        pos = cands[Math.floor(Math.pow(dfsRand(), 2) * top)][1];
      } else {
        let bestScore = -1;
        for (let r = 0; r < h; r++) {
          for (let c = 0; c < w; c++) {
            if (grid[r * w + c] !== 0) continue;
            const p = (rowP[r][c] + colP[c][r]) / 2;
            const entropy = 1 - Math.abs(2 * p - 1);
            const score = entropy / (Math.log2(rowPl[r] + 1) + Math.log2(colPl[c] + 1));
            if (score > bestScore) { bestScore = score; pos = r * w + c; }
          }
        }
        if (pos === -1) return grid; // solved
      }
      branch = { pos, r: Math.floor(pos / w), c: pos % w, order: [1, -1] };
    }
    const order = guide !== null
      ? (w * h > 3000 && dfsRand() < 0.15 ? [-guide[branch.pos], guide[branch.pos]] : [guide[branch.pos], -guide[branch.pos]])
      : branch.order;
    for (const v of order) {
      const next = Int8Array.from(grid);
      next[branch.pos] = v;
      const out = dfs(next, [branch.r], [branch.c], depth + 1);
      if (out !== null) return out;
      if (exhausted) return null;
    }
    return null;
  };
  let solved = null;
  if (w * h > 3000) {
    // Randomized restarts: short searches with different tie-breaking
    // escape the heavy-tailed runtime of one deterministic tree.
    let nodeLimit = 32000;
    let spent = 0;
    while (solved === null && spent < 32000) {
      work.units = 0;
      work.budget = nodeLimit;
      exhausted = false;
      dfsRand = mulberry32(0x9e3779b9 ^ (w * 65536 + h) ^ Math.imul(spent + 1, 2654435761));
      solved = dfs(Int8Array.from(root), [], [], 0);
      spent += work.units;
      if (!exhausted) break;
      nodeLimit = Math.min(20000, nodeLimit * 2);
    }
    work.units = spent;
  } else {
    solved = dfs(Int8Array.from(seed), [], [], 0);
    if (solved === null && seed !== root && !exhausted) {
      // The seeded grid proved unsatisfiable: the guide's fixed cells were
      // wrong. Search again from the root, guide used for ordering only.
      solved = dfs(Int8Array.from(root), [], [], 0);
    }
  }
  if (DEBUG) console.error(`dfs solved=${solved !== null} units=${work.units} exhausted=${exhausted}`);
  return { grid: solved ?? root, units: work.units, solved: solved !== null };
}

// ---------- main: budget work across the set by puzzle size ----------
const TOTAL_WORK = 260000;
const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')),
}));
const totalCells = puzzles.reduce((s, p) => s + p.puzzle.w * p.puzzle.h, 0) || 1;
// Smallest first: unused budget from easy puzzles carries to the big ones.
const order = [...puzzles].sort((a, b) =>
  (a.puzzle.w * a.puzzle.h - b.puzzle.w * b.puzzle.h) || (a.id < b.id ? -1 : 1));
let carry = 0;
for (const { id, puzzle } of order) {
  const share = Math.floor((TOTAL_WORK * puzzle.w * puzzle.h) / totalCells) + carry;
  // Cap the largest puzzles: past this budget they rarely turn, and the
  // saved wall keeps the whole set safely inside the limit.
  const budget = puzzle.w * puzzle.h > 3000 ? Math.min(share, 32000) : share;
  const { grid, units } = solve(puzzle, budget);
  carry = Math.max(0, share - units);
  const rows = [];
  for (let r = 0; r < puzzle.h; r++) {
    let s = '';
    for (let c = 0; c < puzzle.w; c++) s += grid[r * puzzle.w + c] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
