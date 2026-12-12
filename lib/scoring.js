// Dance metrics: joint angles, body control, timing to the beat, and match to a teacher (DTW).
// A port of the Python prototype's scoring.py. Pure functions; no DOM.

export const LM = { L_SHOULDER: 11, R_SHOULDER: 12, L_ELBOW: 13, R_ELBOW: 14, L_WRIST: 15, R_WRIST: 16,
  L_HIP: 23, R_HIP: 24, L_KNEE: 25, R_KNEE: 26, L_ANKLE: 27, R_ANKLE: 28 };

export const JOINTS = [
  ["left elbow", LM.L_SHOULDER, LM.L_ELBOW, LM.L_WRIST],
  ["right elbow", LM.R_SHOULDER, LM.R_ELBOW, LM.R_WRIST],
  ["left shoulder", LM.L_HIP, LM.L_SHOULDER, LM.L_ELBOW],
  ["right shoulder", LM.R_HIP, LM.R_SHOULDER, LM.R_ELBOW],
  ["left hip", LM.L_SHOULDER, LM.L_HIP, LM.L_KNEE],
  ["right hip", LM.R_SHOULDER, LM.R_HIP, LM.R_KNEE],
  ["left knee", LM.L_HIP, LM.L_KNEE, LM.L_ANKLE],
  ["right knee", LM.R_HIP, LM.R_KNEE, LM.R_ANKLE],
];
export const JOINT_NAMES = JOINTS.map(j => j[0]);
export const JOINT_POINTS = Object.fromEntries(JOINTS.map(([n, , b, c]) => [n, [b, c]]));
const MIRROR = [["left elbow", "right elbow"], ["left shoulder", "right shoulder"], ["left hip", "right hip"], ["left knee", "right knee"]];
const LIMBS = [LM.L_WRIST, LM.R_WRIST, LM.L_ANKLE, LM.R_ANKLE, LM.L_ELBOW, LM.R_ELBOW, LM.L_KNEE, LM.R_KNEE];
export const MAX_ANGLE_ERROR = 45;      // degrees of average error at which the match score reaches 0
export const ON_BEAT_TOLERANCE = 0.20;  // seconds: beginner-friendly window agreed with Prakriti (was 0.10)

const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length ? (s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2) : 0; };
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
const ptp = a => Math.max(...a) - Math.min(...a);
const r = (v, d = 0) => Math.round(v * 10 ** d) / 10 ** d;
export const fmtTime = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;

// track.world[t] is a Float32Array of 33*3 (x,y,z) in metres.
const P = (arr, j) => [arr[j * 3], arr[j * 3 + 1], arr[j * 3 + 2]];

export function jointAngles(world) {
  return world.map(f => JOINTS.map(([, a, b, c]) => {
    const A = P(f, a), B = P(f, b), C = P(f, c);
    const v1 = A.map((v, i) => v - B[i]), v2 = C.map((v, i) => v - B[i]);
    const dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
    const n = Math.hypot(...v1) * Math.hypot(...v2) + 1e-9;
    return Math.acos(Math.max(-1, Math.min(1, dot / n))) * 180 / Math.PI;
  }));
}

// Moving average of a 1-D array with edge padding.
export function smooth1(x, w) {
  if (w <= 1 || x.length < w) return Array.from(x);
  const L = w >> 1, out = new Array(x.length);
  for (let i = 0; i < x.length; i++) {
    let s = 0;
    for (let k = -L; k < w - L; k++) s += x[Math.min(x.length - 1, Math.max(0, i + k))];
    out[i] = s / w;
  }
  return out;
}
// Smooth each column of an array of rows.
export function smoothRows(rows, w) {
  if (w <= 1 || rows.length < w) return rows.map(r => Array.from(r));
  const cols = rows[0].length, out = rows.map(() => new Array(cols));
  for (let c = 0; c < cols; c++) {
    const s = smooth1(rows.map(r => r[c]), w);
    for (let i = 0; i < rows.length; i++) out[i][c] = s[i];
  }
  return out;
}

export function motionEnergy(track) {
  const T = track.times.length, w = Math.max(1, Math.round(track.fps * 0.1));
  if (T < 2) return new Array(T).fill(0);
  const pts = smoothRows(track.world.map(f => LIMBS.flatMap(j => P(f, j))), w);
  const vel = new Array(T);
  for (let i = 0; i < T; i++) {
    const a = pts[Math.max(0, i - 1)], b = pts[Math.min(T - 1, i + 1)], span = (i === 0 || i === T - 1) ? 1 : 2;
    let s = 0;
    for (let k = 0; k < LIMBS.length; k++) s += Math.hypot(b[3 * k] - a[3 * k], b[3 * k + 1] - a[3 * k + 1], b[3 * k + 2] - a[3 * k + 2]) / span;
    vel[i] = s / LIMBS.length * track.fps;
  }
  return smooth1(vel, w);
}

export function bodyMetrics(track, angles) {
  const w = Math.max(1, Math.round(track.fps * 0.1)), sm = smoothRows(angles, w);
  const col = k => sm.map(row => row[k]);
  const rom = {}, avg = {};
  JOINT_NAMES.forEach((n, k) => { rom[n] = r(ptp(col(k)), 1); avg[n] = r(mean(col(k)), 1); });
  const symmetry = {};
  for (const [L, R] of MIRROR) symmetry[L.replace("left ", "")] = {
    left_range_deg: rom[L], right_range_deg: rom[R],
    balance_pct: r(100 * Math.min(rom[L], rom[R]) / Math.max(rom[L], rom[R], 1e-6)) };
  const img = track.image, x = (f, j) => f[j * 3];
  const offs = img.map(f => Math.abs((x(f, LM.L_HIP) + x(f, LM.R_HIP)) / 2 - (x(f, LM.L_ANKLE) + x(f, LM.R_ANKLE)) / 2)
    / (Math.abs(x(f, LM.L_SHOULDER) - x(f, LM.R_SHOULDER)) + 1e-6));
  const energy = motionEnergy(track);
  return {
    range_of_motion_deg: rom, average_angle_deg: avg, symmetry,
    balance_offset_shoulder_widths: r(median(offs), 2),
    average_limb_speed_m_per_s: r(mean(energy), 2),
    pose_detected_pct: r(100 * mean(Array.from(track.detected))),
  };
}

// Local maxima with minimum distance and prominence (simplified scipy.signal.find_peaks).
export function findPeaks(x, distance, prominence) {
  let cand = [];
  for (let i = 1; i < x.length - 1; i++) if (x[i] > x[i - 1] && x[i] >= x[i + 1]) cand.push(i);
  cand = cand.filter(i => {
    let lmin = x[i], rmin = x[i];
    for (let j = i - 1; j >= 0 && x[j] <= x[i]; j--) lmin = Math.min(lmin, x[j]);
    for (let j = i + 1; j < x.length && x[j] <= x[i]; j++) rmin = Math.min(rmin, x[j]);
    return x[i] - Math.max(lmin, rmin) >= prominence;
  });
  const keep = new Set(), byHeight = [...cand].sort((a, b) => x[b] - x[a]);
  for (const i of byHeight) if (![...keep].some(k => Math.abs(k - i) < distance)) keep.add(i);
  return [...keep].sort((a, b) => a - b);
}

// A "hit" is the moment a burst of movement arrives and stops (a step landing, an arm snapping into place).
export function movementAccents(track) {
  const e = motionEnergy(track);
  if (!e.length || Math.max(...e) <= 0) return [];
  const peaks = findPeaks(e, Math.max(1, Math.round(track.fps * 0.2)), 0.15 * ptp(e));
  const hits = new Set();
  for (const p of peaks) {
    const floor = e[p] * 0.3; let i = p + 1;
    while (i < e.length - 1 && e[i] > floor && e[i + 1] <= e[i]) i++;
    hits.add(Math.min(i, e.length - 1));
  }
  return [...hits].sort((a, b) => a - b).map(i => track.times[i]);
}

export function timingMetrics(track, beats) {
  if (!beats) return null;
  const bt = beats.beat_times, bi = beats.beat_interval;
  const accents = movementAccents(track).filter(a => a >= bt[0] - bi / 2 && a <= bt[bt.length - 1] + bi / 2);
  if (!accents.length) return { tempo_bpm: r(beats.tempo_bpm, 1), beats: bt.length, movement_accents: 0, note: "No clear movement accents were found." };
  // Moves are matched to the nearest beat. A move within 0.2 s counts as on the beat; on very fast songs the window
  // is capped at 40% of a beat so that "on the beat" still means something.
  const grid = bt, spacing = bi;
  const tol = Math.min(ON_BEAT_TOLERANCE, 0.4 * spacing), chance = Math.min(1, 2 * tol / spacing);
  const offsets = accents.map(a => { let best = grid[0]; for (const g of grid) if (Math.abs(a - g) < Math.abs(a - best)) best = g; return a - best; });
  const pct = mean(offsets.map(o => Math.abs(o) <= tol ? 1 : 0)), mo = mean(offsets);
  const worst = accents.map((t, i) => ({ t, o: offsets[i] })).filter(d => Math.abs(d.o) > tol)
    .sort((a, b) => Math.abs(b.o) - Math.abs(a.o)).slice(0, 5)
    .map(d => ({ time: fmtTime(d.t), seconds: r(d.t, 2), offset_ms: Math.round(d.o * 1000), direction: d.o > 0 ? "late" : "early" }));
  return {
    tempo_bpm: r(beats.tempo_bpm, 1), beats: bt.length, movement_accents: accents.length,
    on_beat_pct: r(100 * pct), tolerance_ms: Math.round(tol * 1000), chance_level_pct: r(100 * chance),
    rhythm_score: r(100 * pct),   // share of moves on the beat (no penalty for lucky hits: beginner-friendly)
    average_offset_ms: Math.round(mo * 1000),
    tendency: Math.abs(mo) < 0.04 ? "on time" : mo > 0 ? "late (behind the beat)" : "early (rushing the beat)",
    timing_consistency_ms: Math.round(std(offsets) * 1000),
    worst_moments: worst, accent_times: accents.map(a => r(a, 3)),
  };
}

// Dynamic time warping over joint-angle sequences. Returns the path as [studentIdx, refIdx] pairs.
export function dtw(A, B) {
  const N = A.length, M = B.length, J = A[0].length;
  const D = new Float64Array((N + 1) * (M + 1)).fill(Infinity), at = (i, j) => i * (M + 1) + j;
  D[0] = 0;
  for (let i = 1; i <= N; i++) {
    const a = A[i - 1];
    for (let j = 1; j <= M; j++) {
      const b = B[j - 1]; let c = 0;
      for (let k = 0; k < J; k++) c += Math.abs(a[k] - b[k]);
      D[at(i, j)] = c / J + Math.min(D[at(i - 1, j - 1)], D[at(i - 1, j)], D[at(i, j - 1)]);
    }
  }
  const path = []; let i = N, j = M;
  while (i > 0 && j > 0) {
    path.push([i - 1, j - 1]);
    const d = D[at(i - 1, j - 1)], u = D[at(i - 1, j)], l = D[at(i, j - 1)];
    if (d <= u && d <= l) { i--; j--; } else if (u <= l) i--; else j--;
  }
  return path.reverse();
}

export function referenceMetrics(student, sAng, ref, rAng, beats, nWorst = 3) {
  const sSm = smoothRows(sAng, Math.max(1, Math.round(student.fps * 0.1)));
  const rSm = smoothRows(rAng, Math.max(1, Math.round(ref.fps * 0.1)));
  const path = dtw(sSm, rSm);
  const err = path.map(([si, ri]) => sSm[si].map((v, k) => Math.abs(v - rSm[ri][k])));
  const meanErr = mean(err.map(mean));
  const perJoint = {};
  JOINT_NAMES.forEach((n, k) => { perJoint[n] = r(mean(err.map(e => e[k])), 1); });
  const sT = path.map(p => student.times[p[0]]), rT = path.map(p => ref.times[p[1]]);
  let lag = sT.map((t, i) => t - rT[i]);
  const startOff = median(lag.slice(0, Math.max(1, lag.length / 10 | 0)));
  lag = lag.map(l => l - startOff);
  const win = beats ? 4 * beats.beat_interval : 2, dur = student.times[student.times.length - 1];
  const sections = [];
  for (let a = 0; a < dur; a += win) {
    const b = a + win, idx = sT.map((t, i) => (t >= a && t < b) ? i : -1).filter(i => i >= 0);
    if (idx.length < 3) continue;
    const jErr = JOINT_NAMES.map((_, k) => mean(idx.map(i => err[i][k])));
    const worst = jErr.map((e, k) => [e, k]).sort((x, y) => y[0] - x[0]).slice(0, 2).map(x => x[1]);
    const mid = idx[idx.length >> 1], [si, ri] = path[mid];
    sections.push({
      start: fmtTime(a), end: fmtTime(Math.min(b, dur)), start_s: r(a, 2), end_s: r(Math.min(b, dur), 2),
      score: r(Math.max(0, 100 * (1 - mean(idx.map(i => mean(err[i]))) / MAX_ANGLE_ERROR))),
      biggest_differences: worst.map(k => ({
        joint: JOINT_NAMES[k], avg_error_deg: r(jErr[k], 1),
        at_middle: sSm[si][k] - rSm[ri][k] < 0 ? "more bent than teacher" : "straighter/more open than teacher",
        student_deg: r(sSm[si][k]), teacher_deg: r(rSm[ri][k]) })),
      timing_vs_teacher_ms: Math.round(median(idx.map(i => lag[i])) * 1000),
      _s: si, _r: ri, _joints: worst.map(k => JOINT_NAMES[k]),
    });
  }
  const worstSections = [...sections].sort((x, y) => x.score - y.score).slice(0, nWorst);
  const clean = s => Object.fromEntries(Object.entries(s).filter(([k]) => !k.startsWith("_")));
  let maxLag = 0; for (const l of lag) if (Math.abs(l) > Math.abs(maxLag)) maxLag = l;
  return {
    metrics: {
      match_score: r(Math.max(0, 100 * (1 - meanErr / MAX_ANGLE_ERROR))),
      average_angle_error_deg: r(meanErr, 1),
      error_by_joint_deg: Object.fromEntries(Object.entries(perJoint).sort((a, b) => b[1] - a[1])),
      timing_vs_teacher: { median_lag_ms: Math.round(median(lag) * 1000), max_lag_ms: Math.round(maxLag * 1000),
        meaning: "positive = behind the teacher, negative = ahead" },
      sections: sections.map(clean), worst_sections: worstSections.map(clean),
    },
    worst: worstSections,
  };
}

export function overallScore(body, timing, ref) {
  const parts = [], w = [];
  if (ref) { parts.push(ref.match_score); w.push(0.6); }
  if (timing && "rhythm_score" in timing) { parts.push(timing.rhythm_score); w.push(ref ? 0.3 : 0.6); }
  const sym = mean(Object.values(body.symmetry).map(v => v.balance_pct));
  const control = Math.max(0, 100 - 40 * body.balance_offset_shoulder_widths);
  parts.push(0.5 * sym + 0.5 * control); w.push(ref ? 0.1 : 0.4);
  return Math.round(parts.reduce((s, p, i) => s + p * w[i], 0) / w.reduce((s, v) => s + v, 0));
}
