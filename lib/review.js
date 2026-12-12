// Review clips: find up to five short moments that need the biggest improvement, and work out an
// "improved" pose for each frame of the clip with simple fix rules (agreed with Prakriti):
//   musicality  - shift the move in time so its hit lands on the beat
//   technique   - straighten a reaching arm, or bring the hips back over the feet
//   execution   - smooth a wobble or stumble into a steady path
// Vocabulary gets no clip: there is no single "better" move to draw.
// Ranking: how far off the moment is (0-1) times the criterion's weight, biggest first, at most two per criterion.
import { LM, smooth1 } from "./scoring.js";
import { CATEGORIES, BODY, smoothPath, wobbleSeries } from "./quality.js";

const MAX_CLIPS = 5, MAX_PER_CRITERION = 2, HALF = 1.5;   // each clip is about 3 seconds long
const clamp01 = v => Math.max(0, Math.min(1, v));
const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const WEIGHT = Object.fromEntries(CATEGORIES.map(([k, , w]) => [k, w / 100]));

// 2-D angle at b (degrees), in square image units.
function angle2(f, a, b, c, ar) {
  const v1 = [(f[a * 3] - f[b * 3]) * ar, f[a * 3 + 1] - f[b * 3 + 1]], v2 = [(f[c * 3] - f[b * 3]) * ar, f[c * 3 + 1] - f[b * 3 + 1]];
  const n = Math.hypot(...v1) * Math.hypot(...v2) + 1e-9;
  return Math.acos(Math.max(-1, Math.min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / n))) * 180 / Math.PI;
}
const shoulderW = (f, ar) => Math.abs(f[LM.L_SHOULDER * 3] - f[LM.R_SHOULDER * 3]) * ar + 1e-6;
const hipOffset = (f, ar) => (((f[LM.L_HIP * 3] + f[LM.R_HIP * 3]) - (f[LM.L_ANKLE * 3] + f[LM.R_ANKLE * 3])) / 2) * ar;

const ARMS = [[LM.L_SHOULDER, LM.L_ELBOW, LM.L_WRIST, "left arm"], [LM.R_SHOULDER, LM.R_ELBOW, LM.R_WRIST, "right arm"]];
// How much a bent arm is "reaching" (wrist far out from the shoulder) but not straight. 0 = fine.
function armDeficit(f, ar, [s, e, w]) {
  const ang = angle2(f, s, e, w, ar);
  const up = Math.hypot((f[e * 3] - f[s * 3]) * ar, f[e * 3 + 1] - f[s * 3 + 1]), fo = Math.hypot((f[w * 3] - f[e * 3]) * ar, f[w * 3 + 1] - f[e * 3 + 1]);
  const reach = Math.hypot((f[w * 3] - f[s * 3]) * ar, f[w * 3 + 1] - f[s * 3 + 1]) / (up + fo + 1e-6);
  if (reach < 0.62 || ang > 165 || ang < 95) return 0;   // not reaching, already straight, or a deliberate fold
  return clamp01((165 - ang) / 55);
}
// Rotate the forearm toward the line of the upper arm, keeping its length.
function straightenArm(f, ar, [s, e, w], amount) {
  const ux = (f[e * 3] - f[s * 3]) * ar, uy = f[e * 3 + 1] - f[s * 3 + 1], ul = Math.hypot(ux, uy) + 1e-9;
  const fx = (f[w * 3] - f[e * 3]) * ar, fy = f[w * 3 + 1] - f[e * 3 + 1], fl = Math.hypot(fx, fy);
  let dx = fx / (fl + 1e-9) * (1 - amount) + ux / ul * amount, dy = fy / (fl + 1e-9) * (1 - amount) + uy / ul * amount;
  const dl = Math.hypot(dx, dy) + 1e-9;
  f[w * 3] = f[e * 3] + dx / dl * fl / ar; f[w * 3 + 1] = f[e * 3 + 1] + dy / dl * fl;
}

function nearestGrid(t, grid) { let best = grid[0]; for (const g of grid) if (Math.abs(t - g) < Math.abs(t - best)) best = g; return best; }

export function findReviewMoments(track, beats, q) {
  const T = track.times.length, fps = track.fps, dur = track.duration, ar = track.width / track.height;
  const cands = [];
  const range = c => [Math.max(0, c - HALF), Math.min(dur, c + HALF)];

  // ---- Musicality: hits that land well off the beat
  if (beats && q.timing?.accent_times?.length) {
    const bt = beats.beat_times, bi = beats.beat_interval;
    const grid = bt, spacing = bi, tol = Math.min(0.2, 0.4 * spacing);   // same window as the score
    for (const h of q.timing.accent_times) {
      const d = h - nearestGrid(h, grid), sev = clamp01((Math.abs(d) - tol) / (spacing / 2 - tol));
      if (sev < 0.25) continue;
      cands.push({ criterion: "musicality", center: h, severity: sev, offset: d, hitTime: h,
        detail: `${Math.round(Math.abs(d) * 1000)} ms ${d > 0 ? "late" : "early"}`, rel: `${Math.round(Math.abs(d) * 1000)} ms ${d > 0 ? "after" : "before"}` });
    }
  }

  // ---- Technique: reaching arms that stay bent, and hips drifting off the feet
  const armDef = track.image.map(f => ARMS.map(a => armDeficit(f, ar, a)));
  const balDef = smooth1(track.image.map(f => clamp01((Math.abs(hipOffset(f, ar)) / shoulderW(f, ar) - 0.6) / 1.0)), Math.round(fps / 2));
  const step = Math.round(fps / 2);
  for (let i = 0; i < T; i += step) {
    const lo = Math.max(0, i - Math.round(fps / 2)), hi = Math.min(T, i + Math.round(fps / 2)), idx = [];
    for (let k = lo; k < hi; k++) idx.push(k);
    const arm = [0, 1].map(a => mean(idx.map(k => armDef[k][a]))), bal = mean(idx.map(k => balDef[k]));
    const a = arm[0] >= arm[1] ? 0 : 1;
    if (arm[a] >= bal && arm[a] > 0.2) cands.push({ criterion: "technique", fix: "arm", arm: a, center: track.times[i], severity: arm[a], detail: ARMS[a][3] });
    else if (bal > 0.2) cands.push({ criterion: "technique", fix: "balance", center: track.times[i], severity: bal, detail: "balance" });
  }

  // ---- Execution: wobbles and stumbles away from a smooth path
  const smoothed = smoothPath(track), wob = wobbleSeries(track, q.scale, smoothed);
  const floor = [...wob].sort((a, b) => a - b)[Math.floor(wob.length * 0.2)] ?? 0;   // tracking noise
  for (let i = 0; i < T; i += step) {
    const sev = clamp01((wob[i] - Math.max(floor * 1.5, 0.02)) / 0.03);
    if (sev > 0.2) cands.push({ criterion: "execution", center: track.times[i], severity: sev, detail: "wobble" });
  }

  // ---- Rank and keep the top five that don't overlap
  for (const c of cands) c.rank = c.severity * WEIGHT[c.criterion];
  cands.sort((a, b) => b.rank - a.rank);
  const chosen = [];
  for (const c of cands) {
    if (chosen.length >= MAX_CLIPS) break;
    if (chosen.some(o => Math.abs(o.center - c.center) < 2 * HALF)) continue;
    if (chosen.filter(o => o.criterion === c.criterion).length >= MAX_PER_CRITERION) continue;   // keep the feedback varied
    [c.start, c.end] = range(c.center);
    chosen.push(c);
  }
  for (const c of chosen) c.improved = improvedPoses(track, c, smoothed);
  return chosen;
}

// The yellow figure: one pose per frame of the clip.
function improvedPoses(track, c, smoothed) {
  const fps = track.fps, T = track.times.length, ar = track.width / track.height;
  const i0 = Math.round(c.start * fps), i1 = Math.min(T - 1, Math.round(c.end * fps)), out = [];
  for (let i = i0; i <= i1; i++) {
    let f;
    if (c.criterion === "musicality") {
      // Late hit (offset > 0): the improved dancer is `offset` seconds ahead, so the hit lands on the beat.
      f = Float32Array.from(track.image[Math.max(0, Math.min(T - 1, i + Math.round(c.offset * fps)))]);
    } else if (c.criterion === "execution") {
      f = Float32Array.from(smoothed[i]);
    } else {
      f = Float32Array.from(track.image[i]);
      if (c.fix === "arm") { const d = armDeficit(f, ar, ARMS[c.arm]); if (d > 0) straightenArm(f, ar, ARMS[c.arm], Math.min(0.9, 0.4 + d)); }
      else {
        // Bring the hips and upper body back over the feet; knees move half as far.
        const dx = hipOffset(f, ar) / ar;
        for (const j of [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]) f[j * 3] -= dx;
        for (const j of [25, 26]) f[j * 3] -= dx / 2;
      }
    }
    out.push(f);
  }
  return { from: i0, poses: out };
}

// Short, plain tips. Wording is a placeholder until we work on the app's text together.
export function clipTip(c) {
  switch (c.criterion) {
    case "musicality": return { title: "Land it on the beat", body: `Great move! It arrives just ${c.rel} the beat. Try this: listen for the beat and hit the move right on it, like the yellow figure.` };
    case "technique": return c.fix === "arm"
      ? { title: `Stretch your ${c.detail}`, body: `Nice reach with your ${c.detail}! Try this: stretch it all the way to your fingertips, like the yellow figure, to make the shape pop.` }
      : { title: "Centre your weight", body: "Good energy here! Try this: keep your hips over your feet, like the yellow figure, so you stay balanced and ready for the next move." };
    default: return { title: "Smooth it out", body: "You're going for it here! Try this: slow the move down in practice until it feels steady, then build the speed back up, like the yellow figure." };
  }
}
