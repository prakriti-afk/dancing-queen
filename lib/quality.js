// General dance-quality scorecard: judges any dance, to any song, with no teacher video.
// Each category is measured from the pose track (and the music when there is one) and mapped to 0-100.
// Targets are set for beginner and intermediate dancers (agreed with Prakriti): "full marks" is what a good
// intermediate does, not a professional. Still first estimates, to calibrate on videos that dance teachers have rated.
import { LM, JOINT_NAMES, jointAngles, motionEnergy, movementAccents, smooth1, smoothRows, timingMetrics, bodyMetrics, fmtTime } from "./scoring.js";

const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
const pct = (a, p) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
const clamp = (v, lo = 0, hi = 100) => Math.max(lo, Math.min(hi, v));
const lerp = (v, at0, at100) => clamp(100 * (v - at0) / (at100 - at0));   // linear map to 0-100, clamped
const r = (v, d = 0) => Math.round(v * 10 ** d) / 10 ** d;

function pearson(a, b) {
  const n = Math.min(a.length, b.length); if (n < 3) return 0;
  const ma = mean(a.slice(0, n)), mb = mean(b.slice(0, n));
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; db += y * y; }
  return da && db ? num / Math.sqrt(da * db) : 0;
}
// Normalised autocorrelation of x at a (fractional) lag in samples.
function autocorr(x, lag) {
  const m = mean(x), v = x.reduce((s, q) => s + (q - m) ** 2, 0); if (!v) return 0;
  const L = Math.round(lag); let s = 0;
  for (let i = L; i < x.length; i++) s += (x[i] - m) * (x[i - L] - m);
  return s / v;
}
// Resample a series from one frame rate to the pose track's times.
function resampleTo(values, fps, times) {
  return times.map(t => { const f = t * fps, i = Math.floor(f), w = f - i; return values[Math.min(values.length - 1, i)] * (1 - w) + values[Math.min(values.length - 1, i + 1)] * w; });
}

// ---- Beat lock: does the body's movement repeat in step with the song's beat?
// For each beat (and each pair of beats) we slice a movement signal into 12 phase bins and average the
// slices. A dancer who is locked to the music repeats the same pattern every beat, so the average profile
// explains much of the variation; at a slightly wrong tempo it washes out. We report how much stronger the
// pattern is at the music's real tempo than at nearby wrong tempos (1 = no better than chance).
// Tested on AIST dance clips: professionals 2.2-25x, tempo-drifted copies of the same dances mostly 0.5-2.4x.
const BINS = 12;
function profileStrength(sig, fps, grid) {
  const profs = [];
  for (let k = 0; k + 1 < grid.length; k++) {
    const p = [];
    for (let b = 0; b < BINS; b++) {
      const f = (grid[k] + (grid[k + 1] - grid[k]) * (b + 0.5) / BINS) * fps, i = Math.floor(f), w = f - i;
      if (i < 0 || i + 1 >= sig.length) break;
      p.push(sig[i] * (1 - w) + sig[i + 1] * w);
    }
    if (p.length === BINS) { const m = mean(p); profs.push(p.map(v => v - m)); }
  }
  if (profs.length < 4) return { strength: 0, profile: null };
  const avg = Array.from({ length: BINS }, (_, b) => mean(profs.map(p => p[b])));
  const total = mean(profs.map(p => p.reduce((q, v) => q + v * v, 0)));
  return { strength: avg.reduce((q, v) => q + v * v, 0) / (total || 1), profile: avg };
}
function evenGrid(grid, factor) {
  const t0 = grid[0], t1 = grid[grid.length - 1], iv = (t1 - t0) / (grid.length - 1) * factor, g = [];
  for (let t = t0; t <= t1 + 1e-9; t += iv) g.push(t);
  return g;
}
export function beatLock(track, beats, energy) {
  const hipY = smooth1(track.image.map(f => (f[LM.L_HIP * 3 + 1] + f[LM.R_HIP * 3 + 1]) / 2), 3);
  let best = { ratio: 0 };
  for (const [name, sig] of [["whole-body energy", energy], ["up-and-down bounce", hipY]])
    for (const every of [1, 2]) {
      const grid = beats.beat_times.filter((_, i) => i % every === 0);
      if (grid.length < 5) continue;
      const real = profileStrength(sig, track.fps, grid);
      const fake = mean([0.83, 0.88, 0.93, 1.07, 1.12, 1.18].map(f => profileStrength(sig, track.fps, evenGrid(grid, f)).strength));
      const ratio = real.strength / (fake || 1e-9);
      if (ratio > best.ratio) best = { ratio, signal: name, every, profile: real.profile };
    }
  return best;
}

// Body size in image units (shoulder centre to ankle centre), so distances work at any camera distance.
function bodyScale(track) {
  const ar = track.width / track.height, d = track.image.map(f => {
    const sx = (f[LM.L_SHOULDER * 3] + f[LM.R_SHOULDER * 3]) / 2 * ar, sy = (f[LM.L_SHOULDER * 3 + 1] + f[LM.R_SHOULDER * 3 + 1]) / 2;
    const ax = (f[LM.L_ANKLE * 3] + f[LM.R_ANKLE * 3]) / 2 * ar, ay = (f[LM.L_ANKLE * 3 + 1] + f[LM.R_ANKLE * 3 + 1]) / 2;
    return Math.hypot(ax - sx, ay - sy);
  });
  return pct(d, 0.5) || 1;
}

// Image-space points (x scaled by aspect ratio so distances are square) for the 12 body joints we draw.
export const BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
// Per-frame distance between each joint and a heavily smoothed (0.5 s) version of its path, averaged over
// joints and divided by body size. Big values = wobbles, stumbles or jerky moves. Tracking noise sets a floor.
export function smoothPath(track, seconds = 0.5) {
  return smoothRows(track.image.map(f => Array.from(f)), Math.max(3, Math.round(track.fps * seconds)));
}
export function wobbleSeries(track, scale, smoothed = smoothPath(track)) {
  const ar = track.width / track.height, light = smoothRows(track.image.map(f => Array.from(f)), 3);
  return smooth1(light.map((f, i) => mean(BODY.map(j => Math.hypot((f[j * 3] - smoothed[i][j * 3]) * ar, f[j * 3 + 1] - smoothed[i][j * 3 + 1]))) / scale), Math.round(track.fps / 3));
}

const GROUPS = { arms: [LM.L_WRIST, LM.R_WRIST, LM.L_ELBOW, LM.R_ELBOW], legs: [LM.L_ANKLE, LM.R_ANKLE, LM.L_KNEE, LM.R_KNEE] };
function groupEnergy(track, joints) {
  const T = track.times.length, w = Math.max(1, Math.round(track.fps * 0.1));
  const pts = smoothRows(track.world.map(f => joints.flatMap(j => [f[j * 3], f[j * 3 + 1], f[j * 3 + 2]])), w);
  return smooth1(pts.map((p, i) => { const q = pts[Math.max(0, i - 1)]; let s = 0; for (let k = 0; k < joints.length; k++) s += Math.hypot(p[3 * k] - q[3 * k], p[3 * k + 1] - q[3 * k + 1], p[3 * k + 2] - q[3 * k + 2]); return s / joints.length * track.fps; }), w);
}

// The four freestyle criteria, adapted from the Olympic breaking system (originality left out by choice).
// Weights agreed with Prakriti: musicality 40%, the other three 20% each. Shown to the dancer out of 10.
export const CATEGORIES = [
  ["musicality", "Musicality", 40, "Do your moves land on the beat and follow the music?"],
  ["vocabulary", "Vocabulary", 20, "How many different moves and shapes do you use, without repeating yourself?"],
  ["technique", "Technique", 20, "Body control: balance, clear lines and shapes, and use of space."],
  ["execution", "Execution", 20, "How clean and smooth it looks: sharp stops, steady holds, no wobbles or stumbles."],
];
export const SUB_LABELS = { rhythm: "Locked to the beat", follow: "Follows the music's loud and soft parts", dynamics: "Energy and contrast",
  control: "Control", extension: "Extension and body use", variety: "Variety and space" };

export function qualityScorecard(track, beats, loudness) {
  const T = track.times.length, fps = track.fps, dur = track.times[T - 1];
  const angles = jointAngles(track.world), body = bodyMetrics(track, angles);
  const energy = motionEnergy(track), scale = bodyScale(track);
  const timing = timingMetrics(track, beats);
  const out = {};

  // 1. Rhythm
  if (beats) {
    const lock = beatLock(track, beats, energy);
    const lockScore = lerp(Math.log2(Math.max(lock.ratio, 1e-6)), 0, Math.log2(3));
    const m = { "locked to the beat": `${r(lock.ratio, 1)}× stronger than at a wrong tempo (1× = chance), seen in your ${lock.signal ?? "movement"}`,
      tempo: `${Math.round(beats.tempo_bpm)} BPM` };
    if (timing?.movement_accents) m["sharp hits"] = `${timing.movement_accents}, on average ${Math.abs(timing.average_offset_ms)} ms ${timing.average_offset_ms >= 0 ? "after" : "before"} the nearest beat`;
    out.rhythm = { score: r(lockScore), measures: m };
  } else {
    // No clear beat in the soundtrack: judge the regularity of the movement's own pulse instead.
    let best = 0, bestLag = 0;
    for (let lag = Math.round(0.3 * fps); lag <= Math.round(1.5 * fps); lag++) { const a = autocorr(energy, lag); if (a > best) { best = a; bestLag = lag; } }
    out.rhythm = { score: r(lerp(best, 0.05, 0.4)), measures: { "music beat": "not detected", "regularity of your own pulse": `${r(best, 2)} (at ${r(60 * fps / (bestLag || 1))} BPM)` } };
  }

  // 2. Musicality: does the dancer's energy follow the music's dynamics (builds, drops, quiet parts)?
  // Only judged when the song actually changes in loudness and the video is long enough to show it.
  const m = {}; let musicality = null;
  if (loudness && dur >= 15) {
    const loud = smooth1(resampleTo(loudness.values, loudness.fps, track.times), Math.round(fps));
    const mov = smooth1(energy, Math.round(fps));
    let bestR = -1;
    for (let lag = 0; lag <= Math.round(0.6 * fps); lag += 3) bestR = Math.max(bestR, pearson(loud.slice(0, T - lag), mov.slice(lag)));
    const loudRange = pct(loud, 0.9) - pct(loud, 0.1);
    m["how much the music's loudness changes"] = `${r(loudRange)} dB`;
    if (loudRange >= 6) { musicality = r(lerp(bestR, 0, 0.35)); m["your energy follows the music's loud and soft moments"] = `correlation ${r(bestR, 2)}`; }
    else m.note = "the song stays at one loudness here, so there is nothing to follow";
  } else m.note = loudness ? "video shorter than 15 seconds" : "no soundtrack detected";
  out.musicality = { score: musicality, measures: m };

  // 3. Energy and dynamics
  const speedBody = energy.map(e => e / (scale * 1.5));   // ~body heights per second (body ≈ 1.5 m)
  const level = mean(speedBody), contrast = (pct(energy, 0.9) - pct(energy, 0.1)) / (pct(energy, 0.9) || 1);
  out.dynamics = { score: r(0.5 * lerp(level, 0.15, 0.9) + 0.5 * lerp(contrast, 0.2, 0.6)), measures: {
    "average energy": `${r(mean(energy), 2)} m/s limb speed`, "contrast between fast and slow": `${r(100 * contrast)}%` } };

  // 4. Control and precision
  const peaks = movementAccents(track), stopTimes = [];
  for (const h of peaks) {   // how quickly each move comes to rest: frames from peak speed down to the hit
    const i = Math.round(h * fps); let j = i; while (j > 0 && energy[j - 1] >= energy[j]) j--;
    stopTimes.push((i - j) / fps);
  }
  const sharp = stopTimes.length ? lerp(pct(stopTimes, 0.5), 0.5, 0.2) : 50;
  const still = energy.map((e, i) => [e, i]).filter(([e]) => e < pct(energy, 0.15));
  const jitter = still.length ? mean(still.map(([e]) => e)) / (mean(energy) || 1) : 0.5;
  const balance = lerp(body.balance_offset_shoulder_widths, 1.2, 0.4);
  out.control = { score: r(0.4 * sharp + 0.3 * lerp(jitter, 0.6, 0.25) + 0.3 * balance), measures: {
    "how sharply moves stop": `${r(pct(stopTimes, 0.5) * 1000)} ms to come to rest`,
    "steadiness in holds": `${r(100 * (1 - jitter))}%`, "balance (hips over feet)": `${body.balance_offset_shoulder_widths} shoulder widths off centre` } };

  // 5. Extension and body use
  const romAvg = mean(Object.values(body.range_of_motion_deg));
  const ext = mean(["left elbow", "right elbow", "left knee", "right knee"].map(n => pct(angles.map(a => a[JOINT_NAMES.indexOf(n)]), 0.9)));
  const arms = groupEnergy(track, GROUPS.arms), legs = groupEnergy(track, GROUPS.legs);
  const share = mean(arms) / (mean(arms) + mean(legs) || 1), whole = 100 - 2 * Math.abs(50 - 100 * share) * 1.25;
  out.extension = { score: r(0.4 * lerp(romAvg, 25, 80) + 0.3 * lerp(ext, 130, 165) + 0.3 * clamp(whole)), measures: {
    "average range of motion": `${r(romAvg)}°`, "full extension of arms and legs": `${r(ext)}° at fullest (180° = straight)`,
    "arms vs legs share of movement": `${r(100 * share)}% arms / ${r(100 - 100 * share)}% legs` } };

  // 6. Variety and use of space
  const step = Math.max(1, Math.round(fps / 2)), shapes = [];
  for (let i = 0; i < T; i += step) {
    const a = angles[i];
    if (!shapes.some(s => mean(s.map((v, k) => Math.abs(v - a[k]))) < 22)) shapes.push(a);
  }
  const perTen = shapes.length / Math.max(dur, 1) * 10;
  const ar = track.width / track.height;
  const hipX = track.image.map(f => (f[LM.L_HIP * 3] + f[LM.R_HIP * 3]) / 2 * ar), hipY = track.image.map(f => (f[LM.L_HIP * 3 + 1] + f[LM.R_HIP * 3 + 1]) / 2);
  const travel = (pct(hipX, 0.95) - pct(hipX, 0.05)) / scale, levels = (pct(hipY, 0.95) - pct(hipY, 0.05)) / scale;
  out.variety = { score: r(0.5 * lerp(perTen, 1, 7) + 0.25 * lerp(travel, 0.05, 0.8) + 0.25 * lerp(levels, 0.02, 0.3)), measures: {
    "different body shapes": `${shapes.length} (${r(perTen, 1)} per 10 s)`, "travel across the space": `${r(travel, 1)} body lengths`,
    "use of levels (up and down)": `${r(levels, 2)} body lengths` } };

  // Smoothness: how far the joints wander from a calm, smoothed path (wobbles and stumbles), in body heights.
  const wob = wobbleSeries(track, scale);
  const wobble = mean(wob);
  out.smooth = { score: r(lerp(wobble, 0.05, 0.02)), measures: { "wobble around a smooth path": `${r(wobble * 100, 1)}% of body height` } };

  // ---- The four freestyle criteria, built from the measurements above
  const mix = parts => { let s = 0, w = 0; for (const [v, k] of parts) if (v != null) { s += v * k; w += k; } return w ? r(s / w) : null; };
  const pick = (key, label) => out[key].score == null ? {} : Object.fromEntries(Object.entries(out[key].measures).map(([k, v]) => [k, v]));
  const onBeat = timing && "rhythm_score" in timing ? timing.rhythm_score : null;
  const crit = {
    musicality: { score: mix([[out.rhythm.score, 0.6], [onBeat, 0.25], [out.musicality.score, 0.15]]),
      measures: { ...pick("rhythm"), ...(onBeat != null ? { "hits landing on the beat": `${timing.on_beat_pct}% within ${timing.tolerance_ms} ms of a beat` } : {}), ...pick("musicality") } },
    vocabulary: { score: mix([[lerp(perTen, 1, 7), 0.6], [lerp(levels, 0.02, 0.3), 0.2], [lerp(contrast, 0.2, 0.6), 0.2]]),
      measures: { "different body shapes": out.variety.measures["different body shapes"], "use of levels (up and down)": out.variety.measures["use of levels (up and down)"],
        "contrast between fast and slow": out.dynamics.measures["contrast between fast and slow"] } },
    technique: { score: mix([[out.extension.score, 0.5], [balance, 0.3], [lerp(travel, 0.05, 0.8), 0.2]]),
      measures: { ...out.extension.measures, "balance (hips over feet)": out.control.measures["balance (hips over feet)"], "travel across the space": out.variety.measures["travel across the space"] } },
    execution: { score: mix([[sharp, 0.4], [lerp(jitter, 0.6, 0.25), 0.3], [out.smooth.score, 0.3]]),
      measures: { "how sharply moves stop": out.control.measures["how sharply moves stop"], "steadiness in holds": out.control.measures["steadiness in holds"], ...out.smooth.measures } },
  };

  // Overall: weighted, skipping criteria that couldn't be judged. Kept 0-100 inside; shown out of 10.
  let s = 0, w = 0;
  for (const [key, , weight] of CATEGORIES) if (crit[key].score != null) { s += crit[key].score * weight; w += weight; }
  const overall = Math.round(s / w);

  // Moments worth showing: weakest and strongest stretches by on-beat hits and energy, per 4-second window
  const windows = [];
  for (let a = 0; a < dur - 1; a += 4) {
    const idx = track.times.map((t, i) => t >= a && t < a + 4 ? i : -1).filter(i => i >= 0);
    const e = mean(idx.map(i => speedBody[i]));
    const hs = (timing?.accent_times ?? []).filter(t => t >= a && t < a + 4);
    const on = beats && hs.length ? mean(hs.map(h => Math.min(...beats.beat_times.map(b => Math.abs(b - h))) <= Math.min(0.1, beats.beat_interval * 0.2) ? 1 : 0)) : null;
    windows.push({ start: a, end: Math.min(a + 4, dur), energy: e, on_beat: on, score: lerp(e, 0.1, 0.8) });   // energy only: per-window hit timing is too noisy to rank by
  }

  return {
    overall, categories: Object.fromEntries(CATEGORIES.map(([k, label, weight, question]) => [k, { label, weight, question, ...crit[k] }])),
    timing, body, scale, energy, windows: windows.map(w => ({ start: fmtTime(w.start), end: fmtTime(w.end), start_s: r(w.start, 2), end_s: r(w.end, 2), score: r(w.score), on_beat_pct: w.on_beat == null ? null : r(100 * w.on_beat) })),
  };
}
