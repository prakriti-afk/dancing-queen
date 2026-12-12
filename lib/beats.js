// Beat tracking in the browser: onset strength (log-mel spectral flux), tempo from the
// onset autocorrelation with a prior around 120 BPM, then Ellis's dynamic-programming
// beat tracker. A port of what librosa.beat.beat_track does, simplified.

const SR = 22050, N_FFT = 2048, HOP = 512, N_MELS = 64;

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

const hz2mel = f => 2595 * Math.log10(1 + f / 700), mel2hz = m => 700 * (10 ** (m / 2595) - 1);
function melFilters() {
  const nb = N_FFT / 2 + 1, lo = hz2mel(30), hi = hz2mel(SR / 2);
  const pts = Array.from({ length: N_MELS + 2 }, (_, i) => mel2hz(lo + (hi - lo) * i / (N_MELS + 1)) * N_FFT / SR);
  return Array.from({ length: N_MELS }, (_, m) => {
    const w = new Float32Array(nb), [a, b, c] = [pts[m], pts[m + 1], pts[m + 2]];
    for (let k = 0; k < nb; k++) w[k] = Math.max(0, Math.min((k - a) / (b - a), (c - k) / (c - b)));
    return w;
  });
}

export function onsetStrength(y) {
  const pad = N_FFT / 2, nFrames = 1 + Math.floor(y.length / HOP), fb = melFilters();
  const win = Float32Array.from({ length: N_FFT }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N_FFT));
  const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
  const S = [];
  let gmax = -Infinity;
  for (let t = 0; t < nFrames; t++) {
    for (let i = 0; i < N_FFT; i++) {
      let idx = t * HOP + i - pad;
      if (idx < 0) idx = -idx; if (idx >= y.length) idx = 2 * y.length - idx - 2;  // reflect padding
      re[i] = (y[Math.max(0, Math.min(y.length - 1, idx))] || 0) * win[i]; im[i] = 0;
    }
    fft(re, im);
    const row = new Float32Array(N_MELS);
    for (let m = 0; m < N_MELS; m++) {
      let s = 0; const w = fb[m];
      for (let k = 0; k < w.length; k++) if (w[k]) s += w[k] * (re[k] * re[k] + im[k] * im[k]);
      row[m] = 10 * Math.log10(Math.max(s, 1e-10)); if (row[m] > gmax) gmax = row[m];
    }
    S.push(row);
  }
  for (const row of S) for (let m = 0; m < N_MELS; m++) row[m] = Math.max(row[m], gmax - 80);
  const env = new Float64Array(nFrames);
  for (let t = 1; t < nFrames; t++) {
    let s = 0; for (let m = 0; m < N_MELS; m++) s += Math.max(0, S[t][m] - S[t - 1][m]);
    env[t] = s / N_MELS;
  }
  return env;
}

export function estimateTempo(env, startBpm = 120) {
  const fps = SR / HOP, n = env.length, maxLag = Math.min(n - 1, Math.round(fps * 60 / 30));
  const m = env.reduce((a, b) => a + b, 0) / n, x = Array.from(env, v => v - m);
  let best = 0, bestScore = -Infinity;
  const ac0 = x.reduce((s, v) => s + v * v, 0) || 1;
  for (let lag = Math.round(fps * 60 / 300); lag <= maxLag; lag++) {
    let s = 0; for (let i = lag; i < n; i++) s += x[i] * x[i - lag];
    const bpm = 60 * fps / lag, prior = -0.5 * (Math.log2(bpm / startBpm)) ** 2;
    const score = Math.log1p(1e6 * Math.max(0, s / ac0)) + prior;
    if (score > bestScore) { bestScore = score; best = bpm; }
  }
  return best;
}

export function beatTrack(y, sr = SR) {
  if (sr !== SR) throw new Error("expected 22050 Hz audio");
  const env = onsetStrength(y), fps = SR / HOP;
  const sd = Math.sqrt(env.reduce((s, v) => s + v * v, 0) / env.length - (env.reduce((s, v) => s + v, 0) / env.length) ** 2);
  if (!(sd > 1e-6)) return null;
  const tempo = estimateTempo(env);
  if (!tempo) return null;
  const period = Math.round(fps * 60 / tempo);
  const norm = Array.from(env, v => v / sd);
  // Local score: onset envelope convolved with a Gaussian about one period wide.
  const half = period, gw = [];
  for (let k = -half; k <= half; k++) gw.push(Math.exp(-0.5 * (k * 32 / period) ** 2));
  const local = norm.map((_, i) => { let s = 0; for (let k = -half; k <= half; k++) { const j = i + k; if (j >= 0 && j < norm.length) s += norm[j] * gw[k + half]; } return s; });
  const n = local.length, cum = new Float64Array(n), back = new Int32Array(n).fill(-1);
  const lmax = Math.max(...local), tight = 100;
  let first = true;
  for (let i = 0; i < n; i++) {
    let bestV = -Infinity, bestJ = -1;
    for (let j = i - Math.round(2 * period); j <= i - Math.round(period / 2); j++) {
      if (j < 0) continue;
      const v = cum[j] - tight * Math.log((i - j) / period) ** 2;
      if (v > bestV) { bestV = v; bestJ = j; }
    }
    cum[i] = local[i] + (bestJ >= 0 ? bestV : 0); back[i] = bestJ;
    if (first && local[i] < 0.01 * lmax) { back[i] = -1; cum[i] = local[i]; } else first = false;
  }
  // Last beat: the last local maximum of the cumulative score above half the median peak.
  const peaks = []; for (let i = 1; i < n - 1; i++) if (cum[i] > cum[i - 1] && cum[i] >= cum[i + 1]) peaks.push(cum[i]);
  const med = peaks.sort((a, b) => a - b)[peaks.length >> 1] || 0;
  let last = n - 1; for (let i = n - 2; i > 0; i--) if (cum[i] > cum[i - 1] && cum[i] >= cum[i + 1] && cum[i] >= 0.5 * med) { last = i; break; }
  let beats = []; for (let b = last; b >= 0; b = back[b]) beats.push(b);
  beats.reverse();
  // Trim weak beats at both ends.
  const rms = Math.sqrt(beats.reduce((s, b) => s + local[b] ** 2, 0) / (beats.length || 1));
  while (beats.length && local[beats[0]] < 0.5 * rms) beats.shift();
  while (beats.length && local[beats[beats.length - 1]] < 0.5 * rms) beats.pop();
  if (beats.length < 4) return null;
  const times = beats.map(b => b * HOP / SR);
  const iv = times.slice(1).map((t, i) => t - times[i]).sort((a, b) => a - b);
  return { tempo_bpm: tempo, beat_times: times, beat_interval: iv[iv.length >> 1] };
}

export { SR as BEAT_SR };

// Loudness (RMS) per analysis frame, in dB, for comparing the music's dynamics with the dancer's energy.
export function loudnessEnvelope(y) {
  const n = 1 + Math.floor(y.length / HOP), out = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    let s = 0, c = 0;
    for (let i = t * HOP - N_FFT / 2; i < t * HOP + N_FFT / 2; i++) if (i >= 0 && i < y.length) { s += y[i] * y[i]; c++; }
    out[t] = 10 * Math.log10(Math.max(s / (c || 1), 1e-10));
  }
  return { values: out, fps: SR / HOP };
}
