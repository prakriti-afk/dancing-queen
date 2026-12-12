// Dance coach: judges any dance video, to any song, in the browser. No teacher video needed.
// Video -> MediaPipe pose -> general dance-quality scorecard (+ beat and loudness from the soundtrack) -> Claude review.
import { FilesetResolver, PoseLandmarker } from "../vendor/vision_bundle.mjs";
import * as S from "./scoring.js";
import { beatTrack, loudnessEnvelope, BEAT_SR } from "./beats.js";
import { qualityScorecard, CATEGORIES } from "./quality.js";
import { findReviewMoments, clipTip } from "./review.js";

// Brand colours (Festival of Defiance): sky blue = the dancer, yellow = the improved pose.
const BLUE = "#54acf3", YELLOW = "#f4d558";
const out10 = v => v == null ? "n/a" : (v / 10).toFixed(1);

const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const SAMPLE_FPS = 30, MAX_SECONDS = 120;
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32], [15, 19], [16, 20]];

let landmarker = null, tsCounter = 0, last = null;

function setStatus(text, frac) {
  $("status").textContent = text;
  $("bar").style.width = frac == null ? "0" : `${Math.round(frac * 100)}%`;
  $("progress").hidden = frac == null;
}

async function loadModel() {
  const res = await fetch(new URL("models/pose_landmarker_full.task", location.href));
  if (!res.ok) throw new Error("Couldn't load the pose model.");
  return new Uint8Array(await res.arrayBuffer());
}

let landmarkerPromise = null;
function getLandmarker() {
  landmarkerPromise ??= (async () => {
    const fileset = await FilesetResolver.forVisionTasks(new URL("wasm", location.href).href);
    const model = await loadModel();
    const opts = delegate => ({ baseOptions: { modelAssetBuffer: model, delegate }, runningMode: "VIDEO", numPoses: 1 });
    try { landmarker = await PoseLandmarker.createFromOptions(fileset, opts("GPU")); }
    catch { landmarker = await PoseLandmarker.createFromOptions(fileset, opts("CPU")); }
    return landmarker;
  })().catch(err => {
    landmarkerPromise = null;
    if (/activeTexture|WebGL|kGpuService/i.test(String(err?.message ?? err)))
      throw new Error("The pose tracker needs graphics acceleration (WebGL), which is turned off in this browser. Try Chrome, Edge, Safari or Firefox with hardware acceleration on.");
    throw err;
  });
  return landmarkerPromise;
}

function loadVideo(file) {
  return new Promise((ok, fail) => {
    const v = document.createElement("video");
    v.muted = true; v.playsInline = true; v.preload = "auto";
    v.onloadeddata = async () => {
      // Recordings made in the browser often don't say how long they are; jumping far ahead makes the browser work it out.
      if (!isFinite(v.duration)) {
        await new Promise(r => { const t = setTimeout(r, 4000); v.addEventListener("durationchange", () => { if (isFinite(v.duration)) { clearTimeout(t); r(); } }); v.currentTime = 1e7; });
        await seek(v, 0);
      }
      ok(v);
    };
    v.onerror = () => fail(new Error(`Your browser can't play "${file.name}". Try an MP4 (H.264) or WebM file.`));
    v.src = URL.createObjectURL(file);
  });
}
const seek = (v, t) => new Promise(ok => {
  if (Math.abs(v.currentTime - t) < 1e-4 && v.readyState >= 2) return ok();
  const done = () => { clearTimeout(timer); ok(); };
  const timer = setTimeout(() => { v.removeEventListener("seeked", done); ok(); }, 3000);
  v.addEventListener("seeked", done, { once: true });
  v.currentTime = t;
});

// Run the pose model on every frame (at 30 fps) by seeking through the video.
async function extractPose(file, label, from, to) {
  const lm = await getLandmarker(), v = await loadVideo(file);
  const dur = Math.min(v.duration || 0, MAX_SECONDS);
  if (!(dur > 1)) throw new Error(`"${file.name}" is too short to analyse.`);
  const n = Math.floor(dur * SAMPLE_FPS);
  const times = [], world = [], image = [], detected = [];
  for (let i = 0; i < n; i++) {
    const t = i / SAMPLE_FPS;
    await seek(v, t);
    const res = lm.detectForVideo(v, ++tsCounter * 40);
    times.push(t);
    if (res.landmarks?.length) {
      image.push(Float32Array.from(res.landmarks[0].flatMap(p => [p.x, p.y, p.z])));
      world.push(Float32Array.from(res.worldLandmarks[0].flatMap(p => [p.x, p.y, p.z])));
      detected.push(1);
    } else { image.push(null); world.push(null); detected.push(0); }
    if (i % 10 === 0) setStatus(`Tracking ${label}: ${t.toFixed(1)} of ${dur.toFixed(1)} s`, from + (to - from) * i / n);
  }
  const ok = detected.map((d, i) => d ? i : -1).filter(i => i >= 0);
  if (ok.length < 0.3 * n) throw new Error(`Couldn't find a dancer in most of ${label}. Film your whole body, in good light, with only you in frame.`);
  for (const arr of [image, world]) for (let i = 0; i < n; i++) if (!arr[i]) {   // fill gaps
    const a = [...ok].reverse().find(k => k < i), b = ok.find(k => k > i);
    if (a == null || b == null) arr[i] = Float32Array.from(arr[a ?? b]);
    else { const w = (i - a) / (b - a); arr[i] = arr[a].map((x, k) => x + (arr[b][k] - x) * w); }
  }
  return { fps: SAMPLE_FPS, times, world, image, detected, video: v, file, duration: dur, width: v.videoWidth, height: v.videoHeight };
}

async function getBeats(file) {
  try {
    const ctx = new OfflineAudioContext(1, BEAT_SR, BEAT_SR);
    const buf = await ctx.decodeAudioData(await file.arrayBuffer());
    const y = new Float32Array(Math.min(buf.length, BEAT_SR * MAX_SECONDS));
    for (let c = 0; c < buf.numberOfChannels; c++) { const d = buf.getChannelData(c); for (let i = 0; i < y.length; i++) y[i] += d[i] / buf.numberOfChannels; }
    let peak = 0; for (let i = 0; i < y.length; i++) peak = Math.max(peak, Math.abs(y[i]));
    if (y.length < BEAT_SR * 2 || peak < 1e-4) return { beats: null, loudness: null };
    return { beats: beatTrack(y), loudness: loudnessEnvelope(y) };
  } catch { return { beats: null, loudness: null }; }   // no soundtrack, or a codec the browser can't decode
}

function drawPose(ctx, pts, w, h, hl = new Set(), lw = 3, color = BLUE) {
  const P = j => [pts[j * 3] * w, pts[j * 3 + 1] * h];
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  // A thin dark outline under each line keeps the figure visible on any background.
  for (const [stroke, width] of [["rgba(0,0,0,.55)", lw + 2.5], [color, lw]]) {
    ctx.strokeStyle = stroke; ctx.lineWidth = width;
    for (const [a, b] of BONES) { ctx.beginPath(); ctx.moveTo(...P(a)); ctx.lineTo(...P(b)); ctx.stroke(); }
  }
  // Head: a circle around the nose, sized from the shoulders.
  const sw = Math.hypot(pts[33] * w - pts[36] * w, pts[34] * h - pts[37] * h);
  ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.beginPath(); ctx.arc(pts[0] * w, pts[1] * h, Math.max(lw * 2, sw * 0.35), 0, 7); ctx.stroke();
  for (const j of [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) { ctx.fillStyle = hl.has(j) ? "#e54c4e" : color; ctx.beginPath(); ctx.arc(...P(j), lw * 1.1, 0, 7); ctx.fill(); }
}

async function frameImage(track, idx, hl, label) {
  const v = track.video, scale = Math.min(1, 480 / Math.max(v.videoWidth, v.videoHeight));
  const c = document.createElement("canvas"); c.width = Math.round(v.videoWidth * scale); c.height = Math.round(v.videoHeight * scale);
  await seek(v, track.times[idx]);
  const ctx = c.getContext("2d"); ctx.drawImage(v, 0, 0, c.width, c.height);
  drawPose(ctx, track.image[idx], c.width, c.height, hl, Math.max(2, c.width / 160));
  ctx.fillStyle = "rgba(0,0,0,.65)"; ctx.fillRect(0, 0, c.width, 26);
  ctx.fillStyle = "#fff"; ctx.font = "600 14px system-ui"; ctx.fillText(label, 8, 18);
  return c;
}
const toBlob = c => new Promise(ok => c.toBlob(ok, "image/jpeg", 0.85));

const PROMPT = `You are an experienced freestyle dance judge and teacher. A student uploaded a video of themselves freestyling
to a song of their choice. There is no reference choreography. Judge it the way a battle judge would, on four criteria
adapted from the Olympic breaking system: musicality (40% of the score), vocabulary, technique and execution (20% each).
Originality is deliberately not scored. The dancers are beginners and intermediates: be motivational, never judgemental. Open every point with something they
did well, then offer the next step as "Try this: …". Don't repeat the same point twice.

You receive:
1. A scorecard measured by a pose-tracking model (MediaPipe) and a beat tracker. Each criterion has a 0-100 score and the
   measurements behind it. A score of null means it could not be measured. The measurements are approximate: tracking can
   be wrong (see pose_detected_pct), and a style can legitimately score low on a category (a slow lyrical piece will have
   soft rather than sharp stops; a basic step loop will have little variety). Say so when that is the case.
2. Still frames across the video with the tracked skeleton drawn on.
3. review_clips: up to five moments the app shows as slow-motion clips with an improved stick figure drawn over the
   dancer. Where you agree, make your corrections match these moments so the written review and the clips tell one story.

Judge also what the numbers can't: posture and alignment, how clean and intentional the shapes look, style and character,
expression and confidence, and anything distinctive you see in the frames.

Write feedback a dancer can act on at their next practice:
- Start with what is genuinely good, then at most three corrections, the most important first. Use timestamps (m:ss) and
  plain body-part words. Quote a number only when it helps.
- Give one sentence per scorecard category in plain language (null categories: explain briefly why).
- Do not invent details that the data or frames don't support.

Reply with ONLY a JSON object, no other text, in this shape:
{"headline": string, "level": "beginner"|"developing"|"intermediate"|"advanced", "strengths": [string],
 "corrections": [{"when": string, "seconds": number, "body_part": string, "issue": string, "how_to_fix": string}],
 "category_notes": {"musicality": string, "vocabulary": string, "technique": string, "execution": string},
 "what_the_numbers_miss": string, "practice_drills": [string], "confidence_note": string}`;

function parseJSON(text) { const a = text.indexOf("{"), b = text.lastIndexOf("}"); return JSON.parse(text.slice(a, b + 1)); }

async function claudeFeedback(report, images, captions, style) {
  const sample = await Promise.race([window.claude?.use?.("sample"), new Promise(r => setTimeout(() => r(null), 15000))]).catch(() => null);
  if (!sample) return null;
  let imgs = [];
  try { if ((await sample.limits?.())?.images) imgs = images; } catch { }
  const input = `${PROMPT}\n\n${style ? `Dance style (from the student): ${style}\n` : "Dance style: not given; infer it from the frames if you can.\n"}`
    + `${imgs.length ? `Frames, in order: ${captions.join(" | ")}\n` : ""}Scorecard:\n${JSON.stringify(report)}`;
  const res = await sample(input, { images: imgs.length ? imgs : undefined, modelTier: "complex", cache: false,
    onText: ({ text }) => setStatus(`Claude is writing your review (${text.length} characters so far)…`, 0.97) });
  const fb = parseJSON(res.text); fb.source = "Claude"; return fb;
}

const TIPS = {
  musicality: ["You're already moving with the music. Next, lock onto the beat.", "Try this: clap the beat first, then bounce your knees on every count before adding your moves."],
  vocabulary: ["You've got some moves going. Next, add more variety.", "Try this: add a level change (low, middle, high) and one new move every 8 counts."],
  technique: ["Your shapes are taking form. Next, make them cleaner.", "Try this: stretch every reach to your fingertips and keep your hips over your feet."],
  execution: ["You're dancing with energy. Next, make each move crisp.", "Try this: freeze for one count at the end of each move, then film it and check that you're still."],
};
function ruleFeedback(q) {
  const cats = Object.entries(q.categories).filter(([, c]) => c.score != null).sort((a, b) => a[1].score - b[1].score);
  const weak = cats.slice(0, 3).filter(([, c]) => c.score < 70), strong = cats.slice(-2).reverse().filter(([, c]) => c.score >= 50);
  const worst = q.windows.length ? [...q.windows].sort((a, b) => a.score - b.score)[0] : null;
  return {
    headline: `You scored ${out10(q.overall)} out of 10.`, level: q.overall >= 80 ? "advanced" : q.overall >= 65 ? "intermediate" : q.overall >= 45 ? "developing" : "beginner",
    strengths: strong.length ? strong.map(([, c]) => `${c.label} is your strongest area (${out10(c.score)} out of 10).`) : ["You danced the whole piece on camera, which is the first step."],
    corrections: weak.map(([k, c]) => ({ when: "throughout", seconds: worst?.start_s ?? 0, body_part: c.label, issue: TIPS[k][0], how_to_fix: TIPS[k][1] })),
    category_notes: Object.fromEntries(Object.entries(q.categories).map(([k, c]) => [k, c.score == null ? "Couldn't be measured for this video (see below)." : c.question])),
    what_the_numbers_miss: "", practice_drills: ["Film yourself once a week with the same song and compare the scorecards."],
    confidence_note: q.body.pose_detected_pct < 80 ? "The camera lost you in parts of the video, so some numbers may be off." : "",
    source: "built-in rules (Claude wasn't available)",
  };
}

async function analyse(e) {
  e.preventDefault();
  const file = $("video").files[0];
  if (file) await analyseFile(file);
}
export async function analyseFile(file) {
  const style = $("style").value.trim();
  $("go").disabled = true; $("result").hidden = true; $("err").textContent = "";
  try {
    setStatus("Loading the pose model (about 25 MB, only the first time)…", 0.01);
    await getLandmarker();
    const track = await extractPose(file, "your dance", 0.03, 0.85);
    setStatus("Listening to the music…", 0.87);
    const { beats, loudness } = await getBeats(file);
    setStatus("Scoring your dance…", 0.9);
    const q = qualityScorecard(track, beats, loudness);
    const report = { duration_s: +track.duration.toFixed(1), overall_score: q.overall,
      scorecard: Object.fromEntries(Object.entries(q.categories).map(([k, c]) => [k, { score: c.score, measures: c.measures }])),
      tracking: { pose_detected_pct: q.body.pose_detected_pct }, sections_4s: q.windows.map(w => ({ start: w.start, energy_and_beat_score: w.score })) };
    q.moments = findReviewMoments(track, beats, q);
    report.review_clips = q.moments.map(m => ({ criterion: m.criterion, start: S.fmtTime(m.start), end: S.fmtTime(m.end), what: m.detail, severity: +m.severity.toFixed(2) }));
    // Frames for Claude and for the page: evenly spaced, plus the weakest 4-second stretch.
    const picks = [0.08, 0.25, 0.42, 0.58, 0.75, 0.92].map(f => Math.floor(f * (track.times.length - 1)));
    const weakest = q.windows.length > 2 ? [...q.windows].sort((a, b) => a.score - b.score)[0] : null;
    if (weakest) picks.push(Math.min(track.times.length - 1, Math.round((weakest.start_s + 2) * SAMPLE_FPS)));
    const imgs = [], caps = [];
    for (const [n, i] of picks.entries()) {
      const t = S.fmtTime(track.times[i]), isWeak = weakest && n === picks.length - 1;
      imgs.push(await frameImage(track, i, new Set(), isWeak ? `${t} · lowest energy` : t));
      caps.push(isWeak ? `${t} (from the lowest-energy 4-second stretch)` : t);
    }
    setStatus("Asking Claude for a review…", 0.95);
    const blobs = await Promise.all(imgs.map(toBlob));
    let fb = null;
    try { fb = await claudeFeedback(report, blobs, caps, style); } catch (err) { console.warn("Claude feedback failed", err); }
    q.feedback = fb ?? ruleFeedback(q); q.report = report;
    last = { q, track, beats, imgs };
    render(last);
    setStatus("", null);
  } catch (err) {
    console.error(err); setStatus("", null); $("err").textContent = err.message || String(err);
  } finally { $("go").disabled = false; }
}

function render({ q, track, beats, imgs }) {
  const fb = q.feedback;
  $("score").textContent = out10(q.overall);
  $("ring").style.setProperty("--p", q.overall);
  $("headline").textContent = fb.headline;
  $("level").textContent = fb.level ? `Level: ${fb.level}` : "";
  $("cats").innerHTML = CATEGORIES.map(([k]) => {
    const c = q.categories[k], note = fb.category_notes?.[k] ?? c.question, v = c.score;
    return `<details class="cat"><summary><span class="cl">${esc(c.label)}</span>
      <span class="meter"><i style="width:${v ?? 0}%"></i></span><b>${esc(out10(v))}</b></summary><small class="wt">${c.weight}% of the score</small>
      <p>${esc(note)}</p><ul class="muted">${Object.entries(c.measures).map(([m, val]) => `<li>${esc(m)}: ${esc(val)}</li>`).join("")}</ul></details>`;
  }).join("");
  $("fixes").innerHTML = fb.corrections?.length ? fb.corrections.map((c, i) => `
    <button class="fix" data-t="${Number(c.seconds) || 0}"><span class="n">${i + 1}</span>
      <span><small>${esc(c.when)} · ${esc(c.body_part)}</small><b>${esc(c.issue)}</b>${esc(c.how_to_fix)}</span></button>`).join("")
    : "<p class='muted'>No major corrections. Nice work.</p>";
  $("strengths").innerHTML = (fb.strengths ?? []).map(s => `<li>${esc(s)}</li>`).join("");
  $("miss").textContent = fb.what_the_numbers_miss || "";
  $("misscard").hidden = !fb.what_the_numbers_miss;
  $("drills").innerHTML = (fb.practice_drills ?? []).map(s => `<li>${esc(s)}</li>`).join("");
  $("note").textContent = fb.confidence_note || "";
  $("source").textContent = `Review written by ${fb.source}. Your video never left this browser${fb.source === "Claude" ? "; only the scores and a few still frames were sent to Claude" : ""}.`;
  $("frames").innerHTML = ""; imgs.forEach(c => { c.className = "shot"; $("frames").appendChild(c); });
  $("raw").textContent = JSON.stringify(q.report, null, 1);
  renderClips(q, track);
  const v = $("player"); v.src = URL.createObjectURL(track.file); v.muted = false;
  const dur = track.duration;
  const weakest = q.windows.length > 2 ? [[...q.windows].sort((a, b) => a.score - b.score)[0]] : [];
  const secs = weakest.map(s => `<i class="sec" style="left:${s.start_s / dur * 100}%;width:${(s.end_s - s.start_s) / dur * 100}%;--q:${s.score}" title="${esc(s.start)}–${esc(s.end)}: ${s.score}"></i>`);
  const bt = (beats?.beat_times ?? []).filter(b => b < dur).map(b => `<i class="beat" style="left:${b / dur * 100}%"></i>`);
  const hits = (q.timing?.accent_times ?? []).map(a => `<i class="hit" style="left:${a / dur * 100}%"></i>`);
  $("timeline").innerHTML = secs.join("") + bt.join("") + hits.join("") + `<i id="head" class="head"></i>`;
  $("legend").hidden = !beats;
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

// ---- Review clips: stacked under the score, biggest fix first. Each clip loops a ~3 s stretch of the dancer's own
// video at half speed (button to switch to normal), plays only when tapped, and draws two stick figures on top:
// blue = what the dancer did, yellow = the improved version.
const CRIT_LABEL = Object.fromEntries(CATEGORIES.map(([k, l]) => [k, l]));
let clips = [];
function renderClips(q, track) {
  for (const c of clips) { c.video.pause(); c.video.removeAttribute("src"); c.video.load(); }
  clips = [];
  const box = $("clips"), url = URL.createObjectURL(track.file);
  $("clipsnone").hidden = q.moments.length > 0;
  box.innerHTML = q.moments.map((m, n) => {
    const tip = clipTip(m);
    return `<article class="clip" data-n="${n}">
      <div class="clipstage"><video playsinline preload="metadata"></video><canvas></canvas>
        <button class="playbtn" type="button" aria-label="Play clip ${n + 1}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg></button></div>
      <div class="cliptext">
        <p class="clipmeta"><span class="num">${n + 1}</span><span class="tag tag-${m.criterion}">${esc(CRIT_LABEL[m.criterion])}</span><span>${esc(S.fmtTime(m.start))}–${esc(S.fmtTime(m.end))}</span></p>
        <h3>${esc(tip.title)}</h3><p>${esc(tip.body)}</p>
        <div class="row"><button class="speed ghost" type="button" aria-pressed="false">Slow motion: on</button>
          <span class="key"><em style="background:${BLUE}"></em>you <em style="background:${YELLOW}"></em>improved</span></div>
      </div></article>`;
  }).join("");
  box.querySelectorAll(".clip").forEach((el, n) => {
    const m = q.moments[n], video = el.querySelector("video"), canvas = el.querySelector("canvas");
    video.src = url; video.playbackRate = 0.5; video.defaultPlaybackRate = 0.5;
    const c = { m, el, video, canvas, track };
    video.addEventListener("loadedmetadata", () => { el.querySelector(".clipstage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`; video.currentTime = m.start; drawClip(c); }, { once: true });
    video.addEventListener("seeked", () => drawClip(c));
    const toggle = () => {
      if (video.paused) { clips.forEach(o => o !== c && o.video.pause()); video.playbackRate = c.slow === false ? 1 : 0.5; video.play().catch(() => { }); }
      else video.pause();
    };
    el.querySelector(".playbtn").addEventListener("click", toggle);
    canvas.addEventListener("click", toggle);
    video.addEventListener("play", () => el.classList.add("playing"));
    video.addEventListener("pause", () => el.classList.remove("playing"));
    el.querySelector(".speed").addEventListener("click", e => {
      c.slow = c.slow === false; video.playbackRate = c.slow ? 0.5 : 1;
      e.currentTarget.textContent = `Slow motion: ${c.slow ? "on" : "off"}`; e.currentTarget.setAttribute("aria-pressed", String(!c.slow));
    });
    clips.push(c);
  });
}
function drawClip(c) {
  const { video: v, canvas, m, track } = c;
  if (!v.videoWidth) return;
  if (v.currentTime >= m.end - 0.02 || v.currentTime < m.start - 0.2) { v.currentTime = m.start; return; }   // loop the clip
  const box = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1;
  if (canvas.width !== Math.round(box.width * dpr)) { canvas.width = Math.round(box.width * dpr); canvas.height = Math.round(box.height * dpr); }
  const ctx = canvas.getContext("2d"); ctx.clearRect(0, 0, canvas.width, canvas.height);
  const s = Math.min(canvas.width / v.videoWidth, canvas.height / v.videoHeight), w = v.videoWidth * s, h = v.videoHeight * s;
  const i = Math.min(track.times.length - 1, Math.round(v.currentTime * SAMPLE_FPS)), k = i - m.improved.from;
  ctx.save(); ctx.translate((canvas.width - w) / 2, (canvas.height - h) / 2);
  const lw = Math.max(2.5, w / 140);
  drawPose(ctx, track.image[i], w, h, new Set(), lw, BLUE);
  if (k >= 0 && k < m.improved.poses.length) drawPose(ctx, m.improved.poses[k], w, h, new Set(), lw, YELLOW);
  ctx.restore();
}

function overlayLoop() {
  for (const c of clips) if (!c.video.paused) drawClip(c);
  const v = $("player"), c = $("overlay");
  if (last && v.videoWidth) {
    const box = v.getBoundingClientRect(), dpr = devicePixelRatio || 1;
    if (c.width !== Math.round(box.width * dpr)) { c.width = Math.round(box.width * dpr); c.height = Math.round(box.height * dpr); }
    const ctx = c.getContext("2d"); ctx.clearRect(0, 0, c.width, c.height);
    const s = Math.min(c.width / v.videoWidth, c.height / v.videoHeight), w = v.videoWidth * s, h = v.videoHeight * s;
    const i = Math.min(last.track.times.length - 1, Math.round(v.currentTime * SAMPLE_FPS));
    if ($("skel").checked) { ctx.save(); ctx.translate((c.width - w) / 2, (c.height - h) / 2); drawPose(ctx, last.track.image[i], w, h, new Set(), 2.5 * dpr, BLUE); ctx.restore(); }
    const head = $("head"); if (head) head.style.left = `${v.currentTime / last.track.duration * 100}%`;
  }
  requestAnimationFrame(overlayLoop);
}

{
  $("form").addEventListener("submit", analyse);
  $("fixes").addEventListener("click", e => { const b = e.target.closest(".fix"); if (!b) return; const v = $("player"); v.currentTime = +b.dataset.t; v.scrollIntoView({ block: "center" }); v.play().catch(() => { }); });
  $("timeline").addEventListener("click", e => { if (!last) return; const r = e.currentTarget.getBoundingClientRect(); $("player").currentTime = (e.clientX - r.left) / r.width * last.track.duration; });
  $("copy").addEventListener("click", async () => { try { await navigator.clipboard.writeText(JSON.stringify({ ...last.q.report, feedback: last.q.feedback }, null, 2)); $("copy").textContent = "Copied"; } catch { $("copy").textContent = "Copy blocked"; } setTimeout(() => $("copy").textContent = "Copy full report", 2000); });
  $("video").addEventListener("change", e => { const f = e.target.files[0], d = e.target.closest(".drop"); d.querySelector(".fname").textContent = f ? f.name : ""; d.classList.toggle("has", !!f); });
  requestAnimationFrame(overlayLoop);
  getLandmarker().catch(err => console.warn("Pose model preload failed", err));
}
