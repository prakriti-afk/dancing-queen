// Live recording: the dancer pastes a YouTube link, turns on the camera, taps Record, gets a countdown, then the
// song and the recording start together. The song plays out loud from YouTube's own player (YouTube doesn't let
// apps take its sound directly), and the microphone picks it up, so the app can still hear the beat.
import { analyseFile } from "./app.js";

const $ = id => document.getElementById(id);
const COUNTDOWN = 3, MAX_SECONDS = 120;
let facing = "user", stream = null, player = null, ytReady = null, recorder = null, chunks = [], timer = null, startedAt = 0, songId = null, busy = false;

// "https://youtu.be/ID", "https://www.youtube.com/watch?v=ID", "/shorts/ID", "/embed/ID", "music.youtube.com/watch?v=ID"
export function youTubeId(text) {
  try {
    const u = new URL(text.trim());
    if (!/(^|\.)youtube\.com$|(^|\.)youtu\.be$|(^|\.)youtube-nocookie\.com$/.test(u.hostname)) return null;
    if (u.hostname.endsWith("youtu.be")) return u.pathname.slice(1).split("/")[0] || null;
    const v = u.searchParams.get("v"); if (v) return v;
    const m = u.pathname.match(/\/(?:shorts|embed|live|v)\/([\w-]{6,})/); return m ? m[1] : null;
  } catch { return null; }
}

function loadYouTubeApi() {
  ytReady ??= new Promise((ok, fail) => {
    if (window.YT?.Player) return ok();
    window.onYouTubeIframeAPIReady = ok;
    const s = document.createElement("script"); s.src = "https://www.youtube.com/iframe_api"; s.onerror = () => { ytReady = null; fail(new Error("Couldn't reach YouTube. Check your internet connection.")); };
    document.head.appendChild(s);
  });
  return ytReady;
}

function say(id, text, bad = false) { const el = $(id); el.textContent = text; el.classList.toggle("bad", bad); }

async function useSong() {
  const id = youTubeId($("yt").value);
  if (!id) return say("ytmsg", "That doesn't look like a YouTube link. Copy the link from YouTube's Share button and paste it here.", true);
  say("ytmsg", "Loading the song…");
  try {
    await loadYouTubeApi();
    if (player) { player.cueVideoById(id); songId = id; say("ytmsg", "Song ready."); updateButtons(); return; }
    player = new YT.Player("ytplayer", { width: 200, height: 200, videoId: id, playerVars: { playsinline: 1, controls: 1, rel: 0 },
      events: {
        onReady: () => { songId = id; $("ytbox").hidden = false; say("ytmsg", "Song ready."); updateButtons(); },
        onStateChange: e => { if (e.data === YT.PlayerState.PLAYING) startRecorder(); if (e.data === YT.PlayerState.ENDED) stop(); },
        onError: () => { songId = null; updateButtons(); say("ytmsg", "YouTube won't play this song inside other apps. Try a different upload of the same song.", true); },
      } });
  } catch (err) { say("ytmsg", err.message, true); }
}

async function cameraOn() {
  if (recorder || busy) return;
  if (!navigator.mediaDevices?.getUserMedia) return say("recmsg", "This browser can't use the camera. Try Chrome, Safari or Edge, or upload a video instead.", true);
  const old = stream; stream = null; old?.getTracks().forEach(t => t.stop());
  try {
    // Echo cancellation and noise suppression are turned off so the music from the speaker isn't filtered out.
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    $("cam").srcObject = stream; $("camstage").classList.add("on"); $("camstage").classList.toggle("mirror", facing === "user");
    say("recmsg", "Step back until your whole body is in the picture, head to feet.");
  } catch (err) {
    say("recmsg", err.name === "NotAllowedError" ? "Camera access was blocked. Allow the camera and microphone for this site in your browser settings, then try again." : `Couldn't start the camera (${err.message}).`, true);
  }
  updateButtons();
}

function setMode(mode) {
  for (const m of ["record", "upload"]) {
    $(`mode-${m}`).setAttribute("aria-pressed", String(m === mode));
    $(`panel-${m}`).hidden = m !== mode;
  }
}

function updateButtons() {
  const rec = recorder?.state === "recording" || busy;
  $("camon").hidden = !!stream; $("facing").hidden = !!stream; $("camoff").hidden = !stream || rec; $("rec").hidden = !stream || rec; $("stop").hidden = !rec;
  $("rec").disabled = !stream;
  $("rec").textContent = songId ? "Record" : "Record without music";
}

function pickType() {
  for (const t of ["video/mp4;codecs=avc1,mp4a", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm"])
    if (window.MediaRecorder?.isTypeSupported?.(t)) return t;
  return "";
}

async function record() {
  if (!stream || busy) return;
  if (!window.MediaRecorder) return say("recmsg", "This browser can't record video. Try Chrome or Safari, or upload a video instead.", true);
  busy = true; updateButtons();
  // Countdown, then start the song. The recording starts the moment YouTube reports the song is playing.
  const box = $("count"); box.hidden = false;
  for (let s = COUNTDOWN; s > 0; s--) { box.textContent = s; await new Promise(r => setTimeout(r, 1000)); if (!busy) { box.hidden = true; return; } }
  box.hidden = true;
  if (songId && player) { player.seekTo(0, true); player.playVideo(); setTimeout(() => { if (!recorder && busy) startRecorder(); }, 4000); }
  else startRecorder();
}

function startRecorder() {
  if (!busy || recorder) return;
  chunks = [];
  const type = pickType();
  recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
  recorder.ondataavailable = e => e.data.size && chunks.push(e.data);
  recorder.onstop = finish;
  recorder.start(1000); startedAt = performance.now();
  $("recdot").hidden = false;
  timer = setInterval(() => {
    const s = (performance.now() - startedAt) / 1000;
    $("recdot").textContent = `● Recording ${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
    if (s >= MAX_SECONDS) stop();
  }, 250);
  updateButtons();
}

function stop() {
  busy = false; clearInterval(timer); $("recdot").hidden = true; $("count").hidden = true;
  try { player?.pauseVideo(); } catch { }
  if (recorder?.state === "recording") recorder.stop(); else { recorder = null; updateButtons(); }
}

async function finish() {
  const type = recorder.mimeType || chunks[0]?.type || "video/webm";
  recorder = null; updateButtons();
  const blob = new Blob(chunks, { type }); chunks = [];
  if (blob.size < 1000) return say("recmsg", "The recording came out empty. Please try again.", true);
  const file = new File([blob], `my-dance.${type.includes("mp4") ? "mp4" : "webm"}`, { type });
  say("recmsg", "Recording saved. Analysing your dance…");
  await analyseFile(file);
}


{
  // Front or back camera is chosen before the camera turns on; "Change camera" turns it off to choose again.
  $("facing").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; facing = b.dataset.f;
    $("facing").querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); });
  $("camoff").addEventListener("click", () => { if (recorder || busy) return; stream?.getTracks().forEach(t => t.stop()); stream = null;
    $("cam").srcObject = null; $("camstage").classList.remove("on", "mirror"); say("recmsg", ""); updateButtons(); });
  $("mode-record").addEventListener("click", () => setMode("record"));
  $("mode-upload").addEventListener("click", () => setMode("upload"));
  $("ytload").addEventListener("click", useSong);
  $("yt").addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); useSong(); } });
  $("camon").addEventListener("click", cameraOn);
  $("rec").addEventListener("click", record);
  $("stop").addEventListener("click", stop);
  updateButtons();
}
