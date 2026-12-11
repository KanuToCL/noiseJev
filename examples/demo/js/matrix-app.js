// Wiring for the fault-matrix page: decode the embedded WAV, build the board, drive it from the <audio> clock.
// ?capture hides the transport, fills the viewport and exposes window.njRenderAt(t) for frame-by-frame
// recording (the audio clock is then ignored); #t=67 opens at 1:07.
(function (NJ) {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const data = window.NOISEJEV_DEMO;
  if (!data) { $("status").textContent = "data.js did not load."; return; }
  const capture = new URLSearchParams(location.search).has("capture");
  if (capture) document.body.classList.add("is-capture");

  const { bytes, pcm } = NJ.decodeWav(data.wav_base64);
  const replay = new NJ.Replay(data);
  const audio = $("audio");
  audio.src = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));

  let board = null, dirty = true, lastT = -1;
  const seek = (t) => { audio.currentTime = Math.min(replay.duration, Math.max(0, t)); dirty = true; };
  const extraBy = (t, kinds) => replay.extra.filter((x) => x.time_s <= t && kinds.includes(x.kind)).length;

  function tally(t) {
    const s = replay.summaryAt(t);
    $("t-hit").textContent = s.detected;
    $("t-miss").textContent = s.missed;
    $("t-wrong").textContent = extraBy(t, ["confusion", "false_alarm"]);
    $("t-other").textContent = extraBy(t, ["repeat", "warmup"]);
    $("t-of").textContent = `of ${replay.episodes.length} faults`;
  }

  function render(t) {
    board.draw(t); tally(t);
    $("clock").textContent = NJ.fmtTime(t);
  }

  function frame() {
    const t = audio.currentTime;
    if (t !== lastT || dirty) { render(t); lastT = t; dirty = false; }
    requestAnimationFrame(frame);
  }

  function build() {
    board = new NJ.MatrixBoard($("board"), NJ.spectrogram(pcm, replay.sr, NJ.SPEC_OPTIONS), replay, seek);
    $("duration").textContent = NJ.fmtTime(replay.duration);
    const followHash = () => {
      const m = location.hash.match(/t=([\d.]+)/);
      if (m) seek(parseFloat(m[1]));
    };
    window.addEventListener("hashchange", followHash);
    followHash();
    $("status").textContent = "";
    document.body.classList.add("is-ready");
    if (capture) { window.njRenderAt = render; render(audio.currentTime); }
    else requestAnimationFrame(frame);
  }

  const play = $("play");
  const sync = () => { play.textContent = audio.paused ? "▶ Play" : "❚❚ Pause"; };
  play.addEventListener("click", () => (audio.paused ? audio.play() : audio.pause()));
  audio.addEventListener("play", sync);
  audio.addEventListener("pause", sync);
  audio.addEventListener("ended", sync);
  audio.addEventListener("seeked", () => { dirty = true; });
  window.addEventListener("resize", () => { dirty = true; });
  const spaceIsOurs = (ev) => ev.code === "Space" && ev.target !== play && !ev.target.closest("input, textarea, select");
  document.addEventListener("keydown", (ev) => {
    if (spaceIsOurs(ev)) { ev.preventDefault(); if (!ev.repeat) play.click(); }
    if (ev.code === "ArrowRight") seek(audio.currentTime + 5);
    if (ev.code === "ArrowLeft") seek(audio.currentTime - 5);
  });
  document.addEventListener("keyup", (ev) => { if (spaceIsOurs(ev)) ev.preventDefault(); });

  $("status").textContent = "Preparing spectrogram…";
  setTimeout(build, 30);
})(window.NJ = window.NJ || {});
