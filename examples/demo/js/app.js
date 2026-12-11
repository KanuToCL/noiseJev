// Wiring: decode the embedded WAV, build the views, drive them from the <audio> clock.
(function (NJ) {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const data = window.NOISEJEV_DEMO;
  if (!data) { $("status").textContent = "data.js did not load."; return; }

  const { bytes, pcm } = NJ.decodeWav(data.wav_base64);
  const replay = new NJ.Replay(data);
  const audio = $("audio");
  audio.src = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));

  const seek = (t) => { audio.currentTime = Math.min(replay.duration, Math.max(0, t)); dirty = true; };
  const spanS = 8;
  let views = null, dirty = true, lastT = -1;

  function build() {
    const spec = NJ.spectrogram(pcm, replay.sr, NJ.SPEC_OPTIONS);
    views = {
      spectrogram: new NJ.SpectrogramView($("spectrogram"), spec, replay, spanS),
      wave: new NJ.WaveView($("wave"), pcm, replay, spanS),
      spectrum: new NJ.SpectrumView($("spectrum"), pcm, replay),
      lamps: new NJ.LampsView($("lamps"), replay, seek),
      timeline: new NJ.TimelineView($("timeline"), pcm, replay, seek),
      score: new NJ.ScoreboardView($("scoreboard"), replay),
      log: new NJ.LogView($("log"), replay),
    };
    fillSummary();
    const followHash = () => { // e.g. index.html#t=67 opens at 1:07
      const m = location.hash.match(/t=([\d.]+)/);
      if (m) seek(parseFloat(m[1]));
    };
    window.addEventListener("hashchange", followHash);
    followHash();
    $("status").textContent = "";
    document.body.classList.add("is-ready");
    requestAnimationFrame(frame);
  }

  function fillSummary() {
    const s = data.outcomes.summary, n = data.clean_control.openings.length;
    $("final").textContent = `On this clip RC1 detected ${s.detected} of ${s.episodes} faults ` +
      `(${s.within_1s} within 1 s, median ${s.median_delay_s.toFixed(2)} s after injection), with ` +
      `${s.false_alarm} false alarms on the clean speech between faults and ${s.confusion} extra ` +
      `alerts of another type while a fault played. The same speech with no faults added produced ` +
      `${n} alert${n === 1 ? "" : "s"} in ${Math.round(data.clean_control.seconds)} s.`;
    $("duration").textContent = NJ.fmtTime(replay.duration);
  }

  function frame() {
    const t = audio.currentTime;
    if (t !== lastT || dirty) {
      views.spectrogram.draw(t); views.wave.draw(t); views.spectrum.draw(t); views.timeline.draw(t);
      views.lamps.update(t); views.score.update(t); views.log.update(t);
      $("clock").textContent = NJ.fmtTime(t);
      lastT = t; dirty = false;
    }
    requestAnimationFrame(frame);
  }

  const play = $("play");
  const sync = () => {
    play.textContent = audio.paused ? "▶ Play" : "❚❚ Pause";
    play.setAttribute("aria-pressed", String(!audio.paused));
  };
  play.addEventListener("click", () => (audio.paused ? audio.play() : audio.pause()));
  $("restart").addEventListener("click", () => { seek(0); audio.play(); });
  audio.addEventListener("play", sync);
  audio.addEventListener("pause", sync);
  audio.addEventListener("ended", sync);
  audio.addEventListener("seeked", () => { dirty = true; });
  window.addEventListener("resize", () => { dirty = true; });
  // Space always toggles playback; it must not re-press a focused lamp or Restart button.
  const spaceIsOurs = (ev) => ev.code === "Space" && ev.target !== play && !ev.target.closest("input, textarea, select");
  document.addEventListener("keydown", (ev) => {
    if (spaceIsOurs(ev)) { ev.preventDefault(); if (!ev.repeat) play.click(); }
    if (ev.target.closest("input, textarea, select")) return;
    if (ev.code === "ArrowRight") seek(audio.currentTime + 5);
    if (ev.code === "ArrowLeft") seek(audio.currentTime - 5);
  });
  document.addEventListener("keyup", (ev) => { if (spaceIsOurs(ev)) ev.preventDefault(); });

  $("status").textContent = "Preparing spectrogram…";
  setTimeout(build, 30); // let the page paint first
})(window.NJ = window.NJ || {});
