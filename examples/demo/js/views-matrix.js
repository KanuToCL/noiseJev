// Fault-matrix board: whole-clip spectrogram on top, one row per fault below, one shared time axis,
// and a playhead through both. Plain styling on purpose: colour only in the spectrogram (magma) and
// the outcome markers. Everything drawn is a pure function of audio time t.
(function (NJ) {
  "use strict";
  const INK = "#111", MUTED = "#666", GRID = "#ddd", FAULT = "#e4e4e4", BG = "#fff";
  const MARK = { hit: "#1a9e3f", miss: "#d62828", wrong: "#f08c00", other: "#888" };
  const SHORT = {
    noise: "Noise", music: "Music", reverb: "Reverb", clipping: "Clipping", lowpass: "Low-pass",
    highpass: "High-pass", codec: "Codec", packet_loss: "Packet loss", hum: "Hum", clicks: "Clicks",
    pitch_shift: "Pitch shift", time_stretch: "Time stretch",
  };
  const tickS = (duration) => (duration > 90 ? 15 : 10);
  // matplotlib "magma" sampled at nine evenly spaced points, linearly interpolated to 256 entries
  const MAGMA = ["#000004", "#1c1044", "#4f127b", "#812581", "#b5367a", "#e55064", "#fb8761", "#fec287", "#fcfdbf"];

  function magmaLut() {
    const stops = MAGMA.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const x = i / 255 * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(x)), f = x - k;
      for (let c = 0; c < 3; c++) lut[3 * i + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f;
    }
    return lut;
  }

  // Every marker is fixed up front by the Python scoring; the board only reveals them as t passes.
  // Each alert marker carries the span its alert stayed open, from RC1's real on/off transitions.
  function markers(replay) {
    const spanFrom = (label, t) => replay.spans.find((sp) => sp.label === label && Math.abs(sp.on - t) < 1e-3) || null;
    const out = [];
    for (const ep of replay.episodes) {
      out.push(ep.outcome === "detected"
        ? { kind: "hit", label: ep.label, t: ep.alert_on_s, text: `+${ep.delay_s.toFixed(1)} s`, span: spanFrom(ep.label, ep.alert_on_s) }
        : { kind: "miss", label: ep.label, t: ep.resolveAt, text: "missed", span: null });
    }
    const text = { confusion: "wrong type", false_alarm: "false alarm", repeat: "repeat", warmup: "warm-up" };
    for (const x of replay.extra) {
      const wrong = x.kind === "confusion" || x.kind === "false_alarm";
      out.push({ kind: wrong ? "wrong" : "other", label: x.label, t: x.time_s, text: text[x.kind] || x.kind, span: spanFrom(x.label, x.time_s) });
    }
    return out.sort((a, b) => a.t - b.t);
  }

  function glyph(ctx, kind, x, y, r) {
    ctx.beginPath();
    if (kind === "hit") { ctx.moveTo(x, y - r); ctx.lineTo(x + r, y + r * 0.8); ctx.lineTo(x - r, y + r * 0.8); ctx.closePath(); }
    else if (kind === "miss") ctx.arc(x, y, r * 0.8, 0, 2 * Math.PI);
    else if (kind === "wrong") ctx.rect(x - r * 0.7, y - r * 0.7, r * 1.4, r * 1.4);
    else { ctx.moveTo(x, y - r); ctx.lineTo(x + r * 0.8, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r * 0.8, y); ctx.closePath(); }
    ctx.fillStyle = MARK[kind]; ctx.fill();
  }

  NJ.MatrixBoard = function (canvas, spec, replay, seek) {
    const rows = replay.order; // injection order
    const marks = markers(replay);
    const opt = NJ.SPEC_OPTIONS;
    let geo = null, bg = null;

    const full = document.createElement("canvas"); // spectrogram at native resolution, built once
    full.width = spec.frames; full.height = spec.rows;
    {
      const img = full.getContext("2d").createImageData(spec.frames, spec.rows), lut = magmaLut();
      for (let f = 0; f < spec.frames; f++) {
        for (let r = 0; r < spec.rows; r++) {
          const v = spec.data[f * spec.rows + r], p = 4 * ((spec.rows - 1 - r) * spec.frames + f);
          img.data[p] = lut[3 * v]; img.data[p + 1] = lut[3 * v + 1]; img.data[p + 2] = lut[3 * v + 2]; img.data[p + 3] = 255;
        }
      }
      full.getContext("2d").putImageData(img, 0, 0);
    }

    function layout(w, h, dpr) {
      const left = w < 900 ? 84 : 110, right = 12, specTop = 4, axisH = 22;
      const specH = Math.round(h * 0.28);
      const mTop = specTop + specH + 10;
      const rowH = (h - mTop - axisH) / rows.length;
      const pw = w - left - right;
      return {
        w, h, dpr, narrow: w < 900, left, pw, specTop, specH, mTop, rowH, mBottom: mTop + rowH * rows.length,
        xOf: (s) => left + pw * s / replay.duration,
        tOf: (x) => (x - left) / pw * replay.duration,
      };
    }

    // Everything that does not move: spectrogram, grid, fault boxes, row labels, time axis.
    function renderBackground(g) {
      const c = document.createElement("canvas");
      c.width = Math.round(g.w * g.dpr); c.height = Math.round(g.h * g.dpr);
      const ctx = c.getContext("2d"); ctx.setTransform(g.dpr, 0, 0, g.dpr, 0, 0);
      ctx.fillStyle = BG; ctx.fillRect(0, 0, g.w, g.h);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
      ctx.drawImage(full, 0, 0, spec.frames, spec.rows, g.left, g.specTop, g.pw, g.specH);
      ctx.strokeStyle = GRID; ctx.lineWidth = 1;
      ctx.strokeRect(g.left + 0.5, g.specTop + 0.5, g.pw - 1, g.specH - 1);

      ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = MUTED; ctx.textBaseline = "middle"; ctx.textAlign = "right";
      for (const [f, text] of [[100, "100 Hz"], [1000, "1 kHz"], [4000, "4 kHz"]]) {
        ctx.fillText(text, g.left - 6, g.specTop + g.specH * (1 - Math.log(f / opt.fmin) / Math.log(opt.fmax / opt.fmin)));
      }

      ctx.font = `${g.narrow ? 11 : 12}px system-ui, sans-serif`;
      rows.forEach((label, r) => {
        const y = g.mTop + r * g.rowH;
        const ep = replay.episodes.find((e) => e.label === label);
        if (ep) { ctx.fillStyle = FAULT; ctx.fillRect(g.xOf(ep.start_s), y + 2, g.xOf(ep.end_s) - g.xOf(ep.start_s), g.rowH - 4); }
        ctx.fillStyle = GRID; ctx.fillRect(g.left, Math.round(y + g.rowH) - 0.5, g.pw, 1);
        ctx.fillStyle = INK; ctx.textAlign = "right";
        ctx.fillText(g.narrow ? SHORT[label] : NJ.TITLES[label], g.left - 6, y + g.rowH / 2);
      });
      ctx.fillStyle = GRID; ctx.fillRect(g.left, Math.round(g.mTop) - 0.5, g.pw, 1);

      ctx.font = "11px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.fillStyle = MUTED;
      for (let s = 0; s <= replay.duration; s += tickS(replay.duration)) {
        const x = Math.round(g.xOf(s)) + 0.5;
        ctx.fillStyle = GRID; ctx.fillRect(x, g.mTop, 1, g.mBottom - g.mTop);
        ctx.fillStyle = MUTED; ctx.fillText(NJ.fmtTime(s, false), x, g.mBottom + 12);
      }
      return c;
    }

    this.draw = function (t) {
      const { ctx, w, h } = NJ.fitCanvas(canvas);
      const dpr = window.devicePixelRatio || 1;
      if (!geo || geo.w !== w || geo.h !== h || geo.dpr !== dpr) { geo = layout(w, h, dpr); bg = renderBackground(geo); }
      const g = geo, x = g.xOf(t);
      ctx.drawImage(bg, 0, 0, w, h);

      ctx.font = `${g.narrow ? 10 : 11}px system-ui, sans-serif`; ctx.textBaseline = "alphabetic";
      for (const m of marks) {
        if (m.t > t) break;
        const y = g.mTop + (rows.indexOf(m.label) + 0.5) * g.rowH, mx = g.xOf(m.t), r = Math.min(7, g.rowH * 0.3);
        if (m.span) { // the alert stays open until RC1 closes it; a short cap marks the close
          const closed = t >= m.span.off, x1 = g.xOf(closed ? m.span.off : t);
          ctx.fillStyle = MARK[m.kind];
          ctx.fillRect(mx, y - 1.5, x1 - mx, 3);
          if (closed) ctx.fillRect(x1 - 2, y - r * 0.6, 2, r * 1.2);
        }
        glyph(ctx, m.kind, mx, y, r);
        const tw = ctx.measureText(m.text).width, fits = mx + r + 4 + tw < g.w - 2;
        ctx.textAlign = fits ? "left" : "right"; ctx.fillStyle = INK;
        ctx.fillText(m.text, fits ? mx + r + 3 : mx - r - 3, y - 4); // above the line
      }

      ctx.fillStyle = BG; // white over the dark spectrogram, black over the matrix
      ctx.fillRect(Math.round(x) - 0.5, g.specTop, 2, g.specH);
      ctx.fillStyle = INK;
      ctx.fillRect(Math.round(x), g.specTop + g.specH, 1, g.mBottom - g.specTop - g.specH);
    };

    let dragging = false;
    const seekTo = (ev) => {
      if (!geo) return;
      const px = ev.clientX - canvas.getBoundingClientRect().left;
      if (px >= geo.left - 4) seek(geo.tOf(px));
    };
    canvas.addEventListener("pointerdown", (ev) => { dragging = true; canvas.setPointerCapture(ev.pointerId); seekTo(ev); });
    canvas.addEventListener("pointermove", (ev) => { if (dragging) seekTo(ev); });
    canvas.addEventListener("pointerup", () => { dragging = false; });
  };
})(window.NJ = window.NJ || {});
