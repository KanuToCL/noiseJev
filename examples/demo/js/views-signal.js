// Audio views, all driven by audio time t:
//   SpectrogramView — scrolling log-frequency spectrogram with "injected" and "RC1 alert" strips
//   WaveView        — scrolling waveform on the same time axis, amber while a fault is injected
//   SpectrumView    — live spectrum with phosphor-style persistence and a decaying peak hold
(function (NJ) {
  "use strict";
  const C = NJ.COLORS;
  const AXIS = 40;              // left margin shared by spectrogram and waveform so time aligns
  const FMIN = 40, FMAX = 8000;
  const FREQ_TICKS = [50, 100, 200, 500, 1000, 2000, 4000, 8000];
  const fLabel = (f) => (f >= 1000 ? `${f / 1000}k` : `${f}`);
  const yOfF = (f, y0, h) => y0 + h * (1 - Math.log(f / FMIN) / Math.log(FMAX / FMIN));

  function colormap() {
    const stops = [[0, [13, 27, 33]], [0.3, [22, 62, 76]], [0.55, [33, 128, 122]],
      [0.75, [96, 225, 192]], [0.9, [232, 230, 150]], [1, [255, 247, 220]]];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const v = i / 255;
      let k = 0;
      while (k < stops.length - 2 && v > stops[k + 1][0]) k++;
      const [a, ca] = stops[k], [b, cb] = stops[k + 1];
      const f = Math.min(1, Math.max(0, (v - a) / (b - a)));
      for (let c = 0; c < 3; c++) lut[3 * i + c] = ca[c] + (cb[c] - ca[c]) * f;
    }
    return lut;
  }

  function labelIfFits(ctx, text, x, y, room) { // never squash text into a narrow bar
    if (ctx.measureText(text).width <= room) ctx.fillText(text, x, y);
  }

  function stackRows(items) { // greedy rows so overlapping bars don't hide each other
    const ends = [];
    return items.map((it) => {
      let r = ends.findIndex((e) => e <= it.a);
      if (r < 0) { r = ends.length; ends.push(0); }
      ends[r] = it.b;
      return Object.assign({ row: r }, it);
    });
  }

  NJ.SPEC_OPTIONS = { n: 1024, hop: 160, rows: 180, fmin: FMIN, fmax: FMAX, floorDb: -100, rangeDb: 72 };

  NJ.SpectrogramView = function (canvas, spec, replay, spanS) {
    const off = document.createElement("canvas");
    off.width = spec.frames; off.height = spec.rows;
    const img = off.getContext("2d").createImageData(spec.frames, spec.rows);
    const lut = colormap();
    for (let f = 0; f < spec.frames; f++) {
      for (let r = 0; r < spec.rows; r++) {
        const v = spec.data[f * spec.rows + r], p = 4 * ((spec.rows - 1 - r) * spec.frames + f);
        img.data[p] = lut[3 * v]; img.data[p + 1] = lut[3 * v + 1]; img.data[p + 2] = lut[3 * v + 2]; img.data[p + 3] = 255;
      }
    }
    off.getContext("2d").putImageData(img, 0, 0);
    const framesPerS = replay.sr / spec.hop;

    this.draw = function (t) {
      const { ctx, w, h } = NJ.fitCanvas(canvas);
      const top = 22, bottom = 34, x0 = AXIS, pw = w - AXIS, ph = h - top - bottom;
      const xOf = (s) => x0 + pw * (s - (t - spanS)) / spanS;
      ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
      const f1 = t * framesPerS, f0 = f1 - spanS * framesPerS, s0 = Math.max(0, f0);
      if (f1 > s0) {
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, s0, 0, f1 - s0, spec.rows, xOf(s0 / framesPerS), top, (f1 - s0) / framesPerS / spanS * pw, ph);
      }
      ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "right";
      for (const f of FREQ_TICKS) {
        const y = yOfF(f, top, ph);
        ctx.fillStyle = "rgba(245,246,237,0.10)"; ctx.fillRect(x0, Math.round(y), pw, 1);
        ctx.fillStyle = C.muted; ctx.fillText(fLabel(f), x0 - 6, y);
      }
      ctx.save(); ctx.translate(10, top + ph / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = "center";
      ctx.fillText("Hz", 0, 0); ctx.restore();
      // Injected strip (top) and RC1 alert strip (bottom), revealed only up to now.
      ctx.textAlign = "left";
      for (const ep of replay.episodes) {
        if (ep.end_s < t - spanS || ep.start_s > t) continue;
        const a = Math.max(x0, xOf(ep.start_s)), b = xOf(Math.min(ep.end_s, t));
        ctx.fillStyle = C.amber; ctx.fillRect(a, 4, b - a, 14);
        ctx.fillStyle = C.bg; ctx.font = "600 11px system-ui, sans-serif";
        labelIfFits(ctx, NJ.TITLES[ep.label], a + 5, 11, b - a - 8);
        ctx.strokeStyle = "rgba(255,209,138,0.55)"; ctx.setLineDash([4, 3]);
        ctx.strokeRect(a + 0.5, top + 0.5, b - a - 1, ph - 1); ctx.setLineDash([]);
      }
      const visible = replay.spans.filter((s) => s.off > t - spanS && s.on <= t)
        .map((s) => ({ s, a: Math.max(x0, xOf(s.on)), b: xOf(Math.min(s.off, t)) }));
      for (const it of stackRows(visible)) {
        const y = top + ph + 4 + it.row * 14;
        if (it.row > 1) continue;
        ctx.fillStyle = C.teal; ctx.fillRect(it.a, y, it.b - it.a, 12);
        ctx.fillStyle = C.bg; ctx.font = "600 10px system-ui, sans-serif";
        labelIfFits(ctx, NJ.TITLES[it.s.label], it.a + 4, y + 6.5, it.b - it.a - 6);
      }
      ctx.fillStyle = C.ink; ctx.fillRect(w - 2, top, 2, ph);
    };
  };

  NJ.WaveView = function (canvas, pcm, replay, spanS) {
    this.draw = function (t) {
      const { ctx, w, h } = NJ.fitCanvas(canvas);
      const pw = w - AXIS, mid = h / 2, gain = (h / 2 - 2) / 0.7;
      ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = "rgba(245,246,237,0.08)"; ctx.fillRect(AXIS, Math.round(mid), pw, 1);
      const perPx = spanS * replay.sr / pw, startS = (t - spanS) * replay.sr;
      for (let x = 0; x < pw; x++) {
        const a = Math.floor(startS + x * perPx), b = Math.floor(startS + (x + 1) * perPx);
        if (b <= 0 || a >= pcm.length) continue;
        let lo = 0, hi = 0;
        for (let i = Math.max(0, a); i < Math.min(b, pcm.length); i++) { const v = pcm[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
        ctx.fillStyle = replay.injectedAt((a + b) / 2 / replay.sr) ? C.amber : C.wave;
        ctx.fillRect(AXIS + x, mid - hi * gain, 1, Math.max(1, (hi - lo) * gain));
      }
      ctx.fillStyle = C.ink; ctx.fillRect(w - 2, 0, 2, h);
      ctx.fillStyle = C.muted; ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
      ctx.fillText(`−${spanS} s`, AXIS + 4, h - 8); ctx.textAlign = "right"; ctx.fillText("now", w - 6, h - 8);
    };
  };

  NJ.SpectrumView = function (canvas, pcm, replay) {
    const spec = new NJ.Spectrum(pcm, replay.sr, 2048);
    const DB0 = -105, DB1 = -25;
    const persist = document.createElement("canvas");
    let bands = null, width = 0, peak = null, smooth = null, lastT = -1;

    this.draw = function (t) {
      const { ctx, w, h } = NJ.fitCanvas(canvas);
      const left = 30, bottom = 18, pw = w - left, ph = h - bottom;
      if (pw !== width) {
        width = pw;
        bands = NJ.logBands(spec.binHz, spec.size / 2 + 1, pw, FMIN, FMAX);
        persist.width = pw; persist.height = ph;
        peak = null;
      }
      const pctx = persist.getContext("2d");
      if (Math.abs(t - lastT) > 0.5 || peak === null) { // seek or first frame: start fresh
        pctx.clearRect(0, 0, pw, ph);
        peak = new Float32Array(pw).fill(DB0); smooth = null;
      }
      const yOf = (db) => ph * (1 - (Math.min(DB1, Math.max(DB0, db)) - DB0) / (DB1 - DB0));
      const db = spec.at(Math.round(t * replay.sr));
      const cur = Float32Array.from(bands, (b) => b(db));
      if (smooth) for (let x = 0; x < pw; x++) cur[x] = 0.45 * cur[x] + 0.55 * smooth[x];
      smooth = cur;
      if (t !== lastT) {
        pctx.globalCompositeOperation = "destination-out";
        pctx.fillStyle = "rgba(0,0,0,0.06)"; pctx.fillRect(0, 0, pw, ph);
        pctx.globalCompositeOperation = "lighter";
        pctx.strokeStyle = "rgba(96,225,192,0.22)"; pctx.lineWidth = 1.5; pctx.beginPath();
        for (let x = 0; x < pw; x++) x ? pctx.lineTo(x, yOf(cur[x])) : pctx.moveTo(x, yOf(cur[x]));
        pctx.stroke();
        for (let x = 0; x < pw; x++) peak[x] = Math.max(peak[x] - 0.35, cur[x]);
      }
      lastT = t;
      ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
      ctx.font = "10px system-ui, sans-serif"; ctx.fillStyle = C.muted;
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      for (let d = -100; d <= -30; d += 20) {
        const y = yOf(d); ctx.fillStyle = "rgba(245,246,237,0.08)"; ctx.fillRect(left, Math.round(y), pw, 1);
        ctx.fillStyle = C.muted; ctx.fillText(`${d}`, left - 4, y);
      }
      ctx.textAlign = "center";
      for (const f of FREQ_TICKS) {
        const x = left + pw * Math.log(f / FMIN) / Math.log(FMAX / FMIN);
        ctx.fillStyle = "rgba(245,246,237,0.08)"; ctx.fillRect(Math.round(x), 0, 1, ph);
        ctx.fillStyle = C.muted; ctx.fillText(fLabel(f), Math.min(w - 10, x), h - 8);
      }
      ctx.drawImage(persist, left, 0);
      ctx.strokeStyle = "rgba(255,209,138,0.7)"; ctx.lineWidth = 1; ctx.setLineDash([2, 2]); ctx.beginPath();
      for (let x = 0; x < pw; x++) x ? ctx.lineTo(left + x, yOf(peak[x])) : ctx.moveTo(left, yOf(peak[x]));
      ctx.stroke(); ctx.setLineDash([]);
      ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4; ctx.beginPath();
      for (let x = 0; x < pw; x++) x ? ctx.lineTo(left + x, yOf(cur[x])) : ctx.moveTo(left, yOf(cur[x]));
      ctx.stroke();
    };
  };
})(window.NJ = window.NJ || {});
