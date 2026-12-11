// Signal processing for the page: WAV parsing, radix-2 FFT, log-frequency spectrogram and
// single-frame spectra. Everything is computed from the embedded PCM, so pause and seek are exact.
(function (NJ) {
  "use strict";

  NJ.decodeWav = function (base64) {
    const bin = atob(base64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    let p = 12;
    while (p + 8 <= bytes.length) {
      const id = String.fromCharCode(bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]);
      const size = view.getUint32(p + 4, true);
      if (id === "data") {
        const pcm = new Float32Array(size >> 1);
        for (let i = 0; i < pcm.length; i++) pcm[i] = view.getInt16(p + 8 + 2 * i, true) / 32768;
        return { bytes, pcm };
      }
      p += 8 + size + (size & 1);
    }
    throw new Error("No data chunk in the embedded WAV");
  };

  function makeFFT(n) {
    const levels = Math.log2(n);
    if (levels % 1) throw new Error("FFT size must be a power of two");
    const rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) rev[i] = (rev[i >> 1] >> 1) | ((i & 1) << (levels - 1));
    const cos = new Float32Array(n / 2), sin = new Float32Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
    return function (re, im) {
      for (let i = 0; i < n; i++) {
        const j = rev[i];
        if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
      }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let i = 0; i < n; i += size) {
          for (let j = i, k = 0; j < i + half; j++, k += step) {
            const tr = re[j + half] * cos[k] + im[j + half] * sin[k];
            const ti = -re[j + half] * sin[k] + im[j + half] * cos[k];
            re[j + half] = re[j] - tr; im[j + half] = im[j] - ti;
            re[j] += tr; im[j] += ti;
          }
        }
      }
    };
  }

  function hann(n) {
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1));
    return w;
  }

  // Analyzer for frames ending at a given sample (causal, like the detector's view of the past).
  NJ.Spectrum = function (pcm, sr, n) {
    const fft = makeFFT(n), win = hann(n);
    const norm = 2 / win.reduce((a, b) => a + b, 0);
    const re = new Float32Array(n), im = new Float32Array(n);
    const db = new Float32Array(n / 2 + 1);
    this.size = n; this.binHz = sr / n;
    this.at = function (endSample) {
      const start = endSample - n;
      for (let i = 0; i < n; i++) {
        const s = start + i;
        re[i] = s >= 0 && s < pcm.length ? pcm[s] * win[i] : 0;
        im[i] = 0;
      }
      fft(re, im);
      for (let k = 0; k <= n / 2; k++) db[k] = 20 * Math.log10(Math.sqrt(re[k] * re[k] + im[k] * im[k]) * norm + 1e-9);
      return db;
    };
  };

  // Map FFT bins onto `rows` log-spaced bands from fmin to fmax; returns, per row, a reader of a dB frame.
  NJ.logBands = function (binHz, nBins, rows, fmin, fmax) {
    const edge = (r) => fmin * Math.pow(fmax / fmin, r / rows) / binHz;
    const bands = [];
    for (let r = 0; r < rows; r++) {
      const lo = edge(r), hi = edge(r + 1), mid = Math.sqrt(lo * hi);
      if (hi - lo < 1) {
        const k = Math.min(Math.floor(mid), nBins - 2), f = mid - k;
        bands.push((db) => db[k] * (1 - f) + db[k + 1] * f);
      } else {
        const a = Math.ceil(lo), b = Math.min(Math.floor(hi), nBins - 1);
        bands.push((db) => { let m = -Infinity; for (let k = a; k <= b; k++) m = Math.max(m, db[k]); return m; });
      }
    }
    return bands;
  };

  // Whole-clip spectrogram as bytes (0..255) on a log-frequency axis, frames every `hop` samples.
  NJ.spectrogram = function (pcm, sr, opt) {
    const spec = new NJ.Spectrum(pcm, sr, opt.n);
    const bands = NJ.logBands(spec.binHz, opt.n / 2 + 1, opt.rows, opt.fmin, opt.fmax);
    const frames = Math.floor(pcm.length / opt.hop);
    const data = new Uint8ClampedArray(frames * opt.rows);
    for (let f = 0; f < frames; f++) {
      const db = spec.at((f + 1) * opt.hop);
      for (let r = 0; r < opt.rows; r++) {
        data[f * opt.rows + r] = 255 * (bands[r](db) - opt.floorDb) / opt.rangeDb;
      }
    }
    return { frames, rows: opt.rows, hop: opt.hop, data };
  };
})(window.NJ = window.NJ || {});
