// Shared display helpers: label titles, fault descriptions, colours, canvas sizing, time format.
(function (NJ) {
  "use strict";

  NJ.TITLES = {
    noise: "Background noise", music: "Background music", reverb: "Reverberation",
    clipping: "Clipping", lowpass: "Low-pass filter", highpass: "High-pass filter",
    codec: "Codec artifacts", packet_loss: "Packet loss", hum: "Mains hum",
    clicks: "Clicks", pitch_shift: "Pitch shift", time_stretch: "Time stretch",
  };

  NJ.COLORS = {
    bg: "#0d1b21", panel: "#132a32", grid: "#24414a", ink: "#f5f6ed", muted: "#8fa9ae",
    amber: "#ffd18a", amberDim: "rgba(255,209,138,0.16)", teal: "#60e1c0",
    tealDim: "rgba(96,225,192,0.22)", miss: "#ff8f7f", wave: "#c6dbdb",
  };

  // What was injected, written from the recorded parameters (not a separate copy of them).
  NJ.describe = function (inj) {
    switch (inj.label) {
      case "noise": return `Band-limited noise, ${inj.snr_db} dB SNR`;
      case "music": return `Jazz under speech, ${inj.snr_db} dB SNR`;
      case "reverb": return `Large room, ${Math.round(inj.wet * 100)}% wet`;
      case "clipping": return `Hard clip at the ${inj.percentile}th percentile`;
      case "lowpass": return `Order-${inj.order} low-pass at ${inj.cutoff_hz} Hz`;
      case "highpass": return `Order-${inj.order} high-pass at ${inj.cutoff_hz} Hz`;
      case "codec": return `MP3 at about ${Math.round(inj.approx_kbps)} kbps`;
      case "packet_loss": return `${Math.round(inj.fraction * 100)}% of 20 ms frames dropped`;
      case "hum": return `${inj.f0_hz} Hz + ${inj.harmonics - 1} harmonics, ${inj.level_db} dB`;
      case "clicks": return `${inj.per_second} clicks per second`;
      case "pitch_shift": return `${inj.semitones > 0 ? "+" : "−"}${Math.abs(inj.semitones)} semitones`;
      case "time_stretch": return `Slowed to ${inj.rate.toFixed(2)}×, pitch kept`;
      default: return inj.label;
    }
  };

  NJ.fmtTime = function (t, tenths = true) {
    const s = Math.max(0, t);
    const m = Math.floor(s / 60);
    const sec = s - 60 * m;
    return `${m}:${(tenths ? sec.toFixed(1) : Math.floor(sec).toString()).padStart(tenths ? 4 : 2, "0")}`;
  };

  // Size a canvas to its CSS box at device resolution; drawing code works in CSS pixels.
  NJ.fitCanvas = function (canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(canvas.clientWidth));
    const h = Math.max(1, Math.round(canvas.clientHeight));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  };
})(window.NJ = window.NJ || {});
