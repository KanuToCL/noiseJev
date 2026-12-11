// Replay state: everything shown is a pure function of the audio time t and the saved RC1 trace.
// Outcomes come from trace.outcomes (scored in Python); this file only decides *when* each is revealed.
(function (NJ) {
  "use strict";

  NJ.Replay = function (data) {
    const sr = data.sample_rate;
    const windowS = data.window_samples / sr;
    const tol = data.outcomes.rule.tolerance_s;
    this.sr = sr;
    this.duration = data.n_samples / sr;
    this.labels = data.labels;
    this.thresholds = data.thresholds;
    this.windowS = windowS;

    // Alert spans from the real on/off transitions; an alert still open at EOF runs to the end.
    const open = {}, spans = [];
    for (const e of data.events) {
      const t = e.end_sample / sr;
      if (e.kind === "on") open[e.label] = t;
      else { spans.push({ label: e.label, on: open[e.label], off: t }); delete open[e.label]; }
    }
    for (const [label, on] of Object.entries(open)) spans.push({ label, on, off: this.duration });
    this.spans = spans;

    this.episodes = data.outcomes.episodes.map((ep, i) => {
      const inj = data.injections[i];
      const resolveAt = ep.outcome === "detected" ? ep.alert_on_s : ep.end_s + windowS + tol;
      return Object.assign({}, ep, { inj, resolveAt, desc: NJ.describe(inj) });
    });
    // Display order: by injection time, so lamps light in sequence and the timeline reads as a staircase.
    this.order = this.episodes.slice().sort((a, b) => a.start_s - b.start_s).map((ep) => ep.label)
      .concat(data.labels.filter((l) => !this.episodes.some((ep) => ep.label === l)));
    this.extra = data.outcomes.extra;
    this.hops = data.hops.map((h) => ({ t: h.end_sample / sr, scores: h.scores }));

    this.scoresAt = function (t) {
      let lo = 0, hi = this.hops.length - 1, best = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (this.hops[mid].t <= t) { best = mid; lo = mid + 1; } else hi = mid - 1;
      }
      return best < 0 ? null : this.hops[best].scores;
    };

    this.openAt = function (t) {
      const s = new Set();
      for (const sp of spans) if (sp.on <= t && t < sp.off) s.add(sp.label);
      return s;
    };

    this.injectedAt = function (t) {
      return this.episodes.find((ep) => ep.start_s <= t && t < ep.end_s) || null;
    };

    // upcoming → injecting → listening (fault over, evidence window still open) → detected | missed
    this.episodeState = function (ep, t) {
      if (t >= ep.resolveAt) return ep.outcome;
      if (t < ep.start_s) return "upcoming";
      return t < ep.end_s ? "injecting" : "listening";
    };

    this.summaryAt = function (t) {
      const done = this.episodes.filter((ep) => t >= ep.resolveAt);
      const hits = done.filter((ep) => ep.outcome === "detected").map((ep) => ep.delay_s).sort((a, b) => a - b);
      const seen = this.extra.filter((x) => x.time_s <= t);
      const median = hits.length ? (hits.length % 2 ? hits[hits.length >> 1]
        : (hits[hits.length / 2 - 1] + hits[hits.length / 2]) / 2) : null;
      return {
        scored: done.length, detected: hits.length, missed: done.length - hits.length, median,
        falseAlarms: seen.filter((x) => x.kind === "false_alarm").length,
        extraDuringFaults: seen.filter((x) => x.kind === "confusion" || x.kind === "repeat").length,
      };
    };

    // The event log, fully determined up front and revealed by time.
    const T = NJ.TITLES, log = [];
    for (const ep of this.episodes) {
      log.push({ t: ep.start_s, cls: "inj", html: `<b>${T[ep.label]}</b> injected · ${ep.desc}` });
      if (ep.outcome === "detected") {
        log.push({ t: ep.alert_on_s, cls: "hit",
          html: `<b>${T[ep.label]}</b> alert on · detected <b>+${ep.delay_s.toFixed(2)} s</b> after injection` });
      } else {
        log.push({ t: ep.resolveAt, cls: "miss", html: `<b>${T[ep.label]}</b> missed · no alert while it was in view` });
      }
    }
    const extraText = {
      false_alarm: "false alarm on clean speech",
      confusion: "extra alert while another fault played",
      repeat: "re-opened for the same fault",
      warmup: "during warm-up",
    };
    for (const x of this.extra) {
      const during = x.during && x.kind === "confusion" ? ` (${T[x.during]})` : "";
      log.push({ t: x.time_s, cls: x.kind === "false_alarm" ? "miss" : "extra",
        html: `<b>${T[x.label]}</b> alert on · ${extraText[x.kind]}${during}` });
    }
    for (const sp of spans) {
      if (sp.off < this.duration) log.push({ t: sp.off, cls: "off", html: `${T[sp.label]} alert off` });
    }
    this.log = log.sort((a, b) => a.t - b.t);
  };
})(window.NJ = window.NJ || {});
