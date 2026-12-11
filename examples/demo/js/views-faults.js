// Fault views, all driven by audio time t:
//   LampsView      — one lamp per label: standby / alert, live score meter, per-fault outcome
//   TimelineView   — whole clip: waveform envelope, 12 lanes of injected faults and revealed alerts
//   ScoreboardView — running counts of scored faults
//   LogView        — newest-first event log
(function (NJ) {
  "use strict";
  const C = NJ.COLORS, T = NJ.TITLES;
  const L0 = -8, L1 = 12; // score meter range in log-odds
  const logit = (p) => { const q = Math.min(1 - 1e-7, Math.max(1e-7, p)); return Math.log(q / (1 - q)); };
  const meterPct = (p) => 100 * (Math.min(L1, Math.max(L0, logit(p))) - L0) / (L1 - L0);

  NJ.LampsView = function (root, replay, seek) {
    const lamps = {};
    for (const label of replay.order) {
      const ep = replay.episodes.find((e) => e.label === label);
      const el = document.createElement("button");
      el.type = "button"; el.className = "lamp";
      el.title = `Jump to the ${T[label].toLowerCase()} fault (${ep.desc})`;
      el.innerHTML = `<span class="lamp-head"><span class="lamp-dot" aria-hidden="true"></span>
        <span class="lamp-title">${T[label]}</span><span class="lamp-state">Standby</span></span>
        <span class="lamp-meter" aria-hidden="true"><span class="lamp-fill"></span>
        <span class="lamp-tick" style="left:${meterPct(replay.thresholds[label])}%"></span></span>
        <span class="lamp-result"></span>`;
      el.addEventListener("click", () => seek(Math.max(0, ep.start_s - 2)));
      root.appendChild(el);
      lamps[label] = { el, ep, fill: el.querySelector(".lamp-fill"), state: el.querySelector(".lamp-state"),
        result: el.querySelector(".lamp-result"), last: "" };
    }
    this.update = function (t) {
      const open = replay.openAt(t), scores = replay.scoresAt(t);
      for (const label of replay.order) {
        const L = lamps[label], st = replay.episodeState(L.ep, t), p = scores ? scores[label] : 0;
        const extras = replay.extra.filter((x) => x.label === label && x.time_s <= t).length;
        L.fill.style.width = `${meterPct(p)}%`;
        L.fill.classList.toggle("is-over", p >= replay.thresholds[label]);
        let text;
        if (st === "upcoming") text = `Fault at ${NJ.fmtTime(L.ep.start_s)}`;
        else if (st === "injecting") text = "Fault playing now";
        else if (st === "listening") text = "Fault over · still in view";
        else if (st === "detected") text = `✓ Detected +${L.ep.delay_s.toFixed(2)} s`;
        else text = "✗ Missed";
        if (extras) text += ` · ${extras} extra`;
        const playing = L.ep.start_s <= t && t < L.ep.end_s;
        const key = `${open.has(label)}|${playing}|${st}|${text}`;
        if (key === L.last) continue;
        L.last = key;
        L.el.classList.toggle("is-alert", open.has(label));
        L.el.classList.toggle("is-fault", playing);
        L.el.dataset.outcome = st;
        L.state.textContent = open.has(label) ? "Alert" : "Standby";
        L.result.textContent = text;
      }
    };
  };

  NJ.TimelineView = function (canvas, pcm, replay, seek) {
    const LEFT = 122, ENV = 30, LANE = 17, AXIS_H = 18;
    let env = null, envW = 0;
    const scrub = (ev) => {
      const r = canvas.getBoundingClientRect();
      const x = ev.clientX - r.left;
      if (x >= LEFT) seek(Math.min(replay.duration, Math.max(0, (x - LEFT) / (r.width - LEFT) * replay.duration)));
    };
    canvas.addEventListener("pointerdown", (ev) => { canvas.setPointerCapture(ev.pointerId); scrub(ev); });
    canvas.addEventListener("pointermove", (ev) => { if (canvas.hasPointerCapture(ev.pointerId)) scrub(ev); });

    this.draw = function (t) {
      const { ctx, w, h } = NJ.fitCanvas(canvas);
      const pw = w - LEFT, xOf = (s) => LEFT + pw * s / replay.duration;
      if (pw !== envW) {
        envW = pw; env = new Float32Array(pw);
        const per = pcm.length / pw;
        for (let x = 0; x < pw; x++) {
          let m = 0;
          for (let i = Math.floor(x * per); i < Math.floor((x + 1) * per); i++) m = Math.max(m, Math.abs(pcm[i]));
          env[x] = m;
        }
      }
      ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
      const px = xOf(t) - LEFT;
      for (let x = 0; x < pw; x++) {
        const a = Math.min(1, env[x] / 0.6) * (ENV / 2 - 1);
        ctx.fillStyle = x <= px ? C.wave : "rgba(198,219,219,0.35)";
        ctx.fillRect(LEFT + x, ENV / 2 - a, 1, Math.max(1, 2 * a));
      }
      ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle";
      const open = replay.openAt(t);
      replay.order.forEach((label, i) => {
        const y = ENV + 4 + i * LANE, ep = replay.episodes.find((e) => e.label === label);
        ctx.fillStyle = i % 2 ? "rgba(245,246,237,0.025)" : "rgba(245,246,237,0.05)";
        ctx.fillRect(LEFT, y, pw, LANE);
        ctx.textAlign = "right"; ctx.fillStyle = open.has(label) ? C.teal : C.muted;
        ctx.fillText(T[label], LEFT - 8, y + LANE / 2);
        const a = xOf(ep.start_s), b = xOf(ep.end_s);
        ctx.fillStyle = C.amberDim; ctx.fillRect(a, y + 2, b - a, LANE - 4);
        ctx.strokeStyle = C.amber; ctx.setLineDash([3, 2]); ctx.strokeRect(a + 0.5, y + 2.5, b - a - 1, LANE - 5); ctx.setLineDash([]);
        for (const s of replay.spans) {
          if (s.label !== label || s.on > t) continue;
          ctx.fillStyle = C.teal; ctx.fillRect(xOf(s.on), y + 5, xOf(Math.min(s.off, t)) - xOf(s.on), LANE - 10);
        }
        for (const x of replay.extra) {
          if (x.label !== label || x.time_s > t) continue;
          const xx = xOf(x.time_s);
          ctx.fillStyle = C.miss; ctx.beginPath();
          ctx.moveTo(xx, y + 2); ctx.lineTo(xx + 5, y + 2); ctx.lineTo(xx + 2.5, y + 7); ctx.fill();
        }
        const st = replay.episodeState(ep, t);
        if (st === "detected" || st === "missed") {
          ctx.textAlign = "left"; ctx.font = "700 12px system-ui, sans-serif";
          ctx.fillStyle = st === "detected" ? C.teal : C.miss;
          ctx.fillText(st === "detected" ? "✓" : "✗", b + 4, y + LANE / 2);
          ctx.font = "11px system-ui, sans-serif";
        }
      });
      const axisY = ENV + 8 + 12 * LANE;
      ctx.textAlign = "center"; ctx.fillStyle = C.muted;
      for (let s = 0; s <= replay.duration; s += 15) {
        ctx.fillRect(Math.round(xOf(s)), axisY - 3, 1, 4);
        ctx.fillText(NJ.fmtTime(s, false), Math.min(w - 14, xOf(s)), axisY + 8);
      }
      ctx.fillStyle = C.ink; ctx.fillRect(Math.round(xOf(t)) - 1, 0, 2, axisY);
    };
  };

  NJ.ScoreboardView = function (root, replay) {
    const el = (k) => root.querySelector(`[data-stat="${k}"]`);
    const out = { detected: el("detected"), scored: el("scored"), missed: el("missed"),
      falseAlarms: el("false"), extra: el("extra"), median: el("median") };
    this.update = function (t) {
      const s = replay.summaryAt(t);
      out.detected.textContent = s.detected;
      out.scored.textContent = `of ${s.scored} scored · ${replay.episodes.length} total`;
      out.missed.textContent = s.missed;
      out.falseAlarms.textContent = s.falseAlarms;
      out.extra.textContent = `${s.extraDuringFaults} extra during faults`;
      out.median.textContent = s.median === null ? "–" : `${s.median.toFixed(2)} s`;
    };
  };

  NJ.LogView = function (list, replay) {
    let shown = -1;
    this.update = function (t) {
      let n = 0;
      while (n < replay.log.length && replay.log[n].t <= t) n++;
      if (n === shown) return;
      shown = n;
      list.innerHTML = replay.log.slice(0, n).reverse().slice(0, 60).map((e) =>
        `<li class="log-${e.cls}"><time>${NJ.fmtTime(e.t)}</time><span>${e.html}</span></li>`).join("")
        || `<li class="log-off"><time>${NJ.fmtTime(0)}</time><span>Press play. All twelve detectors start in standby.</span></li>`;
    };
  };
})(window.NJ = window.NJ || {});
