// SPDX-License-Identifier: Apache-2.0
(() => {
  if (!window.CedryuUI) return;

  window.CedryuUI.registerWidget({
    id: "frametime-oscilloscope",
    slot: "widget-stage",
    order: 10,
    mount(root, api) {
      root.innerHTML = `
        <div class="row-between widget-head">
          <div class="widget-title-wrap">
            <span class="eyebrow">Frame Pacing & Diagnostics</span>
            <span class="power-pill" id="ft-power-pill">LIVE</span>
          </div>
          <div class="diag-actions">
            <button type="button" class="btn-mini" id="btn-diag-md" title="Copy Markdown report">Copy MD</button>
            <button type="button" class="btn-mini" id="btn-diag-json" title="Download JSON bundle">JSON</button>
          </div>
        </div>
        <div class="ft-stats-row">
          <div class="ft-stat"><span>Avg</span><strong id="ft-avg">—</strong></div>
          <div class="ft-stat"><span>P99</span><strong id="ft-p99">—</strong></div>
          <div class="ft-stat"><span>1% Low</span><strong id="ft-low1">—</strong></div>
          <div class="ft-stat"><span>Spikes</span><strong id="ft-spikes" class="ok-text">0</strong></div>
        </div>
        <div class="ft-canvas-wrap">
          <canvas id="ft-chart"></canvas>
        </div>
      `;

      const canvas = root.querySelector("#ft-chart");
      const avgEl = root.querySelector("#ft-avg");
      const p99El = root.querySelector("#ft-p99");
      const low1El = root.querySelector("#ft-low1");
      const spikesEl = root.querySelector("#ft-spikes");
      const powerEl = root.querySelector("#ft-power-pill");
      const btnMd = root.querySelector("#btn-diag-md");
      const btnJson = root.querySelector("#btn-diag-json");

      const draw = () => {
        if (document.hidden) return;
        const ring = api.getRing();
        const stats = api.getStats();
        avgEl.textContent = stats.samples ? `${stats.avgMs.toFixed(2)} ms` : "—";
        p99El.textContent = stats.samples ? `${stats.p99Ms.toFixed(2)} ms` : "—";
        low1El.textContent = stats.samples ? `${stats.low1Fps.toFixed(1)} FPS` : "—";
        spikesEl.textContent = String(stats.spikes);
        spikesEl.className = stats.spikes > 0 ? "warn-text" : "ok-text";

        const rect = canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const dpr = Math.max(1, window.devicePixelRatio || 1);
        const pw = Math.round(rect.width * dpr);
        const ph = Math.round(rect.height * dpr);
        if (canvas.width !== pw || canvas.height !== ph) {
          canvas.width = pw;
          canvas.height = ph;
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const w = rect.width;
        const h = rect.height;
        ctx.clearRect(0, 0, w, h);

        // Reference frametime gridlines (8.3ms / 16.6ms / 33.3ms)
        const maxMs = Math.max(20, Math.min(50, Math.ceil((stats.p99Ms || 16.7) * 1.35)));
        ctx.strokeStyle = "rgba(255, 255, 255, 0.065)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 5]);
        for (const ref of [8.33, 16.67, 33.33]) {
          if (ref > maxMs) continue;
          const y = Math.round(h - (ref / maxMs) * (h - 14) - 7) + 0.5;
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(w, y);
          ctx.stroke();
        }
        ctx.setLineDash([]);

        if (ring.count < 2 || stats.samples === 0) {
          ctx.fillStyle = "rgba(139, 155, 180, 0.55)";
          ctx.font = "500 11px system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.fillText("Zero-GC Frametime Oscilloscope · Ready", w / 2, h / 2 + 4);
          return;
        }

        const n = ring.count;
        const cap = ring.cap;
        const stepX = w / Math.max(1, cap - 1);
        const xOff = (cap - n) * stepX;

        // 1) Fallback spike vertical markers
        ctx.fillStyle = "rgba(255, 92, 119, 0.42)";
        for (let i = 0; i < n; i++) {
          const idx = (ring.head - n + i + cap) % cap;
          if (ring.fbSpike[idx]) {
            ctx.fillRect(xOff + i * stepX - 1, 2, 2.5, h - 4);
          }
        }

        // 2) Half-frame pace curve (amber dashed)
        ctx.strokeStyle = "rgba(255, 196, 86, 0.72)";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < n; i++) {
          const idx = (ring.head - n + i + cap) % cap;
          const p = ring.paceMs[idx];
          if (p <= 0) { started = false; continue; }
          const x = xOff + i * stepX;
          const y = h - Math.min(1, p / maxMs) * (h - 14) - 7;
          if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
        }
        ctx.stroke();
        ctx.setLineDash([]);

        // 3) Output frametime curve (cyan solid)
        ctx.strokeStyle = "#38e8ff";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        started = false;
        for (let i = 0; i < n; i++) {
          const idx = (ring.head - n + i + cap) % cap;
          const ft = ring.frametimeMs[idx];
          if (ft <= 0) { started = false; continue; }
          const x = xOff + i * stepX;
          const y = h - Math.min(1, ft / maxMs) * (h - 14) - 7;
          if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
        }
        ctx.stroke();

        // Scale tag
        ctx.fillStyle = "rgba(180, 198, 224, 0.65)";
        ctx.font = "600 10px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(`0–${maxMs}ms`, w - 6, 12);
      };

      this._draw = draw;

      document.addEventListener("visibilitychange", () => {
        const paused = document.hidden;
        powerEl.textContent = paused ? "PAUSED" : "LIVE";
        powerEl.classList.toggle("paused", paused);
        if (!paused) draw();
      });
      window.addEventListener("resize", draw);

      btnMd.addEventListener("click", async () => {
        const { markdown } = api.buildDiagnostics();
        try {
          await navigator.clipboard.writeText(markdown);
          btnMd.textContent = "Copied!";
          setTimeout(() => { btnMd.textContent = "Copy MD"; }, 1400);
        } catch (_) {
          btnMd.textContent = "Failed";
          setTimeout(() => { btnMd.textContent = "Copy MD"; }, 1400);
        }
      });

      btnJson.addEventListener("click", () => {
        const { json } = api.buildDiagnostics();
        const blob = new Blob([JSON.stringify(json, null, 2) + "\n"], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `cedryu-flow-diag-v${api.version}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });

      draw();
    },
    onTelemetry() {
      if (typeof this._draw === "function") this._draw();
    },
  });
})();
