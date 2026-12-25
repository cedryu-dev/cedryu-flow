// SPDX-License-Identifier: Apache-2.0
(() => {
  const CAP = 120;
  const token = document.querySelector('meta[name="cedryu-token"]')?.content || "";
  const version = document.querySelector('meta[name="cedryu-version"]')?.content || "0.2.0";
  const headers = token ? { "X-Cedryu-Token": token } : {};

  // Zero-GC fixed ring buffer
  const ring = {
    cap: CAP,
    head: 0,
    count: 0,
    fpsOut: new Float32Array(CAP),
    fpsSrc: new Float32Array(CAP),
    frametimeMs: new Float32Array(CAP),
    paceMs: new Float32Array(CAP),
    pass12Ms: new Float32Array(CAP),
    fbSpike: new Uint8Array(CAP),
    scratch: new Float32Array(CAP),
  };

  let lastTelemetryBody = null;
  let lastSnapshot = null;
  let lastFrames = null;
  let lastFallbacks = null;
  let capabilities = null;
  const widgets = [];
  const listeners = new Set();

  function pushSample(t) {
    lastSnapshot = t;
    const active = Boolean(t && t.active && !t.stale && Number(t.out_fps) > 0);
    const outFps = active ? Number(t.out_fps) : 0;
    const srcFps = active ? Number(t.src_fps || 0) : 0;
    const ftMs = outFps > 0 ? 1000 / outFps : 0;
    const paceMs = active ? Number(t.pace_ms || 0) : 0;
    const pass12 = active ? Number(t.pass12_ms || 0) : 0;
    const frames = Number(t.frames || 0);
    const fb = Number(t.fallbacks || 0);
    const spiked = lastFallbacks !== null && lastFrames !== null && frames >= lastFrames && fb > lastFallbacks ? 1 : 0;
    lastFrames = frames;
    lastFallbacks = fb;

    const idx = ring.head;
    ring.fpsOut[idx] = outFps;
    ring.fpsSrc[idx] = srcFps;
    ring.frametimeMs[idx] = ftMs;
    ring.paceMs[idx] = paceMs;
    ring.pass12Ms[idx] = pass12;
    ring.fbSpike[idx] = spiked;
    ring.head = (idx + 1) % CAP;
    if (ring.count < CAP) ring.count++;

    for (const fn of listeners) {
      try { fn(t, ring); } catch (_) {}
    }
    for (const w of widgets) {
      if (w.mounted && typeof w.onTelemetry === "function") {
        try { w.onTelemetry(t, ring); } catch (_) {}
      }
    }
  }

  function computeStats() {
    let n = 0;
    let sumFt = 0;
    let spikes = 0;
    for (let i = 0; i < ring.count; i++) {
      const idx = (ring.head - ring.count + i + CAP) % CAP;
      const ft = ring.frametimeMs[idx];
      if (ft > 0) {
        ring.scratch[n++] = ft;
        sumFt += ft;
      }
      spikes += ring.fbSpike[idx];
    }
    if (n === 0) return { samples: 0, avgMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, low1Fps: 0, spikes: 0 };
    const view = ring.scratch.subarray(0, n);
    view.sort();
    const pick = (p) => view[Math.min(n - 1, Math.floor((n - 1) * p))];
    const p99 = pick(0.99);
    return {
      samples: n,
      avgMs: sumFt / n,
      p50Ms: pick(0.50),
      p95Ms: pick(0.95),
      p99Ms: p99,
      low1Fps: p99 > 0 ? 1000 / p99 : 0,
      spikes,
    };
  }

  function buildDiagnostics() {
    const s = computeStats();
    const t = lastSnapshot || {};
    const report = {
      generated_at: new Date().toISOString(),
      version,
      capabilities,
      telemetry: {
        active: Boolean(t.active),
        stale: Boolean(t.stale),
        profile: t.profile_name || "—",
        multiplier: t.multiplier || 2,
        resolution: t.width && t.height ? `${t.width}x${t.height}` : "—",
        present_mode: t.present_mode || "—",
        blit: t.blit ?? null,
        flow_scale: t.flow_scale ?? null,
        vram_mb: Number(t.vram_mb || 0),
        src_fps: Number(t.src_fps || 0),
        out_fps: Number(t.out_fps || 0),
        pace_ms: Number(t.pace_ms || 0),
        pass12_ms: Number(t.pass12_ms || 0),
        frames: Number(t.frames || 0),
        fallbacks: Number(t.fallbacks || 0),
      },
      frametime_window: {
        samples: s.samples,
        avg_ms: Number(s.avgMs.toFixed(2)),
        p50_ms: Number(s.p50Ms.toFixed(2)),
        p95_ms: Number(s.p95Ms.toFixed(2)),
        p99_ms: Number(s.p99Ms.toFixed(2)),
        low_1pct_fps: Number(s.low1Fps.toFixed(1)),
        fallback_spikes: s.spikes,
      },
    };
    const md = [
      `### Cedryu Flow Diagnostic Report (v${version})`,
      `| Metric | Value |`,
      `| :--- | :--- |`,
      `| Hardware Profile | ${report.telemetry.profile} |`,
      `| Resolution / Mode | ${report.telemetry.resolution} / ${report.telemetry.present_mode} (blit=${report.telemetry.blit}) |`,
      `| Flow Scale / VRAM | ${report.telemetry.flow_scale ?? "—"} / ${report.telemetry.vram_mb.toFixed(2)} MB (budget < 64 MB) |`,
      `| Live FPS (src -> out) | ${report.telemetry.src_fps.toFixed(1)} -> ${report.telemetry.out_fps.toFixed(1)} FPS |`,
      `| Frametime (Avg / P99 / 1% Low) | ${s.avgMs.toFixed(2)} ms / ${s.p99Ms.toFixed(2)} ms / ${s.low1Fps.toFixed(1)} FPS (${s.samples} samples) |`,
      `| Pace / Pass1+2 | ${report.telemetry.pace_ms.toFixed(2)} ms / ${report.telemetry.pass12_ms.toFixed(2)} ms |`,
      `| Frames / Fallbacks | ${report.telemetry.frames} / ${report.telemetry.fallbacks} |`,
    ].join("\n");
    return { json: report, markdown: md };
  }

  function mountWidget(w) {
    if (w.mounted) return;
    const host = document.getElementById(w.slot || "widget-stage");
    if (!host) return;
    const el = document.createElement("section");
    el.className = "glass widget-card";
    el.dataset.widgetId = w.id;
    host.appendChild(el);
    w.root = el;
    w.mounted = true;
    try { w.mount(el, window.CedryuUI); } catch (_) {}
    if (capabilities && typeof w.onCapabilities === "function") {
      try { w.onCapabilities(capabilities); } catch (_) {}
    }
    if (lastSnapshot && typeof w.onTelemetry === "function") {
      try { w.onTelemetry(lastSnapshot, ring); } catch (_) {}
    }
  }

  function setViewMode(mode) {
    const qam = mode === "qam";
    document.body.classList.toggle("mode-qam", qam);
    const btn = document.getElementById("btn-qam");
    if (btn) {
      btn.classList.toggle("active", qam);
      btn.setAttribute("aria-pressed", String(qam));
    }
    localStorage.setItem("cedryu_view", qam ? "qam" : "desktop");
    window.dispatchEvent(new Event("resize"));
  }

  // Power-saving fetch bridge: zero network wakeups while tab/window is hidden
  const origFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const method = (init && init.method ? init.method : "GET").toUpperCase();
    if (method === "GET" && url.includes("/api/telemetry")) {
      if (document.hidden && lastTelemetryBody) {
        return new Response(lastTelemetryBody, {
          status: 200,
          headers: { "Content-Type": "application/json; charset=utf-8", "X-Cedryu-PowerSave": "1" },
        });
      }
      const resp = await origFetch(input, init);
      if (resp.ok) {
        const text = await resp.text();
        lastTelemetryBody = text;
        try { pushSample(JSON.parse(text)); } catch (_) {}
        return new Response(text, { status: resp.status, statusText: resp.statusText, headers: resp.headers });
      }
      return resp;
    }
    return origFetch(input, init);
  };

  window.CedryuUI = {
    version,
    registerWidget(def) {
      if (!def || !def.id || widgets.some((w) => w.id === def.id)) return;
      widgets.push({ order: 100, slot: "widget-stage", mounted: false, ...def });
      widgets.sort((a, b) => a.order - b.order);
      if (document.readyState !== "loading") mountWidget(widgets.find((w) => w.id === def.id));
    },
    onTelemetry(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    getRing() { return ring; },
    getStats: computeStats,
    getSnapshot() { return lastSnapshot; },
    getCapabilities() { return capabilities; },
    buildDiagnostics,
    setViewMode,
    toggleViewMode() { setViewMode(document.body.classList.contains("mode-qam") ? "desktop" : "qam"); },
  };

  document.addEventListener("DOMContentLoaded", () => {
    for (const w of widgets) mountWidget(w);

    const urlMode = new URLSearchParams(location.search).get("mode");
    const saved = localStorage.getItem("cedryu_view");
    setViewMode(urlMode === "qam" || (!urlMode && saved === "qam") ? "qam" : "desktop");

    document.getElementById("btn-qam")?.addEventListener("click", () => window.CedryuUI.toggleViewMode());
    window.addEventListener("keydown", (e) => {
      if (e.altKey && (e.key === "q" || e.key === "Q")) {
        e.preventDefault();
        window.CedryuUI.toggleViewMode();
      }
    });

    origFetch("/api/capabilities", { headers, cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((cap) => {
        if (!cap) return;
        capabilities = cap;
        const scaleEl = document.getElementById("in-scale");
        if (scaleEl && cap.flow_scale) {
          scaleEl.min = String(cap.flow_scale.min);
          scaleEl.max = String(cap.flow_scale.max);
          scaleEl.step = String(cap.flow_scale.step);
        }
        for (const w of widgets) {
          if (w.mounted && typeof w.onCapabilities === "function") {
            try { w.onCapabilities(cap); } catch (_) {}
          }
        }
      })
      .catch(() => {});
  });
})();
