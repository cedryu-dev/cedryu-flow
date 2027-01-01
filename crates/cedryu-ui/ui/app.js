// SPDX-License-Identifier: Apache-2.0
(() => {
  const token = document.querySelector('meta[name="cedryu-token"]')?.content || "";
  const version = document.querySelector('meta[name="cedryu-version"]')?.content || "0.3.2";
  const headers = token ? { "X-Cedryu-Token": token } : {};
  let strings = {};
  let fpsHistory = [];
  let gpusLoaded = false;

  const $ = (id) => document.getElementById(id);
  $("version-badge").textContent = "v" + version;

  function syncSliderFill(el) {
    const min = Number(el.min || 0);
    const max = Number(el.max || 1);
    const val = Number(el.value);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    el.style.setProperty("--pct", `${pct.toFixed(1)}%`);
  }

  async function loadLocale(code) {
    const safe = ["en", "zh-TW", "zh-CN", "ja", "ko"].includes(code) ? code : "en";
    try {
      const res = await fetch(`/locales/${safe}.json`, { cache: "no-store" });
      if (!res.ok) return;
      strings = await res.json();
      document.documentElement.lang = safe;
      for (const [k, v] of Object.entries(strings)) {
        const el = $("t-" + k);
        if (el) el.textContent = v;
      }
      $("btn-simple").textContent = strings.mode_simple || "Simple";
      $("btn-expert").textContent = strings.mode_expert || "Expert";
      $("btn-save").textContent = strings.save || "Save for Next Launch";
      $("btn-copy-lbl").textContent = strings.copy || "Copy";
    } catch (_) {}
  }

  function setMode(expert) {
    $("btn-simple").classList.toggle("active", !expert);
    $("btn-expert").classList.toggle("active", expert);
    $("expert-section").classList.toggle("hidden", !expert);
    $("expert-controls").classList.toggle("hidden", !expert);
    localStorage.setItem("cedryu_mode", expert ? "expert" : "simple");
  }

  function updateSnippet() {
    const parts = ["cedryu-run"];
    const res = $("in-res").value.trim();
    const out = $("in-out").value.trim();
    const fps = $("in-fps").value.trim();
    const gpu = $("in-gpu").value;
    const scale = Number($("in-scale").value).toFixed(2);
    if (res) parts.push(`--res ${res}`);
    if (out) parts.push(`--out ${out}`);
    if (fps) parts.push(`--fps ${fps}`);
    if (gpu && gpu !== "auto") parts.push(`--gpu ${gpu}`);
    if (scale !== "0.50") parts.push(`--scale ${scale}`);
    if ($("in-pace-all").checked) parts.push("--pace-all");
    if ($("in-no-pacer").checked) parts.push("--no-pacer");
    if ($("in-offload") && $("in-offload").checked) {
      parts.push("--offload");
      const cg = $("in-cnfg-gpu") ? $("in-cnfg-gpu").value : "auto";
      if (cg && cg !== "auto") parts.push("--cnfg-gpu", cg);
    }
    if ($("in-refiner") && !$("in-refiner").checked) parts.push("--no-refiner");
    if ($("in-barrier-v1").checked) parts.push("--barrier-v1");
    if ($("in-debug").checked) parts.push("--debug");
    parts.push("-- %command%");
    $("steam-snippet").textContent = parts.join(" ");
  }

  function populateGpus(list, selected) {
    const sel = $("in-gpu");
    const keep = selected || sel.value || "auto";
    if (!gpusLoaded && Array.isArray(list) && list.length > 0) {
      gpusLoaded = true;
      for (const entry of list) {
        const id = entry.split(" ")[0];
        if (![...sel.options].some((o) => o.value === id)) {
          const opt = document.createElement("option");
          opt.value = id;
          opt.textContent = entry;
          sel.appendChild(opt);
        }
      }
    }
    if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
  }

  function drawSparkline() {
    const canvas = $("fps-chart");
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

    // Subtle HiDPI dashed gridlines
    ctx.strokeStyle = "rgba(255, 255, 255, 0.065)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    [0.25, 0.55, 0.85].forEach((f) => {
      const gy = Math.round(h * f) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    });
    ctx.setLineDash([]);

    if (fpsHistory.length < 2) {
      ctx.fillStyle = "rgba(139, 155, 180, 0.5)";
      ctx.font = "500 12px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(strings.waiting || "Waiting for Vulkan layer", w / 2, h / 2 + 4);
      return;
    }

    const maxVal = Math.max(60, ...fpsHistory) * 1.15;
    const pts = fpsHistory.map((v, i) => ({
      x: (i / (fpsHistory.length - 1)) * (w - 10) + 4,
      y: h - 10 - (v / maxVal) * (h - 22),
    }));

    // Gradient area fill
    const fill = ctx.createLinearGradient(0, 0, 0, h);
    fill.addColorStop(0, "rgba(56, 189, 248, 0.30)");
    fill.addColorStop(1, "rgba(56, 189, 248, 0.00)");
    ctx.beginPath();
    ctx.moveTo(pts[0].x, h);
    pts.forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineTo(pts[pts.length - 1].x, h);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();

    // Glowing crisp line
    const lineGrad = ctx.createLinearGradient(0, 0, w, 0);
    lineGrad.addColorStop(0, "rgba(129, 140, 248, 0.85)");
    lineGrad.addColorStop(1, "rgba(125, 211, 252, 1)");
    ctx.strokeStyle = lineGrad;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.stroke();

    // Active endpoint dot
    const last = pts[pts.length - 1];
    ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
    ctx.beginPath();
    ctx.arc(last.x, last.y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#e0f2fe";
    ctx.beginPath();
    ctx.arc(last.x, last.y, 3.2, 0, Math.PI * 2);
    ctx.fill();
  }

  async function loadConfig() {
    const res = await fetch("/api/config", { headers });
    if (!res.ok) return;
    const data = await res.json();
    const cfg = data.config || {};
    $("sel-lang").value = cfg.language || "auto";
    $("in-active").checked = !cfg.bypass;
    $("in-scale").value = Number(cfg.flow_scale ?? 0.5).toFixed(2);
    $("lbl-scale").textContent = Number(cfg.flow_scale ?? 0.5).toFixed(2);
    $("in-sharp").value = Number(cfg.sharpness ?? 0.35).toFixed(2);
    $("lbl-sharp").textContent = Number(cfg.sharpness ?? 0.35).toFixed(2);
    syncSliderFill($("in-scale"));
    syncSliderFill($("in-sharp"));
    $("in-res").value = cfg.res || "";
    $("in-out").value = cfg.out || "";
    $("in-fps").value = cfg.fps || "";
    $("in-pace-all").checked = Boolean(cfg.pace_all);
    $("in-no-pacer").checked = Boolean(cfg.no_pacer);
    $("in-barrier-v1").checked = Boolean(cfg.barrier_v1);
    $("in-debug").checked = Boolean(cfg.debug);
    if ($("in-offload")) $("in-offload").checked = Boolean(cfg.offload);
    if ($("in-refiner")) $("in-refiner").checked = cfg.micro_refiner !== false;
    if ($("in-cnfg-gpu")) {
      const cg = cfg.cnfg_gpu || "auto";
      if (![...$("in-cnfg-gpu").options].some((o) => o.value === cg)) {
        const opt = document.createElement("option");
        opt.value = cg;
        opt.textContent = cg;
        $("in-cnfg-gpu").appendChild(opt);
      }
      $("in-cnfg-gpu").value = cg;
    }
    populateGpus(data.gpus, cfg.gpu || "auto");
    updateSnippet();
  }

  async function pollTelemetry() {
    try {
      const res = await fetch("/api/telemetry", { headers });
      if (!res.ok) return;
      const t = await res.json();
      if (!strings.title && t.locale) await loadLocale(t.locale);

      const live = Boolean(t.active && !t.stale);
      $("status-dot").classList.toggle("live", live);
      $("status-pill").classList.toggle("live", live);
      $("hero-card").classList.toggle("live", live);
      $("status-badge").textContent = live ? (strings.live_badge || "LIVE") : (strings.idle_badge || "IDLE");
      $("status-text").textContent = live
        ? (strings.active || "Frame Generation Active")
        : (t.shm_present ? (strings.offline || "Telemetry idle") : (strings.waiting || "Waiting for Vulkan layer"));

      $("m-src-fps").textContent = live ? t.src_fps.toFixed(1) : "—";
      $("m-out-fps").textContent = live ? t.out_fps.toFixed(1) : "—";
      $("m-profile").textContent = t.profile_name || "—";
      const vramMb = Number(t.vram_mb) || 0;
      $("m-vram").textContent = vramMb > 0 ? `${vramMb.toFixed(2)} MB` : "—";
      $("vram-fill").style.width = `${Math.min(100, (vramMb / 64.0) * 100).toFixed(1)}%`;

      $("m-pass12").textContent = t.pass12_ms > 0 ? `${t.pass12_ms.toFixed(3)} ms` : "—";
      $("m-pass3").textContent = t.pass3_vblank_ms > 0 ? `${t.pass3_vblank_ms.toFixed(3)} ms` : "—";
      $("m-pace").textContent = t.pace_ms > 0 ? `${t.pace_ms.toFixed(2)} ms` : "—";
      $("m-frames").textContent = String(t.frames ?? 0);
      const fb = Number(t.fallbacks ?? 0);
      $("m-fallbacks").textContent = String(fb);
      $("m-fallbacks").className = fb > 0 ? "warn-text" : "ok-text";
      $("m-scale").textContent = Number(t.flow_scale) > 0 ? Number(t.flow_scale).toFixed(2) : "—";
      $("m-mode").textContent = t.present_mode || "—";
      $("m-blit").textContent = t.blit === null ? "—" : (t.blit ? "blit" : "zero-blit");
      $("m-size").textContent = t.width > 0 ? `${t.width}×${t.height}` : "—";
      $("p-shm").textContent = t.shm_path || "—";
      $("p-sock").textContent = t.daemon_sock || "—";
      $("p-cfg").textContent = t.config_path || "—";
      populateGpus(t.gpus, null);

      if (live && Number(t.out_fps) > 0) {
        fpsHistory.push(Number(t.out_fps));
        if (fpsHistory.length > 60) fpsHistory.shift();
      }
      drawSparkline();
    } catch (_) {
      $("status-dot").classList.remove("live");
      $("status-pill").classList.remove("live");
      $("hero-card").classList.remove("live");
      $("status-badge").textContent = strings.idle_badge || "IDLE";
      $("status-text").textContent = strings.offline || "Telemetry idle";
    }
  }

  $("btn-simple").addEventListener("click", () => setMode(false));
  $("btn-expert").addEventListener("click", () => setMode(true));
  $("in-scale").addEventListener("input", () => {
    $("lbl-scale").textContent = Number($("in-scale").value).toFixed(2);
    syncSliderFill($("in-scale"));
    updateSnippet();
  });
  $("in-sharp").addEventListener("input", () => {
    $("lbl-sharp").textContent = Number($("in-sharp").value).toFixed(2);
    syncSliderFill($("in-sharp"));
  });
  ["in-res", "in-out", "in-fps", "in-gpu", "in-offload", "in-cnfg-gpu", "in-refiner", "in-pace-all", "in-no-pacer", "in-barrier-v1", "in-debug"].forEach((id) => {
    $(id).addEventListener("change", updateSnippet);
    $(id).addEventListener("input", updateSnippet);
  });
  $("sel-lang").addEventListener("change", async () => {
    await loadLocale($("sel-lang").value === "auto" ? "en" : $("sel-lang").value);
    drawSparkline();
  });
  $("btn-copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("steam-snippet").textContent);
      $("btn-copy-lbl").textContent = strings.copied || "Copied";
      setTimeout(() => { $("btn-copy-lbl").textContent = strings.copy || "Copy"; }, 1200);
    } catch (_) {}
  });
  $("cfg-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      language: $("sel-lang").value,
      res: $("in-res").value.trim(),
      out: $("in-out").value.trim(),
      fps: $("in-fps").value.trim(),
      gpu: $("in-gpu").value,
      offload: $("in-offload") ? $("in-offload").checked : false,
      cnfg_gpu: $("in-cnfg-gpu") ? $("in-cnfg-gpu").value : "auto",
      micro_refiner: $("in-refiner") ? $("in-refiner").checked : true,
      flow_scale: Number($("in-scale").value),
      sharpness: Number($("in-sharp").value),
      bypass: !$("in-active").checked,
      pace_all: $("in-pace-all").checked,
      no_pacer: $("in-no-pacer").checked,
      barrier_v1: $("in-barrier-v1").checked,
      debug: $("in-debug").checked,
    };
    const toast = $("save-toast");
    toast.classList.remove("err");
    try {
      const res = await fetch("/api/config", {
        method: "POST",
        headers: { ...headers, "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      if (!res.ok) throw new Error(out.error || "save failed");
      toast.textContent = strings.saved || "Saved to config.env";
      if (payload.language !== "auto") await loadLocale(payload.language);
      setTimeout(() => { toast.textContent = ""; }, 2200);
    } catch (err) {
      toast.classList.add("err");
      toast.textContent = String(err.message || err);
    }
  });

  if (window.ResizeObserver) {
    new ResizeObserver(() => drawSparkline()).observe($("fps-chart").parentElement);
  }
  window.addEventListener("resize", drawSparkline);
  setMode(localStorage.getItem("cedryu_mode") === "expert");
  loadConfig().then(pollTelemetry);
  setInterval(pollTelemetry, 350);
})();
