// SPDX-License-Identifier: Apache-2.0
(() => {
  if (!navigator.getGamepads) return;

  let rafId = null;
  let lastMoveTs = 0;
  const prevBtn = new Map();

  function focusables() {
    return [...document.querySelectorAll('button, input, select, [tabindex="0"]')].filter((el) => {
      if (el.disabled || el.offsetParent === null) return false;
      const r = el.getBoundingClientRect();
      return r.width > 0 && r.height > 0;
    });
  }

  function setGamepadMode(on) {
    document.body.classList.toggle("gamepad-active", on);
  }

  function moveFocus(dx, dy) {
    const list = focusables();
    if (!list.length) return;
    const cur = document.activeElement;
    if (!cur || !list.includes(cur)) {
      list[0].focus();
      list[0].scrollIntoView({ block: "nearest", behavior: "smooth" });
      return;
    }

    // Left/Right adjusts range sliders directly
    if (cur.tagName === "INPUT" && cur.type === "range" && dx !== 0) {
      const step = Number(cur.step || 0.05);
      const min = Number(cur.min || 0);
      const max = Number(cur.max || 1);
      const next = Math.min(max, Math.max(min, Number(cur.value) + dx * step));
      cur.value = String(Number(next.toFixed(4)));
      cur.dispatchEvent(new Event("input", { bubbles: true }));
      cur.dispatchEvent(new Event("change", { bubbles: true }));
      return;
    }

    const cr = cur.getBoundingClientRect();
    const cx = cr.left + cr.width / 2;
    const cy = cr.top + cr.height / 2;

    let best = null;
    let bestScore = Infinity;
    for (const el of list) {
      if (el === cur) continue;
      const r = el.getBoundingClientRect();
      const vx = (r.left + r.width / 2) - cx;
      const vy = (r.top + r.height / 2) - cy;
      if (dx > 0 && vx <= 6) continue;
      if (dx < 0 && vx >= -6) continue;
      if (dy > 0 && vy <= 6) continue;
      if (dy < 0 && vy >= -6) continue;
      const primary = dx !== 0 ? Math.abs(vx) : Math.abs(vy);
      const cross = dx !== 0 ? Math.abs(vy) : Math.abs(vx);
      const score = primary + cross * 2.2;
      if (score < bestScore) {
        bestScore = score;
        best = el;
      }
    }
    if (best) {
      best.focus();
      best.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  function justPressed(gp, idx) {
    const key = `${gp.index}:${idx}`;
    const down = Boolean(gp.buttons[idx]?.pressed);
    const was = Boolean(prevBtn.get(key));
    prevBtn.set(key, down);
    return down && !was;
  }

  function tick(ts) {
    rafId = null;
    if (document.hidden) return;
    const pads = [...navigator.getGamepads()].filter(Boolean);
    if (!pads.length) return;

    for (const gp of pads) {
      const axX = gp.axes[0] || 0;
      const axY = gp.axes[1] || 0;
      const up = gp.buttons[12]?.pressed || axY < -0.55;
      const down = gp.buttons[13]?.pressed || axY > 0.55;
      const left = gp.buttons[14]?.pressed || axX < -0.55;
      const right = gp.buttons[15]?.pressed || axX > 0.55;

      if ((up || down || left || right) && ts - lastMoveTs > 175) {
        setGamepadMode(true);
        lastMoveTs = ts;
        if (up) moveFocus(0, -1);
        else if (down) moveFocus(0, 1);
        else if (left) moveFocus(-1, 0);
        else if (right) moveFocus(1, 0);
      }

      if (justPressed(gp, 0)) { // A: Activate / Toggle
        setGamepadMode(true);
        const cur = document.activeElement;
        if (cur && cur !== document.body) {
          if (cur.tagName === "INPUT" && cur.type === "checkbox") {
            cur.checked = !cur.checked;
            cur.dispatchEvent(new Event("change", { bubbles: true }));
          } else if (cur.tagName === "SELECT") {
            cur.selectedIndex = (cur.selectedIndex + 1) % cur.options.length;
            cur.dispatchEvent(new Event("change", { bubbles: true }));
          } else {
            cur.click();
          }
        }
      }
      if (justPressed(gp, 1)) { // B: Blur
        setGamepadMode(true);
        if (document.activeElement && document.activeElement !== document.body) {
          document.activeElement.blur();
        }
      }
      if (justPressed(gp, 4)) { // LB: Simple mode
        setGamepadMode(true);
        document.getElementById("btn-simple")?.click();
      }
      if (justPressed(gp, 5)) { // RB: Expert mode
        setGamepadMode(true);
        document.getElementById("btn-expert")?.click();
      }
      if (justPressed(gp, 8)) { // View / Select: Toggle QAM mode
        setGamepadMode(true);
        window.CedryuUI?.toggleViewMode();
      }
    }
    rafId = requestAnimationFrame(tick);
  }

  function startLoop() {
    if (!rafId && !document.hidden) rafId = requestAnimationFrame(tick);
  }

  window.addEventListener("gamepadconnected", () => { setGamepadMode(true); startLoop(); });
  window.addEventListener("gamepaddisconnected", () => {
    const active = [...navigator.getGamepads()].some(Boolean);
    if (!active) setGamepadMode(false);
  });
  window.addEventListener("pointerdown", () => setGamepadMode(false), { passive: true });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && [...navigator.getGamepads()].some(Boolean)) startLoop();
  });

  if ([...navigator.getGamepads()].some(Boolean)) startLoop();
})();
