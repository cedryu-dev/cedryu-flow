// SPDX-License-Identifier: Apache-2.0
use crate::config::LaunchConfig;
use crate::server::{now_unix_sec, DaemonState};
use cedryu_ipc::{
    runtime_socket_path, runtime_telemetry_path, ControlMessage, TelemetryMmap,
    TELEMETRY_FLAG_ACTIVE,
};
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use cedryu_governor::{compute_fps_per_watt, PowerSampler};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const MAX_ACTIVE_CONNS: usize = 16;
const MAX_BODY_BYTES: usize = 16_384;

fn sample_system_power() -> (Option<f32>, Option<String>) {
    static SAMPLER: OnceLock<Mutex<PowerSampler>> = OnceLock::new();
    let lock = SAMPLER.get_or_init(|| Mutex::new(PowerSampler::discover()));
    match lock.lock() {
        Ok(mut guard) => (guard.sample_watts(), guard.source_name().map(str::to_string)),
        Err(_) => (None, None),
    }
}

pub fn resolve_ui_root(explicit: Option<&Path>) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    if let Some(env_p) = std::env::var_os("CEDRYU_UI_DIR") {
        candidates.push(PathBuf::from(env_p));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(bin_dir) = exe.parent() {
            if let Some(prefix) = bin_dir.parent() {
                candidates.push(prefix.join("share/cedryu-flow/ui"));
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join(".local/share/cedryu-flow/ui"));
    }
    candidates.push(PathBuf::from("/usr/share/cedryu-flow/ui"));
    candidates.push(PathBuf::from("crates/cedryu-ui"));

    candidates
        .into_iter()
        .find(|p| p.join("ui/index.html").is_file() && p.join("locales/en.json").is_file())
}

pub fn generate_token() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        if f.read_exact(&mut bytes).is_ok() {
            return bytes.iter().map(|b| format!("{b:02x}")).collect();
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{:016x}{:016x}", nanos as u64, std::process::id() as u64)
}

pub fn bind_ui_http(port: u16) -> std::io::Result<TcpListener> {
    TcpListener::bind(("127.0.0.1", port))
}

pub fn open_browser(url: &str, app_mode: bool) {
    if app_mode {
        for bin in ["chromium", "chromium-browser", "google-chrome", "brave-browser"] {
            if std::process::Command::new(bin)
                .arg(format!("--app={url}"))
                .arg("--window-size=1180,820")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .is_ok()
            {
                return;
            }
        }
    }
    let _ = std::process::Command::new("xdg-open")
        .arg(url)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

pub fn serve_ui_http(
    listener: TcpListener,
    ui_root: PathBuf,
    token: String,
    state: Arc<Mutex<DaemonState>>,
) {
    let canonical_root = ui_root.canonicalize().unwrap_or(ui_root);
    let active = Arc::new(AtomicUsize::new(0));
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        if active.load(Ordering::Relaxed) >= MAX_ACTIVE_CONNS {
            continue;
        }
        active.fetch_add(1, Ordering::Relaxed);
        let root_cl = canonical_root.clone();
        let tok_cl = token.clone();
        let st_cl = Arc::clone(&state);
        let act_cl = Arc::clone(&active);
        std::thread::spawn(move || {
            handle_http(stream, &root_cl, &tok_cl, &st_cl);
            act_cl.fetch_sub(1, Ordering::Relaxed);
        });
    }
}

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
}

fn send_json(stream: &mut TcpStream, status: &str, val: &serde_json::Value) {
    let body = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    send_response(stream, status, "application/json; charset=utf-8", &body);
}

fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

fn profile_name(id: u8) -> &'static str {
    match id {
        1 => "AMD (RDNA Wave32 / GCN Wave64 Shuffle)",
        2 => "NVIDIA (Warp32 / Shuffle Zero-Barrier)",
        3 => "Universal (Vulkan 1.3)",
        4 => "Intel (Xe/Arc Low-GRF Subgroup)",
        _ => "Auto / Waiting",
    }
}

fn present_mode_name(mode: u8) -> &'static str {
    match mode {
        0 => "IMMEDIATE",
        1 => "MAILBOX",
        2 => "FIFO",
        3 => "FIFO_RELAXED",
        _ => "—",
    }
}

fn is_allowed_host(host: &str) -> bool {
    let h = host.split(':').next().unwrap_or("");
    matches!(h, "127.0.0.1" | "localhost")
}

fn handle_http(
    mut stream: TcpStream,
    ui_root: &Path,
    expected_token: &str,
    state: &Arc<Mutex<DaemonState>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        send_response(&mut stream, "400 Bad Request", "text/plain", b"Bad request");
        return;
    };

    let mut headers = HashMap::new();
    let mut header_bytes = 0usize;
    loop {
        let mut hline = String::new();
        let n = reader.read_line(&mut hline).unwrap_or(0);
        header_bytes += n;
        if n == 0 || header_bytes > 16_384 || hline == "\r\n" || hline == "\n" {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if let Some(host) = headers.get("host") {
        if !is_allowed_host(host) {
            send_response(&mut stream, "403 Forbidden", "text/plain", b"Forbidden host");
            return;
        }
    }

    let content_len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        send_response(&mut stream, "413 Payload Too Large", "text/plain", b"Body too large");
        return;
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        send_response(&mut stream, "400 Bad Request", "text/plain", b"Incomplete body");
        return;
    }

    let (path, query_str) = target.split_once('?').unwrap_or((target, ""));
    let query = parse_query(query_str);
    let supplied_tok = headers
        .get("x-cedryu-token")
        .map(String::as_str)
        .or_else(|| query.get("token").map(String::as_str))
        .unwrap_or("");

    if method == "GET" && path == "/" {
        if supplied_tok != expected_token {
            send_response(
                &mut stream,
                "403 Forbidden",
                "text/plain; charset=utf-8",
                b"Missing or invalid session token. Launch via `cedryu-run --panel`.",
            );
            return;
        }
        let Ok(html) = fs::read_to_string(ui_root.join("ui/index.html")) else {
            send_response(&mut stream, "404 Not Found", "text/plain", b"index.html missing");
            return;
        };
        let meta = format!(
            "<meta name=\"cedryu-token\" content=\"{expected_token}\" />\n  \
             <meta name=\"cedryu-version\" content=\"{}\" />",
            env!("CARGO_PKG_VERSION")
        );
        let injected = html.replace("</head>", &format!("  {meta}\n</head>"));
        send_response(&mut stream, "200 OK", "text/html; charset=utf-8", injected.as_bytes());
        return;
    }

    if path.starts_with("/api/") {
        if supplied_tok != expected_token {
            send_json(&mut stream, "403 Forbidden", &json!({ "error": "invalid token" }));
            return;
        }
        match (method, path) {
            ("GET", "/api/telemetry") => {
                let shm_path = runtime_telemetry_path();
                let (backend_id, backend_name, backend_hdr) =
                    display_backend_info(cedryu_layer::display::detect_preferred_backend());
                let pg = crate::process_guard::scan_system_process_guard();
                let (power_watts, power_source) = sample_system_power();
                let shm_opt = TelemetryMmap::open_ro()
                    .ok()
                    .and_then(|m| m.read_consistent(8));
                let now = now_unix_sec();
                let guard = match state.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        send_json(&mut stream, "500 Internal Server Error", &json!({ "error": "lock poisoned" }));
                        return;
                    }
                };
                let (cfg, gpus, cfg_path) = (
                    guard.config.clone(),
                    guard.gpus.clone(),
                    guard.config_path.display().to_string(),
                );
                drop(guard);
                let offload_req = std::env::var("CEDRYU_CROSS_GPU_OFFLOAD").as_deref() == Ok("1");
                let offload_cnfg = std::env::var("CEDRYU_CNFG_GPU").ok();
                let offload_plan = cedryu_layer::offload::plan_cross_gpu_offload(
                    &gpus,
                    offload_req,
                    Some(cfg.gpu.as_str()),
                    offload_cnfg.as_deref(),
                    cfg!(target_os = "windows"),
                );
                let offload_json = json!({
                    "enabled": offload_plan.enabled,
                    "multi_gpu_available": offload_plan.multi_gpu_available,
                    "render_gpu": offload_plan.render_gpu.as_ref().map(|g| &g.pci_id),
                    "cnfg_gpu": offload_plan.cnfg_gpu.as_ref().map(|g| &g.pci_id),
                    "transport": offload_plan.transport.as_str(),
                });

                let resp = if let Some(snap) = shm_opt {
                    let ext = snap.ext();
                    let has_ext = snap.has_ext();
                    let age_sec = if has_ext && ext.heartbeat_sec > 0 {
                        Some(now.saturating_sub(ext.heartbeat_sec))
                    } else {
                        None
                    };
                    let stale = age_sec.map(|a| a > 3).unwrap_or(true);
                    let active = !stale && (snap.flags & TELEMETRY_FLAG_ACTIVE) != 0;
                    json!({
                        "version": env!("CARGO_PKG_VERSION"),
                        "shm_present": true,
                        "stale": stale,
                        "age_sec": age_sec,
                        "daemon_sock": runtime_socket_path().display().to_string(),
                        "shm_path": shm_path.display().to_string(),
                        "config_path": cfg_path,
                        "active": active,
                        "profile_id": snap.profile_id,
                        "profile_name": profile_name(snap.profile_id),
                        "multiplier": snap.multiplier,
                        "src_fps": snap.src_fps_x10 as f64 / 10.0,
                        "out_fps": snap.out_fps_x10 as f64 / 10.0,
                        "pass12_ms": snap.pass12_us as f64 / 1000.0,
                        "pass3_vblank_ms": snap.pass3_vblank_us as f64 / 1000.0,
                        "vram_mb": snap.vram_kb as f64 / 1024.0,
                        "power_watts": power_watts,
                        "fps_per_watt": power_watts
                            .filter(|_| active && !(power_source.as_deref() == Some("rapl:package-0") && snap.profile_id != 4))
                            .map(|w| compute_fps_per_watt(snap.out_fps_x10 as f32 / 10.0, w)),
                        "power_source": power_source,
                        "gpu_load_pct": snap.gpu_load_pct,
                        "frames": ext.frames,
                        "fallbacks": ext.fallbacks,
                        "pace_ms": ext.pace_delay_us as f64 / 1000.0,
                        "width": ext.width,
                        "height": ext.height,
                        "present_mode": if has_ext { present_mode_name(ext.present_mode) } else { "—" },
                        "blit": if has_ext { Some(ext.blit) } else { None },
                        "flow_scale": if has_ext && ext.flow_scale_x100 > 0 { ext.flow_scale_x100 as f64 / 100.0 } else { (f64::from(cfg.flow_scale) * 100.0).round() / 100.0 },
                        "locale": cfg.resolved_locale().as_bcp47_str(),
                        "security_tier": pg.effective_tier.as_str(),
                        "security_tier_fallback": pg.security_tier_fallback,
                        "detected_anticheat": pg.detected_services,
                        "cross_gpu_offload": offload_json,
                        "display_backend": {
                            "id": backend_id,
                            "name": backend_name,
                            "hdr_capable": backend_hdr,
                        },
                        "gpus": gpus,
                    })
                } else {
                    json!({
                        "version": env!("CARGO_PKG_VERSION"),
                        "shm_present": false,
                        "stale": true,
                        "age_sec": null,
                        "daemon_sock": runtime_socket_path().display().to_string(),
                        "shm_path": shm_path.display().to_string(),
                        "config_path": cfg_path,
                        "active": false,
                        "profile_id": 0,
                        "profile_name": profile_name(0),
                        "multiplier": 2,
                        "src_fps": 0.0,
                        "out_fps": 0.0,
                        "pass12_ms": 0.0,
                        "pass3_vblank_ms": 0.0,
                        "vram_mb": 0.0,
                        "power_watts": power_watts,
                        "fps_per_watt": null,
                        "power_source": power_source,
                        "gpu_load_pct": 0,
                        "frames": 0,
                        "fallbacks": 0,
                        "pace_ms": 0.0,
                        "width": 0,
                        "height": 0,
                        "present_mode": "—",
                        "blit": null,
                        "flow_scale": (f64::from(cfg.flow_scale) * 100.0).round() / 100.0,
                        "locale": cfg.resolved_locale().as_bcp47_str(),
                        "security_tier": pg.effective_tier.as_str(),
                        "security_tier_fallback": pg.security_tier_fallback,
                        "detected_anticheat": pg.detected_services,
                        "cross_gpu_offload": offload_json,
                        "display_backend": {
                            "id": backend_id,
                            "name": backend_name,
                            "hdr_capable": backend_hdr,
                        },
                        "gpus": gpus,
                    })
                };
                send_json(&mut stream, "200 OK", &resp);
            }
            ("GET", "/api/capabilities") => {
                let Ok(guard) = state.lock() else {
                    send_json(&mut stream, "500 Internal Server Error", &json!({ "error": "lock poisoned" }));
                    return;
                };
                let pg = crate::process_guard::scan_system_process_guard();
                let offload_preview = cedryu_layer::offload::plan_cross_gpu_offload(
                    &guard.gpus,
                    true,
                    Some(guard.config.gpu.as_str()),
                    std::env::var("CEDRYU_CNFG_GPU").ok().as_deref(),
                    cfg!(target_os = "windows"),
                );
                send_json(&mut stream, "200 OK", &json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "api_version": 1,
                    "multipliers": [2],
                    "flow_scale": { "min": 0.25, "max": 1.0, "step": 0.05 },
                    "present_modes": ["MAILBOX", "FIFO", "FIFO_RELAXED", "IMMEDIATE"],
                    "vram_budget_mb": 64,
                    "security_tier": pg.effective_tier.as_str(),
                    "security_tier_fallback": pg.security_tier_fallback,
                    "preferred_display_backend": display_backend_info(cedryu_layer::display::detect_preferred_backend()).0,
                    "display_backends": ["gamescope", "pipewire", "x11_dri3", "win32_wgc"],
                    "features": {
                        "cnfg": true,
                        "process_guard": true,
                        "cross_gpu_offload": offload_preview.multi_gpu_available,
                        "shm_telemetry": true,
                        "zero_blit": true,
                        "gamescope_ready": true,
                        "optimus_safe_fallback": true,
                        "eco_pacer": true,
                        "headless_c_abi": true,
                        "qam_mode": true,
                        "gamepad_nav": true,
                        "widget_registry": true
                    },
                    "cross_gpu_topology": {
                        "multi_gpu_available": offload_preview.multi_gpu_available,
                        "recommended_render_gpu": offload_preview.render_gpu.as_ref().map(|g| &g.pci_id),
                        "recommended_cnfg_gpu": offload_preview.cnfg_gpu.as_ref().map(|g| &g.pci_id),
                        "transport": offload_preview.transport.as_str(),
                    },
                    "gpus": guard.gpus,
                }));
            }
            ("GET", "/api/config") => {
                let Ok(guard) = state.lock() else {
                    send_json(&mut stream, "500 Internal Server Error", &json!({ "error": "lock poisoned" }));
                    return;
                };
                send_json(&mut stream, "200 OK", &json!({
                    "config": guard.config,
                    "config_path": guard.config_path.display().to_string(),
                    "gpus": guard.gpus,
                }));
            }
            ("POST", "/api/config") => {
                let mut next: LaunchConfig = match serde_json::from_slice(&body) {
                    Ok(c) => c,
                    Err(e) => {
                        send_json(&mut stream, "400 Bad Request", &json!({ "error": format!("invalid json: {e}") }));
                        return;
                    }
                };
                if let Err(e) = next.sanitize() {
                    send_json(&mut stream, "400 Bad Request", &json!({ "error": e }));
                    return;
                }
                let Ok(mut guard) = state.lock() else {
                    send_json(&mut stream, "500 Internal Server Error", &json!({ "error": "lock poisoned" }));
                    return;
                };
                if let Err(e) = next.save_to(&guard.config_path) {
                    send_json(&mut stream, "500 Internal Server Error", &json!({ "error": format!("save failed: {e}") }));
                    return;
                }
                guard.config = next.clone();
                guard.publish_idle_locale_if_stale();
                send_json(&mut stream, "200 OK", &json!({ "ok": true, "config": next }));
            }
            ("POST", "/api/control") => {
                let msg: ControlMessage = match serde_json::from_slice(&body) {
                    Ok(m) => m,
                    Err(e) => {
                        send_json(&mut stream, "400 Bad Request", &json!({ "error": format!("invalid ControlMessage: {e}") }));
                        return;
                    }
                };
                let Ok(mut guard) = state.lock() else {
                    send_json(&mut stream, "500 Internal Server Error", &json!({ "error": "lock poisoned" }));
                    return;
                };
                let resp = guard.apply_control(msg);
                send_json(&mut stream, "200 OK", &serde_json::to_value(resp).unwrap_or_else(|_| json!({})));
            }
            _ => send_json(&mut stream, "404 Not Found", &json!({ "error": "not found" })),
        }
        return;
    }

    if method != "GET" {
        send_response(&mut stream, "405 Method Not Allowed", "text/plain", b"Method not allowed");
        return;
    }

    let rel = if let Some(rest) = path.strip_prefix("/locales/") {
        format!("locales/{rest}")
    } else {
        format!("ui/{}", path.trim_start_matches('/'))
    };
    if rel.contains("..") || rel.contains('\\') {
        send_response(&mut stream, "403 Forbidden", "text/plain", b"Forbidden");
        return;
    }
    let full = ui_root.join(&rel);
    let Ok(canon) = full.canonicalize() else {
        send_response(&mut stream, "404 Not Found", "text/plain", b"Not found");
        return;
    };
    if !canon.starts_with(ui_root) {
        send_response(&mut stream, "403 Forbidden", "text/plain", b"Forbidden");
        return;
    }
    let mime = match canon.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "woff2" => "font/woff2",
        _ => {
            send_response(&mut stream, "403 Forbidden", "text/plain", b"Disallowed file type");
            return;
        }
    };
    let Ok(bytes) = fs::read(canon) else {
        send_response(&mut stream, "404 Not Found", "text/plain", b"Read failed");
        return;
    };
    send_response(&mut stream, "200 OK", mime, &bytes);
}
fn display_backend_info(kind: cedryu_layer::display::BackendKind) -> (&'static str, &'static str, bool) {
    use cedryu_layer::display::BackendKind;
    match kind {
        BackendKind::Gamescope => ("gamescope", "Gamescope Host Endpoint (linux-dmabuf-v1)", true),
        BackendKind::PipeWire => ("pipewire", "Wayland PipeWire ScreenCast (DMA-BUF)", true),
        BackendKind::X11Dri3 => ("x11_dri3", "X11 Composite + DRI3 (Optimus-Safe)", false),
        BackendKind::Win32Wgc => ("win32_wgc", "Win32 WGC + DirectComposition Flip-Model", true),
    }
}

#[cfg(test)]
mod display_telemetry_tests {
    use super::*;
    use cedryu_layer::display::BackendKind;

    #[test]
    fn maps_all_display_backends_cleanly() {
        assert_eq!(display_backend_info(BackendKind::Gamescope).0, "gamescope");
        assert_eq!(display_backend_info(BackendKind::PipeWire).0, "pipewire");
        assert_eq!(display_backend_info(BackendKind::X11Dri3).0, "x11_dri3");
        assert!(!display_backend_info(BackendKind::X11Dri3).2);
        assert_eq!(display_backend_info(BackendKind::Win32Wgc).0, "win32_wgc");
    }
}
