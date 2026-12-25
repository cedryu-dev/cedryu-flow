// SPDX-License-Identifier: Apache-2.0
use crate::config::{config_env_path, LaunchConfig};
use cedryu_ipc::{
    runtime_socket_path, ControlMessage, ControlResponse, TelemetryMmap, TelemetrySnapshot,
};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub struct DaemonState {
    pub config: LaunchConfig,
    pub config_path: PathBuf,
    pub gpus: Vec<String>,
    pub shm_rw: Option<TelemetryMmap>,
}

impl DaemonState {
    pub fn new(config_path: PathBuf) -> Self {
        let config = LaunchConfig::load_from(&config_path);
        let shm_rw = TelemetryMmap::open_rw().ok();
        let gpus = detect_gpus();
        Self {
            config,
            config_path,
            gpus,
            shm_rw,
        }
    }

    pub fn publish_idle_locale_if_stale(&self) {
        let Some(shm) = &self.shm_rw else {
            return;
        };
        let now = now_unix_sec();
        let existing = shm.read_consistent(4);
        let is_live = existing
            .map(|s| s.has_ext() && now.saturating_sub(s.ext().heartbeat_sec) <= 3)
            .unwrap_or(false);
        if is_live {
            return;
        }
        let snap = TelemetrySnapshot {
            locale_bcp47: self.config.resolved_locale().as_bcp47_bytes(),
            ..existing.unwrap_or_default()
        };
        shm.publish(&snap);
    }

    pub fn apply_control(&mut self, msg: ControlMessage) -> ControlResponse {
        match msg {
            ControlMessage::Ping => ControlResponse::Pong {
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            ControlMessage::SetLocale(loc) => {
                self.config.language = loc.as_bcp47_str().to_string();
                if let Err(e) = self.config.save_to(&self.config_path) {
                    return ControlResponse::Error {
                        message: format!("failed to save config: {e}"),
                    };
                }
                self.publish_idle_locale_if_stale();
                ControlResponse::Ok
            }
            ControlMessage::SetActive(active) => {
                self.config.bypass = !active;
                if let Err(e) = self.config.save_to(&self.config_path) {
                    return ControlResponse::Error {
                        message: format!("failed to save config: {e}"),
                    };
                }
                ControlResponse::Ok
            }
            ControlMessage::ToggleInterpolation => {
                self.config.bypass = !self.config.bypass;
                if let Err(e) = self.config.save_to(&self.config_path) {
                    return ControlResponse::Error {
                        message: format!("failed to save config: {e}"),
                    };
                }
                ControlResponse::Ok
            }
            ControlMessage::SetSharpness(v) => {
                if !v.is_finite() {
                    return ControlResponse::Error {
                        message: "sharpness must be finite".to_string(),
                    };
                }
                self.config.sharpness = v.clamp(0.0, 1.0);
                if let Err(e) = self.config.save_to(&self.config_path) {
                    return ControlResponse::Error {
                        message: format!("failed to save config: {e}"),
                    };
                }
                ControlResponse::Ok
            }
            ControlMessage::SetMultiplier(m) => {
                if m == 2 {
                    ControlResponse::Ok
                } else {
                    ControlResponse::Error {
                        message: "only 2x multiplier is supported in v0.1.x".to_string(),
                    }
                }
            }
            ControlMessage::SetProfileOverride(_)
            | ControlMessage::SetPaperWhiteNits(_)
            | ControlMessage::SetVrrEnabled(_)
            | ControlMessage::SetAntiLagEnabled(_)
            | ControlMessage::SetOsdEnabled(_)
            | ControlMessage::BindWindow { .. } => ControlResponse::Error {
                message: "not wired in v0.1.x standalone layer yet".to_string(),
            },
        }
    }
}

pub fn now_unix_sec() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as u32)
        .unwrap_or(0)
}

pub fn detect_gpus() -> Vec<String> {
    let Ok(out) = std::process::Command::new("vulkaninfo")
        .arg("--summary")
        .env("MESA_VK_DEVICE_SELECT", "list")
        .output()
    else {
        return Vec::new();
    };
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let mut gpus = Vec::new();
    let mut cur_id: Option<String> = None;
    for line in text.lines() {
        let t = line.trim();
        for tok in t.split_whitespace() {
            let clean = tok.trim_matches(|c: char| !c.is_ascii_hexdigit() && c != ':');
            let parts: Vec<&str> = clean.split(':').collect();
            if parts.len() == 2
                && parts[0].len() == 4
                && parts[1].len() == 4
                && parts[0].bytes().all(|b| b.is_ascii_hexdigit())
                && parts[1].bytes().all(|b| b.is_ascii_hexdigit())
                && !clean.eq_ignore_ascii_case("0000:0000")
            {
                let id = clean.to_ascii_lowercase();
                if !gpus.iter().any(|g: &String| g.starts_with(&id)) {
                    cur_id = Some(id.clone());
                    gpus.push(id);
                }
            }
        }
        if let Some((_, name)) = t.split_once("deviceName") {
            let clean_name = name.trim_start_matches([' ', '=']).trim();
            if !clean_name.is_empty() {
                if let Some(id) = cur_id.take() {
                    if let Some(slot) = gpus.iter_mut().find(|g| g.starts_with(&id)) {
                        *slot = format!("{id} {clean_name}");
                    }
                } else if let Some(last) = gpus.last_mut() {
                    if !last.contains(' ') {
                        *last = format!("{last} {clean_name}");
                    }
                }
            }
        }
    }
    gpus
}

pub fn bind_daemon_socket() -> std::io::Result<UnixListener> {
    let sock_path = runtime_socket_path();
    if let Some(parent) = sock_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if sock_path.exists() {
        if UnixStream::connect(&sock_path).is_ok() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AddrInUse,
                format!("cedryud already listening on {}", sock_path.display()),
            ));
        }
        let _ = std::fs::remove_file(&sock_path);
    }
    let listener = UnixListener::bind(&sock_path)?;
    let _ = std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600));
    Ok(listener)
}

pub fn serve_uds(listener: UnixListener, state: Arc<Mutex<DaemonState>>) {
    for conn in listener.incoming() {
        let Ok(stream) = conn else {
            continue;
        };
        let state_cl = Arc::clone(&state);
        std::thread::spawn(move || handle_uds_client(stream, state_cl));
    }
}

fn handle_uds_client(stream: UnixStream, state: Arc<Mutex<DaemonState>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let Ok(read_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(read_stream);
    let mut writer = stream;
    let mut line = String::new();
    while let Ok(n) = reader.read_line(&mut line) {
        if n == 0 || line.len() > 16_384 {
            break;
        }
        let resp = match serde_json::from_str::<ControlMessage>(line.trim()) {
            Ok(msg) => {
                let mut guard = match state.lock() {
                    Ok(g) => g,
                    Err(_) => break,
                };
                guard.apply_control(msg)
            }
            Err(e) => ControlResponse::Error {
                message: format!("invalid ControlMessage: {e}"),
            },
        };
        if let Ok(mut json) = serde_json::to_string(&resp) {
            json.push('\n');
            if writer.write_all(json.as_bytes()).is_err() {
                break;
            }
        }
        line.clear();
    }
}

pub fn default_state() -> Arc<Mutex<DaemonState>> {
    Arc::new(Mutex::new(DaemonState::new(config_env_path())))
}
