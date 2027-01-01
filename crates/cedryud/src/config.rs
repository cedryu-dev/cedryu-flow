// SPDX-License-Identifier: Apache-2.0
use cedryu_ipc::locale::AppLocale;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LaunchConfig {
    pub language: String,
    pub res: String,
    pub out: String,
    pub fps: String,
    pub gpu: String,
    pub offload: bool,
    pub cnfg_gpu: String,
    pub micro_refiner: bool,
    pub flow_scale: f32,
    pub sharpness: f32,
    pub bypass: bool,
    pub pace_all: bool,
    pub no_pacer: bool,
    pub barrier_v1: bool,
    pub debug: bool,
}

impl Default for LaunchConfig {
    fn default() -> Self {
        Self {
            language: "auto".to_string(),
            res: String::new(),
            out: String::new(),
            fps: String::new(),
            gpu: "auto".to_string(),
            offload: false,
            cnfg_gpu: "auto".to_string(),
            micro_refiner: true,
            flow_scale: 0.50,
            sharpness: 0.35,
            bypass: false,
            pace_all: false,
            no_pacer: false,
            barrier_v1: false,
            debug: false,
        }
    }
}

pub fn config_env_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    base.join("cedryu-flow").join("config.env")
}

fn valid_resolution(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    let Some((w, h)) = s.split_once('x') else {
        return false;
    };
    matches!(
        (w.parse::<u32>(), h.parse::<u32>()),
        (Ok(wv), Ok(hv)) if (160..=15360).contains(&wv) && (120..=8640).contains(&hv)
    )
}

fn valid_fps(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    matches!(s.parse::<u32>(), Ok(v) if (15..=480).contains(&v))
}

fn valid_gpu(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    if matches!(lower.as_str(), "auto" | "nvidia" | "amd" | "intel") {
        return true;
    }
    let Some((vid, did)) = lower.split_once(':') else {
        return false;
    };
    vid.len() == 4
        && did.len() == 4
        && vid.bytes().all(|b| b.is_ascii_hexdigit())
        && did.bytes().all(|b| b.is_ascii_hexdigit())
}

fn valid_language(s: &str) -> bool {
    matches!(
        s.trim(),
        "auto" | "en" | "zh-TW" | "zh-CN" | "ja" | "ko"
    )
}

fn parse_bool01(s: &str) -> bool {
    matches!(s.trim(), "1" | "true" | "yes")
}

impl LaunchConfig {
    pub fn sanitize(&mut self) -> Result<(), String> {
        self.language = self.language.trim().to_string();
        if !valid_language(&self.language) {
            return Err("invalid language".to_string());
        }
        self.res = self.res.trim().to_string();
        if !valid_resolution(&self.res) {
            return Err("invalid res (expected WxH)".to_string());
        }
        self.out = self.out.trim().to_string();
        if !valid_resolution(&self.out) {
            return Err("invalid out (expected WxH)".to_string());
        }
        self.fps = self.fps.trim().to_string();
        if !valid_fps(&self.fps) {
            return Err("invalid fps (expected 15..480)".to_string());
        }
        self.gpu = self.gpu.trim().to_ascii_lowercase();
        if !valid_gpu(&self.gpu) {
            return Err("invalid gpu (auto|nvidia|amd|intel|VID:DID)".to_string());
        }
        self.cnfg_gpu = self.cnfg_gpu.trim().to_ascii_lowercase();
        if self.cnfg_gpu.is_empty() {
            self.cnfg_gpu = "auto".to_string();
        }
        if !valid_gpu(&self.cnfg_gpu) {
            return Err("invalid gpu (auto|nvidia|amd|intel|VID:DID)".to_string());
        }
        if !self.flow_scale.is_finite() {
            self.flow_scale = 0.50;
        }
        self.flow_scale = self.flow_scale.clamp(0.25, 1.00);
        if !self.sharpness.is_finite() {
            self.sharpness = 0.35;
        }
        self.sharpness = self.sharpness.clamp(0.00, 1.00);
        Ok(())
    }

    pub fn resolved_locale(&self) -> AppLocale {
        AppLocale::detect_adaptive(&self.language, None)
    }

    pub fn load_from(path: &Path) -> Self {
        let Ok(content) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut cfg = Self::default();
        for raw in content.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let val = v.trim().trim_matches('"').trim_matches('\'');
            match k.trim() {
                "CEDRYU_LOCALE" => {
                    if valid_language(val) {
                        cfg.language = val.to_string();
                    }
                }
                "CEDRYU_RES" => {
                    if valid_resolution(val) {
                        cfg.res = val.to_string();
                    }
                }
                "CEDRYU_OUT" => {
                    if valid_resolution(val) {
                        cfg.out = val.to_string();
                    }
                }
                "CEDRYU_FPS" => {
                    if valid_fps(val) {
                        cfg.fps = val.to_string();
                    }
                }
                "CEDRYU_GPU" => {
                    if valid_gpu(val) {
                        cfg.gpu = val.to_ascii_lowercase();
                    }
                }
                "CEDRYU_OFFLOAD" => cfg.offload = parse_bool01(val),
                "CEDRYU_CNFG_GPU" => {
                    if valid_gpu(val) {
                        cfg.cnfg_gpu = val.to_ascii_lowercase();
                    }
                }
                "CEDRYU_MICRO_REFINER" => {
                    if !val.is_empty() {
                        cfg.micro_refiner = parse_bool01(val);
                    }
                }
                "CEDRYU_FLOW_SCALE" => {
                    if let Ok(f) = val.parse::<f32>() {
                        if f.is_finite() {
                            cfg.flow_scale = f.clamp(0.25, 1.00);
                        }
                    }
                }
                "CEDRYU_SHARPNESS" => {
                    if let Ok(f) = val.parse::<f32>() {
                        if f.is_finite() {
                            cfg.sharpness = f.clamp(0.00, 1.00);
                        }
                    }
                }
                "CEDRYU_BYPASS" => cfg.bypass = parse_bool01(val),
                "CEDRYU_PACE_ALL" => cfg.pace_all = parse_bool01(val),
                "CEDRYU_NO_PACER" => cfg.no_pacer = parse_bool01(val),
                "CEDRYU_FORCE_BARRIER_V1" => cfg.barrier_v1 = parse_bool01(val),
                "CEDRYU_DEBUG_LAYER" => cfg.debug = parse_bool01(val),
                _ => {}
            }
        }
        cfg
    }

    pub fn save_to(&self, path: &Path) -> io::Result<()> {
        let mut clean = self.clone();
        clean.sanitize().map_err(io::Error::other)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = format!(
            "# Managed by cedryud / Cedryu Flow Desktop Panel (sourced by cedryu-run)\n\
             CEDRYU_LOCALE=\"{lang}\"\n\
             CEDRYU_RES=\"{res}\"\n\
             CEDRYU_OUT=\"{out}\"\n\
             CEDRYU_FPS=\"{fps}\"\n\
             CEDRYU_GPU=\"{gpu}\"\n\
             CEDRYU_OFFLOAD=\"{offload}\"\n\
             CEDRYU_CNFG_GPU=\"{cnfg_gpu}\"\n\
             CEDRYU_MICRO_REFINER=\"{micro_refiner}\"\n\
             CEDRYU_FLOW_SCALE=\"{scale:.2}\"\n\
             CEDRYU_SHARPNESS=\"{sharp:.2}\"\n\
             CEDRYU_BYPASS=\"{bypass}\"\n\
             CEDRYU_PACE_ALL=\"{pace_all}\"\n\
             CEDRYU_NO_PACER=\"{no_pacer}\"\n\
             CEDRYU_FORCE_BARRIER_V1=\"{barrier_v1}\"\n\
             CEDRYU_DEBUG_LAYER=\"{debug}\"\n",
            lang = clean.language,
            res = clean.res,
            out = clean.out,
            fps = clean.fps,
            gpu = clean.gpu,
            offload = u8::from(clean.offload),
            cnfg_gpu = clean.cnfg_gpu,
            micro_refiner = u8::from(clean.micro_refiner),
            scale = clean.flow_scale,
            sharp = clean.sharpness,
            bypass = u8::from(clean.bypass),
            pace_all = u8::from(clean.pace_all),
            no_pacer = u8::from(clean.no_pacer),
            barrier_v1 = u8::from(clean.barrier_v1),
            debug = u8::from(clean.debug),
        );
        let tmp = path.with_extension("env.tmp");
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::OpenOptionsExt;
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?;
            f.write_all(body.as_bytes())?;
            f.sync_all()?;
        }
        #[cfg(not(unix))]
        fs::write(&tmp, body)?;
        fs::rename(tmp, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_and_rejects_injection() {
        let mut cfg = LaunchConfig {
            language: "zh-TW".to_string(),
            res: "1280x720".to_string(),
            out: "1920x1080".to_string(),
            fps: "60".to_string(),
            gpu: "10de:1d16".to_string(),
            offload: true,
            cnfg_gpu: "8086:9a49".to_string(),
            micro_refiner: true,
            flow_scale: 0.50,
            sharpness: 0.35,
            bypass: false,
            pace_all: true,
            no_pacer: false,
            barrier_v1: false,
            debug: true,
        };
        let path = std::env::temp_dir().join(format!("cedryu_cfg_test_{}.env", std::process::id()));
        cfg.save_to(&path).expect("save config");
        let loaded = LaunchConfig::load_from(&path);
        assert_eq!(loaded, cfg);
        let _ = fs::remove_file(&path);

        cfg.gpu = "auto;rm -rf /".to_string();
        assert!(cfg.sanitize().is_err());
    }
}
