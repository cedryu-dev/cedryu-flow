// SPDX-License-Identifier: Apache-2.0
use std::fs;
use std::path::Path;

/// Public process name prefixes/exact tokens for known kernel/user anti-cheat services.
/// Matching only inspects public process names (/proc/<pid>/comm) and never opens process memory.
pub const ANTICHEAT_SIGNATURES: &[&str] = &[
    "easyanticheat",
    "easyanticheat_eos",
    "easyanticheat_e", // Linux /proc/<pid>/comm 15-byte truncation of EasyAntiCheat_EOS
    "beservice",
    "vgc",
    "vgk",
    "randgrid",
    "pnkbstra",
    "equ8_helper",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecurityTier {
    Tier0PureExternal,
    Tier1NativeLayer,
}

impl SecurityTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tier0PureExternal => "tier0_external",
            Self::Tier1NativeLayer => "tier1_native",
        }
    }

    pub fn from_env_or_default() -> Self {
        match std::env::var("CEDRYU_SECURITY_TIER").ok().as_deref() {
            Some("tier1" | "tier1_native" | "1") => Self::Tier1NativeLayer,
            _ => Self::Tier0PureExternal,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessGuardReport {
    pub effective_tier: SecurityTier,
    pub security_tier_fallback: bool,
    pub detected_services: Vec<String>,
}

fn normalize_proc_name(raw: &str) -> String {
    let base = raw.trim().rsplit(['/', '\\']).next().unwrap_or("").trim();
    let lower = base.to_ascii_lowercase();
    lower.strip_suffix(".exe").unwrap_or(&lower).to_string()
}

pub fn matches_anticheat_name(raw_name: &str) -> bool {
    let norm = normalize_proc_name(raw_name);
    if norm.is_empty() {
        return false;
    }
    ANTICHEAT_SIGNATURES
        .iter()
        .any(|&sig| norm == sig || (sig.len() >= 6 && norm.starts_with(sig)))
}

pub fn evaluate_security_tier(
    requested: SecurityTier,
    process_names: &[String],
    launcher_forced_fallback: bool,
) -> ProcessGuardReport {
    let mut detected = Vec::new();
    for name in process_names {
        if matches_anticheat_name(name) {
            let trimmed = name.trim().to_string();
            if !detected.contains(&trimmed) {
                detected.push(trimmed);
            }
        }
    }

    let forced_tier0 = !detected.is_empty() || launcher_forced_fallback;
    let effective_tier = if forced_tier0 {
        SecurityTier::Tier0PureExternal
    } else {
        requested
    };

    ProcessGuardReport {
        effective_tier,
        security_tier_fallback: forced_tier0,
        detected_services: detected,
    }
}

pub fn read_public_process_names_from(proc_root: &Path) -> Vec<String> {
    let mut names = Vec::new();
    let Ok(entries) = fs::read_dir(proc_root) else {
        return names;
    };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(pid_str) = file_name.to_str() else {
            continue;
        };
        if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(comm) = fs::read_to_string(entry.path().join("comm")) {
            let trimmed = comm.trim();
            if !trimmed.is_empty() {
                names.push(trimmed.to_string());
            }
        }
    }
    names
}

pub fn scan_system_process_guard() -> ProcessGuardReport {
    let requested = SecurityTier::from_env_or_default();
    let launcher_fallback =
        std::env::var("CEDRYU_SECURITY_TIER_FALLBACK").as_deref() == Ok("1");
    let names = read_public_process_names_from(Path::new("/proc"));
    evaluate_security_tier(requested, &names, launcher_fallback)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_known_anticheat_services_and_truncations() {
        assert!(matches_anticheat_name("EasyAntiCheat.exe"));
        assert!(matches_anticheat_name("EasyAntiCheat_EOS"));
        assert!(matches_anticheat_name("EasyAntiCheat_E"));
        assert!(matches_anticheat_name("BEService"));
        assert!(matches_anticheat_name("vgc.exe"));
        assert!(matches_anticheat_name("vgk"));
        assert!(matches_anticheat_name("Randgrid"));
        assert!(matches_anticheat_name("PnkBstrA"));
        assert!(matches_anticheat_name("equ8_helper"));
        assert!(!matches_anticheat_name("gamescope"));
        assert!(!matches_anticheat_name("supertuxkart"));
    }

    #[test]
    fn forces_tier0_fallback_when_anticheat_detected() {
        let procs = vec![
            "gamescope".to_string(),
            "EasyAntiCheat_EOS".to_string(),
            "BEService.exe".to_string(),
        ];
        let report = evaluate_security_tier(SecurityTier::Tier1NativeLayer, &procs, false);
        assert_eq!(report.effective_tier, SecurityTier::Tier0PureExternal);
        assert!(report.security_tier_fallback);
        assert_eq!(report.detected_services.len(), 2);
    }

    #[test]
    fn preserves_requested_tier_when_clean() {
        let procs = vec!["gamescope".to_string(), "rpcs3".to_string()];
        let report = evaluate_security_tier(SecurityTier::Tier1NativeLayer, &procs, false);
        assert_eq!(report.effective_tier, SecurityTier::Tier1NativeLayer);
        assert!(!report.security_tier_fallback);
        assert!(report.detected_services.is_empty());

        let forced = evaluate_security_tier(SecurityTier::Tier1NativeLayer, &procs, true);
        assert_eq!(forced.effective_tier, SecurityTier::Tier0PureExternal);
        assert!(forced.security_tier_fallback);
    }
}
