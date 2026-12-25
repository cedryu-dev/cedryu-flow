// SPDX-License-Identifier: Apache-2.0
pub mod locale;
pub mod telemetry;

use locale::AppLocale;
use serde::{Deserialize, Serialize};
pub use telemetry::{
    runtime_socket_path, runtime_telemetry_path, ExtTelemetry, SharedTelemetryBuffer,
    TelemetrySnapshot, EXT_FLAG_BLIT, EXT_FLAG_HAS_EXT, TELEMETRY_FLAG_ACTIVE,
    TELEMETRY_FLAG_ANTILAG, TELEMETRY_FLAG_ECO, TELEMETRY_FLAG_OSD, TELEMETRY_FLAG_VRR,
};
#[cfg(unix)]
pub use telemetry::TelemetryMmap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ControlMessage {
    ToggleInterpolation,
    SetActive(bool),
    SetMultiplier(u8),
    SetProfileOverride(Option<u8>),
    SetSharpness(f32),
    SetPaperWhiteNits(f32),
    SetVrrEnabled(bool),
    SetAntiLagEnabled(bool),
    SetOsdEnabled(bool),
    SetLocale(AppLocale),
    BindWindow { pid: u32, window_id: u64 },
    Ping,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ControlResponse {
    Ok,
    Pong { version: String },
    Error { message: String },
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn telemetry_buffer_is_strictly_64_bytes_cacheline_aligned() {
        assert_eq!(size_of::<SharedTelemetryBuffer>(), 64);
        assert_eq!(align_of::<SharedTelemetryBuffer>(), 64);
    }

    #[test]
    fn seqlock_publish_and_read_roundtrip() {
        let buf = SharedTelemetryBuffer::new();
        let snap = TelemetrySnapshot {
            profile_id: 1,
            multiplier: 2,
            src_fps_x10: 600,
            out_fps_x10: 1200,
            pass12_us: 4268,
            pass3_vblank_us: 2431,
            vram_kb: 13790,
            locale_bcp47: AppLocale::ZhTw.as_bcp47_bytes(),
            ..TelemetrySnapshot::default()
        };

        buf.publish(&snap);
        let out = buf.read_consistent(8).expect("SeqLock read must succeed");
        assert_eq!(out, snap);
    }

    #[test]
    fn adaptive_locale_and_paths_use_cedryuflow_naming() {
        assert_eq!(AppLocale::detect_adaptive("ja", Some("tchinese")), AppLocale::Ja);
        assert_eq!(AppLocale::detect_adaptive("auto", Some("tchinese")), AppLocale::ZhTw);
        assert_eq!(AppLocale::from_tag("zh_HK.UTF-8"), AppLocale::ZhTw);
        assert!(runtime_telemetry_path().to_string_lossy().ends_with("cedryuflow_telemetry.shm"));
        assert!(runtime_socket_path().to_string_lossy().ends_with("cedryuflow.sock"));
    }
}
