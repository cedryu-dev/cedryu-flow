// SPDX-License-Identifier: Apache-2.0
use crate::hardware_probe::EngineProfile;
use std::path::Path;

pub const MICRO_REFINER_IN_CH: usize = 10;
pub const MICRO_REFINER_OUT_CH: usize = 4;
pub const MICRO_REFINER_HIDDEN_CH: usize = 48;
pub const MICRO_REFINER_PARAM_COUNT: usize = 14_596;
pub const MICRO_REFINER_FP16_BYTES: usize = MICRO_REFINER_PARAM_COUNT * 2; // 29,192 bytes (28.51 KiB)
pub const MICRO_REFINER_MAX_BYTES: usize = 100_000;
pub const MICRO_REFINER_SSBO_WORDS: usize = MICRO_REFINER_FP16_BYTES / 4;  // 7,298 u32 words
pub const DEFAULT_REFINER_WEIGHTS_REL_PATH: &str = "assets/weights/micro_refiner_fp16.bin";
const EMBEDDED_REFINER_WEIGHTS: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assets/weights/micro_refiner_fp16.bin"
));
pub const INDIRECT_DISPATCH_HEADER_BYTES: u64 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuralBackendMode {
    DisabledZeroCost,
    SubgroupFp16Fallback,
    CooperativeMatrixKhr,
}

pub fn select_neural_mode(
    profile: EngineProfile,
    has_coop_matrix: bool,
    has_fast_fp16: bool,
) -> NeuralBackendMode {
    if profile != EngineProfile::DeepQuality {
        return NeuralBackendMode::DisabledZeroCost;
    }
    if has_coop_matrix {
        NeuralBackendMode::CooperativeMatrixKhr
    } else if has_fast_fp16 {
        NeuralBackendMode::SubgroupFp16Fallback
    } else {
        NeuralBackendMode::DisabledZeroCost
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightLoadError {
    Io(String),
    ExceedsBudget { got: usize, max: usize },
    UnexpectedSize { got: usize, expected: usize },
}

#[derive(Debug, Clone)]
pub struct MicroRefinerWeights {
    /// Raw FP16 weights packed as little-endian u32 pairs (two fp16 values per u32) for std430 SSBO upload.
    packed_words: Vec<u32>,
}

impl MicroRefinerWeights {
    pub fn from_fp16_bytes(bytes: &[u8]) -> Result<Self, WeightLoadError> {
        if bytes.len() > MICRO_REFINER_MAX_BYTES {
            return Err(WeightLoadError::ExceedsBudget {
                got: bytes.len(),
                max: MICRO_REFINER_MAX_BYTES,
            });
        }
        if bytes.len() != MICRO_REFINER_FP16_BYTES {
            return Err(WeightLoadError::UnexpectedSize {
                got: bytes.len(),
                expected: MICRO_REFINER_FP16_BYTES,
            });
        }
        let mut packed_words = Vec::with_capacity(MICRO_REFINER_SSBO_WORDS);
        for chunk in bytes.as_chunks::<4>().0 {
            packed_words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(Self { packed_words })
    }

    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, WeightLoadError> {
        let bytes = std::fs::read(path.as_ref())
            .map_err(|e| WeightLoadError::Io(format!("{}: {e}", path.as_ref().display())))?;
        Self::from_fp16_bytes(&bytes)
    }

    pub fn load_from_env() -> Option<Result<Self, WeightLoadError>> {
        let path = std::env::var("CEDRYU_REFINER_WEIGHTS").ok()?;
        let trimmed = path.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(Self::load_from_file(trimmed))
    }

    pub fn zero_initialized() -> Self {
        Self {
            packed_words: vec![0u32; MICRO_REFINER_SSBO_WORDS],
        }
    }

    pub fn as_ssbo_words(&self) -> &[u32] {
        &self.packed_words
    }

    pub fn byte_len(&self) -> usize {
        self.packed_words.len() * 4
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeuralRuntimePlan {
    pub mode: NeuralBackendMode,
    pub weights_ready: bool,
    pub active: bool,
}

impl NeuralRuntimePlan {
    pub fn resolve(mode: NeuralBackendMode, requested_by_user: bool, weights_ready: bool) -> Self {
        let active = requested_by_user
            && weights_ready
            && mode != NeuralBackendMode::DisabledZeroCost;
        Self {
            mode,
            weights_ready,
            active,
        }
    }
}

pub fn calc_active_tile_indirect_buffer_bytes(dst_width: u32, dst_height: u32) -> u64 {
    if dst_width == 0 || dst_height == 0 {
        return INDIRECT_DISPATCH_HEADER_BYTES;
    }
    let tiles_x = u64::from(dst_width.div_ceil(16));
    let tiles_y = u64::from(dst_height.div_ceil(16));
    INDIRECT_DISPATCH_HEADER_BYTES + tiles_x * tiles_y * 4
}

pub fn parse_refiner_user_enabled(env_val: Option<&str>) -> bool {
    let Some(v) = env_val.map(str::trim) else {
        return true;
    };
    !(v.eq_ignore_ascii_case("0")
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("no"))
}

pub fn select_neural_mode_with_offload(
    profile: EngineProfile,
    has_coop_matrix: bool,
    has_fast_fp16: bool,
    cross_gpu_offload: bool,
    vram_available_mb: u64,
) -> NeuralBackendMode {
    let base = select_neural_mode(profile, has_coop_matrix, has_fast_fp16);
    if base != NeuralBackendMode::DisabledZeroCost {
        return base;
    }
    if cross_gpu_offload && has_fast_fp16 && vram_available_mb >= 512 {
        if has_coop_matrix {
            NeuralBackendMode::CooperativeMatrixKhr
        } else {
            NeuralBackendMode::SubgroupFp16Fallback
        }
    } else {
        NeuralBackendMode::DisabledZeroCost
    }
}

pub fn resolve_default_weights(
    mode: NeuralBackendMode,
    requested_by_user: bool,
) -> (NeuralRuntimePlan, Option<MicroRefinerWeights>) {
    if mode == NeuralBackendMode::DisabledZeroCost || !requested_by_user {
        return (
            NeuralRuntimePlan::resolve(mode, requested_by_user, false),
            None,
        );
    }

    let weights = match MicroRefinerWeights::load_from_env() {
        Some(Ok(w)) => Some(w),
        Some(Err(err)) => {
            eprintln!("[cedryuflow] Failed to load CEDRYU_REFINER_WEIGHTS: {err:?}");
            None
        }
        None => {
            let mut candidates = vec![
                std::path::PathBuf::from(DEFAULT_REFINER_WEIGHTS_REL_PATH),
                std::path::PathBuf::from("/usr/share/cedryu-flow/weights/micro_refiner_fp16.bin"),
                std::path::PathBuf::from("/usr/local/share/cedryu-flow/weights/micro_refiner_fp16.bin"),
            ];
            if let Some(home) = std::env::var_os("HOME") {
                candidates.push(
                    std::path::PathBuf::from(home)
                        .join(".local/share/cedryu-flow/weights/micro_refiner_fp16.bin"),
                );
            }
            candidates.push(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../")
                    .join(DEFAULT_REFINER_WEIGHTS_REL_PATH),
            );

            candidates
                .into_iter()
                .find(|p| p.exists())
                .and_then(|p| MicroRefinerWeights::load_from_file(&p).ok())
                .or_else(|| MicroRefinerWeights::from_fp16_bytes(EMBEDDED_REFINER_WEIGHTS).ok())
        }
    };

    let plan = NeuralRuntimePlan::resolve(mode, requested_by_user, weights.is_some());
    (plan, if plan.active { weights } else { None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gating_keeps_low_vram_profiles_zero_cost() {
        assert_eq!(
            select_neural_mode(EngineProfile::LiteFusedTinyVram, true, true),
            NeuralBackendMode::DisabledZeroCost
        );
        assert_eq!(
            select_neural_mode(EngineProfile::SteamDeckHandheld, true, true),
            NeuralBackendMode::DisabledZeroCost
        );
        assert_eq!(
            select_neural_mode(EngineProfile::DeepQuality, true, true),
            NeuralBackendMode::CooperativeMatrixKhr
        );
        assert_eq!(
            select_neural_mode(EngineProfile::DeepQuality, false, true),
            NeuralBackendMode::SubgroupFp16Fallback
        );
        assert_eq!(
            select_neural_mode_with_offload(EngineProfile::IntelXeLowGrf, false, true, false, 3795),
            NeuralBackendMode::DisabledZeroCost
        );
        assert_eq!(
            select_neural_mode_with_offload(EngineProfile::IntelXeLowGrf, false, true, true, 3795),
            NeuralBackendMode::SubgroupFp16Fallback
        );
        assert_eq!(
            select_neural_mode_with_offload(EngineProfile::IntelXeLowGrf, false, true, true, 256),
            NeuralBackendMode::DisabledZeroCost
        );
        assert!(MicroRefinerWeights::from_fp16_bytes(EMBEDDED_REFINER_WEIGHTS).is_ok());
    }

    #[test]
    fn weight_loader_validates_exact_28kib_fp16_layout() {
        let exact = vec![0x00u8; MICRO_REFINER_FP16_BYTES];
        let loaded = MicroRefinerWeights::from_fp16_bytes(&exact).expect("valid 29,192-byte blob");
        assert_eq!(loaded.byte_len(), 29_192);
        assert_eq!(loaded.as_ssbo_words().len(), 7_298);

        let too_big = vec![0u8; MICRO_REFINER_MAX_BYTES + 4];
        assert!(matches!(
            MicroRefinerWeights::from_fp16_bytes(&too_big),
            Err(WeightLoadError::ExceedsBudget { .. })
        ));

        let wrong_size = vec![0u8; 1024];
        assert!(matches!(
            MicroRefinerWeights::from_fp16_bytes(&wrong_size),
            Err(WeightLoadError::UnexpectedSize { .. })
        ));
    }

    #[test]
    fn runtime_plan_requires_mode_flag_and_weights() {
        assert!(
            NeuralRuntimePlan::resolve(NeuralBackendMode::SubgroupFp16Fallback, true, true).active
        );
        assert!(
            !NeuralRuntimePlan::resolve(NeuralBackendMode::SubgroupFp16Fallback, true, false).active
        );
        assert!(
            !NeuralRuntimePlan::resolve(NeuralBackendMode::DisabledZeroCost, true, true).active
        );
    }

    #[test]
    fn bundled_trained_weights_load_and_contain_non_zero_fp16_params() {
        let bundled = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/weights/micro_refiner_fp16.bin");
        if bundled.exists() {
            let loaded = MicroRefinerWeights::load_from_file(&bundled)
                .expect("trained micro_refiner_fp16.bin must match 29,192-byte SSBO spec");
            assert_eq!(loaded.as_ssbo_words().len(), MICRO_REFINER_SSBO_WORDS);
            assert!(
                loaded.as_ssbo_words().iter().any(|&w| w != 0),
                "trained weights must contain non-zero learned parameters"
            );
        }
    }

    #[test]
    fn active_tile_indirect_buffer_bytes_matches_tile_grid_spec() {
        assert_eq!(calc_active_tile_indirect_buffer_bytes(0, 1080), 16);
        assert_eq!(calc_active_tile_indirect_buffer_bytes(16, 16), 20);
        // 1920x1080 -> 120 * 68 tiles = 8,160 u32 slots + 16B header = 32,656 bytes
        assert_eq!(calc_active_tile_indirect_buffer_bytes(1920, 1080), 32_656);
        // Non-divisible extent: 1366x768 -> 86 * 48 tiles = 4,128 slots + 16B = 16,528 bytes
        assert_eq!(calc_active_tile_indirect_buffer_bytes(1366, 768), 16_528);
    }

    #[test]
    fn disabled_zero_cost_skips_weight_allocation_and_io() {
        let (plan_disabled, weights_disabled) =
            resolve_default_weights(NeuralBackendMode::DisabledZeroCost, true);
        assert!(!plan_disabled.active);
        assert!(!plan_disabled.weights_ready);
        assert!(weights_disabled.is_none());

        let (plan_user_off, weights_user_off) =
            resolve_default_weights(NeuralBackendMode::SubgroupFp16Fallback, false);
        assert!(!plan_user_off.active);
        assert!(weights_user_off.is_none());

        assert!(parse_refiner_user_enabled(None));
        assert!(parse_refiner_user_enabled(Some("1")));
        assert!(!parse_refiner_user_enabled(Some("0")));
        assert!(!parse_refiner_user_enabled(Some("false")));
        assert!(!parse_refiner_user_enabled(Some("OFF")));
    }
}
