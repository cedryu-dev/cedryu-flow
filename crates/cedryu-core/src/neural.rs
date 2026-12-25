// SPDX-License-Identifier: Apache-2.0
use crate::hardware_probe::EngineProfile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuralBackendMode {
    DisabledZeroCost,
    SubgroupFp16Fallback,
    CooperativeMatrixKhr,
}

pub fn select_neural_mode(profile: EngineProfile, has_coop_matrix: bool, has_fast_fp16: bool) -> NeuralBackendMode {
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
