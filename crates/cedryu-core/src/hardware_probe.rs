// SPDX-License-Identifier: Apache-2.0
use ash::vk;

pub const VENDOR_NVIDIA: u32 = 0x10DE;
pub const VENDOR_AMD: u32    = 0x1002;
pub const VENDOR_INTEL: u32  = 0x8086;

pub const DEVICE_STEAM_DECK_LCD: u32  = 0x163F;
pub const DEVICE_STEAM_DECK_OLED: u32 = 0x1435;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EngineProfile {
    LiteFusedTinyVram = 0,
    IntelXeLowGrf     = 1,
    SteamDeckHandheld = 2,
    LiteFused         = 3,
    SteamMachine4K60  = 4,
    DeepQuality       = 5,
}

impl EngineProfile {
    pub fn name(self) -> &'static str {
        match self {
            EngineProfile::LiteFusedTinyVram => "LiteFusedTinyVram",
            EngineProfile::IntelXeLowGrf => "IntelXeLowGrf",
            EngineProfile::SteamDeckHandheld => "SteamDeckHandheld",
            EngineProfile::LiteFused => "LiteFused",
            EngineProfile::SteamMachine4K60 => "SteamMachine4K60",
            EngineProfile::DeepQuality => "DeepQuality",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HardwareProbeInput {
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub dedicated_vram_bytes: u64,
    pub subgroup_size: u32,
    pub has_subgroup_shuffle: bool,
    pub has_fast_fp16: bool,
    pub has_cooperative_matrix: bool,
    pub has_dedicated_async_compute: bool,
    pub dst_width: u32,
    pub dst_height: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct EngineCapabilities {
    pub profile: EngineProfile,
    pub compute_ring_slots: usize,
    pub flow_scale: f32,
    pub private_vram_cap_mb: u32,
    pub use_async_compute_queue: bool,
    pub use_subgroup_shuffle: bool,
}

pub fn select_engine_profile(inp: &HardwareProbeInput) -> EngineCapabilities {
    let vram_mb = inp.dedicated_vram_bytes / (1024 * 1024);
    let is_4k_out = inp.dst_width >= 3200 || inp.dst_height >= 1800;

    if inp.vendor_id == VENDOR_AMD
        && (inp.device_id == DEVICE_STEAM_DECK_LCD || inp.device_id == DEVICE_STEAM_DECK_OLED)
    {
        return EngineCapabilities {
            profile: EngineProfile::SteamDeckHandheld,
            compute_ring_slots: 3,
            flow_scale: 0.50,
            private_vram_cap_mb: 28,
            use_async_compute_queue: inp.has_dedicated_async_compute,
            use_subgroup_shuffle: inp.has_subgroup_shuffle,
        };
    }

    if inp.vendor_id == VENDOR_INTEL
        && (inp.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU || vram_mb <= 6144)
    {
        return EngineCapabilities {
            profile: EngineProfile::IntelXeLowGrf,
            compute_ring_slots: 2,
            flow_scale: 0.50,
            private_vram_cap_mb: 20,
            use_async_compute_queue: false,
            use_subgroup_shuffle: false,
        };
    }

    if vram_mb <= 4608 {
        let is_pascal_or_older = inp.vendor_id == VENDOR_NVIDIA && !inp.has_fast_fp16;
        return EngineCapabilities {
            profile: EngineProfile::LiteFusedTinyVram,
            compute_ring_slots: 2,
            flow_scale: 0.50,
            private_vram_cap_mb: 28,
            use_async_compute_queue: inp.has_dedicated_async_compute && !is_pascal_or_older,
            use_subgroup_shuffle: inp.has_subgroup_shuffle && inp.subgroup_size == 32,
        };
    }

    if vram_mb >= 10240 && inp.has_fast_fp16 {
        return EngineCapabilities {
            profile: EngineProfile::DeepQuality,
            compute_ring_slots: 4,
            flow_scale: 1.0,
            private_vram_cap_mb: 340,
            use_async_compute_queue: inp.has_dedicated_async_compute,
            use_subgroup_shuffle: inp.has_subgroup_shuffle,
        };
    }

    if vram_mb >= 5632 && inp.has_fast_fp16 && is_4k_out {
        return EngineCapabilities {
            profile: EngineProfile::SteamMachine4K60,
            compute_ring_slots: 3,
            flow_scale: 0.50,
            private_vram_cap_mb: 85,
            use_async_compute_queue: inp.has_dedicated_async_compute,
            use_subgroup_shuffle: inp.has_subgroup_shuffle,
        };
    }

    EngineCapabilities {
        profile: EngineProfile::LiteFused,
        compute_ring_slots: 3,
        flow_scale: 0.50,
        private_vram_cap_mb: 40,
        use_async_compute_queue: inp.has_dedicated_async_compute && inp.has_fast_fp16,
        use_subgroup_shuffle: inp.has_subgroup_shuffle,
    }
}
