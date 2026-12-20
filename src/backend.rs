// SPDX-License-Identifier: Apache-2.0
use ash::vk;
use std::ffi::CStr;

pub const VENDOR_AMD: u32 = 0x1002;
pub const VENDOR_NVIDIA: u32 = 0x10DE;
pub const VENDOR_INTEL: u32 = 0x8086;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveProfile {
    Amd = 1,
    Nvidia = 2,
    Universal = 3,
}

impl ActiveProfile {
    pub fn name(self) -> &'static str {
        match self {
            ActiveProfile::Amd => "AMD (Wave32 / Async Compute)",
            ActiveProfile::Nvidia => "NVIDIA (Warp32 / Subgroup)",
            ActiveProfile::Universal => "Universal (Pure Vulkan 1.3)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BackendCaps {
    pub profile: ActiveProfile,
    pub device_name: String,
    pub vendor_id: u32,
    pub vram_mb: u64,
    pub subgroup_arith: bool,
    pub quality_tier: u32,           // 1 = 3x3 LK 張量, 0 = 阻尼法向流
    pub upscale_mode: u32,           // 1 = 智慧雙階 (省頻寬), 2 = 全時 5-Tap
    pub use_ofa_input: bool,
    pub history_format: vk::Format,
    pub flow_scale: f32,
}

pub fn select_backend(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    requested_profile: u32,
    requested_flow_scale: f32,
    _has_ofa_queue: bool,
) -> BackendCaps {
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
    unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
    let props = props2.properties;

    let device_name = unsafe {
        CStr::from_ptr(props.device_name.as_ptr())
            .to_string_lossy()
            .into_owned()
    };

    let subgroup_arith = subgroup_props.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC)
        && subgroup_props.subgroup_size >= 8;

    // 偵測獨佔顯存容量，自動決定預設光流縮放與升頻策略
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
    let vram_bytes: u64 = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    let vram_mb = vram_bytes / (1024 * 1024);

    let mut profile = match requested_profile {
        1 => ActiveProfile::Amd,
        2 => ActiveProfile::Nvidia,
        3 => ActiveProfile::Universal,
        _ => match props.vendor_id {
            VENDOR_AMD => ActiveProfile::Amd,
            VENDOR_NVIDIA => ActiveProfile::Nvidia,
            _ => ActiveProfile::Universal,
        },
    };
    if !subgroup_arith {
        profile = ActiveProfile::Universal;
    }

    let history_format = probe_history_format(instance, pdev);

    // 若呼叫端傳入 0.0 則依顯存自動分級：<= 4.5GB 採 0.35 (極速省顯存)，> 4.5GB 採 0.50
    let auto_scale = if vram_mb > 0 && vram_mb <= 4608 { 0.40 } else { 0.50 };
    let flow_scale = if requested_flow_scale.is_finite()
        && requested_flow_scale >= 0.25
        && requested_flow_scale <= 1.0
    {
        requested_flow_scale
    } else {
        auto_scale
    };

    // 9GB 以上高階卡啟用全時 5-Tap 升頻，其餘啟用智慧雙階升頻 (大幅省頻寬)
    let upscale_mode = if vram_mb >= 9216 { 2 } else { 1 };
    // 單輪 LK (QUALITY_TIER=0) 於雙卡 720p/1080p 實測皆更快且 PSNR 更高
    let quality_tier = 0;

    BackendCaps {
        profile,
        device_name,
        vendor_id: props.vendor_id,
        vram_mb,
        subgroup_arith,
        quality_tier,
        upscale_mode,
        use_ofa_input: false,
        history_format,
        flow_scale,
    }
}

fn probe_history_format(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> vk::Format {
    let required = vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
        | vk::FormatFeatureFlags::BLIT_DST
        | vk::FormatFeatureFlags::TRANSFER_DST;

    let candidates = [
        vk::Format::B10G11R11_UFLOAT_PACK32,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::R8G8B8A8_UNORM,
    ];
    for fmt in candidates {
        let fp = unsafe { instance.get_physical_device_format_properties(pdev, fmt) };
        if fp.optimal_tiling_features.contains(required) {
            return fmt;
        }
    }
    vk::Format::R8G8B8A8_UNORM
}

pub struct ShaderBinaries {
    pub stage1: &'static [u8],
    pub stage2: &'static [u8],
    pub stage3: &'static [u8],
}

pub fn load_embedded_spirv(profile: ActiveProfile, subgroup_arith: bool) -> ShaderBinaries {
    match profile {
        ActiveProfile::Amd => ShaderBinaries {
            stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_amd.spv")),
            stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_amd.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_amd.spv")),
        },
        ActiveProfile::Nvidia => ShaderBinaries {
            stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_nvidia.spv")),
            stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_nvidia.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_nvidia.spv")),
        },
        ActiveProfile::Universal => {
            if subgroup_arith {
                ShaderBinaries {
                    stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_universal_sg.spv")),
                    stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_universal_sg.spv")),
                    stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_universal_sg.spv")),
                }
            } else {
                ShaderBinaries {
                    stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_universal.spv")),
                    stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_universal.spv")),
                    stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_universal.spv")),
                }
            }
        }
    }
}
