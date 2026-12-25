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
    Intel = 4,
}

impl ActiveProfile {
    pub fn name(self) -> &'static str {
        match self {
            ActiveProfile::Amd => "AMD (RDNA Wave32 / GCN Wave64 Shuffle)",
            ActiveProfile::Nvidia => "NVIDIA (Warp32 / Shuffle Zero-Barrier)",
            ActiveProfile::Intel => "Intel (Xe/Arc Low-GRF Subgroup)",
            ActiveProfile::Universal => "Universal (Vulkan 1.3)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BackendCaps {
    pub profile: ActiveProfile,
    pub device_name: String,
    pub vendor_id: u32,
    pub vram_mb: u64,
    pub subgroup_size: u32,
    pub subgroup_arith: bool,
    pub subgroup_shuffle: bool,
    pub subgroup_quad: bool,
    pub timestamp_period: f32,
    pub quality_tier: u32,           // 0 = 阻尼單輪 LK (實測更快且 PSNR 更高), 1 = 雙輪 LK
    pub upscale_mode: u32,           // 1 = 智慧 5-Tap, 2 = 高階 5-Tap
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

    let mut sg_size = subgroup_props.subgroup_size;
    let sg_compute = subgroup_props
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE);
    let mut subgroup_arith = sg_compute
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC)
        && sg_size >= 8;
    let mut subgroup_shuffle = subgroup_arith
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::SHUFFLE)
        && sg_size.is_power_of_two()
        && sg_size <= 64
        && (256 % sg_size == 0);
    let mut subgroup_quad = subgroup_shuffle
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::QUAD);

    // Vulkan 1.0 Instance 可能略過填充 VkPhysicalDeviceSubgroupProperties (sg_size == 0)
    // 若實體卡驅動支援 Vulkan 1.1+ 且為 NVIDIA，安全推斷 Warp32 + Shuffle 能力
    if sg_size == 0 && props.api_version >= vk::API_VERSION_1_1 && props.vendor_id == VENDOR_NVIDIA {
        sg_size = 32;
        subgroup_arith = true;
        subgroup_shuffle = true;
        subgroup_quad = true;
    }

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
        4 => ActiveProfile::Intel,
        _ => match props.vendor_id {
            VENDOR_AMD => ActiveProfile::Amd,
            VENDOR_NVIDIA => ActiveProfile::Nvidia,
            VENDOR_INTEL => ActiveProfile::Intel,
            _ => ActiveProfile::Universal,
        },
    };
    let need_shuffle = matches!(profile, ActiveProfile::Nvidia | ActiveProfile::Amd);
    if (need_shuffle && !subgroup_shuffle) || (profile == ActiveProfile::Intel && !subgroup_arith) {
        profile = ActiveProfile::Universal;
    }

    let history_format = probe_history_format(instance, pdev);

    // 3A 60 FPS 黃金倍率：內顯 (iGPU) 或 <= 4.5GB 入門獨顯採 0.50，中高階獨顯採 0.50 (實測 realsim 37.27 dB)
    let is_igpu = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
    let auto_scale = if is_igpu || (vram_mb > 0 && vram_mb <= 4608) { 0.50 } else { 0.50 };
    let flow_scale = if requested_flow_scale.is_finite()
        && requested_flow_scale >= 0.25
        && requested_flow_scale <= 1.0
    {
        requested_flow_scale
    } else {
        auto_scale
    };

    let upscale_mode = if vram_mb >= 9216 { 2 } else { 1 };
    let quality_tier = 0;

    BackendCaps {
        profile,
        device_name,
        vendor_id: props.vendor_id,
        vram_mb,
        subgroup_size: sg_size,
        subgroup_arith,
        subgroup_shuffle,
        subgroup_quad,
        timestamp_period: props.limits.timestamp_period,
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
    pub stage2b: &'static [u8],
    pub stage2c: &'static [u8],
    pub stage3: &'static [u8],
}

pub fn load_embedded_spirv(caps: &BackendCaps) -> ShaderBinaries {
    match caps.profile {
        ActiveProfile::Amd => {
            if caps.subgroup_size <= 32 && caps.subgroup_quad {
                ShaderBinaries {
                    stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_amd_w32.spv")),
                    stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_amd_w32.spv")),
            stage2b: include_bytes!(concat!(env!("OUT_DIR"), "/stage2b_splat.spv")),
            stage2c: include_bytes!(concat!(env!("OUT_DIR"), "/stage2c_midflow.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_amd_w32.spv")),
                }
            } else {
                ShaderBinaries {
                    stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_amd_w64.spv")),
                    stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_amd_w64.spv")),
            stage2b: include_bytes!(concat!(env!("OUT_DIR"), "/stage2b_splat.spv")),
            stage2c: include_bytes!(concat!(env!("OUT_DIR"), "/stage2c_midflow.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_amd_w64.spv")),
                }
            }
        }
        ActiveProfile::Nvidia => ShaderBinaries {
            stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_nvidia.spv")),
            stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_nvidia.spv")),
            stage2b: include_bytes!(concat!(env!("OUT_DIR"), "/stage2b_splat.spv")),
            stage2c: include_bytes!(concat!(env!("OUT_DIR"), "/stage2c_midflow.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_nvidia.spv")),
        },
        ActiveProfile::Intel => ShaderBinaries {
            stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_intel.spv")),
            stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_intel.spv")),
            stage2b: include_bytes!(concat!(env!("OUT_DIR"), "/stage2b_splat.spv")),
            stage2c: include_bytes!(concat!(env!("OUT_DIR"), "/stage2c_midflow.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_intel.spv")),
        },
        ActiveProfile::Universal => {
            if caps.subgroup_arith {
                ShaderBinaries {
                    stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_universal_sg.spv")),
                    stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_universal_sg.spv")),
            stage2b: include_bytes!(concat!(env!("OUT_DIR"), "/stage2b_splat.spv")),
            stage2c: include_bytes!(concat!(env!("OUT_DIR"), "/stage2c_midflow.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_universal_sg.spv")),
                }
            } else {
                ShaderBinaries {
                    stage1: include_bytes!(concat!(env!("OUT_DIR"), "/stage1_spd_pyramid_universal.spv")),
                    stage2: include_bytes!(concat!(env!("OUT_DIR"), "/stage2_flow_refine_universal.spv")),
            stage2b: include_bytes!(concat!(env!("OUT_DIR"), "/stage2b_splat.spv")),
            stage2c: include_bytes!(concat!(env!("OUT_DIR"), "/stage2c_midflow.spv")),
            stage3: include_bytes!(concat!(env!("OUT_DIR"), "/stage3_synth_easu_osd_universal.spv")),
                }
            }
        }
    }
}
