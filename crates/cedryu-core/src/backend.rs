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
    pub engine_caps: crate::hardware_probe::EngineCapabilities,
    pub has_memory_budget_ext: bool,
    pub vram_budget_mb: u64,
    pub vram_available_mb: u64,
    pub neural_mode: crate::neural::NeuralBackendMode,
}

pub fn select_backend(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    requested_profile: u32,
    requested_flow_scale: f32,
    has_ofa_queue: bool,
) -> BackendCaps {
    select_backend_with_extent(instance, pdev, requested_profile, requested_flow_scale, has_ofa_queue, 0, 0)
}

pub fn select_backend_with_extent(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    requested_profile: u32,
    requested_flow_scale: f32,
    _has_ofa_queue: bool,
    max_width: u32,
    max_height: u32,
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

    let dev_exts = unsafe { instance.enumerate_device_extension_properties(pdev) }.unwrap_or_default();
    let has_dev_ext = |target: &CStr| -> bool {
        dev_exts.iter().any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == target)
    };
    let has_memory_budget_ext = has_dev_ext(c"VK_EXT_memory_budget");
    let has_coop_matrix = has_dev_ext(c"VK_KHR_cooperative_matrix");

    let has_fast_fp16 = if props.api_version >= vk::API_VERSION_1_1 {
        let mut f16_feats = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16_feats);
        unsafe { instance.get_physical_device_features2(pdev, &mut feats2) };
        f16_feats.shader_float16 != 0
    } else {
        false
    };

    let q_props = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
    let has_dedicated_async_compute = q_props.iter().any(|q| {
        q.queue_count > 0
            && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
    });

    let (mem_props, vram_budget_bytes, vram_avail_bytes) =
        if has_memory_budget_ext && props.api_version >= vk::API_VERSION_1_1 {
            let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut mem_props2 =
                vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
            unsafe { instance.get_physical_device_memory_properties2(pdev, &mut mem_props2) };
            let mp = mem_props2.memory_properties;
            let mut max_budget = 0u64;
            let mut max_avail = 0u64;
            for i in 0..mp.memory_heap_count as usize {
                if mp.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    let b = budget_props.heap_budget[i];
                    let u = budget_props.heap_usage[i];
                    max_budget = max_budget.max(b);
                    max_avail = max_avail.max(b.saturating_sub(u));
                }
            }
            (mp, max_budget, max_avail)
        } else {
            (unsafe { instance.get_physical_device_memory_properties(pdev) }, 0, 0)
        };

    let vram_bytes: u64 = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    let vram_mb = vram_bytes / (1024 * 1024);
    let vram_budget_mb = if vram_budget_bytes > 0 { vram_budget_bytes / (1024 * 1024) } else { vram_mb };
    let vram_available_mb = if vram_budget_bytes > 0 { vram_avail_bytes / (1024 * 1024) } else { vram_mb };

    let engine_caps = crate::hardware_probe::select_engine_profile(
        &crate::hardware_probe::HardwareProbeInput {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            device_type: props.device_type,
            dedicated_vram_bytes: vram_bytes,
            subgroup_size: sg_size,
            has_subgroup_shuffle: subgroup_shuffle,
            has_fast_fp16,
            has_cooperative_matrix: has_coop_matrix,
            has_dedicated_async_compute,
            dst_width: max_width,
            dst_height: max_height,
        },
    );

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
    let auto_scale = 0.50;
    let flow_scale = if requested_flow_scale.is_finite()
        && (0.25..=1.0).contains(&requested_flow_scale)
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
        neural_mode: crate::neural::select_neural_mode_with_offload(
            engine_caps.profile,
            has_coop_matrix,
            has_fast_fp16,
            std::env::var("CEDRYU_CROSS_GPU_OFFLOAD").as_deref() == Ok("1"),
            vram_available_mb,
        ),
        engine_caps: crate::hardware_probe::EngineCapabilities {
            private_vram_cap_mb: if std::env::var("CEDRYU_CROSS_GPU_OFFLOAD").as_deref() == Ok("1")
                && has_fast_fp16
                && vram_available_mb >= 512
                && engine_caps.private_vram_cap_mb < 48
            {
                48
            } else {
                engine_caps.private_vram_cap_mb
            },
            ..engine_caps
        },
        has_memory_budget_ext,
        vram_budget_mb,
        vram_available_mb,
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

pub struct RefinerShaderBinaries {
    pub pass7a_classify: &'static [u8],
    pub pass7b_refiner: &'static [u8],
}

pub fn load_refiner_spirv() -> RefinerShaderBinaries {
    RefinerShaderBinaries {
        pass7a_classify: include_bytes!(concat!(env!("OUT_DIR"), "/pass7a_tile_classify.spv")),
        pass7b_refiner: include_bytes!(concat!(env!("OUT_DIR"), "/pass7_micro_refiner.spv")),
    }
}
