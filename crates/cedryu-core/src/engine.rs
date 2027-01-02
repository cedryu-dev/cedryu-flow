// SPDX-License-Identifier: Apache-2.0
use crate::backend::{
    load_embedded_spirv, load_refiner_spirv, select_backend_with_extent, BackendCaps,
};
use crate::neural::{
    calc_active_tile_indirect_buffer_bytes, parse_refiner_user_enabled, resolve_default_weights,
    MicroRefinerWeights, NeuralRuntimePlan, MICRO_REFINER_FP16_BYTES,
};
use crate::{CedryuDispatchInfo, CedryuHostInfo};
use ash::vk;
use cedryu_governor::{ExecutionTier, LoadGovernor};
use std::time::Instant;

const RING_SIZE: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CedryuPushConstants {
    src_size_packed: u32,
    dst_size_packed: u32,
    flow_size_packed: u32,
    alpha: f32,
    hdr_soft_knee_white: f32,
    sharp_hud_f16: u32,
    cut_div_f16: u32,
    input_vel_f16: u32,
    conf_smooth_f16: u32,
    frame_meta: u32,
    frame_index: u32,
    osd_telemetry_a: u32,
    osd_telemetry_b: u32,
    reserved_nes: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Stage2Spec {
    use_ofa: u32,
    quality_tier: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Stage3Spec {
    upscale_mode: u32,
    enable_osd: u32,
    pass_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RefinerClassifyPushConstants {
    dst_size: [u32; 2],
    conf_threshold: f32,
    diff_threshold: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RefinerInferPushConstants {
    dst_size: [u32; 2],
    residual_scale: f32,
    flags: u32,
}

struct RefinerTarget {
    dst_w: u32,
    dst_h: u32,
    input_img: ImageResource,
    active_tile_indirect_buf: vk::Buffer,
    active_tile_indirect_mem: vk::DeviceMemory,
    indirect_buf_bytes: u64,
}

struct RefinerResources {
    desc_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_sets: [vk::DescriptorSet; RING_SIZE],
    pipe_layout: vk::PipelineLayout,
    pipe_pass7a: vk::Pipeline,
    pipe_pass7b: vk::Pipeline,
    weights_ssbo: vk::Buffer,
    weights_mem: vk::DeviceMemory,
    weights_staging_buf: vk::Buffer,
    weights_staging_mem: vk::DeviceMemory,
    weights_uploaded: bool,
    active_tile_cap: u16,
    target: Option<RefinerTarget>,
}

struct ImageResource {
    image: vk::Image,
    memory: vk::DeviceMemory,
    full_view: vk::ImageView,
    unorm_view: Option<vk::ImageView>,
    mip_views: Vec<vk::ImageView>,
    format: vk::Format,
    mip_levels: u32,
    alloc_bytes: u64,
}

struct FrameResources {
    src_w: u32,
    src_h: u32,
    flow_w: u32,
    flow_h: u32,
    feat: [ImageResource; 2],
    flow: [ImageResource; 2],
    mid_flow: ImageResource,
    bi_flow: ImageResource,
    hud: [ImageResource; 2],
    history_src: [ImageResource; 2],
    dummy_1x1: ImageResource,
    initialized: bool,
    total_vram_bytes: u64,
}

pub struct CedryuEngine {
    _entry: Option<ash::Entry>,
    use_sync2: bool,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    pub caps: BackendCaps,

    linear_sampler: vk::Sampler,
    nearest_sampler: vk::Sampler,

    stats_buf: vk::Buffer,
    stats_mem: vk::DeviceMemory,

    desc_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_sets: [vk::DescriptorSet; RING_SIZE],
    ring_idx: usize,

    pipe_layout: vk::PipelineLayout,
    pipe_stage1: vk::Pipeline,
    pipe_stage2: vk::Pipeline,
    pipe_stage2b: vk::Pipeline,
    pipe_stage2c: vk::Pipeline,
    pipe_stage3_pass_native: vk::Pipeline,
    pipe_stage3_pass_upscale: vk::Pipeline,
    pipe_stage3_native: vk::Pipeline,
    pipe_stage3_upscale: vk::Pipeline,
    pipe_stage3_extrap_native: vk::Pipeline,
    pipe_stage3_extrap_upscale: vk::Pipeline,

    query_pool: Option<vk::QueryPool>,
    query_written: [bool; RING_SIZE],
    gpu_ema_ms: f32,
    governor: LoadGovernor,
    qos_gear: u32,
    adaptive_qos_env: bool,
    base_tile_cap: u16,
    active_tile_cap: u16,
    debug_label_begin: Option<vk::PFN_vkCmdBeginDebugUtilsLabelEXT>,
    debug_label_end: Option<vk::PFN_vkCmdEndDebugUtilsLabelEXT>,

    neural_plan: NeuralRuntimePlan,
    refiner: Option<RefinerResources>,

    res: Option<FrameResources>,
    curr_slot: usize,
    frame_index: u32,
    last_dispatch_tp: Instant,
    ema_out_ms: f32,
}

impl CedryuEngine {
    pub fn new(host: &CedryuHostInfo) -> Result<Self, String> {
        Self::new_with_procs(host, None, None)
    }

    pub fn new_with_procs(
        host: &CedryuHostInfo,
        next_gipa: Option<vk::PFN_vkGetInstanceProcAddr>,
        next_gdpa: Option<vk::PFN_vkGetDeviceProcAddr>,
    ) -> Result<Self, String> {
        let force_v1 = std::env::var("CEDRYU_FORCE_BARRIER_V1").as_deref() == Ok("1");
        let (entry, instance, device, use_sync2) = match (next_gipa, next_gdpa) {
            (Some(gipa), Some(gdpa)) => unsafe {
                let instance = ash::Instance::load_with(
                    |name| {
                        gipa(host.instance, name.as_ptr())
                            .map(|f| f as *const std::ffi::c_void)
                            .unwrap_or(std::ptr::null())
                    },
                    host.instance,
                );
                let has_sync2 = !force_v1 && gdpa(host.device, c"vkCmdPipelineBarrier2".as_ptr()).is_some();
                let device = ash::Device::load_with(
                    |name| {
                        gdpa(host.device, name.as_ptr())
                            .map(|f| f as *const std::ffi::c_void)
                            .unwrap_or(std::ptr::null())
                    },
                    host.device,
                );
                (None, instance, device, has_sync2)
            },
            _ => unsafe {
                let entry = ash::Entry::load().map_err(|e| format!("Failed to load libvulkan: {e}"))?;
                let instance = ash::Instance::load(entry.static_fn(), host.instance);
                let device = ash::Device::load(instance.fp_v1_0(), host.device);
                (Some(entry), instance, device, !force_v1)
            },
        };

        let caps = select_backend_with_extent(
            &instance,
            host.physical_device,
            host.requested_profile,
            host.flow_scale,
            host.ofa_queue != vk::Queue::null(),
            host.max_width,
            host.max_height,
        );

        let linear_sampler = unsafe {
            device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
                .map_err(|e| format!("create_sampler(linear): {e:?}"))?
        };

        let nearest_sampler = unsafe {
            device
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::NEAREST)
                        .min_filter(vk::Filter::NEAREST)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .max_lod(vk::LOD_CLAMP_NONE),
                    None,
                )
                .map_err(|e| format!("create_sampler(nearest): {e:?}"))?
        };

        let (stats_buf, stats_mem) = create_buffer(
            &instance,
            host.physical_device,
            &device,
            32,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        let binding_types: [(u32, vk::DescriptorType); 24] = [
            (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (2, vk::DescriptorType::STORAGE_BUFFER),
            (3, vk::DescriptorType::STORAGE_IMAGE),
            (4, vk::DescriptorType::STORAGE_IMAGE),
            (5, vk::DescriptorType::STORAGE_IMAGE),
            (6, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (7, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (8, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (9, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (10, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (11, vk::DescriptorType::STORAGE_IMAGE),
            (12, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (13, vk::DescriptorType::STORAGE_IMAGE),
            (14, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (15, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (16, vk::DescriptorType::STORAGE_IMAGE),
            (17, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (18, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (19, vk::DescriptorType::STORAGE_IMAGE),
            (20, vk::DescriptorType::STORAGE_IMAGE),
            (21, vk::DescriptorType::STORAGE_IMAGE),
            (22, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            (23, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
        ];

        let dsl_bindings: Vec<vk::DescriptorSetLayoutBinding> = binding_types
            .iter()
            .map(|&(b, ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();

        let desc_layout = unsafe {
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_bindings),
                    None,
                )
                .map_err(|e| format!("create_descriptor_set_layout: {e:?}"))?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(14 * RING_SIZE as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(9 * RING_SIZE as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(RING_SIZE as u32),
        ];

        let desc_pool = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(RING_SIZE as u32)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(|e| format!("create_descriptor_pool: {e:?}"))?
        };

        let layouts = [desc_layout; RING_SIZE];
        let allocated_sets = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&layouts),
                )
                .map_err(|e| format!("allocate_descriptor_sets: {e:?}"))?
        };
        let desc_sets = [
            allocated_sets[0],
            allocated_sets[1],
            allocated_sets[2],
            allocated_sets[3],
        ];

        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<CedryuPushConstants>() as u32)];

        let pipe_layout = unsafe {
            device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[desc_layout])
                        .push_constant_ranges(&pc_range),
                    None,
                )
                .map_err(|e| format!("create_pipeline_layout: {e:?}"))?
        };

        let spv = load_embedded_spirv(&caps);
        let pipe_stage1 = create_compute_pipeline(&device, pipe_layout, spv.stage1, None)?;
        let pipe_stage2b = create_compute_pipeline(&device, pipe_layout, spv.stage2b, None)?;
        let pipe_stage2c = create_compute_pipeline(&device, pipe_layout, spv.stage2c, None)?;

        let s2_spec = Stage2Spec {
            use_ofa: u32::from(caps.use_ofa_input),
            quality_tier: caps.quality_tier,
        };
        let s2_entries = [
            vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4),
            vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4),
        ];
        let pipe_stage2 = create_compute_pipeline(
            &device,
            pipe_layout,
            spv.stage2,
            Some((&s2_entries, bytemuck::bytes_of(&s2_spec))),
        )?;

        let s3_entries = [
            vk::SpecializationMapEntry::default().constant_id(0).offset(0).size(4),
            vk::SpecializationMapEntry::default().constant_id(1).offset(4).size(4),
            vk::SpecializationMapEntry::default().constant_id(2).offset(8).size(4),
        ];
        let mk_s3 = |upscale_mode: u32, pass_mode: u32| -> Result<vk::Pipeline, String> {
            let spec = Stage3Spec { upscale_mode, enable_osd: 1, pass_mode };
            create_compute_pipeline(
                &device,
                pipe_layout,
                spv.stage3,
                Some((&s3_entries, bytemuck::bytes_of(&spec))),
            )
        };
        let pipe_stage3_pass_native    = mk_s3(0, 1)?;
        let pipe_stage3_pass_upscale   = mk_s3(caps.upscale_mode, 1)?;
        let pipe_stage3_native         = mk_s3(0, 0)?;
        let pipe_stage3_upscale        = mk_s3(caps.upscale_mode, 0)?;
        let pipe_stage3_extrap_native  = mk_s3(0, 2)?;
        let pipe_stage3_extrap_upscale = mk_s3(caps.upscale_mode, 2)?;

        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(host.physical_device) };
        let ts_supported = caps.timestamp_period > 0.0
            && qf_props
                .get(host.compute_queue_family as usize)
                .map(|p| p.timestamp_valid_bits > 0)
                .unwrap_or(false);
        let query_pool = if ts_supported {
            unsafe {
                device
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count((RING_SIZE * 2) as u32),
                        None,
                    )
                    .ok()
            }
        } else {
            None
        };

        let res = if host.max_width > 0 && host.max_height > 0 {
            Some(allocate_frame_resources(
                &instance,
                host.physical_device,
                &device,
                &caps,
                host.max_width,
                host.max_height,
            )?)
        } else {
            None
        };

        let user_refiner_enabled =
            parse_refiner_user_enabled(std::env::var("CEDRYU_MICRO_REFINER").ok().as_deref());
        let effective_neural_mode = if std::env::var("CEDRYU_FORCE_REFINER_MODE").as_deref() == Ok("1") {
            crate::neural::NeuralBackendMode::SubgroupFp16Fallback
        } else {
            caps.neural_mode
        };
        let (neural_plan, refiner_weights) =
            resolve_default_weights(effective_neural_mode, user_refiner_enabled);
        let adaptive_qos_env = std::env::var("CEDRYU_ADAPTIVE_QOS")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"));
        let is_offload = std::env::var("CEDRYU_CROSS_GPU_OFFLOAD").as_deref() == Ok("1");
        let base_tile_cap: u16 = match caps.engine_caps.profile {
            crate::hardware_probe::EngineProfile::SteamDeckHandheld => 48,
            crate::hardware_probe::EngineProfile::IntelXeLowGrf
            | crate::hardware_probe::EngineProfile::LiteFusedTinyVram => {
                if is_offload { 128 } else { 48 }
            }
            _ => 160,
        };
        let enable_debug_markers = std::env::var("CEDRYU_DEBUG_MARKERS")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"));
        let (debug_label_begin, debug_label_end) = if enable_debug_markers {
            if let Some(gdpa) = next_gdpa {
                unsafe {
                    let begin_raw = gdpa(device.handle(), c"vkCmdBeginDebugUtilsLabelEXT".as_ptr());
                    let end_raw = gdpa(device.handle(), c"vkCmdEndDebugUtilsLabelEXT".as_ptr());
                    if begin_raw.is_some() && end_raw.is_some() {
                        (
                            Some(std::mem::transmute::<
                                vk::PFN_vkVoidFunction,
                                vk::PFN_vkCmdBeginDebugUtilsLabelEXT,
                            >(begin_raw)),
                            Some(std::mem::transmute::<
                                vk::PFN_vkVoidFunction,
                                vk::PFN_vkCmdEndDebugUtilsLabelEXT,
                            >(end_raw)),
                        )
                    } else {
                        (None, None)
                    }
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let refiner = if let Some(ref weights) = refiner_weights {
            Some(create_refiner_resources(
                &instance,
                host.physical_device,
                &device,
                weights,
                host.max_width,
                host.max_height,
            )?)
        } else {
            None
        };

        Ok(Self {
            _entry: entry,
            use_sync2,
            instance,
            pdev: host.physical_device,
            device,
            caps,
            linear_sampler,
            nearest_sampler,
            stats_buf,
            stats_mem,
            desc_layout,
            desc_pool,
            desc_sets,
            ring_idx: 0,
            pipe_layout,
            pipe_stage1,
            pipe_stage2,
            pipe_stage2b,
            pipe_stage2c,
            pipe_stage3_pass_native,
            pipe_stage3_pass_upscale,
            pipe_stage3_native,
            pipe_stage3_upscale,
            pipe_stage3_extrap_native,
            pipe_stage3_extrap_upscale,
            query_pool,
            query_written: [false; RING_SIZE],
            gpu_ema_ms: 3.0,
            governor: LoadGovernor::new(ExecutionTier::DeepQuality),
            qos_gear: 3,
            adaptive_qos_env,
            base_tile_cap,
            active_tile_cap: base_tile_cap,
            debug_label_begin,
            debug_label_end,
            neural_plan,
            refiner,
            res,
            curr_slot: 0,
            frame_index: 0,
            last_dispatch_tp: Instant::now(),
            ema_out_ms: 16.666,
        })
    }

    pub fn vram_usage_bytes(&self) -> u64 {
        self.res.as_ref().map(|r| r.total_vram_bytes).unwrap_or(0)
            + 32
            + refiner_vram_bytes(self.refiner.as_ref())
    }

    pub fn neural_plan(&self) -> NeuralRuntimePlan {
        self.neural_plan
    }

    pub fn active_qos_gear(&self) -> u32 {
        self.qos_gear
    }

    pub fn active_tile_cap(&self) -> u16 {
        self.active_tile_cap
    }

    pub fn gpu_ema_us(&self) -> u32 {
        (self.gpu_ema_ms.max(0.0) * 1000.0).round() as u32
    }

    pub fn active_flow_extent(&self) -> (u32, u32) {
        self.res.as_ref().map(|r| (r.flow_w, r.flow_h)).unwrap_or((0, 0))
    }

    pub fn resize_resources(&mut self, width: u32, height: u32) -> Result<(), vk::Result> {
        if width == 0 || height == 0 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        if let Some(ref mut refiner) = self.refiner {
            ensure_refiner_target(
                &self.instance,
                self.pdev,
                &self.device,
                refiner,
                width,
                height,
            )
            .map_err(|_| vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        }
        let need_realloc = match &self.res {
            Some(r) => r.src_w != width || r.src_h != height,
            None => true,
        };
        if !need_realloc {
            return Ok(());
        }
        if let Some(old) = self.res.take() {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
            destroy_frame_resources(&self.device, old);
        }
        match allocate_frame_resources(
            &self.instance,
            self.pdev,
            &self.device,
            &self.caps,
            width,
            height,
        ) {
            Ok(new_res) => {
                self.res = Some(new_res);
                self.frame_index = 0;
                self.curr_slot = 0;
                self.query_written = [false; RING_SIZE];
                Ok(())
            }
            Err(_) => Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
        }
    }

    pub fn dispatch(&mut self, desc: &CedryuDispatchInfo) -> vk::Result {
        if desc.src_width == 0 || desc.src_height == 0 || desc.dst_width == 0 || desc.dst_height == 0 {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }

        let need_realloc = match &self.res {
            Some(r) => r.src_w != desc.src_width || r.src_h != desc.src_height,
            None => true,
        };
        if need_realloc {
            if let Some(old) = self.res.take() {
                unsafe { let _ = self.device.device_wait_idle(); }
                destroy_frame_resources(&self.device, old);
            }
            match allocate_frame_resources(
                &self.instance,
                self.pdev,
                &self.device,
                &self.caps,
                desc.src_width,
                desc.src_height,
            ) {
                Ok(new_res) => {
                    self.res = Some(new_res);
                    self.frame_index = 0;
                    self.curr_slot = 0;
                    self.query_written = [false; RING_SIZE];
                }
                Err(_) => return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            }
        }

        if let Some(ref mut refiner) = self.refiner {
            if ensure_refiner_target(
                &self.instance,
                self.pdev,
                &self.device,
                refiner,
                desc.dst_width,
                desc.dst_height,
            )
            .is_err()
            {
                return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
            }
        }

        let res = self.res.as_mut().unwrap();
        let cmd = desc.cmd;

        if !res.initialized {
            init_clear_all_resources(&self.device, self.use_sync2, cmd, res);
            res.initialized = true;
        }

        let now = Instant::now();
        let dt_ms = (now - self.last_dispatch_tp).as_secs_f32() * 1000.0;
        if dt_ms > 0.5 && dt_ms < 200.0 {
            self.ema_out_ms = self.ema_out_ms * 0.90 + dt_ms * 0.10;
        }
        self.last_dispatch_tp = now;
        let est_fps_x10 = ((1000.0 / self.ema_out_ms.max(0.5)) * 10.0).clamp(0.0, 9990.0) as u32;

        let slot = self.ring_idx;
        self.ring_idx = (self.ring_idx + 1) % RING_SIZE;

        if let Some(qp) = self.query_pool {
            if self.query_written[slot] {
                let mut ts = [0u64; 2];
                let ok = unsafe {
                    self.device
                        .get_query_pool_results(qp, (slot * 2) as u32, &mut ts, vk::QueryResultFlags::TYPE_64)
                        .is_ok()
                };
                if ok && ts[1] > ts[0] {
                    let gpu_ms = ((ts[1] - ts[0]) as f64 * self.caps.timestamp_period as f64 * 1e-6) as f32;
                    if gpu_ms > 0.05 && gpu_ms < 100.0 {
                        self.gpu_ema_ms = self.gpu_ema_ms * 0.85 + gpu_ms * 0.15;
                        let budget_us = (self.ema_out_ms.clamp(4.0, 33.3) * 1000.0 * 0.65) as f64;
                        let _ = self.governor.update((gpu_ms * 1000.0) as f64, budget_us);
                    }
                }
            }
        }
        let adaptive_active = desc.mode == 2 || self.adaptive_qos_env;
        let budget_us = (self.ema_out_ms.clamp(4.0, 33.3) * 1000.0 * 0.65) as f64;
        self.qos_gear = if adaptive_active {
            match self.governor.current_tier {
                ExecutionTier::DeepQuality => 3,
                ExecutionTier::LiteFused => 2,
                ExecutionTier::PassthroughCopy => 1,
            }
        } else {
            3
        };
        self.active_tile_cap = if adaptive_active {
            self.governor.recommend_tile_cap(budget_us, self.base_tile_cap)
        } else {
            0 // 0 keeps shader DEFAULT_OVERFLOW_HARD (160) for deterministic fixed-mode benchmarks
        };
        if let Some(ref mut r) = self.refiner {
            r.active_tile_cap = self.active_tile_cap;
        }

        let is_new_frame = desc.is_new_frame != 0;
        if is_new_frame && self.frame_index > 0 {
            self.curr_slot = 1 - self.curr_slot;
        }
        let curr = self.curr_slot;
        let prev = 1 - curr;

        let dset = self.desc_sets[slot];
        let prev_src_view = if self.frame_index == 0 {
            desc.src_view
        } else {
            res.history_src[prev].full_view
        };

        let paper_white = if desc.paper_white_nits > 10.0 { desc.paper_white_nits } else { 240.0 };
        let s_white = (paper_white / 80.0).max(1.0);
        let effective_alpha = if self.frame_index == 0 {
            if desc.mode == 1 { 0.0 } else { 1.0 }
        } else {
            desc.alpha
        };

        let use_upscale = desc.dst_width != desc.src_width || desc.dst_height != desc.src_height;
        let has_debug = (desc.flags & (2 | 4)) != 0;
        let fast_passthrough = !has_debug
            && ((desc.mode != 1 && effective_alpha >= 0.995)
                || (desc.mode == 1 && effective_alpha <= 0.005));
        let fast_extrap =
            !has_debug && (desc.mode == 1 || (adaptive_active && self.qos_gear == 1));
        let run_refiner = self.refiner.is_some()
            && !fast_passthrough
            && !fast_extrap
            && !has_debug
            && self.qos_gear >= 3
            && (!adaptive_active || self.active_tile_cap >= 12);

        let stage3_dst_view = if run_refiner {
            self.refiner
                .as_ref()
                .and_then(|r| r.target.as_ref())
                .map(|t| t.input_img.full_view)
                .unwrap_or(desc.dst_view)
        } else {
            desc.dst_view
        };

        update_descriptor_set(
            &self.device,
            dset,
            self.linear_sampler,
            self.nearest_sampler,
            self.stats_buf,
            desc.src_view,
            prev_src_view,
            stage3_dst_view,
            res,
            curr,
            prev,
        );

        if run_refiner {
            if let Some(ref refiner) = self.refiner {
                if let Some(ref target) = refiner.target {
                    update_refiner_descriptor_set(
                        &self.device,
                        refiner.desc_sets[slot],
                        self.linear_sampler,
                        target.input_img.full_view,
                        desc.src_view,
                        res.mid_flow.full_view,
                        res.hud[curr].full_view,
                        desc.dst_view,
                        refiner.weights_ssbo,
                        target.active_tile_indirect_buf,
                        target.indirect_buf_bytes,
                    );
                }
            }
        }

        let frame_meta = ((desc.color_profile & 0xF) << 8)
            | ((desc.mode & 0xF) << 12)
            | ((desc.flags & 0xFFFF) << 16);

        let pc = CedryuPushConstants {
            src_size_packed: pack_u16x2(desc.src_width, desc.src_height),
            dst_size_packed: pack_u16x2(desc.dst_width, desc.dst_height),
            flow_size_packed: pack_u16x2(res.flow_w, res.flow_h),
            alpha: effective_alpha,
            hdr_soft_knee_white: s_white,
            sharp_hud_f16: pack_half2x16(desc.sharpness.clamp(0.0, 1.0), {
                static HUD_THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                *HUD_THRESH.get_or_init(|| {
                    std::env::var("CEDRYU_HUD_THRESH")
                        .ok()
                        .and_then(|s| s.parse::<f32>().ok())
                        .unwrap_or(0.50)
                        .clamp(0.05, 0.99)
                })
            }),
            cut_div_f16: pack_half2x16(38.0, 3.5),
            input_vel_f16: pack_half2x16(0.0, 0.0),
            conf_smooth_f16: pack_half2x16(0.0, 0.5),
            frame_meta,
            frame_index: self.frame_index,
            osd_telemetry_a: (est_fps_x10 & 0xFFFF) | (((self.ema_out_ms * 1000.0) as u32 & 0xFFFF) << 16),
            osd_telemetry_b: pack_osd_telemetry_b(
                self.caps.profile as u32,
                desc.mode,
                run_refiner,
                self.gpu_ema_ms,
            ),
            reserved_nes: [self.qos_gear, 0, 0],
        };

        let flow_gx = div_ceil(res.flow_w, 16);
        let flow_gy = div_ceil(res.flow_h, 16);
        let dst_gx = div_ceil(desc.dst_width, 16);
        let dst_gy = div_ceil(desc.dst_height, 16);

        unsafe {
            if let (Some(begin_fn), Some(_)) = (self.debug_label_begin, self.debug_label_end) {
                let lbl = vk::DebugUtilsLabelEXT::default()
                    .label_name(c"CNFG::FrameDispatch")
                    .color([0.22, 0.74, 0.97, 1.0]);
                begin_fn(cmd, &lbl);
            }
            if let Some(qp) = self.query_pool {
                self.device.cmd_reset_query_pool(cmd, qp, (slot * 2) as u32, 2);
                self.device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, (slot * 2) as u32);
            }

            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[dset],
                &[],
            );
            self.device.cmd_push_constants(
                cmd,
                self.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );

            if is_new_frame {
                self.device.cmd_fill_buffer(cmd, self.stats_buf, 0, 32, 0);

                let mem_b0 = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
                let img_b0 = [img_barrier(
                    res.feat[curr].image,
                    4,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                )];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default()
                        .memory_barriers(&mem_b0)
                        .image_memory_barriers(&img_b0),
                );

                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_stage1);
                self.device.cmd_dispatch(cmd, flow_gx, flow_gy, 1);

                let mem_b1 = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
                let img_b1 = [
                    img_barrier(
                        res.feat[curr].image,
                        4,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ),
                    img_barrier(
                        res.flow[curr].image,
                        1,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                    ),
                    img_barrier(
                        res.hud[curr].image,
                        1,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                    ),
                ];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default()
                        .memory_barriers(&mem_b1)
                        .image_memory_barriers(&img_b1),
                );

                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_stage2);
                self.device.cmd_dispatch(cmd, flow_gx, flow_gy, 1);

                let mem_b2 = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
                let img_b2 = [
                    img_barrier(
                        res.flow[curr].image,
                        1,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ),
                    img_barrier(
                        res.hud[curr].image,
                        1,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ),
                ];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default()
                        .memory_barriers(&mem_b2)
                        .image_memory_barriers(&img_b2),
                );

                let bf_b0 = [img_barrier(
                    res.bi_flow.image,
                    1,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                )];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&bf_b0),
                );

                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_stage2b);
                self.device.cmd_dispatch(cmd, flow_gx, flow_gy, 1);

                let bf_b1 = [img_barrier(
                    res.bi_flow.image,
                    1,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&bf_b1),
                );
            }

            let pipe3 = if fast_passthrough {
                if use_upscale { self.pipe_stage3_pass_upscale } else { self.pipe_stage3_pass_native }
            } else if fast_extrap {
                if use_upscale { self.pipe_stage3_extrap_upscale } else { self.pipe_stage3_extrap_native }
            } else if use_upscale {
                self.pipe_stage3_upscale
            } else {
                self.pipe_stage3_native
            };
            if !fast_passthrough && !fast_extrap {
                let mf_b0 = [img_barrier(
                    res.mid_flow.image,
                    1,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                )];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&mf_b0),
                );

                self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_stage2c);
                self.device.cmd_dispatch(cmd, flow_gx, flow_gy, 1);

                let mf_b1 = [img_barrier(
                    res.mid_flow.image,
                    1,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )];
                cmd_barrier_compat(&self.device, self.use_sync2, cmd, &vk::DependencyInfo::default().image_memory_barriers(&mf_b1));
            }

            if run_refiner {
                if let Some(ref refiner) = self.refiner {
                    if let Some(ref target) = refiner.target {
                        let ri_pre = [img_barrier(
                            target.input_img.image,
                            1,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_SAMPLED_READ,
                            vk::PipelineStageFlags2::COMPUTE_SHADER,
                            vk::AccessFlags2::SHADER_STORAGE_WRITE,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::GENERAL,
                        )];
                        cmd_barrier_compat(
                            &self.device,
                            self.use_sync2,
                            cmd,
                            &vk::DependencyInfo::default().image_memory_barriers(&ri_pre),
                        );
                    }
                }
            }

            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe3);
            self.device.cmd_dispatch(cmd, dst_gx, dst_gy, 1);

            if run_refiner {
                if let Some(ref mut refiner) = self.refiner {
                    record_refiner_passes(
                        &self.device,
                        self.use_sync2,
                        cmd,
                        slot,
                        desc,
                        dst_gx,
                        dst_gy,
                        refiner,
                    );
                }
            }

            if is_new_frame && desc.src_image != vk::Image::null() {
                let pre_blit = [
                    img_barrier(
                        desc.src_image,
                        1,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    ),
                    img_barrier(
                        res.history_src[curr].image,
                        1,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ),
                ];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&pre_blit),
                );

                let sub = vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1);
                let region = vk::ImageBlit::default()
                    .src_subresource(sub)
                    .src_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D { x: desc.src_width as i32, y: desc.src_height as i32, z: 1 },
                    ])
                    .dst_subresource(sub)
                    .dst_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D { x: desc.src_width as i32, y: desc.src_height as i32, z: 1 },
                    ]);

                self.device.cmd_blit_image(
                    cmd,
                    desc.src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.history_src[curr].image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                    vk::Filter::NEAREST,
                );

                let post_blit = [
                    img_barrier(
                        desc.src_image,
                        1,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ,
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ),
                    img_barrier(
                        res.history_src[curr].image,
                        1,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ),
                ];
                cmd_barrier_compat(&self.device, self.use_sync2, 
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&post_blit),
                );

                self.frame_index = self.frame_index.wrapping_add(1);
            }

            if let Some(qp) = self.query_pool {
                self.device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    qp,
                    (slot * 2 + 1) as u32,
                );
                self.query_written[slot] = true;
            }
            if let (Some(_), Some(end_fn)) = (self.debug_label_begin, self.debug_label_end) {
                end_fn(cmd);
            }
        }

        vk::Result::SUCCESS
    }
}

impl Drop for CedryuEngine {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(refiner) = self.refiner.take() {
                destroy_refiner_resources(&self.device, refiner);
            }
            if let Some(res) = self.res.take() {
                destroy_frame_resources(&self.device, res);
            }
            if let Some(qp) = self.query_pool.take() {
                self.device.destroy_query_pool(qp, None);
            }
            self.device.destroy_pipeline(self.pipe_stage1, None);
            self.device.destroy_pipeline(self.pipe_stage2, None);
            self.device.destroy_pipeline(self.pipe_stage2b, None);
            self.device.destroy_pipeline(self.pipe_stage2c, None);
            self.device.destroy_pipeline(self.pipe_stage3_pass_native, None);
            self.device.destroy_pipeline(self.pipe_stage3_pass_upscale, None);
            self.device.destroy_pipeline(self.pipe_stage3_native, None);
            self.device.destroy_pipeline(self.pipe_stage3_upscale, None);
            self.device.destroy_pipeline(self.pipe_stage3_extrap_native, None);
            self.device.destroy_pipeline(self.pipe_stage3_extrap_upscale, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_buffer(self.stats_buf, None);
            self.device.free_memory(self.stats_mem, None);
            self.device.destroy_sampler(self.linear_sampler, None);
            self.device.destroy_sampler(self.nearest_sampler, None);
        }
    }
}

fn div_ceil(a: u32, b: u32) -> u32 { a.div_ceil(b) }
fn pack_u16x2(x: u32, y: u32) -> u32 { (x & 0xFFFF) | ((y & 0xFFFF) << 16) }

fn pack_osd_telemetry_b(profile: u32, mode: u32, cnfg_active: bool, gpu_ema_ms: f32) -> u32 {
    let gpu_ms_x10 = (gpu_ema_ms.max(0.0) * 10.0).round().clamp(0.0, 999.0) as u32;
    (profile & 0xF)
        | ((mode & 0xF) << 4)
        | (u32::from(cnfg_active) << 8)
        | ((gpu_ms_x10 & 0xFFFF) << 16)
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 { return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 }; }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 { return sign | 0x7C00; }
    if new_exp <= 0 {
        if new_exp < -10 { return sign; }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn pack_half2x16(x: f32, y: f32) -> u32 {
    (f32_to_f16(x) as u32) | ((f32_to_f16(y) as u32) << 16)
}

fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "SPIR-V byte length must be multiple of 4");
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn select_memory_type_index(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    props: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let prefer_pure_vram = props.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        && !props.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);

    if prefer_pure_vram {
        for i in 0..mem_props.memory_type_count {
            if (type_bits & (1 << i)) == 0 {
                continue;
            }
            let mt = mem_props.memory_types[i as usize];
            let heap_is_vram = (mt.heap_index < mem_props.memory_heap_count)
                && mem_props.memory_heaps[mt.heap_index as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            if heap_is_vram
                && mt.property_flags.contains(props)
                && !mt.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            {
                return Ok(i);
            }
        }
    }

    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize].property_flags.contains(props)
        {
            return Ok(i);
        }
    }
    Err("No matching Vulkan memory type found".to_string())
}

fn find_memory_type(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    type_bits: u32,
    props: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
    select_memory_type_index(&mem_props, type_bits, props)
}


fn create_buffer(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    props: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
    unsafe {
        let buf = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
            .map_err(|e| format!("create_buffer: {e:?}"))?;
        let req = device.get_buffer_memory_requirements(buf);
        let mem_idx = find_memory_type(instance, pdev, req.memory_type_bits, props)?;
        let mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_idx),
                None,
            )
            .map_err(|e| format!("allocate_memory(buf): {e:?}"))?;
        device.bind_buffer_memory(buf, mem, 0).map_err(|e| format!("bind_buffer_memory: {e:?}"))?;
        Ok((buf, mem))
    }
}

#[allow(clippy::too_many_arguments)]
fn create_image_resource(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    device: &ash::Device,
    width: u32,
    height: u32,
    mip_levels: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    unorm_alias: bool,
) -> Result<ImageResource, String> {
    unsafe {
        let view_formats = [vk::Format::R8G8B8A8_UINT, vk::Format::R8G8B8A8_UNORM];
        let mut fmt_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);

        let mut ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(mip_levels)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if unorm_alias {
            ci = ci
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                .push_next(&mut fmt_list);
        }

        let image = device
            .create_image(&ci, None)
            .map_err(|e| format!("create_image({format:?}): {e:?}"))?;

        let req = device.get_image_memory_requirements(image);
        let mem_idx = find_memory_type(instance, pdev, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        let memory = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mem_idx),
                None,
            )
            .map_err(|e| format!("allocate_memory(img): {e:?}"))?;
        device.bind_image_memory(image, memory, 0).map_err(|e| format!("bind_image_memory: {e:?}"))?;

        let full_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(0)
            .level_count(mip_levels)
            .base_array_layer(0)
            .layer_count(1);

        let full_view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(full_range),
                None,
            )
            .map_err(|e| format!("create_image_view(full): {e:?}"))?;

        let unorm_view = if unorm_alias {
            Some(
                device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(vk::Format::R8G8B8A8_UNORM)
                            .subresource_range(full_range),
                        None,
                    )
                    .map_err(|e| format!("create_image_view(unorm): {e:?}"))?,
            )
        } else {
            None
        };

        let mut mip_views = Vec::new();
        if mip_levels > 1 {
            for m in 0..mip_levels {
                let mv = device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .base_mip_level(m)
                                    .level_count(1)
                                    .base_array_layer(0)
                                    .layer_count(1),
                            ),
                        None,
                    )
                    .map_err(|e| format!("create_image_view(mip {m}): {e:?}"))?;
                mip_views.push(mv);
            }
        }

        Ok(ImageResource {
            image,
            memory,
            full_view,
            unorm_view,
            mip_views,
            format,
            mip_levels,
            alloc_bytes: req.size,
        })
    }
}

fn destroy_image_resource(device: &ash::Device, r: ImageResource) {
    unsafe {
        for mv in r.mip_views { device.destroy_image_view(mv, None); }
        if let Some(uv) = r.unorm_view { device.destroy_image_view(uv, None); }
        device.destroy_image_view(r.full_view, None);
        device.destroy_image(r.image, None);
        device.free_memory(r.memory, None);
    }
}

fn allocate_frame_resources(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    device: &ash::Device,
    caps: &BackendCaps,
    src_w: u32,
    src_h: u32,
) -> Result<FrameResources, String> {
    let flow_w = (((src_w as f32 * caps.flow_scale).round() as u32).max(16) + 15) & !15;
    let flow_h = (((src_h as f32 * caps.flow_scale).round() as u32).max(16) + 15) & !15;

    let usage_rw = vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_DST;

    let feat0 = create_image_resource(instance, pdev, device, flow_w, flow_h, 4, vk::Format::R8G8B8A8_UINT, usage_rw, true)?;
    let feat1 = create_image_resource(instance, pdev, device, flow_w, flow_h, 4, vk::Format::R8G8B8A8_UINT, usage_rw, true)?;

    let flow0 = create_image_resource(instance, pdev, device, flow_w, flow_h, 1, vk::Format::R16G16B16A16_SFLOAT, usage_rw, false)?;
    let flow1 = create_image_resource(instance, pdev, device, flow_w, flow_h, 1, vk::Format::R16G16B16A16_SFLOAT, usage_rw, false)?;
    let mid_flow = create_image_resource(instance, pdev, device, flow_w, flow_h, 1, vk::Format::R16G16B16A16_SFLOAT, usage_rw, false)?;
    let bi_flow = create_image_resource(instance, pdev, device, flow_w, flow_h, 1, vk::Format::R16G16B16A16_SFLOAT, usage_rw, false)?;

    let hud0 = create_image_resource(instance, pdev, device, flow_w, flow_h, 1, vk::Format::R8_UNORM, usage_rw, false)?;
    let hud1 = create_image_resource(instance, pdev, device, flow_w, flow_h, 1, vk::Format::R8_UNORM, usage_rw, false)?;

    let hist_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
    let hist0 = create_image_resource(instance, pdev, device, src_w, src_h, 1, caps.history_format, hist_usage, false)?;
    let hist1 = create_image_resource(instance, pdev, device, src_w, src_h, 1, caps.history_format, hist_usage, false)?;

    let dummy_1x1 = create_image_resource(
        instance, pdev, device, 1, 1, 1, vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST, false,
    )?;

    let total_vram_bytes = feat0.alloc_bytes + feat1.alloc_bytes
        + flow0.alloc_bytes + flow1.alloc_bytes + mid_flow.alloc_bytes + bi_flow.alloc_bytes
        + hud0.alloc_bytes + hud1.alloc_bytes
        + hist0.alloc_bytes + hist1.alloc_bytes
        + dummy_1x1.alloc_bytes;

    Ok(FrameResources {
        src_w, src_h, flow_w, flow_h,
        feat: [feat0, feat1],
        flow: [flow0, flow1],
        mid_flow,
        bi_flow,
        hud: [hud0, hud1],
        history_src: [hist0, hist1],
        dummy_1x1,
        initialized: false,
        total_vram_bytes,
    })
}

fn destroy_frame_resources(device: &ash::Device, res: FrameResources) {
    for r in res.feat { destroy_image_resource(device, r); }
    for r in res.flow { destroy_image_resource(device, r); }
    destroy_image_resource(device, res.mid_flow);
    destroy_image_resource(device, res.bi_flow);
    for r in res.hud { destroy_image_resource(device, r); }
    for r in res.history_src { destroy_image_resource(device, r); }
    destroy_image_resource(device, res.dummy_1x1);
}

#[allow(clippy::too_many_arguments)]
fn img_barrier<'a>(
    image: vk::Image,
    mip_levels: u32,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2<'a> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(mip_levels)
                .base_array_layer(0)
                .layer_count(1),
        )
}

fn init_clear_all_resources(device: &ash::Device, use_sync2: bool, cmd: vk::CommandBuffer, res: &FrameResources) {
    let all: [&ImageResource; 11] = [
        &res.feat[0], &res.feat[1], &res.flow[0], &res.flow[1], &res.mid_flow, &res.bi_flow,
        &res.hud[0], &res.hud[1], &res.history_src[0], &res.history_src[1], &res.dummy_1x1,
    ];
    let to_dst: Vec<vk::ImageMemoryBarrier2> = all
        .iter()
        .map(|r| {
            img_barrier(
                r.image, r.mip_levels,
                vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )
        })
        .collect();

    unsafe {
        cmd_barrier_compat(device, use_sync2, cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_dst));
        let clear_f = vk::ClearColorValue { float32: [0.0; 4] };
        let clear_u = vk::ClearColorValue { uint32: [0; 4] };
        for r in &all {
            let range = [vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0).level_count(r.mip_levels)
                .base_array_layer(0).layer_count(1)];
            let val = if r.format == vk::Format::R8G8B8A8_UINT { &clear_u } else { &clear_f };
            device.cmd_clear_color_image(cmd, r.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, val, &range);
        }
        let to_read: Vec<vk::ImageMemoryBarrier2> = all
            .iter()
            .map(|r| {
                img_barrier(
                    r.image, r.mip_levels,
                    vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                )
            })
            .collect();
        cmd_barrier_compat(device, use_sync2, cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_read));
    }
}


struct ScopedDiskPipelineCache<'a> {
    device: &'a ash::Device,
    cache: vk::PipelineCache,
    path: Option<std::path::PathBuf>,
}

impl<'a> ScopedDiskPipelineCache<'a> {
    fn new(device: &'a ash::Device) -> Self {
        let base = std::env::var_os("XDG_CACHE_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")));
        let path = base.map(|b| b.join("cedryuflow").join("vk_pipeline.bin"));
        let init_bytes = path.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        let info = vk::PipelineCacheCreateInfo::default().initial_data(&init_bytes);
        let cache = unsafe { device.create_pipeline_cache(&info, None) }.unwrap_or(vk::PipelineCache::null());
        Self { device, cache, path }
    }
}

impl<'a> Drop for ScopedDiskPipelineCache<'a> {
    fn drop(&mut self) {
        if self.cache != vk::PipelineCache::null() {
            if let Some(ref p) = self.path {
                if let Ok(bytes) = unsafe { self.device.get_pipeline_cache_data(self.cache) } {
                    if !bytes.is_empty() {
                        if let Some(parent) = p.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        let _ = std::fs::write(p, &bytes);
                    }
                }
            }
            unsafe { self.device.destroy_pipeline_cache(self.cache, None) };
        }
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv_bytes: &[u8],
    spec: Option<(&[vk::SpecializationMapEntry], &[u8])>,
) -> Result<vk::Pipeline, String> {
    let _disk_cache = ScopedDiskPipelineCache::new(device);
    let words = bytes_to_words(spv_bytes);
    let module = unsafe {
        device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| format!("create_shader_module: {e:?}"))?
    };
    let entry = c"main";
    let spec_info = spec.map(|(entries, data)| {
        vk::SpecializationInfo::default().map_entries(entries).data(data)
    });
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    if let Some(ref si) = spec_info { stage = stage.specialization_info(si); }
    let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let res = unsafe { device.create_compute_pipelines(_disk_cache.cache, &ci, None) };
    unsafe { device.destroy_shader_module(module, None) };
    match res {
        Ok(pipes) => Ok(pipes[0]),
        Err((_, e)) => Err(format!("create_compute_pipelines: {e:?}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn update_descriptor_set(
    device: &ash::Device,
    dset: vk::DescriptorSet,
    linear_sampler: vk::Sampler,
    nearest_sampler: vk::Sampler,
    stats_buf: vk::Buffer,
    curr_src_view: vk::ImageView,
    prev_src_view: vk::ImageView,
    dst_view: vk::ImageView,
    res: &FrameResources,
    curr: usize,
    prev: usize,
) {
    let b0  = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(curr_src_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b1  = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(prev_src_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b2  = [vk::DescriptorBufferInfo::default().buffer(stats_buf).offset(0).range(32)];
    let b3  = [vk::DescriptorImageInfo::default().image_view(res.feat[curr].mip_views[0]).image_layout(vk::ImageLayout::GENERAL)];
    let b4  = [vk::DescriptorImageInfo::default().image_view(res.feat[curr].mip_views[1]).image_layout(vk::ImageLayout::GENERAL)];
    let b5  = [vk::DescriptorImageInfo::default().image_view(res.feat[curr].mip_views[2]).image_layout(vk::ImageLayout::GENERAL)];
    let b6  = [vk::DescriptorImageInfo::default().sampler(nearest_sampler).image_view(res.feat[curr].full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b7  = [vk::DescriptorImageInfo::default().sampler(nearest_sampler).image_view(res.feat[prev].full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b8  = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.flow[prev].full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b9  = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.dummy_1x1.full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b10 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.dummy_1x1.full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b11 = [vk::DescriptorImageInfo::default().image_view(res.flow[curr].full_view).image_layout(vk::ImageLayout::GENERAL)];
    let b12 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.flow[curr].full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b13 = [vk::DescriptorImageInfo::default().image_view(res.hud[curr].full_view).image_layout(vk::ImageLayout::GENERAL)];
    let b14 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.hud[prev].full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b15 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.hud[curr].full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b16 = [vk::DescriptorImageInfo::default().image_view(dst_view).image_layout(vk::ImageLayout::GENERAL)];
    let b17 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.feat[prev].unorm_view.unwrap()).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b18 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.feat[curr].unorm_view.unwrap()).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b19 = [vk::DescriptorImageInfo::default().image_view(res.feat[curr].mip_views[3]).image_layout(vk::ImageLayout::GENERAL)];
    let b20 = [vk::DescriptorImageInfo::default().image_view(res.bi_flow.full_view).image_layout(vk::ImageLayout::GENERAL)];
    let b21 = [vk::DescriptorImageInfo::default().image_view(res.mid_flow.full_view).image_layout(vk::ImageLayout::GENERAL)];
    let b22 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.mid_flow.full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b23 = [vk::DescriptorImageInfo::default().sampler(linear_sampler).image_view(res.bi_flow.full_view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

    let writes = [
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b0),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(1).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b1),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b2),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b3),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b4),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(5).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b5),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(6).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b6),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(7).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b7),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(8).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b8),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(9).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b9),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(10).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b10),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(11).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b11),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(12).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b12),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(13).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b13),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(14).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b14),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(15).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b15),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(16).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b16),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(17).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b17),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(18).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b18),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(19).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b19),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(20).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b20),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(21).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&b21),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(22).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b22),
        vk::WriteDescriptorSet::default().dst_set(dset).dst_binding(23).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&b23),
    ];

    unsafe { device.update_descriptor_sets(&writes, &[]); }
}

fn refiner_vram_bytes(refiner: Option<&RefinerResources>) -> u64 {
    let Some(r) = refiner else {
        return 0;
    };
    let target_bytes = r
        .target
        .as_ref()
        .map(|t| t.input_img.alloc_bytes + t.indirect_buf_bytes)
        .unwrap_or(0);
    MICRO_REFINER_FP16_BYTES as u64 + target_bytes
}

fn allocate_refiner_target(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    device: &ash::Device,
    dst_w: u32,
    dst_h: u32,
) -> Result<RefinerTarget, String> {
    let input_img = create_image_resource(
        instance,
        pdev,
        device,
        dst_w,
        dst_h,
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST,
        false,
    )?;
    let indirect_buf_bytes = calc_active_tile_indirect_buffer_bytes(dst_w, dst_h);
    let (active_tile_indirect_buf, active_tile_indirect_mem) = match create_buffer(
        instance,
        pdev,
        device,
        indirect_buf_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            destroy_image_resource(device, input_img);
            return Err(err);
        }
    };

    Ok(RefinerTarget {
        dst_w,
        dst_h,
        input_img,
        active_tile_indirect_buf,
        active_tile_indirect_mem,
        indirect_buf_bytes,
    })
}

fn destroy_refiner_target(device: &ash::Device, target: RefinerTarget) {
    destroy_image_resource(device, target.input_img);
    unsafe {
        device.destroy_buffer(target.active_tile_indirect_buf, None);
        device.free_memory(target.active_tile_indirect_mem, None);
    }
}

fn ensure_refiner_target(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    device: &ash::Device,
    refiner: &mut RefinerResources,
    dst_w: u32,
    dst_h: u32,
) -> Result<(), String> {
    let need_realloc = match &refiner.target {
        Some(t) => t.dst_w != dst_w || t.dst_h != dst_h,
        None => true,
    };
    if !need_realloc {
        return Ok(());
    }
    if let Some(old) = refiner.target.take() {
        unsafe {
            let _ = device.device_wait_idle();
        }
        destroy_refiner_target(device, old);
    }
    let new_target = allocate_refiner_target(instance, pdev, device, dst_w, dst_h)?;
    refiner.target = Some(new_target);
    Ok(())
}

fn create_refiner_resources(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    device: &ash::Device,
    weights: &MicroRefinerWeights,
    initial_w: u32,
    initial_h: u32,
) -> Result<RefinerResources, String> {
    let binding_types: [(u32, vk::DescriptorType); 7] = [
        (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
        (1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
        (2, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
        (3, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
        (4, vk::DescriptorType::STORAGE_IMAGE),
        (5, vk::DescriptorType::STORAGE_BUFFER),
        (6, vk::DescriptorType::STORAGE_BUFFER),
    ];

    let dsl_bindings: Vec<vk::DescriptorSetLayoutBinding> = binding_types
        .iter()
        .map(|&(b, ty)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();

    let desc_layout = unsafe {
        device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_bindings),
                None,
            )
            .map_err(|e| format!("create_descriptor_set_layout(refiner): {e:?}"))?
    };

    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(4 * RING_SIZE as u32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(RING_SIZE as u32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(2 * RING_SIZE as u32),
    ];

    let desc_pool = unsafe {
        device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(RING_SIZE as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .map_err(|e| format!("create_descriptor_pool(refiner): {e:?}"))?
    };

    let layouts = [desc_layout; RING_SIZE];
    let allocated_sets = unsafe {
        device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts),
            )
            .map_err(|e| format!("allocate_descriptor_sets(refiner): {e:?}"))?
    };
    let desc_sets = [
        allocated_sets[0],
        allocated_sets[1],
        allocated_sets[2],
        allocated_sets[3],
    ];

    let pc_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(std::mem::size_of::<RefinerClassifyPushConstants>() as u32)];

    let pipe_layout = unsafe {
        device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[desc_layout])
                    .push_constant_ranges(&pc_range),
                None,
            )
            .map_err(|e| format!("create_pipeline_layout(refiner): {e:?}"))?
    };

    let spv = load_refiner_spirv();
    let pipe_pass7a = create_compute_pipeline(device, pipe_layout, spv.pass7a_classify, None)?;
    let pipe_pass7b = create_compute_pipeline(device, pipe_layout, spv.pass7b_refiner, None)?;

    let (weights_ssbo, weights_mem) = create_buffer(
        instance,
        pdev,
        device,
        MICRO_REFINER_FP16_BYTES as vk::DeviceSize,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    let (weights_staging_buf, weights_staging_mem) = create_buffer(
        instance,
        pdev,
        device,
        MICRO_REFINER_FP16_BYTES as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;

    unsafe {
        let ptr = device
            .map_memory(
                weights_staging_mem,
                0,
                MICRO_REFINER_FP16_BYTES as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )
            .map_err(|e| format!("map_memory(weights_staging): {e:?}"))?;
        let src_bytes: &[u8] = bytemuck::cast_slice(weights.as_ssbo_words());
        std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), ptr.cast::<u8>(), MICRO_REFINER_FP16_BYTES);
        device.unmap_memory(weights_staging_mem);
    }

    let target = if initial_w > 0 && initial_h > 0 {
        Some(allocate_refiner_target(
            instance, pdev, device, initial_w, initial_h,
        )?)
    } else {
        None
    };

    Ok(RefinerResources {
        desc_layout,
        desc_pool,
        desc_sets,
        pipe_layout,
        pipe_pass7a,
        pipe_pass7b,
        weights_ssbo,
        weights_mem,
        weights_staging_buf,
        weights_staging_mem,
        weights_uploaded: false,
        active_tile_cap: 0,
        target,
    })
}

fn destroy_refiner_resources(device: &ash::Device, mut refiner: RefinerResources) {
    if let Some(target) = refiner.target.take() {
        destroy_refiner_target(device, target);
    }
    unsafe {
        device.destroy_pipeline(refiner.pipe_pass7a, None);
        device.destroy_pipeline(refiner.pipe_pass7b, None);
        device.destroy_pipeline_layout(refiner.pipe_layout, None);
        device.destroy_descriptor_pool(refiner.desc_pool, None);
        device.destroy_descriptor_set_layout(refiner.desc_layout, None);
        device.destroy_buffer(refiner.weights_ssbo, None);
        device.free_memory(refiner.weights_mem, None);
        device.destroy_buffer(refiner.weights_staging_buf, None);
        device.free_memory(refiner.weights_staging_mem, None);
    }
}

#[allow(clippy::too_many_arguments)]
fn update_refiner_descriptor_set(
    device: &ash::Device,
    dset: vk::DescriptorSet,
    linear_sampler: vk::Sampler,
    warped_prev_view: vk::ImageView,
    curr_src_view: vk::ImageView,
    flow_conf_view: vk::ImageView,
    hud_mask_view: vk::ImageView,
    out_refined_view: vk::ImageView,
    weights_ssbo: vk::Buffer,
    indirect_buf: vk::Buffer,
    indirect_buf_bytes: u64,
) {
    let b0 = [vk::DescriptorImageInfo::default()
        .sampler(linear_sampler)
        .image_view(warped_prev_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b1 = [vk::DescriptorImageInfo::default()
        .sampler(linear_sampler)
        .image_view(curr_src_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b2 = [vk::DescriptorImageInfo::default()
        .sampler(linear_sampler)
        .image_view(flow_conf_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b3 = [vk::DescriptorImageInfo::default()
        .sampler(linear_sampler)
        .image_view(hud_mask_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let b4 = [vk::DescriptorImageInfo::default()
        .image_view(out_refined_view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let b5 = [vk::DescriptorBufferInfo::default()
        .buffer(weights_ssbo)
        .offset(0)
        .range(MICRO_REFINER_FP16_BYTES as u64)];
    let b6 = [vk::DescriptorBufferInfo::default()
        .buffer(indirect_buf)
        .offset(0)
        .range(indirect_buf_bytes)];

    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&b0),
        vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&b1),
        vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&b2),
        vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&b3),
        vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&b4),
        vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b5),
        vk::WriteDescriptorSet::default()
            .dst_set(dset)
            .dst_binding(6)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b6),
    ];

    unsafe {
        device.update_descriptor_sets(&writes, &[]);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_refiner_passes(
    device: &ash::Device,
    use_sync2: bool,
    cmd: vk::CommandBuffer,
    slot: usize,
    desc: &CedryuDispatchInfo,
    dst_gx: u32,
    dst_gy: u32,
    refiner: &mut RefinerResources,
) {
    let Some(ref target) = refiner.target else {
        return;
    };

    let mut did_upload_weights = false;
    if !refiner.weights_uploaded {
        let copy_region = [vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(0)
            .size(MICRO_REFINER_FP16_BYTES as vk::DeviceSize)];
        device.cmd_copy_buffer(
            cmd,
            refiner.weights_staging_buf,
            refiner.weights_ssbo,
            &copy_region,
        );
        refiner.weights_uploaded = true;
        did_upload_weights = true;
    }

    device.cmd_fill_buffer(cmd, target.active_tile_indirect_buf, 0, 16, 0);

    let ri_to_read = [img_barrier(
        target.input_img.image,
        1,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_STORAGE_WRITE,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_SAMPLED_READ,
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )];
    let pre_p7a_bufs = [
        vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
            )
            .buffer(target.active_tile_indirect_buf)
            .offset(0)
            .size(16),
        vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
            .buffer(refiner.weights_ssbo)
            .offset(0)
            .size(MICRO_REFINER_FP16_BYTES as vk::DeviceSize),
    ];
    let buf_slice = if did_upload_weights {
        &pre_p7a_bufs[..2]
    } else {
        &pre_p7a_bufs[..1]
    };
    cmd_barrier_compat(
        device,
        use_sync2,
        cmd,
        &vk::DependencyInfo::default()
            .buffer_memory_barriers(buf_slice)
            .image_memory_barriers(&ri_to_read),
    );

    let refiner_dset = refiner.desc_sets[slot];
    device.cmd_bind_descriptor_sets(
        cmd,
        vk::PipelineBindPoint::COMPUTE,
        refiner.pipe_layout,
        0,
        &[refiner_dset],
        &[],
    );

    let pc_7a = RefinerClassifyPushConstants {
        dst_size: [desc.dst_width, desc.dst_height],
        conf_threshold: 0.65,
        diff_threshold: 0.05,
    };
    device.cmd_push_constants(
        cmd,
        refiner.pipe_layout,
        vk::ShaderStageFlags::COMPUTE,
        0,
        bytemuck::bytes_of(&pc_7a),
    );
    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, refiner.pipe_pass7a);
    device.cmd_dispatch(cmd, dst_gx, dst_gy, 1);

    let p7a_to_p7b_buf = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(
            vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
        .dst_access_mask(
            vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_STORAGE_READ,
        )
        .buffer(target.active_tile_indirect_buf)
        .offset(0)
        .size(target.indirect_buf_bytes)];
    let p7a_to_p7b_mem = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)];
    cmd_barrier_compat(
        device,
        use_sync2,
        cmd,
        &vk::DependencyInfo::default()
            .memory_barriers(&p7a_to_p7b_mem)
            .buffer_memory_barriers(&p7a_to_p7b_buf),
    );

    let pc_7b = RefinerInferPushConstants {
        dst_size: [desc.dst_width, desc.dst_height],
        residual_scale: 0.25,
        flags: 0b11 | (u32::from(refiner.active_tile_cap) << 16),
    };
    device.cmd_push_constants(
        cmd,
        refiner.pipe_layout,
        vk::ShaderStageFlags::COMPUTE,
        0,
        bytemuck::bytes_of(&pc_7b),
    );
    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, refiner.pipe_pass7b);
    device.cmd_dispatch_indirect(cmd, target.active_tile_indirect_buf, 0);

    if desc.dst_image != vk::Image::null() {
        let dst_done = [img_barrier(
            desc.dst_image,
            1,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::TRANSFER_READ,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::GENERAL,
        )];
        cmd_barrier_compat(
            device,
            use_sync2,
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&dst_done),
        );
    }
}

fn map_stage_v1(s: vk::PipelineStageFlags2) -> vk::PipelineStageFlags {
    let mut out = vk::PipelineStageFlags::empty();
    if s.contains(vk::PipelineStageFlags2::TOP_OF_PIPE) { out |= vk::PipelineStageFlags::TOP_OF_PIPE; }
    if s.contains(vk::PipelineStageFlags2::BOTTOM_OF_PIPE) { out |= vk::PipelineStageFlags::BOTTOM_OF_PIPE; }
    if s.contains(vk::PipelineStageFlags2::DRAW_INDIRECT) { out |= vk::PipelineStageFlags::DRAW_INDIRECT; }
    if s.contains(vk::PipelineStageFlags2::COMPUTE_SHADER) { out |= vk::PipelineStageFlags::COMPUTE_SHADER; }
    if s.contains(vk::PipelineStageFlags2::TRANSFER) { out |= vk::PipelineStageFlags::TRANSFER; }
    if s.contains(vk::PipelineStageFlags2::ALL_COMMANDS) { out |= vk::PipelineStageFlags::ALL_COMMANDS; }
    out
}

fn map_access_v1(a: vk::AccessFlags2) -> vk::AccessFlags {
    let mut out = vk::AccessFlags::empty();
    if a.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ) {
        out |= vk::AccessFlags::INDIRECT_COMMAND_READ;
    }
    if a.contains(vk::AccessFlags2::SHADER_READ)
        || a.contains(vk::AccessFlags2::SHADER_SAMPLED_READ)
        || a.contains(vk::AccessFlags2::SHADER_STORAGE_READ)
    {
        out |= vk::AccessFlags::SHADER_READ;
    }
    if a.contains(vk::AccessFlags2::SHADER_WRITE)
        || a.contains(vk::AccessFlags2::SHADER_STORAGE_WRITE)
    {
        out |= vk::AccessFlags::SHADER_WRITE;
    }
    if a.contains(vk::AccessFlags2::TRANSFER_READ) { out |= vk::AccessFlags::TRANSFER_READ; }
    if a.contains(vk::AccessFlags2::TRANSFER_WRITE) { out |= vk::AccessFlags::TRANSFER_WRITE; }
    if a.contains(vk::AccessFlags2::MEMORY_READ) { out |= vk::AccessFlags::MEMORY_READ; }
    if a.contains(vk::AccessFlags2::MEMORY_WRITE) { out |= vk::AccessFlags::MEMORY_WRITE; }
    out
}

unsafe fn cmd_barrier_compat(
    device: &ash::Device,
    use_sync2: bool,
    cmd: vk::CommandBuffer,
    dep: &vk::DependencyInfo<'_>,
) {
    if use_sync2 {
        device.cmd_pipeline_barrier2(cmd, dep);
        return;
    }
    let mut src_stage = vk::PipelineStageFlags::empty();
    let mut dst_stage = vk::PipelineStageFlags::empty();
    let mut mem_v1 = Vec::new();
    let mut buf_v1 = Vec::new();
    let mut img_v1 = Vec::new();

    if dep.memory_barrier_count > 0 && !dep.p_memory_barriers.is_null() {
        let slice = std::slice::from_raw_parts(dep.p_memory_barriers, dep.memory_barrier_count as usize);
        mem_v1.reserve(slice.len());
        for b in slice {
            src_stage |= map_stage_v1(b.src_stage_mask);
            dst_stage |= map_stage_v1(b.dst_stage_mask);
            mem_v1.push(
                vk::MemoryBarrier::default()
                    .src_access_mask(map_access_v1(b.src_access_mask))
                    .dst_access_mask(map_access_v1(b.dst_access_mask)),
            );
        }
    }
    if dep.buffer_memory_barrier_count > 0 && !dep.p_buffer_memory_barriers.is_null() {
        let slice = std::slice::from_raw_parts(
            dep.p_buffer_memory_barriers,
            dep.buffer_memory_barrier_count as usize,
        );
        buf_v1.reserve(slice.len());
        for b in slice {
            src_stage |= map_stage_v1(b.src_stage_mask);
            dst_stage |= map_stage_v1(b.dst_stage_mask);
            buf_v1.push(
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(map_access_v1(b.src_access_mask))
                    .dst_access_mask(map_access_v1(b.dst_access_mask))
                    .src_queue_family_index(b.src_queue_family_index)
                    .dst_queue_family_index(b.dst_queue_family_index)
                    .buffer(b.buffer)
                    .offset(b.offset)
                    .size(b.size),
            );
        }
    }
    if dep.image_memory_barrier_count > 0 && !dep.p_image_memory_barriers.is_null() {
        let slice = std::slice::from_raw_parts(dep.p_image_memory_barriers, dep.image_memory_barrier_count as usize);
        img_v1.reserve(slice.len());
        for b in slice {
            src_stage |= map_stage_v1(b.src_stage_mask);
            dst_stage |= map_stage_v1(b.dst_stage_mask);
            img_v1.push(
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(map_access_v1(b.src_access_mask))
                    .dst_access_mask(map_access_v1(b.dst_access_mask))
                    .old_layout(b.old_layout)
                    .new_layout(b.new_layout)
                    .src_queue_family_index(b.src_queue_family_index)
                    .dst_queue_family_index(b.dst_queue_family_index)
                    .image(b.image)
                    .subresource_range(b.subresource_range),
            );
        }
    }
    if src_stage.is_empty() { src_stage = vk::PipelineStageFlags::TOP_OF_PIPE; }
    if dst_stage.is_empty() { dst_stage = vk::PipelineStageFlags::BOTTOM_OF_PIPE; }
    device.cmd_pipeline_barrier(cmd, src_stage, dst_stage, dep.dependency_flags, &mem_v1, &buf_v1, &img_v1);
}

#[cfg(test)]
mod vram_alloc_tests {
    use super::*;

    #[test]
    fn prefers_pure_device_local_over_host_visible_pool() {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            memory_type_count: 2,
            ..Default::default()
        };
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_heaps[1].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_types[0].heap_index = 0;
        mp.memory_types[0].property_flags =
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        mp.memory_types[1].heap_index = 1;
        mp.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;

        let idx = select_memory_type_index(&mp, 0b11, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .expect("should pick pure DEVICE_LOCAL");
        assert_eq!(idx, 1);
    }

    #[test]
    fn falls_back_to_unified_memory_on_apu() {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 1,
            memory_type_count: 1,
            ..Default::default()
        };
        mp.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        mp.memory_types[0].heap_index = 0;
        mp.memory_types[0].property_flags =
            vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;

        let idx = select_memory_type_index(&mp, 0b1, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .expect("should fall back on unified memory");
        assert_eq!(idx, 0);
    }

    #[test]
    fn refiner_push_constants_match_16b_shader_layout_and_zero_cost_vram() {
        assert_eq!(std::mem::size_of::<RefinerClassifyPushConstants>(), 16);
        assert_eq!(std::mem::size_of::<RefinerInferPushConstants>(), 16);
        assert_eq!(refiner_vram_bytes(None), 0);
    }

    #[test]
    fn v1_barrier_mapper_preserves_indirect_dispatch_flags() {
        let stage = map_stage_v1(
            vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER,
        );
        assert!(stage.contains(vk::PipelineStageFlags::DRAW_INDIRECT));
        assert!(stage.contains(vk::PipelineStageFlags::COMPUTE_SHADER));

        let access = map_access_v1(
            vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_STORAGE_READ,
        );
        assert!(access.contains(vk::AccessFlags::INDIRECT_COMMAND_READ));
        assert!(access.contains(vk::AccessFlags::SHADER_READ));
    }

    #[test]
    fn osd_telemetry_b_packs_cnfg_mode_and_gpu_ms_x10() {
        let cnfg = pack_osd_telemetry_b(2, 0, true, 1.46);
        assert_eq!(cnfg & 0xF, 2);
        assert_eq!((cnfg >> 8) & 1, 1);
        assert_eq!((cnfg >> 16) & 0xFFFF, 15);

        let lite = pack_osd_telemetry_b(1, 2, false, 0.84);
        assert_eq!(lite & 0xF, 1);
        assert_eq!((lite >> 4) & 0xF, 2);
        assert_eq!((lite >> 8) & 1, 0);
        assert_eq!((lite >> 16) & 0xFFFF, 8);
    }
}
