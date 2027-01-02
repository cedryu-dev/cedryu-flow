// SPDX-License-Identifier: Apache-2.0
pub mod backend;
pub mod engine;

use ash::vk;
use engine::CedryuEngine;
use std::ptr;

pub const CEDRYU_ABI_VERSION: u32 = 1;

#[repr(C)]
pub struct CedryuHostInfo {
    pub abi_version: u32,
    pub instance: vk::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: vk::Device,
    pub compute_queue: vk::Queue,
    pub compute_queue_family: u32,
    pub ofa_queue: vk::Queue,
    pub ofa_queue_family: u32,
    pub max_width: u32,
    pub max_height: u32,
    pub requested_profile: u32,
    pub flow_scale: f32,
}

#[repr(C)]
pub struct CedryuDispatchInfo {
    pub cmd: vk::CommandBuffer,
    pub src_image: vk::Image,
    pub src_view: vk::ImageView,
    pub dst_image: vk::Image,
    pub dst_view: vk::ImageView,
    pub src_width: u32,
    pub src_height: u32,
    pub dst_width: u32,
    pub dst_height: u32,
    pub alpha: f32,
    pub is_new_frame: u32,
    pub mode: u32,
    pub color_profile: u32,
    pub paper_white_nits: f32,
    pub sharpness: f32,
    pub flags: u32,
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CedryuResult {
    Ok = 0,
    StatusBypassed = 1,
    ErrInvalidArgument = -1,
    ErrAbiMismatch = -2,
    ErrUnsupportedFormat = -3,
    ErrOutOfMemory = -4,
    ErrVulkanFailure = -5,
    ErrInternal = -6,
}

pub const CEDRYU_FLAG_NONE: u32 = 0;
pub const CEDRYU_FLAG_HUD_MASK: u32 = 1 << 0;
pub const CEDRYU_FLAG_HDR10_PQ: u32 = 1 << 1;
pub const CEDRYU_FLAG_SCRGB_LINEAR: u32 = 1 << 2;
pub const CEDRYU_FLAG_MICRO_REFINER: u32 = 1 << 3;
pub const CEDRYU_FLAG_FORCE_PASSTHROUGH: u32 = 1 << 4;
pub const CEDRYU_FLAG_CAP_FLOW_480P: u32 = 1 << 5;
pub const CEDRYU_FLAG_ADAPTIVE_QOS: u32 = 1 << 6;

#[repr(C)]
pub struct CedryuCreateInfo {
    pub abi_version: u32,
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub instance: vk::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: vk::Device,
    pub compute_queue_family_index: u32,
    pub flow_scale: f32,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct CedryuFrameInputs {
    pub cmd: vk::CommandBuffer,
    pub prev_image: vk::Image,
    pub prev_view: vk::ImageView,
    pub curr_image: vk::Image,
    pub curr_view: vk::ImageView,
    pub hud_mask_image: vk::Image,
    pub hud_mask_view: vk::ImageView,
    pub output_image: vk::Image,
    pub output_view: vk::ImageView,
    pub frame_delta_us: u64,
    pub alpha: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CedryuTelemetry {
    pub vram_allocated_bytes: u64,
    pub last_gpu_time_us: u32,
    pub scene_cut_sad: f32,
    pub last_frame_bypassed: u32,
    pub active_flow_width: u32,
    pub active_flow_height: u32,
    pub reserved: u32,
}

pub struct CedryuContext {
    pub engine: CedryuEngine,
    headless_width: u32,
    headless_height: u32,
    headless_format: vk::Format,
    headless_flags: u32,
    last_curr_image: vk::Image,
    last_frame_bypassed: u32,
}

unsafe fn cedryu_create_inner(
    info: *const CedryuHostInfo,
    next_gipa: Option<vk::PFN_vkGetInstanceProcAddr>,
    next_gdpa: Option<vk::PFN_vkGetDeviceProcAddr>,
) -> *mut CedryuContext {
    if info.is_null() {
        return ptr::null_mut();
    }
    let host = &*info;
    if host.abi_version != CEDRYU_ABI_VERSION {
        eprintln!("[cedryuflow] ABI version mismatch: got {}, expected {}", host.abi_version, CEDRYU_ABI_VERSION);
        return ptr::null_mut();
    }
    match CedryuEngine::new_with_procs(host, next_gipa, next_gdpa) {
        Ok(engine) => {
            eprintln!(
                "[cedryuflow] Ready | GPU: {} | Profile: {} | Tier: {} (cap {} MB, avail {} MB{}) | FlowScale: {:.2} | VRAM: {:.2} MB",
                engine.caps.device_name,
                engine.caps.profile.name(),
                engine.caps.engine_caps.profile.name(),
                engine.caps.engine_caps.private_vram_cap_mb,
                engine.caps.vram_available_mb,
                if engine.caps.has_memory_budget_ext { " ext" } else { " heap" },
                engine.caps.flow_scale,
                engine.vram_usage_bytes() as f64 / (1024.0 * 1024.0),
            );
            Box::into_raw(Box::new(CedryuContext {
                engine,
                headless_width: host.max_width,
                headless_height: host.max_height,
                headless_format: vk::Format::UNDEFINED,
                headless_flags: 0,
                last_curr_image: vk::Image::null(),
                last_frame_bypassed: 0,
            }))
        }
        Err(err) => {
            eprintln!("[cedryuflow] Init failed: {err}");
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `info` must be null or point to a valid, initialized `CedryuHostInfo` with live Vulkan handles.
#[no_mangle]
pub unsafe extern "C" fn cedryu_create(info: *const CedryuHostInfo) -> *mut CedryuContext {
    cedryu_create_inner(info, None, None)
}

/// # Safety
/// `info` must point to a valid `CedryuHostInfo` and `next_gipa`/`next_gdpa` must remain valid for the context lifetime.
pub unsafe fn cedryu_create_with_loader(
    info: *const CedryuHostInfo,
    next_gipa: vk::PFN_vkGetInstanceProcAddr,
    next_gdpa: vk::PFN_vkGetDeviceProcAddr,
) -> *mut CedryuContext {
    cedryu_create_inner(info, Some(next_gipa), Some(next_gdpa))
}

/// # Safety
/// `ctx` must be null or returned by `cedryu_create*` with exclusive access; `desc` must be null or a valid `CedryuDispatchInfo`.
#[no_mangle]
pub unsafe extern "C" fn cedryu_dispatch(
    ctx: *mut CedryuContext,
    desc: *const CedryuDispatchInfo,
) -> vk::Result {
    if ctx.is_null() || desc.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    (&mut *ctx).engine.dispatch(&*desc)
}

/// # Safety
/// `ctx` must be null or a valid pointer previously returned by `cedryu_create*`.
#[no_mangle]
pub unsafe extern "C" fn cedryu_active_profile(ctx: *const CedryuContext) -> u32 {
    if ctx.is_null() {
        return 0;
    }
    (*ctx).engine.caps.profile as u32
}

/// # Safety
/// `ctx` must be null or a valid, uniquely owned pointer returned by `cedryu_create*`, and must not be used after return.
#[no_mangle]
pub unsafe extern "C" fn cedryu_destroy(ctx: *mut CedryuContext) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// # Safety
/// `ctx` must be null or a valid pointer previously returned by `cedryu_create*`.
#[no_mangle]
pub unsafe extern "C" fn cedryu_vram_kb(ctx: *const CedryuContext) -> u32 {
    if ctx.is_null() {
        return 0;
    }
    ((*ctx).engine.vram_usage_bytes() / 1024).min(u64::from(u32::MAX)) as u32
}

/// # Safety
/// `ctx` must be null or a valid pointer previously returned by `cedryu_create*`.
#[no_mangle]
pub unsafe extern "C" fn cedryu_flow_scale_x100(ctx: *const CedryuContext) -> u32 {
    if ctx.is_null() {
        return 0;
    }
    ((*ctx).engine.caps.flow_scale * 100.0).round().clamp(0.0, 65535.0) as u32
}
#[no_mangle]
pub extern "C" fn cedryu_flow_abi_version() -> u32 {
    CEDRYU_ABI_VERSION
}

/// # Safety
/// `create_info` and `out_ctx` must be valid pointers; Vulkan handles inside `create_info` must remain alive until `cedryu_context_destroy`.
#[no_mangle]
pub unsafe extern "C" fn cedryu_context_create(
    create_info: *const CedryuCreateInfo,
    out_ctx: *mut *mut CedryuContext,
) -> CedryuResult {
    if out_ctx.is_null() {
        return CedryuResult::ErrInvalidArgument;
    }
    *out_ctx = ptr::null_mut();
    if create_info.is_null() {
        return CedryuResult::ErrInvalidArgument;
    }
    let info = &*create_info;
    if info.abi_version != CEDRYU_ABI_VERSION {
        return CedryuResult::ErrAbiMismatch;
    }
    if info.format == vk::Format::UNDEFINED {
        return CedryuResult::ErrUnsupportedFormat;
    }
    if info.width == 0
        || info.height == 0
        || info.instance == vk::Instance::null()
        || info.physical_device == vk::PhysicalDevice::null()
        || info.device == vk::Device::null()
    {
        return CedryuResult::ErrInvalidArgument;
    }

    let mut flow_scale = if info.flow_scale.is_finite() && info.flow_scale > 0.0 {
        info.flow_scale
    } else {
        0.50
    };
    if (info.flags & CEDRYU_FLAG_CAP_FLOW_480P) != 0 && info.height > 480 {
        flow_scale = flow_scale.min(480.0 / info.height as f32).clamp(0.25, 1.0);
    }

    let host = CedryuHostInfo {
        abi_version: CEDRYU_ABI_VERSION,
        instance: info.instance,
        physical_device: info.physical_device,
        device: info.device,
        compute_queue: vk::Queue::null(),
        compute_queue_family: info.compute_queue_family_index,
        ofa_queue: vk::Queue::null(),
        ofa_queue_family: u32::MAX,
        max_width: info.width,
        max_height: info.height,
        requested_profile: 0,
        flow_scale,
    };

    let mut engine = match CedryuEngine::new_with_procs(&host, None, None) {
        Ok(e) => e,
        Err(err) => {
            eprintln!("[cedryuflow] cedryu_context_create init failed: {err}");
            return CedryuResult::ErrVulkanFailure;
        }
    };

    if let Err(err) = engine.resize_resources(info.width, info.height) {
        return match err {
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                CedryuResult::ErrOutOfMemory
            }
            vk::Result::ERROR_INITIALIZATION_FAILED => CedryuResult::ErrInvalidArgument,
            _ => CedryuResult::ErrVulkanFailure,
        };
    }

    *out_ctx = Box::into_raw(Box::new(CedryuContext {
        engine,
        headless_width: info.width,
        headless_height: info.height,
        headless_format: info.format,
        headless_flags: info.flags,
        last_curr_image: vk::Image::null(),
        last_frame_bypassed: 0,
    }));
    CedryuResult::Ok
}

/// # Safety
/// `ctx` must be a valid pointer returned by `cedryu_context_create` with exclusive access.
#[no_mangle]
pub unsafe extern "C" fn cedryu_context_resize(
    ctx: *mut CedryuContext,
    width: u32,
    height: u32,
    format: vk::Format,
) -> CedryuResult {
    if ctx.is_null() {
        return CedryuResult::ErrInvalidArgument;
    }
    if format == vk::Format::UNDEFINED {
        return CedryuResult::ErrUnsupportedFormat;
    }
    if width == 0 || height == 0 {
        return CedryuResult::ErrInvalidArgument;
    }
    let c = &mut *ctx;
    match c.engine.resize_resources(width, height) {
        Ok(()) => {
            c.headless_width = width;
            c.headless_height = height;
            c.headless_format = format;
            c.last_curr_image = vk::Image::null();
            CedryuResult::Ok
        }
        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
            CedryuResult::ErrOutOfMemory
        }
        Err(vk::Result::ERROR_INITIALIZATION_FAILED) => CedryuResult::ErrInvalidArgument,
        Err(_) => CedryuResult::ErrVulkanFailure,
    }
}

/// # Safety
/// `ctx` and `inputs` must be valid pointers, and `inputs.cmd` must be in the recording state.
#[no_mangle]
pub unsafe extern "C" fn cedryu_record_interpolate(
    ctx: *mut CedryuContext,
    inputs: *const CedryuFrameInputs,
) -> CedryuResult {
    if ctx.is_null() || inputs.is_null() {
        return CedryuResult::ErrInvalidArgument;
    }
    let inp = &*inputs;
    if inp.cmd == vk::CommandBuffer::null()
        || inp.curr_image == vk::Image::null()
        || inp.curr_view == vk::ImageView::null()
        || inp.output_image == vk::Image::null()
        || inp.output_view == vk::ImageView::null()
        || !inp.alpha.is_finite()
        || !(0.0..=1.0).contains(&inp.alpha)
    {
        return CedryuResult::ErrInvalidArgument;
    }

    let c = &mut *ctx;
    if c.headless_width == 0 || c.headless_height == 0 {
        return CedryuResult::ErrInvalidArgument;
    }

    let combined_flags = c.headless_flags | inp.flags;
    let force_passthrough = (combined_flags & CEDRYU_FLAG_FORCE_PASSTHROUGH) != 0;
    let color_profile = if (combined_flags & CEDRYU_FLAG_HDR10_PQ) != 0 {
        1
    } else if (combined_flags & CEDRYU_FLAG_SCRGB_LINEAR) != 0 {
        2
    } else {
        0
    };

    let is_new_frame = u32::from(inp.curr_image != c.last_curr_image);
    let desc = CedryuDispatchInfo {
        cmd: inp.cmd,
        src_image: inp.curr_image,
        src_view: inp.curr_view,
        dst_image: inp.output_image,
        dst_view: inp.output_view,
        src_width: c.headless_width,
        src_height: c.headless_height,
        dst_width: c.headless_width,
        dst_height: c.headless_height,
        alpha: if force_passthrough { 1.0 } else { inp.alpha },
        is_new_frame,
        mode: if (combined_flags & CEDRYU_FLAG_ADAPTIVE_QOS) != 0 { 2 } else { 0 },
        color_profile,
        paper_white_nits: 240.0,
        sharpness: 0.35,
        flags: 0,
    };

    match c.engine.dispatch(&desc) {
        vk::Result::SUCCESS => {
            c.last_curr_image = inp.curr_image;
            c.last_frame_bypassed = u32::from(force_passthrough);
            if force_passthrough {
                CedryuResult::StatusBypassed
            } else {
                CedryuResult::Ok
            }
        }
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
            CedryuResult::ErrOutOfMemory
        }
        vk::Result::ERROR_INITIALIZATION_FAILED => CedryuResult::ErrInvalidArgument,
        _ => CedryuResult::ErrVulkanFailure,
    }
}

/// # Safety
/// `ctx` and `out_telemetry` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn cedryu_get_telemetry(
    ctx: *const CedryuContext,
    out_telemetry: *mut CedryuTelemetry,
) -> CedryuResult {
    if ctx.is_null() || out_telemetry.is_null() {
        return CedryuResult::ErrInvalidArgument;
    }
    let c = &*ctx;
    let (flow_w, flow_h) = c.engine.active_flow_extent();
    *out_telemetry = CedryuTelemetry {
        vram_allocated_bytes: c.engine.vram_usage_bytes(),
        last_gpu_time_us: c.engine.gpu_ema_us(),
        scene_cut_sad: 0.0,
        last_frame_bypassed: c.last_frame_bypassed,
        active_flow_width: flow_w,
        active_flow_height: flow_h,
        reserved: (c.engine.active_qos_gear() & 0xFFFF) | (u32::from(c.engine.active_tile_cap()) << 16),
    };
    CedryuResult::Ok
}

/// # Safety
/// `ctx` must be null or a valid, uniquely owned pointer returned by `cedryu_context_create`.
#[no_mangle]
pub unsafe extern "C" fn cedryu_context_destroy(ctx: *mut CedryuContext) {
    cedryu_destroy(ctx);
}

pub mod hardware_probe;
pub mod rings;
pub mod neural;
pub mod color_calib;

#[cfg(test)]
mod headless_abi_tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn c_abi_struct_sizes_match_header_layout() {
        assert_eq!(cedryu_flow_abi_version(), CEDRYU_ABI_VERSION);
        assert_eq!(size_of::<CedryuCreateInfo>(), 56);
        assert_eq!(size_of::<CedryuFrameInputs>(), 88);
        assert_eq!(size_of::<CedryuTelemetry>(), 32);
    }

    #[test]
    fn c_abi_guards_invalid_and_mismatched_inputs() {
        unsafe {
            let mut ctx: *mut CedryuContext = ptr::null_mut();
            assert_eq!(
                cedryu_context_create(ptr::null(), &mut ctx),
                CedryuResult::ErrInvalidArgument
            );

            let bad_abi = CedryuCreateInfo {
                abi_version: 99,
                width: 1280,
                height: 720,
                format: vk::Format::R8G8B8A8_UNORM,
                instance: vk::Instance::null(),
                physical_device: vk::PhysicalDevice::null(),
                device: vk::Device::null(),
                compute_queue_family_index: 0,
                flow_scale: 0.5,
                flags: 0,
                reserved: 0,
            };
            assert_eq!(
                cedryu_context_create(&bad_abi, &mut ctx),
                CedryuResult::ErrAbiMismatch
            );

            let bad_fmt = CedryuCreateInfo {
                abi_version: CEDRYU_ABI_VERSION,
                format: vk::Format::UNDEFINED,
                ..bad_abi
            };
            assert_eq!(
                cedryu_context_create(&bad_fmt, &mut ctx),
                CedryuResult::ErrUnsupportedFormat
            );

            let mut tel = CedryuTelemetry::default();
            assert_eq!(
                cedryu_get_telemetry(ptr::null(), &mut tel),
                CedryuResult::ErrInvalidArgument
            );
            cedryu_context_destroy(ptr::null_mut());
        }
    }
}
