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

pub struct CedryuContext {
    pub engine: CedryuEngine,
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
            Box::into_raw(Box::new(CedryuContext { engine }))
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
pub mod hardware_probe;
pub mod rings;
pub mod neural;
pub mod color_calib;
