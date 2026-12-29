// SPDX-License-Identifier: Apache-2.0
// Clean-Room Vulkan Implicit Layer (`libcedryu_layer.so`) for Gamescope / Wayland / X11.
// Intercepts swapchain presentation to inject 2x motion-interpolated frames via `cedryuflow`.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use ash::vk::{self, Handle};
use cedryu_pacer::{PacerMode, TriModePacer};
use cedryuflow::{
    cedryu_create_with_loader, cedryu_destroy, cedryu_dispatch, CedryuContext, CedryuDispatchInfo,
    cedryu_active_profile, cedryu_flow_scale_x100, cedryu_vram_kb, CedryuHostInfo, CEDRYU_ABI_VERSION,
};

const LAYER_NAME: &str = "VK_LAYER_CEDRYU_flow";
const LAYER_DESC: &str = "Cedryu Flow low-VRAM compute frame generation layer (gamescope-ready)";
const VK_LAYER_LINK_INFO: u32 = 0;
const LAYER_NEGOTIATE_INTERFACE_STRUCT: u32 = 1;
const CURRENT_LOADER_LAYER_INTERFACE_VERSION: u32 = 2;
const MAX_FRAMES_IN_FLIGHT: usize = 3;

#[repr(C)]
struct VkLayerInstanceLink {
    p_next: *mut VkLayerInstanceLink,
    pfn_next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pfn_next_get_physical_device_proc_addr: Option<
        unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction,
    >,
}

#[repr(C)]
struct VkLayerInstanceCreateInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    function: u32,
    p_layer_info: *mut VkLayerInstanceLink,
}

#[repr(C)]
struct VkLayerDeviceLink {
    p_next: *mut VkLayerDeviceLink,
    pfn_next_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pfn_next_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
struct VkLayerDeviceCreateInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    function: u32,
    p_layer_info: *mut VkLayerDeviceLink,
}

#[repr(C)]
pub struct VkNegotiateLayerInterface {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub loader_layer_interface_version: u32,
    pub pfn_get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub pfn_get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
    pub pfn_get_physical_device_proc_addr: Option<
        unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction,
    >,
}

type PfnCreateInstance = unsafe extern "system" fn(
    *const vk::InstanceCreateInfo<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut vk::Instance,
) -> vk::Result;
type PfnDestroyInstance =
    unsafe extern "system" fn(vk::Instance, *const vk::AllocationCallbacks<'_>);
type PfnCreateDevice = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *const vk::DeviceCreateInfo<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut vk::Device,
) -> vk::Result;
type PfnDestroyDevice = unsafe extern "system" fn(vk::Device, *const vk::AllocationCallbacks<'_>);
type PfnGetDeviceQueue = unsafe extern "system" fn(vk::Device, u32, u32, *mut vk::Queue);
type PfnGetDeviceQueue2 =
    unsafe extern "system" fn(vk::Device, *const vk::DeviceQueueInfo2<'_>, *mut vk::Queue);
type PfnCreateSwapchainKHR = unsafe extern "system" fn(
    vk::Device,
    *const vk::SwapchainCreateInfoKHR<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut vk::SwapchainKHR,
) -> vk::Result;
type PfnDestroySwapchainKHR =
    unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const vk::AllocationCallbacks<'_>);
type PfnGetSwapchainImagesKHR = unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    *mut u32,
    *mut vk::Image,
) -> vk::Result;
type PfnAcquireNextImageKHR = unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    u64,
    vk::Semaphore,
    vk::Fence,
    *mut u32,
) -> vk::Result;
type PfnQueuePresentKHR =
    unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'_>) -> vk::Result;
type PfnGetPhysSurfaceCapsKHR = unsafe extern "system" fn(
    vk::PhysicalDevice,
    vk::SurfaceKHR,
    *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result;
type PfnEnumDevExtProps = unsafe extern "system" fn(
    vk::PhysicalDevice,
    *const c_char,
    *mut u32,
    *mut vk::ExtensionProperties,
) -> vk::Result;

struct InstanceData {
    handle: vk::Instance,
    next_gipa: vk::PFN_vkGetInstanceProcAddr,
    next_gpdpa: Option<
        unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction,
    >,
    inst: ash::Instance,
    pfn_destroy_instance: Option<PfnDestroyInstance>,
    pfn_get_surface_caps: Option<PfnGetPhysSurfaceCapsKHR>,
    pfn_enum_dev_ext: Option<PfnEnumDevExtProps>,
}
unsafe impl Send for InstanceData {}
unsafe impl Sync for InstanceData {}

#[derive(Clone, Copy)]
struct FrameSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    acquire_sem: vk::Semaphore,
    interp_done_sem: vk::Semaphore,
    real_ready_sem: vk::Semaphore,
}

struct WorkImage {
    image: vk::Image,
    mem: vk::DeviceMemory,
    view: vk::ImageView,
}

struct SwapchainData {
    extent: vk::Extent2D,
    present_mode: vk::PresentModeKHR,
    use_blit: bool,
    can_transfer: bool,
    images: Vec<vk::Image>,
    cmd_pool: vk::CommandPool,
    slots: [FrameSlot; MAX_FRAMES_IN_FLIGHT],
    slot_idx: usize,
    src_work: WorkImage,
    dst_work: WorkImage,
    work_initialized: bool,
    cedryu_ctx: *mut CedryuContext,
    present_ok: u64,
    present_fallback: u64,
    last_log_tp: std::time::Instant,
    pacer: TriModePacer,
    last_present_tp: Option<std::time::Instant>,
    last_pace_us: u64,
    tel_last_tp: std::time::Instant,
    tel_last_frames: u64,
}
unsafe impl Send for SwapchainData {}

struct DeviceData {
    instance_key: usize,
    pdev: vk::PhysicalDevice,
    device_handle: vk::Device,
    dev: ash::Device,
    next_gdpa: vk::PFN_vkGetDeviceProcAddr,
    compute_families: Vec<u32>,
    api_version: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    queue_families: HashMap<u64, u32>,
    swapchains: HashMap<u64, SwapchainData>,
    pfn_destroy_device: Option<PfnDestroyDevice>,
    pfn_get_device_queue: Option<PfnGetDeviceQueue>,
    pfn_get_device_queue2: Option<PfnGetDeviceQueue2>,
    pfn_create_swapchain: Option<PfnCreateSwapchainKHR>,
    pfn_destroy_swapchain: Option<PfnDestroySwapchainKHR>,
    pfn_get_swapchain_images: Option<PfnGetSwapchainImagesKHR>,
    pfn_acquire_next_image: Option<PfnAcquireNextImageKHR>,
    pfn_queue_present: Option<PfnQueuePresentKHR>,
}
unsafe impl Send for DeviceData {}

struct GlobalState {
    instances: HashMap<usize, InstanceData>,
    devices: HashMap<usize, DeviceData>,
    phys_to_inst: HashMap<usize, usize>,
    queue_to_dev: HashMap<u64, usize>,
}

fn state() -> &'static Mutex<GlobalState> {
    static STATE: OnceLock<Mutex<GlobalState>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(GlobalState {
            instances: HashMap::new(),
            devices: HashMap::new(),
            phys_to_inst: HashMap::new(),
            queue_to_dev: HashMap::new(),
        })
    })
}

#[inline]
unsafe fn dispatch_key<T: Copy>(handle: T) -> usize {
    let ptr_to_ptr = *(&handle as *const T as *const *const c_void);
    ptr_to_ptr as usize
}

fn process_is_gamescope() -> bool {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(name) = exe.file_name().and_then(|s| s.to_str()) {
            if matches!(name, "gamescope" | "gamescope-wl") {
                return true;
            }
        }
    }
    if let Ok(comm) = std::fs::read_to_string("/proc/self/comm") {
        if matches!(comm.trim(), "gamescope" | "gamescope-wl") {
            return true;
        }
    }
    false
}

fn layer_enabled_for_process() -> bool {
    if std::env::var("DISABLE_CEDRYU").as_deref() == Ok("1") {
        return false;
    }
    if std::env::var("ENABLE_CEDRYU").as_deref() != Ok("1") {
        return false;
    }
    if std::env::var("CEDRYU_HOOK_COMPOSITOR").as_deref() == Ok("1") {
        return process_is_gamescope();
    }
    if process_is_gamescope() {
        return false;
    }
    if let Ok(comm) = std::fs::read_to_string("/proc/self/comm") {
        if matches!(comm.trim(), "mangoapp" | "steamwebhelper" | "vulkaninfo") {
            return false;
        }
    }
    true
}

fn cfg_flow_scale() -> f32 {
    std::env::var("CEDRYU_FLOW_SCALE")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .map(|v| v.clamp(0.25, 1.0))
        .unwrap_or(0.50)
}

fn cfg_sharpness() -> f32 {
    std::env::var("CEDRYU_SHARPNESS")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(0.30)
}

fn cfg_bypass() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CEDRYU_BYPASS").as_deref() == Ok("1"))
}

fn cfg_flags() -> u32 {
    static F: OnceLock<u32> = OnceLock::new();
    *F.get_or_init(|| std::env::var("CEDRYU_FLAGS").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0))
}

fn cfg_pacer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CEDRYU_NO_PACER").as_deref() != Ok("1"))
}

fn cfg_pace_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CEDRYU_PACE_ALL").as_deref() == Ok("1"))
}

fn pace_wait_us(delay_us: u64, spin_window_us: u64) {
    if delay_us == 0 {
        return;
    }
    let target = std::time::Instant::now() + std::time::Duration::from_micros(delay_us);
    if delay_us > spin_window_us {
        std::thread::sleep(std::time::Duration::from_micros(delay_us - spin_window_us));
    }
    while std::time::Instant::now() < target {
        std::hint::spin_loop();
    }
}

fn debug_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("CEDRYU_DEBUG_LAYER").as_deref() == Ok("1"))
}

fn find_mem_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1u32 << i)) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(required)
    })
}

fn create_work_image(
    dev: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    format: vk::Format,
    extent: vk::Extent2D,
    usage: vk::ImageUsageFlags,
) -> Result<WorkImage, vk::Result> {
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = unsafe { dev.create_image(&info, None)? };
    let req = unsafe { dev.get_image_memory_requirements(image) };
    let Some(mem_type) = find_mem_type(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    ) else {
        unsafe { dev.destroy_image(image, None) };
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    };
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let mem = match unsafe { dev.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    if let Err(e) = unsafe { dev.bind_image_memory(image, mem, 0) } {
        unsafe {
            dev.destroy_image(image, None);
            dev.free_memory(mem, None);
        }
        return Err(e);
    }
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = match unsafe { dev.create_image_view(&view_info, None) } {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                dev.destroy_image(image, None);
                dev.free_memory(mem, None);
            }
            return Err(e);
        }
    };
    Ok(WorkImage { image, mem, view })
}

unsafe fn destroy_work_image(dev: &ash::Device, w: WorkImage) {
    dev.destroy_image_view(w.view, None);
    dev.destroy_image(w.image, None);
    dev.free_memory(w.mem, None);
}

unsafe fn destroy_swapchain_data(dev: &ash::Device, sc: SwapchainData) {
    let fences: [vk::Fence; MAX_FRAMES_IN_FLIGHT] = sc.slots.map(|s| s.fence);
    let _ = dev.wait_for_fences(&fences, true, 500_000_000);
    if !sc.cedryu_ctx.is_null() {
        cedryu_destroy(sc.cedryu_ctx);
    }
    destroy_work_image(dev, sc.src_work);
    destroy_work_image(dev, sc.dst_work);
    for s in sc.slots {
        dev.destroy_semaphore(s.acquire_sem, None);
        dev.destroy_semaphore(s.interp_done_sem, None);
        dev.destroy_semaphore(s.real_ready_sem, None);
        dev.destroy_fence(s.fence, None);
    }
    dev.destroy_command_pool(sc.cmd_pool, None);
}

fn choose_work_format(
    inst: &ash::Instance,
    pdev: vk::PhysicalDevice,
    sc_fmt: vk::Format,
) -> (vk::Format, bool) {
    let preferred = match sc_fmt {
        vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM => vk::Format::B8G8R8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB | vk::Format::R8G8B8A8_UNORM => vk::Format::R8G8B8A8_UNORM,
        vk::Format::A2B10G10R10_UNORM_PACK32 => vk::Format::A2B10G10R10_UNORM_PACK32,
        vk::Format::R16G16B16A16_SFLOAT => vk::Format::R16G16B16A16_SFLOAT,
        _ => vk::Format::R8G8B8A8_UNORM,
    };
    let props = unsafe { inst.get_physical_device_format_properties(pdev, preferred) };
    let req = vk::FormatFeatureFlags::STORAGE_IMAGE
        | vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_SRC
        | vk::FormatFeatureFlags::TRANSFER_DST;
    if props.optimal_tiling_features.contains(req) {
        let same_layout = matches!(
            (sc_fmt, preferred),
            (vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM)
                | (vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_UNORM)
                | (vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM)
                | (vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_UNORM)
                | (vk::Format::A2B10G10R10_UNORM_PACK32, vk::Format::A2B10G10R10_UNORM_PACK32)
                | (vk::Format::R16G16B16A16_SFLOAT, vk::Format::R16G16B16A16_SFLOAT)
        );
        return (preferred, !same_layout);
    }
    (vk::Format::R8G8B8A8_UNORM, true)
}

#[inline]
fn img_barrier_v1(
    image: vk::Image,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

fn fill_layer_props(out: &mut vk::LayerProperties) {
    *out = vk::LayerProperties::default();
    for (i, &b) in LAYER_NAME.as_bytes().iter().take(out.layer_name.len() - 1).enumerate() {
        out.layer_name[i] = b as c_char;
    }
    for (i, &b) in LAYER_DESC.as_bytes().iter().take(out.description.len() - 1).enumerate() {
        out.description[i] = b as c_char;
    }
    out.spec_version = vk::API_VERSION_1_3;
    out.implementation_version = 1;
}

unsafe fn get_inst_chain(p_next: *const c_void) -> *mut VkLayerInstanceCreateInfo {
    let mut cur = p_next as *mut VkLayerInstanceCreateInfo;
    while !cur.is_null() {
        if (*cur).s_type == vk::StructureType::LOADER_INSTANCE_CREATE_INFO
            && (*cur).function == VK_LAYER_LINK_INFO
        {
            return cur;
        }
        cur = (*cur).p_next as *mut VkLayerInstanceCreateInfo;
    }
    ptr::null_mut()
}

unsafe fn get_dev_chain(p_next: *const c_void) -> *mut VkLayerDeviceCreateInfo {
    let mut cur = p_next as *mut VkLayerDeviceCreateInfo;
    while !cur.is_null() {
        if (*cur).s_type == vk::StructureType::LOADER_DEVICE_CREATE_INFO
            && (*cur).function == VK_LAYER_LINK_INFO
        {
            return cur;
        }
        cur = (*cur).p_next as *mut VkLayerDeviceCreateInfo;
    }
    ptr::null_mut()
}

unsafe fn cstr_eq(p_name: *const c_char, target: &str) -> bool {
    !p_name.is_null() && CStr::from_ptr(p_name).to_bytes() == target.as_bytes()
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_EnumerateInstanceLayerProperties(
    p_property_count: *mut u32,
    p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    if p_property_count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if p_properties.is_null() {
        *p_property_count = 1;
        return vk::Result::SUCCESS;
    }
    if *p_property_count >= 1 {
        fill_layer_props(&mut *p_properties);
        *p_property_count = 1;
        vk::Result::SUCCESS
    } else {
        *p_property_count = 0;
        vk::Result::INCOMPLETE
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_EnumerateInstanceExtensionProperties(
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    _p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    if cstr_eq(p_layer_name, LAYER_NAME) {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
        return vk::Result::SUCCESS;
    }
    vk::Result::ERROR_LAYER_NOT_PRESENT
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_EnumerateDeviceExtensionProperties(
    physical_device: vk::PhysicalDevice,
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    if cstr_eq(p_layer_name, LAYER_NAME) {
        if !p_property_count.is_null() {
            *p_property_count = 0;
        }
        return vk::Result::SUCCESS;
    }
    let next = {
        let g = state().lock().unwrap();
        g.phys_to_inst
            .get(&dispatch_key(physical_device))
            .and_then(|ik| g.instances.get(ik))
            .and_then(|d| d.pfn_enum_dev_ext)
    };
    if let Some(f) = next {
        f(physical_device, p_layer_name, p_property_count, p_properties)
    } else {
        vk::Result::ERROR_LAYER_NOT_PRESENT
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_CreateInstance(
    p_create_info: *const vk::InstanceCreateInfo<'_>,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    let chain = get_inst_chain((*p_create_info).p_next);
    if chain.is_null() || (*chain).p_layer_info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let next_gipa = (*(*chain).p_layer_info).pfn_next_get_instance_proc_addr;
    let next_gpdpa = (*(*chain).p_layer_info).pfn_next_get_physical_device_proc_addr;
    (*chain).p_layer_info = (*(*chain).p_layer_info).p_next;

    let fp_create: PfnCreateInstance =
        match next_gipa(vk::Instance::null(), c"vkCreateInstance".as_ptr()) {
            Some(f) => std::mem::transmute::<unsafe extern "system" fn(), PfnCreateInstance>(f),
            None => return vk::Result::ERROR_INITIALIZATION_FAILED,
        };
    let res = fp_create(p_create_info, p_allocator, p_instance);
    if res != vk::Result::SUCCESS {
        return res;
    }

    let inst_handle = *p_instance;
    let inst = ash::Instance::load_with(
        |name| {
            next_gipa(inst_handle, name.as_ptr())
                .map(|f| f as *const c_void)
                .unwrap_or(ptr::null())
        },
        inst_handle,
    );
    let pfn_destroy_instance = next_gipa(inst_handle, c"vkDestroyInstance".as_ptr())
        .map(|f| std::mem::transmute::<_, PfnDestroyInstance>(f));
    let pfn_get_surface_caps =
        next_gipa(inst_handle, c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnGetPhysSurfaceCapsKHR>(f));
    let pfn_enum_dev_ext =
        next_gipa(inst_handle, c"vkEnumerateDeviceExtensionProperties".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnEnumDevExtProps>(f));

    let ikey = dispatch_key(inst_handle);
    let mut g = state().lock().unwrap();
    if let Ok(pdevs) = inst.enumerate_physical_devices() {
        for p in pdevs {
            g.phys_to_inst.insert(dispatch_key(p), ikey);
        }
    }
    g.instances.insert(
        ikey,
        InstanceData {
            handle: inst_handle,
            next_gipa,
            next_gpdpa,
            inst,
            pfn_destroy_instance,
            pfn_get_surface_caps,
            pfn_enum_dev_ext,
        },
    );
    if debug_log() && layer_enabled_for_process() {
        let mode_tag = if std::env::var("CEDRYU_HOOK_COMPOSITOR").as_deref() == Ok("1") {
            "compositor-isolated: gamescope"
        } else {
            "gamescope-ready"
        };
        eprintln!("[cedryu-layer] Hooked VkInstance ({mode_tag})");
    }
    vk::Result::SUCCESS
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_DestroyInstance(
    instance: vk::Instance,
    p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    let key = dispatch_key(instance);
    let removed = {
        let mut g = state().lock().unwrap();
        g.phys_to_inst.retain(|_, v| *v != key);
        g.instances.remove(&key)
    };
    if let Some(data) = removed {
        if let Some(f) = data.pfn_destroy_instance {
            f(instance, p_allocator);
        }
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_CreateDevice(
    physical_device: vk::PhysicalDevice,
    p_create_info: *const vk::DeviceCreateInfo<'_>,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_device: *mut vk::Device,
) -> vk::Result {
    let chain = get_dev_chain((*p_create_info).p_next);
    if chain.is_null() || (*chain).p_layer_info.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let next_gipa = (*(*chain).p_layer_info).pfn_next_get_instance_proc_addr;
    let next_gdpa = (*(*chain).p_layer_info).pfn_next_get_device_proc_addr;
    (*chain).p_layer_info = (*(*chain).p_layer_info).p_next;

    let (ikey, inst_handle, api_version, mem_props, compute_families) = {
        let g = state().lock().unwrap();
        let Some(&ik) = g
            .phys_to_inst
            .get(&dispatch_key(physical_device))
            .or_else(|| g.instances.keys().next())
        else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let id = &g.instances[&ik];
        let props = id.inst.get_physical_device_properties(physical_device);
        let mem_p = id
            .inst
            .get_physical_device_memory_properties(physical_device);
        let qprops = id
            .inst
            .get_physical_device_queue_family_properties(physical_device);
        let cfams: Vec<u32> = qprops
            .iter()
            .enumerate()
            .filter(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|(i, _)| i as u32)
            .collect();
        (ik, id.handle, props.api_version, mem_p, cfams)
    };

    let fp_create_dev: PfnCreateDevice =
        match next_gipa(inst_handle, c"vkCreateDevice".as_ptr()) {
            Some(f) => std::mem::transmute::<unsafe extern "system" fn(), PfnCreateDevice>(f),
            None => return vk::Result::ERROR_INITIALIZATION_FAILED,
        };
    let res = fp_create_dev(physical_device, p_create_info, p_allocator, p_device);
    if res != vk::Result::SUCCESS {
        return res;
    }

    let dev_handle = *p_device;
    let dev = ash::Device::load_with(
        |name| {
            next_gdpa(dev_handle, name.as_ptr())
                .map(|f| f as *const c_void)
                .unwrap_or(ptr::null())
        },
        dev_handle,
    );

    let dkey = dispatch_key(dev_handle);
    let data = DeviceData {
        instance_key: ikey,
        pdev: physical_device,
        device_handle: dev_handle,
        dev,
        next_gdpa,
        compute_families,
        api_version,
        mem_props,
        queue_families: HashMap::new(),
        swapchains: HashMap::new(),
        pfn_destroy_device: next_gdpa(dev_handle, c"vkDestroyDevice".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnDestroyDevice>(f)),
        pfn_get_device_queue: next_gdpa(dev_handle, c"vkGetDeviceQueue".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnGetDeviceQueue>(f)),
        pfn_get_device_queue2: next_gdpa(dev_handle, c"vkGetDeviceQueue2".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnGetDeviceQueue2>(f)),
        pfn_create_swapchain: next_gdpa(dev_handle, c"vkCreateSwapchainKHR".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnCreateSwapchainKHR>(f)),
        pfn_destroy_swapchain: next_gdpa(dev_handle, c"vkDestroySwapchainKHR".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnDestroySwapchainKHR>(f)),
        pfn_get_swapchain_images: next_gdpa(dev_handle, c"vkGetSwapchainImagesKHR".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnGetSwapchainImagesKHR>(f)),
        pfn_acquire_next_image: next_gdpa(dev_handle, c"vkAcquireNextImageKHR".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnAcquireNextImageKHR>(f)),
        pfn_queue_present: next_gdpa(dev_handle, c"vkQueuePresentKHR".as_ptr())
            .map(|f| std::mem::transmute::<_, PfnQueuePresentKHR>(f)),
    };
    state().lock().unwrap().devices.insert(dkey, data);
    vk::Result::SUCCESS
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_DestroyDevice(
    device: vk::Device,
    p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    let key = dispatch_key(device);
    let removed = {
        let mut g = state().lock().unwrap();
        g.queue_to_dev.retain(|_, v| *v != key);
        g.devices.remove(&key)
    };
    if let Some(mut dd) = removed {
        for (_, sc) in dd.swapchains.drain() {
            destroy_swapchain_data(&dd.dev, sc);
        }
        if let Some(f) = dd.pfn_destroy_device {
            f(device, p_allocator);
        }
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_GetDeviceQueue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    p_queue: *mut vk::Queue,
) {
    let dkey = dispatch_key(device);
    let f = {
        let g = state().lock().unwrap();
        g.devices.get(&dkey).and_then(|d| d.pfn_get_device_queue)
    };
    if let Some(fp) = f {
        fp(device, queue_family_index, queue_index, p_queue);
        if !p_queue.is_null() {
            let qraw = (*p_queue).as_raw();
            let mut g = state().lock().unwrap();
            g.queue_to_dev.insert(qraw, dkey);
            if let Some(dd) = g.devices.get_mut(&dkey) {
                dd.queue_families.insert(qraw, queue_family_index);
            }
        }
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_GetDeviceQueue2(
    device: vk::Device,
    p_queue_info: *const vk::DeviceQueueInfo2<'_>,
    p_queue: *mut vk::Queue,
) {
    let dkey = dispatch_key(device);
    let f = {
        let g = state().lock().unwrap();
        g.devices.get(&dkey).and_then(|d| d.pfn_get_device_queue2)
    };
    if let Some(fp) = f {
        fp(device, p_queue_info, p_queue);
        if !p_queue.is_null() && !p_queue_info.is_null() {
            let qraw = (*p_queue).as_raw();
            let fam = (*p_queue_info).queue_family_index;
            let mut g = state().lock().unwrap();
            g.queue_to_dev.insert(qraw, dkey);
            if let Some(dd) = g.devices.get_mut(&dkey) {
                dd.queue_families.insert(qraw, fam);
            }
        }
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_CreateSwapchainKHR(
    device: vk::Device,
    p_create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    p_allocator: *const vk::AllocationCallbacks<'_>,
    p_swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    let dkey = dispatch_key(device);
    let active = layer_enabled_for_process();
    let (fp_create, fp_get_imgs, pdev, api_ver, mem_props, comp_fams, pfn_caps, next_inst, next_gdpa) = {
        let g = state().lock().unwrap();
        let Some(dd) = g.devices.get(&dkey) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let id = g.instances.get(&dd.instance_key);
        (
            dd.pfn_create_swapchain,
            dd.pfn_get_swapchain_images,
            dd.pdev,
            dd.api_version,
            dd.mem_props,
            dd.compute_families.clone(),
            id.and_then(|x| x.pfn_get_surface_caps),
            id.map(|x| (x.handle, x.inst.clone(), x.next_gipa)),
            dd.next_gdpa,
        )
    };
    let Some(fp_create) = fp_create else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };

    let mut modified = *p_create_info;
    let mut can_transfer = false;
    if active && api_ver >= vk::API_VERSION_1_1 && !comp_fams.is_empty() {
        if let Some(fp_caps) = pfn_caps {
            let mut caps = vk::SurfaceCapabilitiesKHR::default();
            if fp_caps(pdev, modified.surface, &mut caps) == vk::Result::SUCCESS {
                let req_usage =
                    vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
                if caps.supported_usage_flags.contains(req_usage) {
                    modified.image_usage |= req_usage;
                    can_transfer = true;
                    let extra = modified.min_image_count.saturating_add(1);
                    modified.min_image_count = if caps.max_image_count > 0 {
                        extra.min(caps.max_image_count)
                    } else {
                        extra
                    };
                }
            }
        }
    }

    let res = fp_create(device, &modified, p_allocator, p_swapchain);
    if res != vk::Result::SUCCESS {
        return res;
    }

    if !active || !can_transfer || next_inst.is_none() || fp_get_imgs.is_none() {
        return vk::Result::SUCCESS;
    }
    let (inst_handle, inst, next_gipa) = next_inst.unwrap();
    let fp_get_imgs = fp_get_imgs.unwrap();
    let sc_handle = *p_swapchain;

    let mut img_count = 0u32;
    if fp_get_imgs(device, sc_handle, &mut img_count, ptr::null_mut()) != vk::Result::SUCCESS
        || img_count == 0
    {
        return vk::Result::SUCCESS;
    }
    let mut images = vec![vk::Image::null(); img_count as usize];
    if fp_get_imgs(device, sc_handle, &mut img_count, images.as_mut_ptr()) != vk::Result::SUCCESS {
        return vk::Result::SUCCESS;
    }

    let (work_format, use_blit) = choose_work_format(&inst, pdev, modified.image_format);
    let qfam = comp_fams[0];

    let mut g = state().lock().unwrap();
    let Some(dd) = g.devices.get_mut(&dkey) else {
        return vk::Result::SUCCESS;
    };

    let Ok(src_work) = create_work_image(
        &dd.dev,
        &mem_props,
        work_format,
        modified.image_extent,
        vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED,
    ) else {
        return vk::Result::SUCCESS;
    };
    let Ok(dst_work) = create_work_image(
        &dd.dev,
        &mem_props,
        work_format,
        modified.image_extent,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
    ) else {
        destroy_work_image(&dd.dev, src_work);
        return vk::Result::SUCCESS;
    };

    let pool_info = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
        .queue_family_index(qfam);
    let Ok(cmd_pool) = dd.dev.create_command_pool(&pool_info, None) else {
        destroy_work_image(&dd.dev, src_work);
        destroy_work_image(&dd.dev, dst_work);
        return vk::Result::SUCCESS;
    };
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
    let Ok(cmds) = dd.dev.allocate_command_buffers(&alloc_info) else {
        dd.dev.destroy_command_pool(cmd_pool, None);
        destroy_work_image(&dd.dev, src_work);
        destroy_work_image(&dd.dev, dst_work);
        return vk::Result::SUCCESS;
    };

    let mut slot_vec = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
    for &cmd in &cmds {
        let fence = dd
            .dev
            .create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
            .ok();
        let acq = dd.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok();
        let d_i = dd.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok();
        let d_r = dd.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ok();
        if let (Some(fence), Some(acquire_sem), Some(interp_done_sem), Some(real_ready_sem)) =
            (fence, acq, d_i, d_r)
        {
            slot_vec.push(FrameSlot {
                cmd,
                fence,
                acquire_sem,
                interp_done_sem,
                real_ready_sem,
            });
        } else {
            if let Some(x) = fence { dd.dev.destroy_fence(x, None); }
            if let Some(x) = acq { dd.dev.destroy_semaphore(x, None); }
            if let Some(x) = d_i { dd.dev.destroy_semaphore(x, None); }
            if let Some(x) = d_r { dd.dev.destroy_semaphore(x, None); }
            for s in slot_vec {
                dd.dev.destroy_semaphore(s.acquire_sem, None);
                dd.dev.destroy_semaphore(s.interp_done_sem, None);
                dd.dev.destroy_semaphore(s.real_ready_sem, None);
                dd.dev.destroy_fence(s.fence, None);
            }
            dd.dev.destroy_command_pool(cmd_pool, None);
            destroy_work_image(&dd.dev, src_work);
            destroy_work_image(&dd.dev, dst_work);
            return vk::Result::SUCCESS;
        }
    }
    let slots = [slot_vec[0], slot_vec[1], slot_vec[2]];

    let host_info = CedryuHostInfo {
        abi_version: CEDRYU_ABI_VERSION,
        instance: inst_handle,
        physical_device: pdev,
        device,
        compute_queue: vk::Queue::null(),
        compute_queue_family: qfam,
        ofa_queue: vk::Queue::null(),
        ofa_queue_family: qfam,
        max_width: modified.image_extent.width,
        max_height: modified.image_extent.height,
        requested_profile: 0,
        flow_scale: cfg_flow_scale(),
    };
    let cedryu_ctx = cedryu_create_with_loader(&host_info, next_gipa, next_gdpa);
    if cedryu_ctx.is_null() {
        for s in slots {
            dd.dev.destroy_semaphore(s.acquire_sem, None);
            dd.dev.destroy_semaphore(s.interp_done_sem, None);
            dd.dev.destroy_semaphore(s.real_ready_sem, None);
            dd.dev.destroy_fence(s.fence, None);
        }
        dd.dev.destroy_command_pool(cmd_pool, None);
        destroy_work_image(&dd.dev, src_work);
        destroy_work_image(&dd.dev, dst_work);
        return vk::Result::SUCCESS;
    }

    if debug_log() {
        eprintln!(
            "[cedryu-layer] Swapchain {}x{} fmt={:?} -> work={:?} (blit={}) imgs={} mode={:?}",
            modified.image_extent.width,
            modified.image_extent.height,
            modified.image_format,
            work_format,
            use_blit,
            images.len(),
            modified.present_mode
        );
    }

    dd.swapchains.insert(
        sc_handle.as_raw(),
        SwapchainData {
            extent: modified.image_extent,
            present_mode: modified.present_mode,
            use_blit,
            can_transfer,
            images,
            cmd_pool,
            slots,
            slot_idx: 0,
            src_work,
            dst_work,
            work_initialized: false,
            cedryu_ctx,
            present_ok: 0,
            present_fallback: 0,
            last_log_tp: std::time::Instant::now(),
            pacer: TriModePacer::new(PacerMode::VrrDualSpeed, 60.0, 28),
            last_present_tp: None,
            last_pace_us: 0,
            tel_last_tp: std::time::Instant::now(),
            tel_last_frames: 0,
        },
    );
    vk::Result::SUCCESS
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_DestroySwapchainKHR(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    let dkey = dispatch_key(device);
    let (removed, fp_destroy, dev_clone) = {
        let mut g = state().lock().unwrap();
        if let Some(dd) = g.devices.get_mut(&dkey) {
            (
                dd.swapchains.remove(&swapchain.as_raw()),
                dd.pfn_destroy_swapchain,
                Some(dd.dev.clone()),
            )
        } else {
            (None, None, None)
        }
    };
    if let (Some(sc), Some(dev)) = (removed, dev_clone) {
        destroy_swapchain_data(&dev, sc);
    }
    if let Some(fp) = fp_destroy {
        fp(device, swapchain, p_allocator);
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_GetSwapchainImagesKHR(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_swapchain_image_count: *mut u32,
    p_swapchain_images: *mut vk::Image,
) -> vk::Result {
    let fp = {
        let g = state().lock().unwrap();
        g.devices
            .get(&dispatch_key(device))
            .and_then(|d| d.pfn_get_swapchain_images)
    };
    if let Some(f) = fp {
        f(device, swapchain, p_swapchain_image_count, p_swapchain_images)
    } else {
        vk::Result::ERROR_INITIALIZATION_FAILED
    }
}

unsafe fn record_copy_or_blit(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    src: vk::Image,
    dst: vk::Image,
    extent: vk::Extent2D,
    use_blit: bool,
) {
    let sub = vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    };
    if use_blit {
        let region = vk::ImageBlit::default()
            .src_subresource(sub)
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D { x: extent.width as i32, y: extent.height as i32, z: 1 },
            ])
            .dst_subresource(sub)
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D { x: extent.width as i32, y: extent.height as i32, z: 1 },
            ]);
        dev.cmd_blit_image(
            cmd,
            src,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
            vk::Filter::NEAREST,
        );
    } else {
        let region = vk::ImageCopy::default()
            .src_subresource(sub)
            .dst_subresource(sub)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        dev.cmd_copy_image(
            cmd,
            src,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_QueuePresentKHR(
    queue: vk::Queue,
    p_present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let qraw = queue.as_raw();
    let pi = &*p_present_info;

    let Some(dkey) = ({ state().lock().unwrap().queue_to_dev.get(&qraw).copied() }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };

    let (fp_present, fp_acquire, dev_handle, dev, q_fam_ok, sc_opt) = {
        let mut g = state().lock().unwrap();
        let Some(dd) = g.devices.get_mut(&dkey) else {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        let qfam = dd.queue_families.get(&qraw).copied();
        let fp_p = dd.pfn_queue_present;
        let fp_a = dd.pfn_acquire_next_image;
        if pi.swapchain_count != 1 || pi.p_swapchains.is_null() || pi.p_image_indices.is_null() {
            (fp_p, fp_a, dd.device_handle, dd.dev.clone(), false, None)
        } else {
            let sc_raw = (*pi.p_swapchains).as_raw();
            let q_ok = qfam.map(|qf| dd.compute_families.contains(&qf)).unwrap_or(false);
            let sc_taken = if q_ok {
                dd.swapchains.remove(&sc_raw)
            } else {
                None
            };
            (fp_p, fp_a, dd.device_handle, dd.dev.clone(), q_ok, sc_taken)
        }
    };

    let Some(fp_present) = fp_present else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(mut sc) = sc_opt else {
        return fp_present(queue, p_present_info);
    };
    let sc_handle = *pi.p_swapchains;
    let put_back = |sc_val: SwapchainData| {
        if let Some(d) = state().lock().unwrap().devices.get_mut(&dkey) {
            d.swapchains.insert(sc_handle.as_raw(), sc_val);
        }
    };

    let Some(fp_acquire) = fp_acquire else {
        put_back(sc);
        return fp_present(queue, p_present_info);
    };

    let game_idx = *pi.p_image_indices as usize;
    if !sc.can_transfer || !q_fam_ok || game_idx >= sc.images.len() || sc.cedryu_ctx.is_null() {
        put_back(sc);
        return fp_present(queue, p_present_info);
    }

    let slot_i = sc.slot_idx;
    sc.slot_idx = (sc.slot_idx + 1) % MAX_FRAMES_IN_FLIGHT;
    let slot = sc.slots[slot_i];

    let _ = dev.wait_for_fences(&[slot.fence], true, 100_000_000);

    let mut interp_idx = 0u32;
    let acq_res = fp_acquire(
        dev_handle,
        sc_handle,
        50_000_000,
        slot.acquire_sem,
        vk::Fence::null(),
        &mut interp_idx,
    );
    if (acq_res != vk::Result::SUCCESS && acq_res != vk::Result::SUBOPTIMAL_KHR)
        || (interp_idx as usize) >= sc.images.len()
        || (interp_idx as usize) == game_idx
    {
        sc.present_fallback += 1;
        if debug_log() && sc.present_fallback <= 5 {
            eprintln!("[cedryu-layer] Fallback #{}: acq={:?} interp_idx={} game_idx={} imgs={}", sc.present_fallback, acq_res, interp_idx, game_idx, sc.images.len());
        }
        put_back(sc);
        return fp_present(queue, p_present_info);
    }

    let game_img = sc.images[game_idx];
    let interp_img = sc.images[interp_idx as usize];
    let _ = dev.reset_fences(&[slot.fence]);
    let _ = dev.reset_command_buffer(slot.cmd, vk::CommandBufferResetFlags::empty());

    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    let _ = dev.begin_command_buffer(slot.cmd, &begin);

    let src_old = if sc.work_initialized {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::UNDEFINED
    };
    let dst_old = if sc.work_initialized {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
    } else {
        vk::ImageLayout::UNDEFINED
    };

    let b_pre = [
        img_barrier_v1(
            game_img,
            vk::AccessFlags::MEMORY_READ,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        ),
        img_barrier_v1(
            sc.src_work.image,
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::TRANSFER_WRITE,
            src_old,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        ),
    ];
    dev.cmd_pipeline_barrier(
        slot.cmd,
        vk::PipelineStageFlags::ALL_COMMANDS,
        vk::PipelineStageFlags::TRANSFER,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &b_pre,
    );

    record_copy_or_blit(&dev, slot.cmd, game_img, sc.src_work.image, sc.extent, sc.use_blit);

    let b_mid = [
        img_barrier_v1(
            game_img,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::empty(),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
        ),
        img_barrier_v1(
            sc.src_work.image,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ),
        img_barrier_v1(
            sc.dst_work.image,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::SHADER_WRITE,
            dst_old,
            vk::ImageLayout::GENERAL,
        ),
    ];
    dev.cmd_pipeline_barrier(
        slot.cmd,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &b_mid,
    );

    let d_info = CedryuDispatchInfo {
        cmd: slot.cmd,
        src_image: sc.src_work.image,
        src_view: sc.src_work.view,
        dst_image: sc.dst_work.image,
        dst_view: sc.dst_work.view,
        src_width: sc.extent.width,
        src_height: sc.extent.height,
        dst_width: sc.extent.width,
        dst_height: sc.extent.height,
        alpha: if cfg_bypass() { 1.0 } else { 0.5 },
        is_new_frame: 1,
        mode: 0,
        color_profile: 0,
        paper_white_nits: 240.0,
        sharpness: cfg_sharpness(),
        flags: cfg_flags(),
    };
    let disp_res = cedryu_dispatch(sc.cedryu_ctx, &d_info);
    if debug_log() && disp_res != vk::Result::SUCCESS {
        eprintln!("[cedryu-layer] cedryu_dispatch failed: {:?}", disp_res);
    }
    sc.work_initialized = true;

    let b_copy_out = [
        img_barrier_v1(
            sc.dst_work.image,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        ),
        img_barrier_v1(
            interp_img,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        ),
    ];
    dev.cmd_pipeline_barrier(
        slot.cmd,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::PipelineStageFlags::TRANSFER,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &b_copy_out,
    );

    record_copy_or_blit(&dev, slot.cmd, sc.dst_work.image, interp_img, sc.extent, sc.use_blit);

    let b_done = [img_barrier_v1(
        interp_img,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::empty(),
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::PRESENT_SRC_KHR,
    )];
    dev.cmd_pipeline_barrier(
        slot.cmd,
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &b_done,
    );
    let _ = dev.end_command_buffer(slot.cmd);

    let mut wait_sems = Vec::with_capacity(pi.wait_semaphore_count as usize + 1);
    if !pi.p_wait_semaphores.is_null() && pi.wait_semaphore_count > 0 {
        wait_sems.extend_from_slice(std::slice::from_raw_parts(
            pi.p_wait_semaphores,
            pi.wait_semaphore_count as usize,
        ));
    }
    wait_sems.push(slot.acquire_sem);
    let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_sems.len()];
    let sig_sems = [slot.interp_done_sem, slot.real_ready_sem];
    let cmd_bufs = [slot.cmd];

    let submit = vk::SubmitInfo::default()
        .wait_semaphores(&wait_sems)
        .wait_dst_stage_mask(&wait_stages)
        .command_buffers(&cmd_bufs)
        .signal_semaphores(&sig_sems);
    let now_tp = std::time::Instant::now();
    let ema_us = if let Some(prev_tp) = sc.last_present_tp {
        let raw_us = now_tp.duration_since(prev_tp).as_secs_f64() * 1_000_000.0;
        let work_us = (raw_us - sc.last_pace_us as f64).max(1_000.0);
        sc.pacer.observe_game_frame_interval_us(work_us)
    } else {
        16_667.0
    };
    sc.last_present_tp = Some(now_tp);
    let need_pace = cfg_pacer_enabled()
        && (cfg_pace_all()
            || matches!(sc.present_mode, vk::PresentModeKHR::MAILBOX | vk::PresentModeKHR::IMMEDIATE));
    let pace_delay_us = if need_pace { (ema_us * 0.5).clamp(1_000.0, 25_000.0) as u64 } else { 0 };
    sc.last_pace_us = pace_delay_us;
    sc.pacer.refresh_power_mode(now_tp);
    let spin_us = sc.pacer.spin_window_us();

    let sub_res = dev.queue_submit(queue, &[submit], slot.fence);
    if sub_res.is_ok() {
        sc.present_ok += 1;
        if debug_log() && sc.present_ok % 60 == 0 {
            let dt = sc.last_log_tp.elapsed().as_secs_f64().max(1e-6);
            let real_fps = 60.0 / dt;
            eprintln!("[cedryu-layer] 2x Active | frames={} fallbacks={} | real={:.1} FPS -> out={:.1} FPS | pace={:.2}ms ({:?})", sc.present_ok, sc.present_fallback, real_fps, real_fps * 2.0, pace_delay_us as f64 / 1000.0, sc.present_mode);
            sc.last_log_tp = std::time::Instant::now();
        }
    } else {
        sc.present_fallback += 1;
        if debug_log() {
            eprintln!("[cedryu-layer] queue_submit err: {:?}", sub_res);
        }
    }
    publish_layer_telemetry(&mut sc, pace_delay_us);
    put_back(sc);

    if sub_res.is_err() {
        return fp_present(queue, p_present_info);
    }

    // Present #1: interpolated frame (strip caller pNext so present fences fire only on the real frame)
    let interp_wait = [slot.interp_done_sem];
    let sc_arr = [sc_handle];
    let idx_interp = [interp_idx];
    let mut pi_interp = vk::PresentInfoKHR::default()
        .wait_semaphores(&interp_wait)
        .swapchains(&sc_arr)
        .image_indices(&idx_interp);
    pi_interp.p_next = ptr::null();
    let _ = fp_present(queue, &pi_interp);
    pace_wait_us(pace_delay_us, spin_us);

    // Present #2: original real game frame
    let real_wait = [slot.real_ready_sem];
    let mut pi_real = vk::PresentInfoKHR::default()
        .wait_semaphores(&real_wait)
        .swapchains(&sc_arr);
    pi_real.p_next = pi.p_next;
    pi_real.p_image_indices = pi.p_image_indices;
    pi_real.p_results = pi.p_results;
    fp_present(queue, &pi_real)
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_GetInstanceProcAddr(
    instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    macro_rules! ret {
        ($fn_item:ident) => {
            return Some(std::mem::transmute::<*const (), unsafe extern "system" fn()>($fn_item as *const ()))
        };
    }
    match CStr::from_ptr(p_name).to_bytes() {
        b"vkGetInstanceProcAddr" => ret!(cedryu_GetInstanceProcAddr),
        b"vkCreateInstance" => ret!(cedryu_CreateInstance),
        b"vkDestroyInstance" => ret!(cedryu_DestroyInstance),
        b"vkEnumerateInstanceLayerProperties" => ret!(cedryu_EnumerateInstanceLayerProperties),
        b"vkEnumerateInstanceExtensionProperties" => ret!(cedryu_EnumerateInstanceExtensionProperties),
        b"vkEnumerateDeviceExtensionProperties" => ret!(cedryu_EnumerateDeviceExtensionProperties),
        b"vkCreateDevice" => ret!(cedryu_CreateDevice),
        b"vkGetDeviceProcAddr" => ret!(cedryu_GetDeviceProcAddr),
        b"vkCreateSwapchainKHR" => ret!(cedryu_CreateSwapchainKHR),
        b"vkDestroySwapchainKHR" => ret!(cedryu_DestroySwapchainKHR),
        b"vkGetSwapchainImagesKHR" => ret!(cedryu_GetSwapchainImagesKHR),
        b"vkQueuePresentKHR" => ret!(cedryu_QueuePresentKHR),
        _ => {}
    }
    if instance == vk::Instance::null() {
        return None;
    }
    let next = {
        let g = state().lock().unwrap();
        g.instances.get(&dispatch_key(instance)).map(|d| d.next_gipa)
    };
    next.and_then(|f| f(instance, p_name))
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_GetDeviceProcAddr(
    device: vk::Device,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if p_name.is_null() {
        return None;
    }
    macro_rules! ret {
        ($fn_item:ident) => {
            return Some(std::mem::transmute::<*const (), unsafe extern "system" fn()>($fn_item as *const ()))
        };
    }
    match CStr::from_ptr(p_name).to_bytes() {
        b"vkGetDeviceProcAddr" => ret!(cedryu_GetDeviceProcAddr),
        b"vkDestroyDevice" => ret!(cedryu_DestroyDevice),
        b"vkGetDeviceQueue" => ret!(cedryu_GetDeviceQueue),
        b"vkGetDeviceQueue2" => ret!(cedryu_GetDeviceQueue2),
        b"vkCreateSwapchainKHR" => ret!(cedryu_CreateSwapchainKHR),
        b"vkDestroySwapchainKHR" => ret!(cedryu_DestroySwapchainKHR),
        b"vkGetSwapchainImagesKHR" => ret!(cedryu_GetSwapchainImagesKHR),
        b"vkQueuePresentKHR" => ret!(cedryu_QueuePresentKHR),
        _ => {}
    }
    if device == vk::Device::null() {
        return None;
    }
    let next = {
        let g = state().lock().unwrap();
        g.devices.get(&dispatch_key(device)).map(|d| d.next_gdpa)
    };
    next.and_then(|f| f(device, p_name))
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_GetPhysicalDeviceProcAddr(
    instance: vk::Instance,
    p_name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if instance == vk::Instance::null() {
        return None;
    }
    let next = {
        let g = state().lock().unwrap();
        g.instances.get(&dispatch_key(instance)).and_then(|d| d.next_gpdpa)
    };
    next.and_then(|f| f(instance, p_name))
}

/// # Safety
/// Vulkan loader/runtime callback; caller must pass valid Vulkan handles and pointers per the Vulkan specification.
#[no_mangle]
pub unsafe extern "system" fn cedryu_NegotiateLoaderLayerInterfaceVersion(
    p_version_struct: *mut VkNegotiateLayerInterface,
) -> vk::Result {
    if p_version_struct.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let v = &mut *p_version_struct;
    if v.s_type != LAYER_NEGOTIATE_INTERFACE_STRUCT {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    if v.loader_layer_interface_version > CURRENT_LOADER_LAYER_INTERFACE_VERSION {
        v.loader_layer_interface_version = CURRENT_LOADER_LAYER_INTERFACE_VERSION;
    }
    v.pfn_get_instance_proc_addr = cedryu_GetInstanceProcAddr;
    v.pfn_get_device_proc_addr = cedryu_GetDeviceProcAddr;
    v.pfn_get_physical_device_proc_addr = Some(cedryu_GetPhysicalDeviceProcAddr);
    vk::Result::SUCCESS
}

fn layer_telemetry_shm() -> Option<&'static cedryu_ipc::TelemetryMmap> {
    static SHM: std::sync::OnceLock<Option<cedryu_ipc::TelemetryMmap>> =
        std::sync::OnceLock::new();
    SHM.get_or_init(|| cedryu_ipc::TelemetryMmap::open_rw().ok())
        .as_ref()
}

fn present_mode_to_u8(mode: vk::PresentModeKHR) -> u8 {
    match mode {
        vk::PresentModeKHR::IMMEDIATE => 0,
        vk::PresentModeKHR::MAILBOX => 1,
        vk::PresentModeKHR::FIFO => 2,
        vk::PresentModeKHR::FIFO_RELAXED => 3,
        _ => 255,
    }
}

fn publish_layer_telemetry(sc: &mut SwapchainData, pace_delay_us: u64) {
    let dt = sc.tel_last_tp.elapsed().as_secs_f64();
    let first = sc.tel_last_frames == 0 && sc.present_ok == 1;
    if !first && dt < 0.25 {
        return;
    }
    let Some(shm) = layer_telemetry_shm() else {
        return;
    };
    let delta = sc.present_ok.saturating_sub(sc.tel_last_frames);
    let real_fps = if delta == 0 || dt < 0.001 || (first && dt < 0.05) {
        0.0
    } else {
        delta as f64 / dt
    };
    sc.tel_last_tp = std::time::Instant::now();
    sc.tel_last_frames = sc.present_ok;

    let profile_id = unsafe { cedryu_active_profile(sc.cedryu_ctx) } as u8;
    let vram_kb = unsafe { cedryu_vram_kb(sc.cedryu_ctx) };
    let flow_scale_x100 =
        unsafe { cedryu_flow_scale_x100(sc.cedryu_ctx) }.min(u16::MAX as u32) as u16;
    let heartbeat_sec = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as u32)
        .unwrap_or(0);

    let mut snap = cedryu_ipc::TelemetrySnapshot {
        profile_id,
        multiplier: 2,
        flags: cedryu_ipc::TELEMETRY_FLAG_ACTIVE,
        src_fps_x10: (real_fps * 10.0).round().clamp(0.0, u32::MAX as f64) as u32,
        out_fps_x10: (real_fps * 20.0).round().clamp(0.0, u32::MAX as f64) as u32,
        vram_kb,
        ..cedryu_ipc::TelemetrySnapshot::default()
    };
    snap.set_ext(cedryu_ipc::ExtTelemetry {
        frames: sc.present_ok.min(u32::MAX as u64) as u32,
        fallbacks: sc.present_fallback.min(u32::MAX as u64) as u32,
        pace_delay_us: pace_delay_us.min(u32::MAX as u64) as u32,
        width: sc.extent.width.min(u16::MAX as u32) as u16,
        height: sc.extent.height.min(u16::MAX as u32) as u16,
        present_mode: present_mode_to_u8(sc.present_mode),
        blit: sc.use_blit,
        flow_scale_x100,
        heartbeat_sec,
    });
    shm.publish(&snap);
}
