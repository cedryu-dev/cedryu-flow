// SPDX-License-Identifier: Apache-2.0
use ash::vk;
use cedryu_governor::{compute_fps_per_watt, PowerSampler};
use cedryuflow::{
    cedryu_active_profile, cedryu_create, cedryu_destroy, cedryu_dispatch, CedryuDispatchInfo,
    CedryuHostInfo, CEDRYU_ABI_VERSION,
};
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::time::Instant;

struct BenchConfig {
    profile: u32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    frames: u32,
    mode: u32,
    flow_scale: f32,
    alpha: f32,
    sharpness: f32,
    osd: bool,
    dump_ppm: bool,
    debug_flags: u32,
    out_ppm: String,
    input_files: Vec<String>,
}

fn parse_args() -> BenchConfig {
    let mut cfg = BenchConfig {
        profile: 0,
        src_w: 1920,
        src_h: 1080,
        dst_w: 0,
        dst_h: 0,
        frames: 60,
        mode: 0,
        flow_scale: 0.0,
        alpha: 0.5,
        sharpness: 0.15,
        osd: true,
        dump_ppm: false,
        debug_flags: 0,
        out_ppm: "cedryu_interp_05.ppm".to_string(),
        input_files: Vec::new(),
    };

    let mut in_f0: Option<String> = None;
    let mut in_f1: Option<String> = None;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" if i + 1 < args.len() => {
                i += 1;
                cfg.profile = match args[i].as_str() {
                    "amd" => 1,
                    "intel" => 4,
                    "nvidia" => 2,
                    "universal" => 3,
                    _ => 0,
                };
            }
            "--width" if i + 1 < args.len() => { i += 1; cfg.src_w = args[i].parse().unwrap_or(1920); }
            "--height" if i + 1 < args.len() => { i += 1; cfg.src_h = args[i].parse().unwrap_or(1080); }
            "--dst-width" if i + 1 < args.len() => { i += 1; cfg.dst_w = args[i].parse().unwrap_or(0); }
            "--dst-height" if i + 1 < args.len() => { i += 1; cfg.dst_h = args[i].parse().unwrap_or(0); }
            "--frames" if i + 1 < args.len() => { i += 1; cfg.frames = args[i].parse().unwrap_or(60); }
            "--flow-scale" if i + 1 < args.len() => { i += 1; cfg.flow_scale = args[i].parse().unwrap_or(0.0); }
            "--alpha" if i + 1 < args.len() => { i += 1; cfg.alpha = args[i].parse().unwrap_or(0.5); }
            "--sharpness" if i + 1 < args.len() => { i += 1; cfg.sharpness = args[i].parse().unwrap_or(0.30); }
            "--out-ppm" if i + 1 < args.len() => { i += 1; cfg.out_ppm = args[i].clone(); }
            "--input-f0" if i + 1 < args.len() => { i += 1; in_f0 = Some(args[i].clone()); }
            "--input-f1" if i + 1 < args.len() => { i += 1; in_f1 = Some(args[i].clone()); }
            "--input-seq" if i + 1 < args.len() => {
                i += 1;
                for p in args[i].split(',').filter(|s| !s.is_empty()) {
                    cfg.input_files.push(p.to_string());
                }
            }
            "--mode" if i + 1 < args.len() => {
                i += 1;
                cfg.mode = if args[i] == "extrap" { 1 } else { 0 };
            }
            "--no-osd" => cfg.osd = false,
            "--dump-ppm" => cfg.dump_ppm = true,
            "--debug-flow" => cfg.debug_flags |= 2,
            "--debug-hud" => cfg.debug_flags |= 4,
            _ => {}
        }
        i += 1;
    }

    if cfg.input_files.is_empty() {
        if let (Some(f0), Some(f1)) = (in_f0, in_f1) {
            cfg.input_files.push(f0);
            cfg.input_files.push(f1);
        }
    }
    cfg
}

fn read_ppm_rgba(path: &str) -> (u32, u32, Vec<u8>) {
    let data = fs::read(path).unwrap_or_else(|e| panic!("Failed to read PPM {path}: {e}"));
    let mut pos = 0usize;
    let mut tokens: Vec<String> = Vec::with_capacity(4);
    while tokens.len() < 4 {
        while pos < data.len() {
            if data[pos] == b'#' {
                while pos < data.len() && data[pos] != b'\n' {
                    pos += 1;
                }
            } else if data[pos].is_ascii_whitespace() {
                pos += 1;
            } else {
                break;
            }
        }
        let start = pos;
        while pos < data.len() && !data[pos].is_ascii_whitespace() && data[pos] != b'#' {
            pos += 1;
        }
        assert!(pos > start, "Invalid PPM header in {path}");
        tokens.push(String::from_utf8_lossy(&data[start..pos]).into_owned());
    }
    assert_eq!(tokens[0], "P6", "Only binary P6 PPM is supported: {path}");
    let w: u32 = tokens[1].parse().expect("Invalid PPM width");
    let h: u32 = tokens[2].parse().expect("Invalid PPM height");
    let maxv: u32 = tokens[3].parse().expect("Invalid PPM maxval");
    assert_eq!(maxv, 255, "Only 8-bit PPM (maxval=255) is supported: {path}");
    if pos < data.len() && data[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let expected_rgb = (w as usize) * (h as usize) * 3;
    let rgb = &data[pos..];
    assert!(
        rgb.len() >= expected_rgb,
        "Truncated PPM data in {path}: got {}, expected {}",
        rgb.len(),
        expected_rgb
    );
    let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for px in rgb[..expected_rgb].as_chunks::<3>().0 {
        rgba.push(px[0]);
        rgba.push(px[1]);
        rgba.push(px[2]);
        rgba.push(255);
    }
    (w, h, rgba)
}

fn generate_test_frame(w: u32, h: u32, shift_x: i32) -> Vec<u8> {
    let mut buf = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let sx = x as i32 - shift_x;
            let checker = (((sx >> 5) ^ (y as i32 >> 5)) & 1) != 0;
            let mut r = if checker { 48u8 } else { 28u8 };
            let mut g = ((y * 120) / h.max(1)) as u8 + 24;
            let mut b = if checker { 92u8 } else { 64u8 };

            let cx = (w as i32 / 2) + shift_x;
            let cy = h as i32 / 2;
            let dx = x as i32 - cx;
            let dy = y as i32 - cy;
            let rad = (h as i32 / 7).max(24);
            if dx * dx + dy * dy < rad * rad {
                r = 240;
                g = 150;
                b = 55;
            }

            if (40..280).contains(&x) && y >= h.saturating_sub(64) && y < h.saturating_sub(40) {
                r = 225;
                g = 45;
                b = 65;
            }

            buf[idx] = r;
            buf[idx + 1] = g;
            buf[idx + 2] = b;
            buf[idx + 3] = 255;
        }
    }
    buf
}

fn find_mem_type(instance: &ash::Instance, pdev: vk::PhysicalDevice, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
    let props = unsafe { instance.get_physical_device_memory_properties(pdev) };
    for i in 0..props.memory_type_count {
        if (bits & (1 << i)) != 0 && props.memory_types[i as usize].property_flags.contains(flags) {
            return i;
        }
    }
    panic!("No suitable memory type");
}

fn create_test_image(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    device: &ash::Device,
    w: u32,
    h: u32,
    usage: vk::ImageUsageFlags,
) -> (vk::Image, vk::DeviceMemory, vk::ImageView) {
    unsafe {
        let img = device
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
            .expect("create_image");
        let req = device.get_image_memory_requirements(img);
        let mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(find_mem_type(instance, pdev, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)),
                None,
            )
            .expect("allocate_memory");
        device.bind_image_memory(img, mem, 0).expect("bind_image_memory");
        let view = device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
            .expect("create_image_view");
        (img, mem, view)
    }
}

fn write_ppm(path: &str, w: u32, h: u32, rgba: &[u8]) {
    let mut f = File::create(path).expect("create ppm");
    writeln!(f, "P6\n{w} {h}\n255").unwrap();
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[0..3]);
    }
    f.write_all(&rgb).unwrap();
}

fn main() {
    let mut cfg = parse_args();
    let external_mode = !cfg.input_files.is_empty();
    let frame_buffers: Vec<Vec<u8>> = if external_mode {
        assert!(cfg.input_files.len() >= 2, "Need at least 2 input PPM frames");
        let mut loaded = Vec::with_capacity(cfg.input_files.len());
        for (idx, path) in cfg.input_files.iter().enumerate() {
            let (w, h, rgba) = read_ppm_rgba(path);
            if idx == 0 {
                cfg.src_w = w;
                cfg.src_h = h;
            } else {
                assert_eq!((w, h), (cfg.src_w, cfg.src_h), "PPM resolution mismatch in {path}");
            }
            loaded.push(rgba);
        }
        loaded
    } else {
        vec![
            generate_test_frame(cfg.src_w, cfg.src_h, -24),
            generate_test_frame(cfg.src_w, cfg.src_h, 0),
            generate_test_frame(cfg.src_w, cfg.src_h, 24),
        ]
    };
    if cfg.dst_w == 0 { cfg.dst_w = cfg.src_w; }
    if cfg.dst_h == 0 { cfg.dst_h = cfg.src_h; }

    println!("=== Cedryu Flow v{} Benchmark ({}) ===",
        env!("CARGO_PKG_VERSION"),
        if external_mode { format!("External {} frames", frame_buffers.len()) } else { "Built-in Smoke".to_string() }
    );

    unsafe {
        let entry = ash::Entry::load().expect("Failed to load Vulkan loader");
        let app_name = c"cedryu-bench";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app_info), None)
            .expect("create_instance failed");

        let pdevs = instance.enumerate_physical_devices().expect("enumerate_physical_devices");
        let pdev = *pdevs
            .iter()
            .max_by_key(|&&d| match instance.get_physical_device_properties(d).device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                _ => 1,
            })
            .expect("No Vulkan GPU found");

        let props = instance.get_physical_device_properties(pdev);
        let qfams = instance.get_physical_device_queue_family_properties(pdev);
        let (q_idx, q_props) = qfams
            .iter()
            .enumerate()
            .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .or_else(|| qfams.iter().enumerate().find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE)))
            .expect("No compute queue found");

        let mut features13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let prio = [1.0f32];
        let q_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(q_idx as u32)
            .queue_priorities(&prio)];
        let device = instance
            .create_device(
                pdev,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&q_ci)
                    .push_next(&mut features13),
                None,
            )
            .expect("create_device failed");

        let queue = device.get_device_queue(q_idx as u32, 0);
        let pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(q_idx as u32)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();

        let has_timestamps = q_props.timestamp_valid_bits > 0 && props.limits.timestamp_period > 0.0;
        let query_pool = if has_timestamps {
            Some(
                device
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(4),
                        None,
                    )
                    .unwrap(),
            )
        } else {
            None
        };

        let src_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let dst_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;

        let mut src_imgs = Vec::with_capacity(frame_buffers.len());
        for _ in 0..frame_buffers.len() {
            src_imgs.push(create_test_image(&instance, pdev, &device, cfg.src_w, cfg.src_h, src_usage));
        }
        let (dst_img, dst_mem, dst_view) = create_test_image(&instance, pdev, &device, cfg.dst_w, cfg.dst_h, dst_usage);

        let max_bytes = ((cfg.src_w * cfg.src_h).max(cfg.dst_w * cfg.dst_h) * 4) as vk::DeviceSize;
        let stg_buf = device
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(max_bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST),
                None,
            )
            .unwrap();
        let stg_req = device.get_buffer_memory_requirements(stg_buf);
        let stg_mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(stg_req.size)
                    .memory_type_index(find_mem_type(
                        &instance, pdev, stg_req.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )),
                None,
            )
            .unwrap();
        device.bind_buffer_memory(stg_buf, stg_mem, 0).unwrap();
        let stg_ptr = device.map_memory(stg_mem, 0, max_bytes, vk::MemoryMapFlags::empty()).unwrap() as *mut u8;

        let upload = |img: vk::Image, data: &[u8]| {
            std::ptr::copy_nonoverlapping(data.as_ptr(), stg_ptr, data.len());
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            let b_dst = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(img)
                .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b_dst));
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: cfg.src_w, height: cfg.src_h, depth: 1 })];
            device.cmd_copy_buffer_to_image(cmd, stg_buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copy);
            let b_read = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(img)
                .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b_read));
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.reset_fences(&[fence]).unwrap();
        };

        for ((img, _, _), data) in src_imgs.iter().zip(frame_buffers.iter()) {
            upload(*img, data);
        }

        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
        let b_out = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(dst_img)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b_out));
        device.end_command_buffer(cmd).unwrap();
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        device.reset_fences(&[fence]).unwrap();

        let host = CedryuHostInfo {
            abi_version: CEDRYU_ABI_VERSION,
            instance: instance.handle(),
            physical_device: pdev,
            device: device.handle(),
            compute_queue: queue,
            compute_queue_family: q_idx as u32,
            ofa_queue: vk::Queue::null(),
            ofa_queue_family: vk::QUEUE_FAMILY_IGNORED,
            max_width: cfg.src_w,
            max_height: cfg.src_h,
            requested_profile: cfg.profile,
            flow_scale: cfg.flow_scale,
        };
        let ctx = cedryu_create(&host);
        assert!(!ctx.is_null(), "cedryu_create returned null");

        let flags = (if cfg.osd { 1u32 } else { 0u32 }) | cfg.debug_flags;
        let run_step = |src_img, src_view, alpha: f32, is_new: u32| -> f64 {
            let t0 = Instant::now();
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            if let Some(qp) = query_pool {
                device.cmd_reset_query_pool(cmd, qp, 0, 2);
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
            }
            let d = CedryuDispatchInfo {
                cmd,
                src_image: src_img,
                src_view,
                dst_image: dst_img,
                dst_view,
                src_width: cfg.src_w,
                src_height: cfg.src_h,
                dst_width: cfg.dst_w,
                dst_height: cfg.dst_h,
                alpha,
                is_new_frame: is_new,
                mode: cfg.mode,
                color_profile: 0,
                paper_white_nits: 240.0,
                sharpness: cfg.sharpness,
                flags,
            };
            let res = cedryu_dispatch(ctx, &d);
            assert_eq!(res, vk::Result::SUCCESS, "cedryu_dispatch failed: {res:?}");
            if let Some(qp) = query_pool {
                device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
            }
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.reset_fences(&[fence]).unwrap();

            if let Some(qp) = query_pool {
                let mut ts = [0u64; 2];
                device
                    .get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                    .unwrap();
                (ts[1].saturating_sub(ts[0]) as f64) * (props.limits.timestamp_period as f64) / 1_000_000.0
            } else {
                t0.elapsed().as_secs_f64() * 1000.0
            }
        };

        let readback_and_save = |out_path: &str| {
            device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            let b_src = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(dst_img)
                .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b_src));
            let copy = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: cfg.dst_w, height: cfg.dst_h, depth: 1 })];
            device.cmd_copy_image_to_buffer(cmd, dst_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stg_buf, &copy);
            let b_back = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(dst_img)
                .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b_back));
            device.end_command_buffer(cmd).unwrap();
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.reset_fences(&[fence]).unwrap();

            let out_slice = std::slice::from_raw_parts(stg_ptr, (cfg.dst_w * cfg.dst_h * 4) as usize);
            write_ppm(out_path, cfg.dst_w, cfg.dst_h, out_slice);
        };

        let key_alpha = if cfg.mode == 1 { 0.0 } else { 1.0 };

        // 外部序列模式：先在完全乾淨、無循環污染的狀態下依序送入所有影格並匯出中間幀
        if external_mode {
            for &(si, _, sv) in &src_imgs {
                run_step(si, sv, key_alpha, 1);
            }
            let &(last_img, _, last_view) = src_imgs.last().unwrap();
            run_step(last_img, last_view, cfg.alpha, 0);
            if cfg.dump_ppm {
                readback_and_save(&cfg.out_ppm);
                println!("Saved external interpolated PPM: {} (alpha={:.2})", cfg.out_ppm, cfg.alpha);
            }
        } else {
            for &(si, _, sv) in &src_imgs {
                run_step(si, sv, key_alpha, 1);
            }
        }

        if cfg.frames > 0 {
            let mut power_sampler = PowerSampler::discover();
            let _ = power_sampler.sample_watts(); // Prime RAPL energy counter
            let mut hwmon_w_sum = 0.0_f64;
            let mut hwmon_w_cnt = 0_u32;

            let mut sum_new_ms = 0.0;
            let mut sum_pass_ms = 0.0;
            let mut sum_interp_ms = 0.0;
            let n_src = src_imgs.len();
            for i in 0..cfg.frames {
                let (si, _, sv) = src_imgs[(i as usize) % n_src];
                sum_new_ms += run_step(si, sv, key_alpha, 1);
                sum_pass_ms += run_step(si, sv, key_alpha, 0);
                sum_interp_ms += run_step(si, sv, cfg.alpha, 0);
                if !power_sampler.is_rapl() && i % 10 == 0 {
                    if let Some(w) = power_sampler.sample_watts() {
                        hwmon_w_sum += f64::from(w);
                        hwmon_w_cnt += 1;
                    }
                }
            }
            let avg_watts: Option<f32> = if power_sampler.is_rapl() {
                power_sampler.sample_watts()
            } else {
                if let Some(w) = power_sampler.sample_watts() {
                    hwmon_w_sum += f64::from(w);
                    hwmon_w_cnt += 1;
                }
                if hwmon_w_cnt > 0 {
                    Some((hwmon_w_sum / f64::from(hwmon_w_cnt)) as f32)
                } else {
                    None
                }
            };

            let avg_new = sum_new_ms / cfg.frames as f64;
            let avg_pass = sum_pass_ms / cfg.frames as f64;
            let avg_interp = sum_interp_ms / cfg.frames as f64;
            let avg_pair_per_out = (avg_new + avg_interp) * 0.5;
            let pass12_ms = (avg_new - avg_pass).max(0.0);
            let max_fps = 1000.0 / avg_pair_per_out.max(0.01);

            println!(
                "Resolution : {}x{} -> {}x{} (Upscale: {})",
                cfg.src_w, cfg.src_h, cfg.dst_w, cfg.dst_h,
                if cfg.dst_w != cfg.src_w || cfg.dst_h != cfg.src_h { "Smart 2-Tier" } else { "OFF (Zero-Branch)" }
            );
            println!(
                "New Frame (Pass 1+2+3) : {:.3} ms  (Pass 1+2: {:.3} ms | Pass 3 Passthrough: {:.3} ms)",
                avg_new, pass12_ms, avg_pass
            );
            println!("VBlank Interp (Pass 3) : {:.3} ms", avg_interp);
            println!(
                "2x Avg GPU Cost / Out  : {:.3} ms  (Max Engine Throughput: {:.0} FPS)",
                avg_pair_per_out,
                max_fps
            );
            let sensor_name = power_sampler.source_name().unwrap_or("unknown");
            let active_profile = cedryu_active_profile(ctx);
            if let Some(w) = avg_watts {
                if power_sampler.is_rapl() && active_profile == 2 {
                    println!(
                        "Power / Efficiency     : N/A for dGPU ({:.2} W CPU/SoC only — excludes NVIDIA dGPU | sensor: {})",
                        w, sensor_name
                    );
                } else if power_sampler.is_rapl() && active_profile != 4 {
                    println!(
                        "Power / Efficiency     : {:.2} W CPU/SoC package only (dGPU excluded if discrete | sensor: {})",
                        w, sensor_name
                    );
                } else {
                    let fps_w = compute_fps_per_watt(max_fps as f32, w);
                    let scope = if power_sampler.is_rapl() {
                        "SoC pkg incl. iGPU"
                    } else {
                        "device"
                    };
                    println!(
                        "Power / Efficiency     : {:.2} W  ({:.1} FPS/W max | {:.1} FPS/W @60 | {:.1} FPS/W @90 | sensor: {}, {})",
                        w,
                        fps_w,
                        compute_fps_per_watt(60.0, w),
                        compute_fps_per_watt(90.0, w),
                        sensor_name,
                        scope
                    );
                }
            } else {
                println!(
                    "Power / Efficiency     : N/A (sensor: {} — use sudo for Intel RAPL or unplug AC for BAT0)",
                    power_sampler.source_name().unwrap_or("none")
                );
            }
        }

        if cfg.dump_ppm && !external_mode {
            for _ in 0..2 {
                for &(si, _, sv) in &src_imgs {
                    run_step(si, sv, key_alpha, 1);
                }
            }
            let &(last_img, _, last_view) = src_imgs.last().unwrap();
            run_step(last_img, last_view, cfg.alpha, 0);
            readback_and_save(&cfg.out_ppm);
            write_ppm("cedryu_f1.ppm", cfg.src_w, cfg.src_h, &frame_buffers[1]);
            write_ppm("cedryu_f2.ppm", cfg.src_w, cfg.src_h, &frame_buffers[2]);
            println!("Saved PPM snapshots: cedryu_f1.ppm, cedryu_f2.ppm, {}", cfg.out_ppm);
        }

        cedryu_destroy(ctx);
        device.unmap_memory(stg_mem);
        device.destroy_buffer(stg_buf, None);
        device.free_memory(stg_mem, None);
        for (i, m, v) in src_imgs {
            device.destroy_image_view(v, None);
            device.destroy_image(i, None);
            device.free_memory(m, None);
        }
        device.destroy_image_view(dst_view, None);
        device.destroy_image(dst_img, None);
        device.free_memory(dst_mem, None);
        if let Some(qp) = query_pool { device.destroy_query_pool(qp, None); }
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        device.destroy_device(None);
        instance.destroy_instance(None);
    }
}
