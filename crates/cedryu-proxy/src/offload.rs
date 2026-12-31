// SPDX-License-Identifier: Apache-2.0
//! Cross-GPU offload planner (`dGPU renders game -> iGPU/secondary GPU runs CNFG`).
//! Reuses Linux DMA-BUF modifier negotiation (`x11::negotiate_optimus_transfer`) and
//! Windows DXGI Shared NT Handle (`win32::VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT`).

use crate::display::TransferPath;
use crate::win32::VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
use crate::x11::{negotiate_optimus_transfer, OptimusNegotiation};

pub const VENDOR_AMD: u16 = 0x1002;
pub const VENDOR_NVIDIA: u16 = 0x10DE;
pub const VENDOR_INTEL: u16 = 0x8086;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuRole {
    Discrete,
    Integrated,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuCandidate {
    pub pci_id: String,
    pub name: String,
    pub vendor_id: u16,
    pub role: GpuRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossGpuTransport {
    SingleGpuDirect,
    LinuxDmaBuf(TransferPath),
    Win32SharedNtHandle { vk_handle_type: u32 },
}

impl CrossGpuTransport {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SingleGpuDirect => "single_gpu_direct",
            Self::LinuxDmaBuf(TransferPath::ZeroCopyNative { .. }) => "linux_dmabuf_zero_copy",
            Self::LinuxDmaBuf(TransferPath::LinearDmaBufFallback) => "linux_dmabuf_linear",
            Self::LinuxDmaBuf(TransferPath::HostStagingRingFallback) => "linux_host_staging",
            Self::Win32SharedNtHandle { .. } => "win32_shared_nt_handle",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossGpuOffloadPlan {
    pub enabled: bool,
    pub multi_gpu_available: bool,
    pub render_gpu: Option<GpuCandidate>,
    pub cnfg_gpu: Option<GpuCandidate>,
    pub transport: CrossGpuTransport,
}

fn classify_gpu_role(vendor_id: u16, name: &str) -> GpuRole {
    let lower = name.to_ascii_lowercase();
    match vendor_id {
        VENDOR_NVIDIA => GpuRole::Discrete,
        VENDOR_INTEL => {
            let is_discrete_arc = lower.contains("arc")
                && !lower.contains("uhd")
                && !lower.contains("iris")
                && !lower.contains("integrated");
            if is_discrete_arc {
                GpuRole::Discrete
            } else {
                GpuRole::Integrated
            }
        }
        VENDOR_AMD => {
            let is_apu = lower.contains("radeon graphics")
                || lower.contains("680m")
                || lower.contains("780m")
                || lower.contains("880m")
                || lower.contains("890m")
                || lower.contains("vega")
                || lower.contains("vangogh")
                || lower.contains("rembrandt")
                || lower.contains("phoenix")
                || lower.contains("strix")
                || lower.contains("raphael")
                || lower.contains("apu");
            if is_apu {
                GpuRole::Integrated
            } else {
                GpuRole::Discrete
            }
        }
        _ => GpuRole::Unknown,
    }
}

/// Parse a `VID:DID [Device Name]` GPU descriptor string (matching `cedryud::server::detect_gpus`).
pub fn parse_gpu_entry(entry: &str) -> Option<GpuCandidate> {
    let trimmed = entry.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (id_part, name_part) = match trimmed.split_once(char::is_whitespace) {
        Some((id, rest)) => (id.trim(), rest.trim()),
        None => (trimmed, ""),
    };
    let (vid_str, did_str) = id_part.split_once(':')?;
    if vid_str.len() != 4 || did_str.len() != 4 {
        return None;
    }
    let vendor_id = u16::from_str_radix(vid_str, 16).ok()?;
    let _device_id = u16::from_str_radix(did_str, 16).ok()?;
    let pci_id = id_part.to_ascii_lowercase();
    let role = classify_gpu_role(vendor_id, name_part);
    Some(GpuCandidate {
        pci_id,
        name: name_part.to_string(),
        vendor_id,
        role,
    })
}

fn matches_selector(gpu: &GpuCandidate, selector: &str) -> bool {
    let sel = selector.trim().to_ascii_lowercase();
    if sel.is_empty() || sel == "auto" {
        return false;
    }
    match sel.as_str() {
        "nvidia" => gpu.vendor_id == VENDOR_NVIDIA,
        "amd" => gpu.vendor_id == VENDOR_AMD,
        "intel" => gpu.vendor_id == VENDOR_INTEL,
        other => gpu.pci_id == other,
    }
}

/// Resolve cross-GPU offload topology (`dGPU -> iGPU`) from detected Vulkan GPU entries.
pub fn plan_cross_gpu_offload(
    gpu_entries: &[String],
    requested_offload: bool,
    preferred_render: Option<&str>,
    preferred_cnfg: Option<&str>,
    is_windows: bool,
) -> CrossGpuOffloadPlan {
    let mut gpus: Vec<GpuCandidate> = Vec::new();
    for raw in gpu_entries {
        if let Some(cand) = parse_gpu_entry(raw) {
            if !gpus.iter().any(|g| g.pci_id == cand.pci_id) {
                gpus.push(cand);
            }
        }
    }

    let multi_gpu_available = gpus.len() >= 2;
    let render_gpu = preferred_render
        .and_then(|sel| gpus.iter().find(|g| matches_selector(g, sel)).cloned())
        .or_else(|| gpus.iter().find(|g| g.role == GpuRole::Discrete).cloned())
        .or_else(|| gpus.first().cloned());

    if !requested_offload || !multi_gpu_available {
        return CrossGpuOffloadPlan {
            enabled: false,
            multi_gpu_available,
            render_gpu,
            cnfg_gpu: None,
            transport: CrossGpuTransport::SingleGpuDirect,
        };
    }

    let render_id = render_gpu.as_ref().map(|g| g.pci_id.as_str()).unwrap_or("");
    let cnfg_gpu = preferred_cnfg
        .and_then(|sel| {
            gpus.iter()
                .find(|g| g.pci_id != render_id && matches_selector(g, sel))
                .cloned()
        })
        .or_else(|| {
            gpus.iter()
                .find(|g| g.pci_id != render_id && g.role == GpuRole::Integrated)
                .cloned()
        })
        .or_else(|| gpus.iter().find(|g| g.pci_id != render_id).cloned());

    if cnfg_gpu.is_none() {
        return CrossGpuOffloadPlan {
            enabled: false,
            multi_gpu_available,
            render_gpu,
            cnfg_gpu: None,
            transport: CrossGpuTransport::SingleGpuDirect,
        };
    }

    let transport = if is_windows {
        CrossGpuTransport::Win32SharedNtHandle {
            vk_handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT,
        }
    } else {
        CrossGpuTransport::LinuxDmaBuf(TransferPath::LinearDmaBufFallback)
    };

    CrossGpuOffloadPlan {
        enabled: true,
        multi_gpu_available,
        render_gpu,
        cnfg_gpu,
        transport,
    }
}

/// Negotiate the exact Linux DMA-BUF transfer path between `render_gpu` and `cnfg_gpu`.
pub fn negotiate_linux_offload_transport(
    src_modifier: u64,
    cnfg_gpu_supported_modifiers: &[u64],
    fd_memory_type_bits: u32,
    image_memory_type_bits: u32,
) -> (CrossGpuTransport, OptimusNegotiation) {
    let neg = negotiate_optimus_transfer(
        src_modifier,
        cnfg_gpu_supported_modifiers,
        fd_memory_type_bits,
        image_memory_type_bits,
    );
    (CrossGpuTransport::LinuxDmaBuf(neg.transfer_path), neg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x11::DRM_FORMAT_MOD_LINEAR;

    #[test]
    fn single_gpu_keeps_offload_disabled() {
        let gpus = vec!["10de:2684 NVIDIA GeForce RTX 4090".to_string()];
        let plan = plan_cross_gpu_offload(&gpus, true, None, None, false);
        assert!(!plan.enabled);
        assert!(!plan.multi_gpu_available);
        assert_eq!(plan.transport, CrossGpuTransport::SingleGpuDirect);
        assert_eq!(
            plan.render_gpu.as_ref().map(|g| g.pci_id.as_str()),
            Some("10de:2684")
        );
        assert!(plan.cnfg_gpu.is_none());
    }

    #[test]
    fn dual_gpu_routes_dgpu_render_to_igpu_cnfg_across_platforms() {
        let gpus = vec![
            "8086:a780 Intel(R) UHD Graphics".to_string(),
            "10de:2704 NVIDIA GeForce RTX 4080".to_string(),
        ];

        let linux_plan = plan_cross_gpu_offload(&gpus, true, None, None, false);
        assert!(linux_plan.enabled);
        assert!(linux_plan.multi_gpu_available);
        assert_eq!(
            linux_plan.render_gpu.as_ref().map(|g| g.pci_id.as_str()),
            Some("10de:2704")
        );
        assert_eq!(
            linux_plan.cnfg_gpu.as_ref().map(|g| g.pci_id.as_str()),
            Some("8086:a780")
        );
        assert_eq!(linux_plan.transport.as_str(), "linux_dmabuf_linear");

        let win_plan = plan_cross_gpu_offload(&gpus, true, None, None, true);
        assert!(win_plan.enabled);
        assert_eq!(
            win_plan.transport,
            CrossGpuTransport::Win32SharedNtHandle {
                vk_handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT
            }
        );
    }

    #[test]
    fn linux_offload_negotiation_delegates_to_optimus_ladder() {
        let tiled = 0x0300_0000_0000_0010;
        let (tr_zero, neg_zero) = negotiate_linux_offload_transport(
            tiled,
            &[tiled, DRM_FORMAT_MOD_LINEAR],
            0b1111,
            0b0100,
        );
        assert_eq!(tr_zero.as_str(), "linux_dmabuf_zero_copy");
        assert_eq!(neg_zero.memory_type_bits, 0b0100);

        let (tr_stage, neg_stage) = negotiate_linux_offload_transport(
            tiled,
            &[DRM_FORMAT_MOD_LINEAR],
            0b0010,
            0b0100,
        );
        assert_eq!(tr_stage.as_str(), "linux_host_staging");
        assert_eq!(neg_stage.memory_type_bits, 0);
    }
}
