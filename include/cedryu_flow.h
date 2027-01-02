/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Cedryu Flow Headless Vulkan C-ABI for Compositors (Gamescope / ScopeFlow KMS)
 *
 * Pre-Composite Integration Pattern inside gamescope (`steamcompmgr`):
 *   1. Import the primary game surface (`wlr_dmabuf_attributes`) into a VkImage/VkImageView.
 *   2. Before compositing Steam Overlay / QAM / MangoHud planes, record `cedryu_record_interpolate`
 *      on the game plane only (`CEDRYU_FLAG_ADAPTIVE_QOS` enables GPU-timestamp dynamic Pass 7B tile caps).
 *   3. Composite unwarped UI planes on top and submit atomic DRM/KMS flip on the VBlank timeline.
 */
#ifndef CEDRYU_FLOW_H_
#define CEDRYU_FLOW_H_

#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CEDRYU_ABI_VERSION 1u

#define CEDRYU_FLAG_NONE              0u
#define CEDRYU_FLAG_HUD_MASK          (1u << 0)
#define CEDRYU_FLAG_HDR10_PQ          (1u << 1)
#define CEDRYU_FLAG_SCRGB_LINEAR      (1u << 2)
#define CEDRYU_FLAG_MICRO_REFINER     (1u << 3)
#define CEDRYU_FLAG_FORCE_PASSTHROUGH (1u << 4)
#define CEDRYU_FLAG_CAP_FLOW_480P     (1u << 5)
#define CEDRYU_FLAG_ADAPTIVE_QOS      (1u << 6)

typedef enum CedryuResult {
    CEDRYU_OK                      =  0,
    CEDRYU_STATUS_BYPASSED         =  1,
    CEDRYU_ERR_INVALID_ARGUMENT    = -1,
    CEDRYU_ERR_ABI_MISMATCH        = -2,
    CEDRYU_ERR_UNSUPPORTED_FORMAT  = -3,
    CEDRYU_ERR_OUT_OF_MEMORY       = -4,
    CEDRYU_ERR_VULKAN_FAILURE      = -5,
    CEDRYU_ERR_INTERNAL            = -6
} CedryuResult;

typedef struct CedryuContext CedryuContext;

/* Exact 56-byte layout on 64-bit targets (verified by headless_abi_tests) */
typedef struct CedryuCreateInfo {
    uint32_t         abi_version;
    uint32_t         width;
    uint32_t         height;
    VkFormat         format;
    VkInstance       instance;
    VkPhysicalDevice physical_device;
    VkDevice         device;
    uint32_t         compute_queue_family_index;
    float            flow_scale;
    uint32_t         flags;
    uint32_t         reserved;
} CedryuCreateInfo;

/* Exact 88-byte layout on 64-bit targets (verified by headless_abi_tests) */
typedef struct CedryuFrameInputs {
    VkCommandBuffer cmd;
    VkImage         prev_image;
    VkImageView     prev_view;
    VkImage         curr_image;
    VkImageView     curr_view;
    VkImage         hud_mask_image;
    VkImageView     hud_mask_view;
    VkImage         output_image;
    VkImageView     output_view;
    uint64_t        frame_delta_us;
    float           alpha;
    uint32_t        flags;
} CedryuFrameInputs;

/* Exact 32-byte layout on 64-bit targets; `qos_and_tile_cap` packs (qos_gear & 0xFFFF) | (tile_cap << 16) */
typedef struct CedryuTelemetry {
    uint64_t vram_allocated_bytes;
    uint32_t last_gpu_time_us;
    float    scene_cut_sad;
    uint32_t last_frame_bypassed;
    uint32_t active_flow_width;
    uint32_t active_flow_height;
    uint32_t qos_and_tile_cap;
} CedryuTelemetry;

uint32_t     cedryu_flow_abi_version(void);
CedryuResult cedryu_context_create(const CedryuCreateInfo* create_info, CedryuContext** out_ctx);
CedryuResult cedryu_context_resize(CedryuContext* ctx, uint32_t width, uint32_t height, VkFormat format);
CedryuResult cedryu_record_interpolate(CedryuContext* ctx, const CedryuFrameInputs* inputs);
CedryuResult cedryu_get_telemetry(const CedryuContext* ctx, CedryuTelemetry* out_telemetry);
void         cedryu_context_destroy(CedryuContext* ctx);

#ifdef __cplusplus
}
#endif

#endif /* CEDRYU_FLOW_H_ */
