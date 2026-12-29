// SPDX-License-Identifier: Apache-2.0
#ifndef CEDRYU_FLOW_H_
#define CEDRYU_FLOW_H_

#include <stddef.h>
#include <stdint.h>

#if defined(VK_VERSION_1_0)
/* Vulkan headers already included by host compositor. */
#elif defined(__has_include)
#  if __has_include(<vulkan/vulkan_core.h>)
#    include <vulkan/vulkan_core.h>
#  endif
#endif

#if !defined(VK_VERSION_1_0)
/* ABI-compatible Vulkan handle fallbacks when system vulkan-headers are absent. */
typedef struct VkInstance_T* VkInstance;
typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
typedef struct VkDevice_T* VkDevice;
typedef struct VkQueue_T* VkQueue;
typedef struct VkCommandBuffer_T* VkCommandBuffer;
#  if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || \
      defined(_M_X64) || defined(__aarch64__) || defined(__powerpc64__) || \
      (defined(__riscv) && __riscv_xlen == 64)
typedef struct VkImage_T* VkImage;
typedef struct VkImageView_T* VkImageView;
#  else
typedef uint64_t VkImage;
typedef uint64_t VkImageView;
#  endif
typedef int32_t VkFormat;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CEDRYU_FLOW_ABI_VERSION 1u

typedef struct CedryuContext CedryuContext;

typedef enum CedryuResult {
    CEDRYU_OK = 0,
    CEDRYU_STATUS_BYPASSED = 1,
    CEDRYU_ERR_INVALID_ARGUMENT = -1,
    CEDRYU_ERR_ABI_MISMATCH = -2,
    CEDRYU_ERR_UNSUPPORTED_FORMAT = -3,
    CEDRYU_ERR_OUT_OF_MEMORY = -4,
    CEDRYU_ERR_VULKAN_FAILURE = -5,
    CEDRYU_ERR_INTERNAL = -6
} CedryuResult;

typedef enum CedryuFlagBits {
    CEDRYU_FLAG_NONE = 0,
    CEDRYU_FLAG_HUD_MASK = (1 << 0),
    CEDRYU_FLAG_HDR10_PQ = (1 << 1),
    CEDRYU_FLAG_SCRGB_LINEAR = (1 << 2),
    CEDRYU_FLAG_MICRO_REFINER = (1 << 3),
    CEDRYU_FLAG_FORCE_PASSTHROUGH = (1 << 4),
    CEDRYU_FLAG_CAP_FLOW_480P = (1 << 5)
} CedryuFlagBits;

typedef uint32_t CedryuFlags;

typedef struct CedryuCreateInfo {
    uint32_t abi_version;
    uint32_t width;
    uint32_t height;
    VkFormat format;
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    uint32_t compute_queue_family_index;
    float flow_scale;
    CedryuFlags flags;
    uint32_t reserved;
} CedryuCreateInfo;

typedef struct CedryuFrameInputs {
    VkCommandBuffer cmd;
    VkImage prev_image;
    VkImageView prev_view;
    VkImage curr_image;
    VkImageView curr_view;
    VkImage hud_mask_image;
    VkImageView hud_mask_view;
    VkImage output_image;
    VkImageView output_view;
    uint64_t frame_delta_us;
    float alpha;
    CedryuFlags flags;
} CedryuFrameInputs;

typedef struct CedryuTelemetry {
    uint64_t vram_allocated_bytes;
    uint32_t last_gpu_time_us;
    float scene_cut_sad;
    uint32_t last_frame_bypassed;
    uint32_t active_flow_width;
    uint32_t active_flow_height;
    uint32_t reserved;
} CedryuTelemetry;

uint32_t cedryu_flow_abi_version(void);

CedryuResult cedryu_context_create(
    const CedryuCreateInfo* create_info,
    CedryuContext** out_ctx
);

CedryuResult cedryu_context_resize(
    CedryuContext* ctx,
    uint32_t width,
    uint32_t height,
    VkFormat format
);

CedryuResult cedryu_record_interpolate(
    CedryuContext* ctx,
    const CedryuFrameInputs* inputs
);

CedryuResult cedryu_get_telemetry(
    const CedryuContext* ctx,
    CedryuTelemetry* out_telemetry
);

void cedryu_context_destroy(CedryuContext* ctx);

#ifdef __cplusplus
}
#endif

#endif /* CEDRYU_FLOW_H_ */
