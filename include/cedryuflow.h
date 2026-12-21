// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CEDRYU_ABI_VERSION 1u

typedef struct CedryuContext CedryuContext;

typedef enum CedryuProfile {
    CEDRYU_PROFILE_AUTO      = 0,
    CEDRYU_PROFILE_AMD       = 1,
    CEDRYU_PROFILE_NVIDIA    = 2,
    CEDRYU_PROFILE_UNIVERSAL = 3,
    CEDRYU_PROFILE_INTEL     = 4,
} CedryuProfile;

typedef enum CedryuMode {
    CEDRYU_MODE_INTERPOLATE  = 0,
    CEDRYU_MODE_EXTRAPOLATE  = 1,
    CEDRYU_MODE_HYBRID_AUTO  = 2,
} CedryuMode;

typedef enum CedryuColorProfile {
    CEDRYU_COLOR_SDR      = 0,
    CEDRYU_COLOR_HDR10_PQ = 1,
    CEDRYU_COLOR_SCRGB    = 2,
} CedryuColorProfile;

typedef enum CedryuFlags {
    CEDRYU_FLAG_NONE       = 0u,
    CEDRYU_FLAG_OSD        = 1u << 0,
    CEDRYU_FLAG_DEBUG_FLOW = 1u << 1,
    CEDRYU_FLAG_DEBUG_HUD  = 1u << 2,
} CedryuFlags;

typedef struct CedryuHostInfo {
    uint32_t         abi_version;
    VkInstance       instance;
    VkPhysicalDevice physical_device;
    VkDevice         device;
    VkQueue          compute_queue;
    uint32_t         compute_queue_family;
    VkQueue          ofa_queue;
    uint32_t         ofa_queue_family;
    uint32_t         max_width;
    uint32_t         max_height;
    CedryuProfile    requested_profile;
    float            flow_scale;
} CedryuHostInfo;

typedef struct CedryuDispatchInfo {
    VkCommandBuffer    cmd;
    VkImage            src_image;
    VkImageView        src_view;
    VkImage            dst_image;
    VkImageView        dst_view;
    uint32_t           src_width;
    uint32_t           src_height;
    uint32_t           dst_width;
    uint32_t           dst_height;
    float              alpha;
    uint32_t           is_new_frame;
    CedryuMode         mode;
    CedryuColorProfile color_profile;
    float              paper_white_nits;
    float              sharpness;
    uint32_t           flags;
} CedryuDispatchInfo;

CedryuContext* cedryu_create(const CedryuHostInfo* info);
VkResult       cedryu_dispatch(CedryuContext* ctx, const CedryuDispatchInfo* desc);
uint32_t       cedryu_active_profile(const CedryuContext* ctx);
void           cedryu_destroy(CedryuContext* ctx);

#ifdef __cplusplus
}
#endif
