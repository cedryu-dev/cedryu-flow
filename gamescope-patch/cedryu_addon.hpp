// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include "cedryuflow.h"

namespace gamescope {

class CedryuAddon {
public:
    ~CedryuAddon() { shutdown(); }

    bool init(const CedryuHostInfo& base_info) {
        const char* enable_env = std::getenv("CEDRYU_ENABLE");
        if (!enable_env || std::strcmp(enable_env, "1") != 0) return false;

        const char* lib_path = std::getenv("CEDRYU_LIB_PATH");
        if (!lib_path || !*lib_path) lib_path = "libcedryuflow.so";

        m_handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
        if (!m_handle) return false;

        m_create   = reinterpret_cast<CreateFn>(dlsym(m_handle, "cedryu_create"));
        m_dispatch = reinterpret_cast<DispatchFn>(dlsym(m_handle, "cedryu_dispatch"));
        m_destroy  = reinterpret_cast<DestroyFn>(dlsym(m_handle, "cedryu_destroy"));
        if (!m_create || !m_dispatch || !m_destroy) { shutdown(); return false; }

        CedryuHostInfo info = base_info;
        info.abi_version = CEDRYU_ABI_VERSION;
        info.requested_profile = parse_profile_env();
        info.flow_scale = parse_float_env("CEDRYU_FLOW_SCALE", 0.0f);

        m_mode      = parse_mode_env();
        m_sharpness = parse_float_env("CEDRYU_SHARP", 0.15f);
        m_flags     = parse_flags_env();

        m_ctx = m_create(&info);
        if (!m_ctx) { shutdown(); return false; }
        m_last_new_frame_tp = std::chrono::steady_clock::now();
        return true;
    }

    bool is_active() const { return m_ctx != nullptr; }

    VkResult record_vblank(
        VkCommandBuffer cmd, uint64_t commit_id,
        VkImage src_image, VkImageView src_view, uint32_t src_w, uint32_t src_h,
        VkImage dst_image, VkImageView dst_view, uint32_t dst_w, uint32_t dst_h,
        CedryuColorProfile color_profile, float paper_white_nits = 240.0f
    ) {
        if (!m_ctx || !m_dispatch) return VK_ERROR_INITIALIZATION_FAILED;

        const auto now = std::chrono::steady_clock::now();
        const bool is_new = (commit_id != m_last_commit_id);
        float alpha = 0.0f;
        CedryuMode frame_mode = m_mode;

        if (is_new) {
            const float dt_ms = std::chrono::duration<float, std::milli>(now - m_last_new_frame_tp).count();
            if (dt_ms > 2.0f && dt_ms < 100.0f) {
                m_ema_frame_ms = (m_ema_frame_ms <= 0.0f) ? dt_ms : (m_ema_frame_ms * 0.85f + dt_ms * 0.15f);
            }
            m_last_new_frame_tp = now;
            m_last_commit_id = commit_id;
            alpha = (m_mode == CEDRYU_MODE_EXTRAPOLATE) ? 0.0f : 1.0f;
        } else {
            const float elapsed_ms = std::chrono::duration<float, std::milli>(now - m_last_new_frame_tp).count();
            const float denom = (m_ema_frame_ms > 4.0f) ? m_ema_frame_ms : 16.666f;
            const float raw_phase = elapsed_ms / denom;
            if (m_mode == CEDRYU_MODE_HYBRID_AUTO && raw_phase > 1.35f) {
                frame_mode = CEDRYU_MODE_EXTRAPOLATE;
                float ex = raw_phase - 1.0f;
                alpha = (ex > 0.65f) ? 0.65f : (ex < 0.05f ? 0.05f : ex);
            } else {
                alpha = (m_mode == CEDRYU_MODE_EXTRAPOLATE)
                            ? (raw_phase > 0.65f ? 0.65f : (raw_phase < 0.0f ? 0.0f : raw_phase))
                            : (raw_phase > 0.95f ? 0.95f : (raw_phase < 0.05f ? 0.05f : raw_phase));
            }
        }

        CedryuDispatchInfo desc{};
        desc.cmd = cmd;
        desc.src_image = src_image; desc.src_view = src_view;
        desc.dst_image = dst_image; desc.dst_view = dst_view;
        desc.src_width = src_w; desc.src_height = src_h;
        desc.dst_width = dst_w; desc.dst_height = dst_h;
        desc.alpha = alpha;
        desc.is_new_frame = is_new ? 1u : 0u;
        desc.mode = frame_mode;
        desc.color_profile = color_profile;
        desc.paper_white_nits = paper_white_nits;
        desc.sharpness = m_sharpness;
        desc.flags = m_flags;
        return m_dispatch(m_ctx, &desc);
    }

    void shutdown() {
        if (m_ctx && m_destroy) { m_destroy(m_ctx); m_ctx = nullptr; }
        if (m_handle) { dlclose(m_handle); m_handle = nullptr; }
        m_create = nullptr; m_dispatch = nullptr; m_destroy = nullptr;
    }

private:
    using CreateFn   = CedryuContext* (*)(const CedryuHostInfo*);
    using DispatchFn = VkResult (*)(CedryuContext*, const CedryuDispatchInfo*);
    using DestroyFn  = void (*)(CedryuContext*);

    static CedryuProfile parse_profile_env() {
        const char* p = std::getenv("CEDRYU_PROFILE");
        if (!p) return CEDRYU_PROFILE_AUTO;
        if (std::strcmp(p, "amd") == 0) return CEDRYU_PROFILE_AMD;
        if (std::strcmp(p, "nvidia") == 0) return CEDRYU_PROFILE_NVIDIA;
        if (std::strcmp(p, "intel") == 0) return CEDRYU_PROFILE_INTEL;
        if (std::strcmp(p, "universal") == 0) return CEDRYU_PROFILE_UNIVERSAL;
        return CEDRYU_PROFILE_AUTO;
    }

    static CedryuMode parse_mode_env() {
        const char* m = std::getenv("CEDRYU_MODE");
        if (!m) return CEDRYU_MODE_INTERPOLATE;
        if (std::strcmp(m, "extrap") == 0) return CEDRYU_MODE_EXTRAPOLATE;
        if (std::strcmp(m, "hybrid") == 0) return CEDRYU_MODE_HYBRID_AUTO;
        return CEDRYU_MODE_INTERPOLATE;
    }

    static float parse_float_env(const char* name, float fallback) {
        const char* v = std::getenv(name);
        if (!v || !*v) return fallback;
        char* end = nullptr;
        float parsed = std::strtof(v, &end);
        return (end != v) ? parsed : fallback;
    }

    static uint32_t parse_flags_env() {
        uint32_t f = CEDRYU_FLAG_NONE;
        if (const char* v = std::getenv("CEDRYU_OSD"); v && std::strcmp(v, "1") == 0) f |= CEDRYU_FLAG_OSD;
        if (const char* v = std::getenv("CEDRYU_DEBUG_FLOW"); v && std::strcmp(v, "1") == 0) f |= CEDRYU_FLAG_DEBUG_FLOW;
        if (const char* v = std::getenv("CEDRYU_DEBUG_HUD"); v && std::strcmp(v, "1") == 0) f |= CEDRYU_FLAG_DEBUG_HUD;
        return f;
    }

    void* m_handle = nullptr;
    CedryuContext* m_ctx = nullptr;
    CreateFn m_create = nullptr;
    DispatchFn m_dispatch = nullptr;
    DestroyFn m_destroy = nullptr;
    CedryuMode m_mode = CEDRYU_MODE_INTERPOLATE;
    float m_sharpness = 0.15f;
    uint32_t m_flags = CEDRYU_FLAG_NONE;
    uint64_t m_last_commit_id = UINT64_MAX;
    float m_ema_frame_ms = 16.666f;
    std::chrono::steady_clock::time_point m_last_new_frame_tp{};
};

} // namespace gamescope
