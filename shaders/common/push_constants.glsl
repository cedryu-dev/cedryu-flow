// SPDX-License-Identifier: Apache-2.0
#ifndef CEDRYU_PUSH_CONSTANTS_GLSL
#define CEDRYU_PUSH_CONSTANTS_GLSL

layout(std430, push_constant) uniform CedryuPC {
    uint  src_size_packed;     // 0..4
    uint  dst_size_packed;     // 4..8
    uint  flow_size_packed;    // 8..12
    float alpha;               // 12..16
    float hdr_soft_knee_white; // 16..20
    uint  sharp_hud_f16;       // 20..24
    uint  cut_div_f16;         // 24..28
    uint  input_vel_f16;       // 28..32
    uint  conf_smooth_f16;     // 32..36
    uint  frame_meta;          // 36..40
    uint  frame_index;         // 40..44
    uint  osd_telemetry_a;     // 44..48
    uint  osd_telemetry_b;     // 48..52
    uint  reserved_nes0;       // 52..56 (low 8b = QoS gear: 0/3=Quality, 2=Balanced, 1=Rescue)
    uint  reserved_nes1;       // 56..60
    uint  reserved_nes2;       // 60..64
} pc;

layout(std430, set = 0, binding = 2) buffer GlobalStatsSSBO {
    uint g_accum_diff;
    uint g_duplicate_cnt;
    uint g_flow_divergence;
    uint g_hud_coverage;
    uint g_saliency_x_sum;
    uint g_saliency_y_sum;
    uint g_saliency_weight;
    uint g_wg_count;
};

ivec2 unpack_u16x2(uint packed) {
    return ivec2(int(packed & 0xFFFFu), int(packed >> 16u));
}

uint pc_dup_streak()    { return pc.frame_meta & 0xFFu; }
uint pc_color_profile() { return (pc.frame_meta >> 8u) & 0xFu; }
uint pc_motion_mode()   { return (pc.frame_meta >> 12u) & 0xFu; }
uint pc_flags()         { return (pc.frame_meta >> 16u) & 0xFFFFu; }
uint pc_qos_gear()      { uint g = pc.reserved_nes0 & 0xFFu; return (g == 0u) ? 3u : g; }

const uint MODE_INTERPOLATE = 0u;
const uint MODE_EXTRAPOLATE = 1u;
const uint MODE_HYBRID_AUTO = 2u;

const uint FLAG_OSD        = 1u << 0;
const uint FLAG_DEBUG_FLOW = 1u << 1;
const uint FLAG_DEBUG_HUD  = 1u << 2;

#endif
