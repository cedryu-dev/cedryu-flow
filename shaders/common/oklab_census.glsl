// SPDX-License-Identifier: Apache-2.0
#ifndef CEDRYU_OKLAB_CENSUS_GLSL
#define CEDRYU_OKLAB_CENSUS_GLSL

vec3 pq_to_linear_nits_norm(vec3 pq) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 p = pow(clamp(pq, 0.0, 1.0), vec3(1.0 / m2));
    vec3 num = max(p - c1, 0.0);
    vec3 den = max(c2 - c3 * p, 1e-6);
    return pow(num / den, vec3(1.0 / m1)) * 125.0;
}

vec3 srgb_to_linear(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow(max((c + 0.055) / 1.055, 0.0), vec3(2.4));
    return mix(low, high, greaterThan(c, vec3(0.04045)));
}

vec3 rgb_to_oklab_safe(vec3 raw_rgb, uint color_profile, float s_white) {
    vec3 lin = raw_rgb;
    if (color_profile == 0u) {
        lin = srgb_to_linear(clamp(raw_rgb, 0.0, 1.0));
    } else if (color_profile == 1u) {
        lin = pq_to_linear_nits_norm(raw_rgb);
    }

    vec3 c_safe = max(lin, vec3(0.0));
    float m = max(c_safe.r, max(c_safe.g, c_safe.b));
    vec3 c_unit = (color_profile == 0u) ? c_safe : (c_safe / (m + max(s_white, 1.0)));

    float l  = 0.4122214708 * c_unit.r + 0.5363325363 * c_unit.g + 0.0514459929 * c_unit.b;
    float mm = 0.2119034982 * c_unit.r + 0.6806995451 * c_unit.g + 0.1073969566 * c_unit.b;
    float s  = 0.0883024619 * c_unit.r + 0.2817188376 * c_unit.g + 0.6299787005 * c_unit.b;

    float l_ = pow(max(l, 0.0), 1.0 / 3.0);
    float m_ = pow(max(mm, 0.0), 1.0 / 3.0);
    float s_ = pow(max(s, 0.0), 1.0 / 3.0);

    float L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
    float a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
    float b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;

    L = (color_profile == 0u) ? sqrt(clamp(L, 0.0, 1.0)) : clamp(L, 0.0, 1.0);
    return vec3(L, a, b);
}

uvec4 pack_oklab_census(vec3 lab, uint census8) {
    uint r = uint(round(clamp(lab.x, 0.0, 1.0) * 255.0));
    uint g = uint(round(clamp(lab.y * 1.25 + 0.5, 0.0, 1.0) * 255.0));
    uint b = uint(round(clamp(lab.z * 1.25 + 0.5, 0.0, 1.0) * 255.0));
    return uvec4(r, g, b, census8 & 0xFFu);
}

vec3 unpack_oklab(uvec4 p) {
    return vec3(
        float(p.r) * (1.0 / 255.0),
        (float(p.g) * (1.0 / 255.0) - 0.5) * 0.8,
        (float(p.b) * (1.0 / 255.0) - 0.5) * 0.8
    );
}

float feat_match_cost(uvec4 a, uvec4 b) {
    vec3 d = unpack_oklab(a) - unpack_oklab(b);
    float color_dist = sqrt(d.x * d.x + 0.5 * (d.y * d.y + d.z * d.z) + 1e-6);
    float hamming = float(bitCount((a.w ^ b.w) & 0xFFu));
    return color_dist + 0.035 * hamming;
}

// 5-Tap 硬體雙線性加速 Bicubic Catmull-Rom 升頻 (取代 12-Tap EASU，省下 58% 紋理頻寬並附防振鈴鉗位)
vec3 sample_catmull_rom_5tap(sampler2D tex, vec2 uv, vec2 src_size, vec2 inv_src_size) {
    vec2 pos = uv * src_size;
    vec2 tc = floor(pos - 0.5) + 0.5;
    vec2 f = pos - tc;
    vec2 f2 = f * f;
    vec2 f3 = f2 * f;

    vec2 w0 = f2 - 0.5 * (f3 + f);
    vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    vec2 w3 = 0.5 * (f3 - f2);
    vec2 w2 = 1.0 - w0 - w1 - w3;

    vec2 w12 = w1 + w2;
    vec2 tc0  = (tc - 1.0) * inv_src_size;
    vec2 tc3  = (tc + 2.0) * inv_src_size;
    vec2 tc12 = (tc + w2 / max(w12, vec2(1e-5))) * inv_src_size;

    vec3 s_top    = texture(tex, vec2(tc12.x, tc0.y)).rgb;
    vec3 s_left   = texture(tex, vec2(tc0.x,  tc12.y)).rgb;
    vec3 s_center = texture(tex, vec2(tc12.x, tc12.y)).rgb;
    vec3 s_right  = texture(tex, vec2(tc3.x,  tc12.y)).rgb;
    vec3 s_bottom = texture(tex, vec2(tc12.x, tc3.y)).rgb;

    float wt = w12.x * w0.y;
    float wl = w0.x  * w12.y;
    float wc = w12.x * w12.y;
    float wr = w3.x  * w12.y;
    float wb = w12.x * w3.y;

    vec3 res = (s_top * wt + s_left * wl + s_center * wc + s_right * wr + s_bottom * wb)
             / max(wt + wl + wc + wr + wb, 1e-5);

    vec3 c_min = min(min(s_center, s_left), min(s_right, min(s_top, s_bottom)));
    vec3 c_max = max(max(s_center, s_left), max(s_right, max(s_top, s_bottom)));
    return clamp(res, c_min, c_max);
}

#endif
