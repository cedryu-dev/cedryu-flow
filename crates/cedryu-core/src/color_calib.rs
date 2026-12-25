// SPDX-License-Identifier: Apache-2.0

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorProfile {
    SdrSrgb  = 0,
    Hdr10Pq  = 1,
    HdrScRgb = 2,
}

/// Unit-calibrated linear soft-knee white point preventing scRGB 80x over-compression.
pub fn calibrated_soft_knee_white(color: ColorProfile, paper_white_nits: f32) -> f32 {
    let target_nits = (paper_white_nits * 4.0).max(800.0);
    match color {
        ColorProfile::SdrSrgb  => 1.0,
        ColorProfile::Hdr10Pq  => target_nits / 100.0,
        ColorProfile::HdrScRgb => target_nits / 80.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrgb_and_pq_soft_knee_units_calibrated() {
        assert!((calibrated_soft_knee_white(ColorProfile::HdrScRgb, 240.0) - 12.0).abs() < 1e-4);
        assert!((calibrated_soft_knee_white(ColorProfile::Hdr10Pq, 240.0) - 9.6).abs() < 1e-4);
    }
}
