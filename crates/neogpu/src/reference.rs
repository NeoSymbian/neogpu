// SPDX-License-Identifier: Apache-2.0
//! The CPU references the [`Compute`](crate::Compute) kernels must match bit for bit, copied from their sources (keep
//! them in step by hand): NEOGPUT compares against these on the phone, the host tests run the kernels' assembly on
//! them.
use crate::{Matrix, Rotation};

/// neoui `crates/neoui-render/src/layer.rs` `blend_row`, verbatim: each channel `(a * (256 - t) + b * t) >> 8`.
pub fn blend_row(dst: &mut [u32], a: &[u32], b: &[u32], t: u32) {
    let t = t.min(256);
    let s = 256 - t;
    for ((d, &a), &b) in dst.iter_mut().zip(a).zip(b) {
        let rb = ((a & 0x00ff_00ff) * s + (b & 0x00ff_00ff) * t) >> 8 & 0x00ff_00ff;
        let g = ((a & 0x0000_ff00) * s + (b & 0x0000_ff00) * t) >> 8 & 0x0000_ff00;
        *d = 0xff00_0000 | rb | g;
    }
}

/// Files `crates/neo-format-media/src/av/yuv.rs` `Colour::px`: one limited-range pixel, XRGB with X = 0.
pub fn yuv_px(m: Matrix, y: u8, u: u8, v: u8) -> u32 {
    let [rv, gu, gv, bu] = m.coeffs().map(|c| c as i32);
    let l = (i32::from(y) - 16) * 298 + 128;
    let (u, v) = (i32::from(u) - 128, i32::from(v) - 128);
    let r = (l + rv * v) >> 8;
    let g = (l - gu * u - gv * v) >> 8;
    let b = (l + bu * u) >> 8;
    (r.clamp(0, 255) as u32) << 16 | (g.clamp(0, 255) as u32) << 8 | b.clamp(0, 255) as u32
}

/// An NV12 picture into XRGB pixels at 1:1, chroma nearest (`yuv.rs` `draw` without scaling or turning).
#[allow(clippy::too_many_arguments)]
pub fn nv12_to_xrgb(
    m: Matrix,
    y: &[u8],
    y_pitch: usize,
    uv: &[u8],
    uv_pitch: usize,
    w: usize,
    h: usize,
    dst: &mut [u32],
    dst_stride: usize,
) {
    for r in 0..h {
        for c in 0..w {
            let at = (r / 2) * uv_pitch + (c / 2) * 2;
            dst[r * dst_stride + c] = yuv_px(m, y[r * y_pitch + c], uv[at], uv[at + 1]);
        }
    }
}

/// `src` (`w` × `h`) turned clockwise into `dst` (`h` × `w` for the quarter turns).
pub fn rotate(
    src: &[u32],
    src_stride: usize,
    w: usize,
    h: usize,
    dst: &mut [u32],
    dst_stride: usize,
    rot: Rotation,
) {
    for y in 0..h {
        for x in 0..w {
            let (dx, dy) = match rot {
                Rotation::Deg0 => (x, y),
                Rotation::Deg90 => (h - 1 - y, x),
                Rotation::Deg180 => (w - 1 - x, h - 1 - y),
                Rotation::Deg270 => (y, w - 1 - x),
            };
            dst[dy * dst_stride + dx] = src[y * src_stride + x];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_ends_and_middle() {
        let (a, b) = ([0x0010_2030u32], [0x00f0_e0d0u32]);
        let mut d = [0];
        blend_row(&mut d, &a, &b, 0);
        assert_eq!(d[0], 0xff10_2030);
        blend_row(&mut d, &a, &b, 256);
        assert_eq!(d[0], 0xfff0_e0d0);
        blend_row(&mut d, &a, &b, 128);
        assert_eq!(d[0], 0xff80_8080);
    }

    #[test]
    fn yuv_black_white_red() {
        assert_eq!(yuv_px(Matrix::Bt601, 16, 128, 128), 0);
        assert_eq!(yuv_px(Matrix::Bt601, 235, 128, 128), 0x00ff_ffff);
        // BT.601 red: Y 81, U 90, V 240
        assert_eq!(yuv_px(Matrix::Bt601, 81, 90, 240), 0x00ff_0000);
    }

    #[test]
    fn rotate_moves_the_top_left_corner_clockwise() {
        // 3 × 2, value = index
        let src: [u32; 6] = [0, 1, 2, 3, 4, 5];
        let mut d = [9u32; 6];
        rotate(&src, 3, 3, 2, &mut d, 2, Rotation::Deg90);
        assert_eq!(d, [3, 0, 4, 1, 5, 2]);
        rotate(&src, 3, 3, 2, &mut d, 3, Rotation::Deg180);
        assert_eq!(d, [5, 4, 3, 2, 1, 0]);
        rotate(&src, 3, 3, 2, &mut d, 2, Rotation::Deg270);
        assert_eq!(d, [2, 5, 1, 4, 0, 3]);
    }
}
