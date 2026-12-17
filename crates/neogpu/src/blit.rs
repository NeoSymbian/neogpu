// SPDX-License-Identifier: Apache-2.0
//! The a6xx 2D engine (`CP_BLIT` with `BLIT_OP_SCALE`) for linear surfaces: fills, copies and scaled copies.
//!
//! The register sequences follow Mesa's freedreno gallium driver (`src/gallium/drivers/freedreno/a6xx/
//! fd6_blitter.cc`, MIT) for a linear, single-sample, non-UBWC colour surface, with the chip quirks turnip applies
//! (`src/freedreno/vulkan/tu_clear_blit.cc` `r2d_*`). Each function below names the Mesa function it follows.
use crate::pm4::CmdBuf;
use adreno_regs::*;

/// The facts about one Adreno model that the 2D path depends on (Mesa `freedreno_devices.py`). One entry per
/// supported chip; a6xx gen1 A615 (the Pixel 3a XL) first, A630 (SDM845) later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chip {
    /// GMEM offset of the CCU colour cache when rendering to system memory: `num_ccu` ×
    /// `sysmem_per_ccu_depth_cache_size` (Mesa `fd6_calc_gmem_cache_offsets`, sysmem config).
    pub ccu_color_offset: u32,
    /// `blit_wfi_quirk`: a `CP_WAIT_FOR_IDLE` before every `CP_BLIT` (turnip `r2d_run`).
    pub blit_wfi: bool,
    /// `instr_cache_size`: how many 128-byte units of a compute kernel `CP_LOAD_STATE6` preloads.
    pub instr_cache_size: u32,
    /// `raw_magic_regs`: (register, value) pairs Mesa writes before any work (computerator `cs_restore_emit`).
    pub magic_raw: &'static [(u32, u32)],
}

impl Chip {
    /// Adreno 615/616/618/619: `a6xx_gen1`, one CCU, 64 KiB sysmem depth cache, `blit_wfi_quirk`.
    pub const A615: Chip = Chip {
        ccu_color_offset: 64 * 1024,
        blit_wfi: true,
        instr_cache_size: 64,
        magic_raw: &[
            (REG_A6XX_PC_MODE_CNTL, 0x1f),
            (REG_A6XX_PC_POWER_CNTL, 0),
            (REG_A6XX_VFD_POWER_CNTL, 0),
            (REG_A6XX_TPL1_DBG_ECO_CNTL, 0x0010_8000),
            (REG_A6XX_GRAS_DBG_ECO_CNTL, 0x0000_0880),
            (REG_A6XX_SP_CHICKEN_BITS, 0x0000_0430),
            (REG_A6XX_SP_DBG_ECO_CNTL, 0),
            (REG_A6XX_HLSQ_DBG_ECO_CNTL, 0x0008_0000),
            (REG_A6XX_VPC_DBG_ECO_CNTL, 0),
            (REG_A6XX_UCHE_UNKNOWN_0E12, 0x1),
            (REG_A6XX_RB_RBP_CNTL, 0x1),
            (REG_A6XX_RB_DBG_ECO_CNTL, 0x0410_0000),
        ],
    };
}

/// A linear pixel format, as Mesa maps the matching `PIPE_FORMAT_*` (`fd6_format_table.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// 32-bit `0xXXRRGGBB` words (`B8G8R8X8_UNORM`).
    Xrgb8888,
    /// 32-bit `0xAARRGGBB` words (`B8G8R8A8_UNORM`).
    Argb8888,
    /// 16-bit `RRRRRGGGGGGBBBBB` (`B5G6R5_UNORM`).
    Rgb565,
}

impl Format {
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Format::Xrgb8888 | Format::Argb8888 => 4,
            Format::Rgb565 => 2,
        }
    }

    /// The a6xx colour format. X8 is read as 8_8_8_8 like Mesa does (its alpha bytes come along on a copy).
    const fn fmt6(self) -> u32 {
        match self {
            Format::Xrgb8888 | Format::Argb8888 => FMT6_8_8_8_8_UNORM,
            Format::Rgb565 => FMT6_5_6_5_UNORM,
        }
    }

    /// All three are BGRA-ordered in memory: swap WXYZ.
    const fn swap(self) -> u32 {
        WXYZ
    }
}

/// A linear surface in GPU memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Surface {
    /// GPU address of pixel (0, 0); 64-byte aligned.
    pub iova: u64,
    /// Bytes per row; a multiple of 64.
    pub pitch: u32,
    pub w: u32,
    pub h: u32,
    pub format: Format,
}

/// A rectangle in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Why a blit was refused (nothing was appended).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlitError {
    /// A rectangle of width or height 0.
    EmptyRect,
    /// A rectangle not inside its surface.
    OutOfBounds,
    /// `iova` not 64-byte aligned, or `pitch` not a multiple of 64 or shorter than a row.
    Misaligned,
    /// Wider or taller than 16384 pixels, or a pitch of 2 MiB or more: beyond the 2D engine's fields.
    TooLarge,
    /// A format the operation doesn't take (the compute kernels: 32-bit pixels only).
    Format,
}

impl core::fmt::Display for BlitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            BlitError::EmptyRect => "empty rectangle",
            BlitError::OutOfBounds => "rectangle outside the surface",
            BlitError::Misaligned => "surface address or pitch misaligned",
            BlitError::TooLarge => "surface too large for the 2D engine",
            BlitError::Format => "pixel format not supported by this operation",
        })
    }
}

impl core::error::Error for BlitError {}

const MAX_DIM: u32 = 0x4000; // GRAS_A2D_DEST_TL/BR: 14-bit coordinates
const MAX_PITCH: u32 = 0x20_0000; // TPL1_A2D_SRC_TEXTURE_PITCH: 15 bits of pitch >> 6

pub(crate) fn check_surface(s: &Surface) -> Result<(), BlitError> {
    if s.w > MAX_DIM || s.h > MAX_DIM || s.pitch >= MAX_PITCH {
        return Err(BlitError::TooLarge);
    }
    if s.iova % 64 != 0 || s.pitch % 64 != 0 || s.pitch < s.w * s.format.bytes_per_pixel() {
        return Err(BlitError::Misaligned);
    }
    Ok(())
}

fn check_rect(s: &Surface, r: Rect) -> Result<(), BlitError> {
    check_surface(s)?;
    if r.w == 0 || r.h == 0 {
        return Err(BlitError::EmptyRect);
    }
    let inside = |p: u32, len: u32, max: u32| p.checked_add(len).is_some_and(|end| end <= max);
    if !inside(r.x, r.w, s.w) || !inside(r.y, r.h, s.h) {
        return Err(BlitError::OutOfBounds);
    }
    Ok(())
}

const fn lo(v: u64) -> u32 {
    v as u32
}

const fn hi(v: u64) -> u32 {
    (v >> 32) as u32
}

/// Plans 2D blits into a [`CmdBuf`]. Every operation is self-contained: it flushes and sets up the CCU before, and
/// flushes caches and waits for idle after, as `handle_rgba_blit` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blitter {
    chip: Chip,
    scratch: u64,
}

impl Blitter {
    /// `scratch_iova`: 4 bytes of GPU memory the cache-flush events write their (unused) timestamps to, like
    /// Mesa's per-context control buffer.
    pub const fn new(chip: Chip, scratch_iova: u64) -> Self {
        Blitter {
            chip,
            scratch: scratch_iova,
        }
    }

    /// Fills `rect` of `dst` with `argb` (`0xAARRGGBB`; alpha is ignored by XRGB/RGB565 surfaces).
    ///
    /// Follows `fd6_clear_texture` → `clear_surface_setup` + `emit_clear_color` (`R2D_UNORM8`: one byte per
    /// channel, R G B A) + `fd6_clear_surface`.
    ///
    /// # Errors
    /// See [`BlitError`]; `cb` is unchanged on error.
    pub fn fill(
        &self,
        cb: &mut CmdBuf,
        dst: &Surface,
        rect: Rect,
        argb: u32,
    ) -> Result<(), BlitError> {
        check_rect(dst, rect)?;
        let [b, g, r, a] = argb.to_le_bytes();
        self.setup(cb);
        let [tl, br] = dest_corners(rect);
        let [c0, c1, c2, c3] = blit_cntl(dst.format, true);
        cb.regs(&[
            tl,
            br,
            (REG_A6XX_RB_A2D_CLEAR_COLOR_DW0, r.into()),
            (REG_A6XX_RB_A2D_CLEAR_COLOR_DW1, g.into()),
            (REG_A6XX_RB_A2D_CLEAR_COLOR_DW2, b.into()),
            (REG_A6XX_RB_A2D_CLEAR_COLOR_DW3, a.into()),
            c0,
            c1,
            c2,
            c3,
        ]);
        cb.regs(&dest_regs(dst));
        self.fini(cb);
        Ok(())
    }

    /// Copies `rect` of `src` to the same place in `dst` (formats may differ).
    ///
    /// # Errors
    /// See [`BlitError`]; `cb` is unchanged on error.
    pub fn copy(
        &self,
        cb: &mut CmdBuf,
        src: &Surface,
        dst: &Surface,
        rect: Rect,
    ) -> Result<(), BlitError> {
        self.scaled_copy(cb, src, rect, dst, rect)
    }

    /// Copies `srect` of `src` onto `drect` of `dst`, scaling with bilinear filtering when the sizes differ.
    ///
    /// Follows `handle_rgba_blit` → `emit_blit_texture` (`emit_blit_texture_setup`, `emit_blit_src`,
    /// `emit_blit_dst`, `emit_blit_fini`).
    ///
    /// # Errors
    /// See [`BlitError`]; `cb` is unchanged on error.
    pub fn scaled_copy(
        &self,
        cb: &mut CmdBuf,
        src: &Surface,
        srect: Rect,
        dst: &Surface,
        drect: Rect,
    ) -> Result<(), BlitError> {
        check_rect(src, srect)?;
        check_rect(dst, drect)?;
        let filter = srect.w != drect.w || srect.h != drect.h;
        self.setup(cb);
        // emit_blit_texture_setup: source box (inclusive), destination box, then emit_blit_setup.
        let [tl, br] = dest_corners(drect);
        let [c0, c1, c2, c3] = blit_cntl(dst.format, false);
        cb.regs(&[
            (REG_A6XX_GRAS_A2D_SRC_XMIN, A6XX_GRAS_A2D_SRC_XMIN(srect.x)),
            (
                REG_A6XX_GRAS_A2D_SRC_XMAX,
                A6XX_GRAS_A2D_SRC_XMAX(srect.x + srect.w - 1),
            ),
            (REG_A6XX_GRAS_A2D_SRC_YMIN, A6XX_GRAS_A2D_SRC_YMIN(srect.y)),
            (
                REG_A6XX_GRAS_A2D_SRC_YMAX,
                A6XX_GRAS_A2D_SRC_YMAX(srect.y + srect.h - 1),
            ),
            tl,
            br,
            c0,
            c1,
            c2,
            c3,
        ]);
        // emit_blit_src (linear, one sample, no UBWC: flag buffer zeroed) then emit_blit_dst, in one register run.
        let mut info = A6XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_FORMAT(src.format.fmt6())
            | A6XX_TPL1_A2D_SRC_TEXTURE_INFO_TILE_MODE(TILE6_LINEAR)
            | A6XX_TPL1_A2D_SRC_TEXTURE_INFO_COLOR_SWAP(src.format.swap())
            | A6XX_TPL1_A2D_SRC_TEXTURE_INFO_SAMPLES(MSAA_ONE)
            | A6XX_TPL1_A2D_SRC_TEXTURE_INFO_UNK20
            | A6XX_TPL1_A2D_SRC_TEXTURE_INFO_UNK22;
        if filter {
            info |= A6XX_TPL1_A2D_SRC_TEXTURE_INFO_FILTER;
        }
        let [d0, d1, d2, d3] = dest_regs(dst);
        cb.regs(&[
            (REG_A6XX_TPL1_A2D_SRC_TEXTURE_INFO, info),
            (
                REG_A6XX_TPL1_A2D_SRC_TEXTURE_SIZE,
                A6XX_TPL1_A2D_SRC_TEXTURE_SIZE_WIDTH(src.w)
                    | A6XX_TPL1_A2D_SRC_TEXTURE_SIZE_HEIGHT(src.h),
            ),
            (REG_A6XX_TPL1_A2D_SRC_TEXTURE_BASE, lo(src.iova)),
            (REG_A6XX_TPL1_A2D_SRC_TEXTURE_BASE + 1, hi(src.iova)),
            (
                REG_A6XX_TPL1_A2D_SRC_TEXTURE_PITCH,
                A6XX_TPL1_A2D_SRC_TEXTURE_PITCH_PITCH(src.pitch),
            ),
            (REG_A6XX_TPL1_A2D_SRC_TEXTURE_FLAG_BASE, 0),
            (REG_A6XX_TPL1_A2D_SRC_TEXTURE_FLAG_BASE + 1, 0),
            (REG_A6XX_TPL1_A2D_SRC_TEXTURE_FLAG_PITCH, 0),
            d0,
            d1,
            d2,
            d3,
        ]);
        self.fini(cb);
        Ok(())
    }

    /// `emit_setup` (after a UCHE invalidate): clean + invalidate the CCU (`fd6_emit_flushes`), `CP_SET_MARKER(RM6_BLIT2DSCALE)`, and the
    /// sysmem CCU layout the 2D engine needs (`fd6_emit_gmem_cache_cntl(gmem = false)`, a6xx branch).
    fn setup(&self, cb: &mut CmdBuf) {
        // the source may come from the CPU: drop stale UCHE lines (Mesa does this at the start of a batch)
        cb.event_write(CACHE_INVALIDATE);
        // a6xx fd_gpu_events: FD_CCU_CLEAN_COLOR/DEPTH are the *_TS events and need an address.
        cb.event_write_ts(PC_CCU_FLUSH_COLOR_TS, self.scratch, 0);
        cb.event_write_ts(PC_CCU_FLUSH_DEPTH_TS, self.scratch, 0);
        cb.event_write(PC_CCU_INVALIDATE_COLOR);
        cb.event_write(PC_CCU_INVALIDATE_DEPTH);
        cb.set_marker(RM6_BLIT2DSCALE);
        cb.wait_for_idle();
        let off = self.chip.ccu_color_offset;
        cb.reg(
            REG_A6XX_RB_CCU_CNTL,
            A6XX_RB_CCU_CNTL_DEPTH_CACHE_SIZE(CCU_CACHE_SIZE_FULL)
                | A6XX_RB_CCU_CNTL_DEPTH_OFFSET(0)
                | A6XX_RB_CCU_CNTL_COLOR_CACHE_SIZE(CCU_CACHE_SIZE_FULL)
                | A6XX_RB_CCU_CNTL_COLOR_OFFSET(off & 0x1f_ffff)
                | A6XX_RB_CCU_CNTL_COLOR_OFFSET_HI(off >> 21),
        );
    }

    /// `emit_blit_fini` (`FD_LABEL`, then `CP_BLIT`) with turnip's `blit_wfi_quirk`; then the flushes that end
    /// `handle_rgba_blit` (CCU colour + depth clean, `CACHE_FLUSH_TS`, `CP_WAIT_FOR_IDLE`).
    fn fini(&self, cb: &mut CmdBuf) {
        cb.event_write(DEBUG_LABEL);
        if self.chip.blit_wfi {
            cb.wait_for_idle();
        }
        cb.pkt7(CP_BLIT, &[CP_BLIT_0_OP(BLIT_OP_SCALE)]);
        cb.event_write_ts(PC_CCU_FLUSH_COLOR_TS, self.scratch, 0);
        cb.event_write_ts(PC_CCU_FLUSH_DEPTH_TS, self.scratch, 0);
        cb.event_write_ts(CACHE_FLUSH_TS, self.scratch, 0);
        cb.wait_for_idle();
    }
}

/// `GRAS_A2D_DEST_TL/BR` (inclusive corners).
fn dest_corners(r: Rect) -> [(u32, u32); 2] {
    [
        (
            REG_A6XX_GRAS_A2D_DEST_TL,
            A6XX_GRAS_A2D_DEST_TL_X(r.x) | A6XX_GRAS_A2D_DEST_TL_Y(r.y),
        ),
        (
            REG_A6XX_GRAS_A2D_DEST_BR,
            A6XX_GRAS_A2D_DEST_BR_X(r.x + r.w - 1) | A6XX_GRAS_A2D_DEST_BR_Y(r.y + r.h - 1),
        ),
    ]
}

/// `emit_blit_setup` for a UNORM8 colour destination: `RB_`/`GRAS_A2D_BLT_CNTL` (same value), `SP_A2D_OUTPUT_INFO`,
/// `RB_A2D_PIXEL_CNTL` (blending off).
fn blit_cntl(f: Format, solid: bool) -> [(u32, u32); 4] {
    let fmt = f.fmt6();
    let mut cntl = A6XX_RB_A2D_BLT_CNTL_ROTATE(ROTATE_0)
        | A6XX_RB_A2D_BLT_CNTL_COLOR_FORMAT(fmt)
        | A6XX_RB_A2D_BLT_CNTL_MASK(0xf)
        | A6XX_RB_A2D_BLT_CNTL_IFMT(R2D_UNORM8);
    if solid {
        cntl |= A6XX_RB_A2D_BLT_CNTL_SOLID_COLOR;
    }
    [
        (REG_A6XX_RB_A2D_BLT_CNTL, cntl),
        (REG_A6XX_GRAS_A2D_BLT_CNTL, cntl), // a6xx_a2d_blt_cntl: the same bitset
        (
            REG_A6XX_SP_A2D_OUTPUT_INFO,
            A6XX_SP_A2D_OUTPUT_INFO_IFMT_TYPE(OUTPUT_IFMT_2D_FLOAT)
                | A6XX_SP_A2D_OUTPUT_INFO_COLOR_FORMAT(fmt)
                | A6XX_SP_A2D_OUTPUT_INFO_MASK(0xf),
        ),
        (
            REG_A6XX_RB_A2D_PIXEL_CNTL,
            A6XX_RB_A2D_PIXEL_CNTL_PIXEL_OP(PIXEL_OP_DISABLED)
                | A6XX_RB_A2D_PIXEL_CNTL_COLOR_SRC_FACTOR(FACTOR_ZERO)
                | A6XX_RB_A2D_PIXEL_CNTL_COLOR_DST_FACTOR(FACTOR_ZERO)
                | A6XX_RB_A2D_PIXEL_CNTL_ALPHA_SRC_FACTOR(FACTOR_ZERO)
                | A6XX_RB_A2D_PIXEL_CNTL_ALPHA_DST_FACTOR(FACTOR_ZERO),
        ),
    ]
}

/// `emit_blit_dst` for a linear, non-UBWC, non-sRGB surface.
fn dest_regs(s: &Surface) -> [(u32, u32); 4] {
    [
        (
            REG_A6XX_RB_A2D_DEST_BUFFER_INFO,
            A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_FORMAT(s.format.fmt6())
                | A6XX_RB_A2D_DEST_BUFFER_INFO_TILE_MODE(TILE6_LINEAR)
                | A6XX_RB_A2D_DEST_BUFFER_INFO_COLOR_SWAP(s.format.swap()),
        ),
        (REG_A6XX_RB_A2D_DEST_BUFFER_BASE, lo(s.iova)),
        (REG_A6XX_RB_A2D_DEST_BUFFER_BASE + 1, hi(s.iova)),
        (
            REG_A6XX_RB_A2D_DEST_BUFFER_PITCH,
            A6XX_RB_A2D_DEST_BUFFER_PITCH(s.pitch),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const DST: Surface = Surface {
        iova: 0x1_0000_0000,
        pitch: 4352,
        w: 1080,
        h: 2160,
        format: Format::Xrgb8888,
    };

    #[test]
    fn refuses_bad_input_without_appending() {
        let bl = Blitter::new(Chip::A615, 0x1000);
        let mut cb = CmdBuf::new();
        let r = |x, y, w, h| Rect { x, y, w, h };
        assert_eq!(
            bl.fill(&mut cb, &DST, r(0, 0, 0, 1), 0),
            Err(BlitError::EmptyRect)
        );
        assert_eq!(
            bl.fill(&mut cb, &DST, r(1000, 0, 81, 1), 0),
            Err(BlitError::OutOfBounds)
        );
        assert_eq!(
            bl.fill(&mut cb, &DST, r(u32::MAX, 0, 1, 1), 0),
            Err(BlitError::OutOfBounds)
        );
        let odd = Surface { pitch: 4320, ..DST };
        assert_eq!(
            bl.fill(&mut cb, &odd, r(0, 0, 1, 1), 0),
            Err(BlitError::Misaligned)
        );
        let short = Surface { pitch: 4288, ..DST };
        assert_eq!(
            bl.fill(&mut cb, &short, r(0, 0, 1, 1), 0),
            Err(BlitError::Misaligned)
        );
        let huge = Surface {
            w: 0x4001,
            pitch: 0x10_0040,
            ..DST
        };
        assert_eq!(
            bl.fill(&mut cb, &huge, r(0, 0, 1, 1), 0),
            Err(BlitError::TooLarge)
        );
        assert!(cb.as_slice().is_empty());
    }

    #[test]
    fn copy_filters_only_when_scaling() {
        let bl = Blitter::new(Chip::A615, 0x1000);
        let info_of = |cb: &CmdBuf| {
            let dw = cb.as_slice();
            let i = dw
                .iter()
                .position(|&h| h == crate::pkt4_hdr(REG_A6XX_TPL1_A2D_SRC_TEXTURE_INFO, 5))
                .unwrap();
            dw[i + 1]
        };
        let mut cb = CmdBuf::new();
        let r = Rect {
            x: 0,
            y: 0,
            w: 64,
            h: 64,
        };
        bl.copy(&mut cb, &DST, &DST, r).unwrap();
        assert_eq!(info_of(&cb) & A6XX_TPL1_A2D_SRC_TEXTURE_INFO_FILTER, 0);
        let mut cb = CmdBuf::new();
        bl.scaled_copy(&mut cb, &DST, r, &DST, Rect { w: 128, ..r })
            .unwrap();
        assert_ne!(info_of(&cb) & A6XX_TPL1_A2D_SRC_TEXTURE_INFO_FILTER, 0);
    }
}
