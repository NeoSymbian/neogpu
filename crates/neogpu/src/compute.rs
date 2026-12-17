// SPDX-License-Identifier: Apache-2.0
//! The operations the 2D engine can't do bit-exactly, as fixed compute kernels on the shader cores: blend (neoui's
//! cross-fade), NV12 → XRGB and quarter turns. The kernels are ir3 assembly (`shaders/*.asm`, assembled offline by
//! `tools/ir3asm` into `shaders.rs`) doing the CPU references' integer arithmetic, so the results match them exactly.
//!
//! Compute instead of turnip's r3d draws: the same shader cores with a tenth of the state (no VS, rasteriser, MRT or
//! blend state) and plain loads and stores. The state follows Mesa's computerator (`src/freedreno/computerator/
//! a6xx.cc`, MIT: `cs_restore_emit`, `cs_program_emit`, `emit_const`, `a6xx_emit_grid`) for an a6xx without LPAC.
use crate::blit::{BlitError, Chip, Format, Surface, check_surface};
use crate::pm4::CmdBuf;
use crate::shaders;
use adreno_regs::*;
use alloc::vec::Vec;

/// One assembled kernel: its code and the facts the `SP_CS_*` registers need (from Mesa's `ir3_shader_variant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub code: &'static [u32],
    /// In units of 128 bytes.
    pub instrlen: u32,
    /// What the assembler counted (0: our kernels take their constants at dispatch, see [`Compute`]).
    pub constlen: u32,
    pub max_reg: i32,
    pub max_half_reg: i32,
    pub branchstack: u32,
    pub mergedregs: bool,
    pub double_threadsize: bool,
    pub local_size: [u32; 3],
    pub local_id_reg: u32,
    pub wg_id_reg: u32,
}

/// The kernels in the order [`Compute::shader_code`] lays them out.
const KERNELS: [&Kernel; 3] = [&shaders::BLEND, &shaders::NV12, &shaders::ROTATE];
const BLEND: usize = 0;
const NV12: usize = 1;
const ROTATE: usize = 2;

/// Each kernel starts on a 128-byte boundary (`SP_CS_BASE` wants 32; `instrlen` counts 128-byte units).
const KERNEL_ALIGN_DW: usize = 32;
const INVALID_REG: u32 = 0xfc;

/// A clockwise quarter turn (the 2D engine's `ROTATE_*` would do too, but its 90° semantics are undocumented).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotation {
    Deg0,
    Deg90,
    Deg180,
    Deg270,
}

/// An NV12 picture: 8-bit Y plane, then interleaved U/V at half width and height (rounded up).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nv12 {
    /// GPU addresses of the planes, 64-byte aligned.
    pub y: u64,
    pub uv: u64,
    /// Bytes per row of each plane, multiples of 64.
    pub y_pitch: u32,
    pub uv_pitch: u32,
    pub w: u32,
    pub h: u32,
}

/// The YUV → RGB matrix (limited range), as Files' `yuv.rs` picks it: BT.709 for HD, BT.601 below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
}

impl Matrix {
    /// `Colour::new`'s (rv, gu, gv, bu), × 256.
    pub const fn coeffs(self) -> [u32; 4] {
        match self {
            Matrix::Bt601 => [409, 100, 208, 516],
            Matrix::Bt709 => [459, 55, 136, 541],
        }
    }
}

/// Plans compute dispatches into a [`CmdBuf`]. Each is self-contained: it invalidates the GPU caches before (the CPU
/// may have written the inputs), and flushes and waits for idle after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Compute {
    chip: Chip,
    shaders: u64,
    scratch: u64,
}

impl Compute {
    /// `shader_iova`: where the caller has put [`Compute::shader_code`] (GPU-readable, 128-byte aligned);
    /// `scratch_iova`: 4 bytes the cache-flush event writes its (unused) timestamp to.
    pub const fn new(chip: Chip, shader_iova: u64, scratch_iova: u64) -> Self {
        Compute {
            chip,
            shaders: shader_iova,
            scratch: scratch_iova,
        }
    }

    /// Every kernel's code, each on a 128-byte boundary: upload it once at the `shader_iova` given to [`new`](Self::new).
    pub fn shader_code() -> Vec<u32> {
        let mut out = Vec::new();
        for k in KERNELS {
            out.resize(out.len().next_multiple_of(KERNEL_ALIGN_DW), 0);
            out.extend_from_slice(k.code);
        }
        out
    }

    fn kernel_iova(&self, which: usize) -> u64 {
        let mut at = 0;
        for k in &KERNELS[..which] {
            at = (at + k.code.len()).next_multiple_of(KERNEL_ALIGN_DW);
        }
        self.shaders + 4 * at as u64
    }

    /// `dst = a * (256 - t) + b * t >> 8` per channel, alpha 0xff: neoui-render's `layer::blend_row` over whole
    /// 32-bit surfaces of one size (`t` is clamped to 256). `dst` may be `a` or `b`.
    ///
    /// # Errors
    /// See [`BlitError`]; [`BlitError::Format`] for a 16-bit surface, [`BlitError::OutOfBounds`] for sizes that
    /// differ. `cb` is unchanged on error.
    pub fn blend(
        &self,
        cb: &mut CmdBuf,
        a: &Surface,
        b: &Surface,
        dst: &Surface,
        t: u32,
    ) -> Result<(), BlitError> {
        for s in [a, b, dst] {
            check32(s)?;
            if (s.w, s.h) != (dst.w, dst.h) {
                return Err(BlitError::OutOfBounds);
            }
        }
        let t = t.min(256);
        let [al, ah] = split(a.iova);
        let [bl, bh] = split(b.iova);
        let [dl, dh] = split(dst.iova);
        let consts = [
            al,
            ah,
            bl,
            bh,
            dl,
            dh,
            dst.w,
            t,
            a.pitch / 4,
            b.pitch / 4,
            dst.pitch / 4,
            256 - t,
            0x00ff_00ff,
            0x0000_ff00,
            0xff00_0000,
            0,
        ];
        self.dispatch(cb, BLEND, &consts, dst.w, dst.h);
        Ok(())
    }

    /// `src` (NV12) into `dst` (32-bit, same size) as XRGB with X = 0, chroma nearest: Files' `yuv.rs` `Colour::px`
    /// per pixel, i.e. its `draw` at 1:1 without a turn.
    ///
    /// # Errors
    /// See [`BlitError`]; sizes that differ are [`BlitError::OutOfBounds`]. `cb` is unchanged on error.
    pub fn nv12_to_xrgb(
        &self,
        cb: &mut CmdBuf,
        src: &Nv12,
        dst: &Surface,
        matrix: Matrix,
    ) -> Result<(), BlitError> {
        check32(dst)?;
        if (src.w, src.h) != (dst.w, dst.h) {
            return Err(BlitError::OutOfBounds);
        }
        if src.w == 0 || src.h == 0 {
            return Err(BlitError::EmptyRect);
        }
        let aligned = |iova: u64, pitch: u32| iova % 64 == 0 && pitch % 64 == 0;
        if !aligned(src.y, src.y_pitch)
            || !aligned(src.uv, src.uv_pitch)
            || src.y_pitch < src.w
            || src.uv_pitch < src.w.next_multiple_of(2)
        {
            return Err(BlitError::Misaligned);
        }
        let [yl, yh] = split(src.y);
        let [ul, uh] = split(src.uv);
        let [dl, dh] = split(dst.iova);
        let [rv, gu, gv, bu] = matrix.coeffs();
        let consts = [
            yl,
            yh,
            ul,
            uh,
            dl,
            dh,
            dst.w,
            0,
            src.y_pitch,
            src.uv_pitch,
            dst.pitch / 4,
            0,
            rv,
            gu,
            gv,
            bu,
            298,
            128,
            0,
            255,
        ];
        self.dispatch(cb, NV12, &consts, dst.w, dst.h);
        Ok(())
    }

    /// `src` turned clockwise by `rot` into `dst` (32-bit both; `dst` is `src`'s size, width and height swapped for
    /// 90° and 270°). `dst` must not overlap `src`.
    ///
    /// # Errors
    /// See [`BlitError`]; a `dst` of the wrong size is [`BlitError::OutOfBounds`]. `cb` is unchanged on error.
    pub fn rotate(
        &self,
        cb: &mut CmdBuf,
        src: &Surface,
        dst: &Surface,
        rot: Rotation,
    ) -> Result<(), BlitError> {
        check32(src)?;
        check32(dst)?;
        let (w, h) = (src.w, src.h);
        let turned = matches!(rot, Rotation::Deg90 | Rotation::Deg270);
        if (dst.w, dst.h) != if turned { (h, w) } else { (w, h) } {
            return Err(BlitError::OutOfBounds);
        }
        // source (x, y) = (ax*x + bx*y + cx, ay*x + by*y + cy) of destination (x, y); -1 is 0xffffffff
        let m = u32::MAX;
        let [ax, bx, cx, ay, by, cy] = match rot {
            Rotation::Deg0 => [1, 0, 0, 0, 1, 0],
            Rotation::Deg90 => [0, 1, 0, m, 0, h - 1],
            Rotation::Deg180 => [m, 0, w - 1, 0, m, h - 1],
            Rotation::Deg270 => [0, m, w - 1, 1, 0, 0],
        };
        let [sl, sh] = split(src.iova);
        let [dl, dh] = split(dst.iova);
        let consts = [
            sl,
            sh,
            dl,
            dh,
            src.pitch / 4,
            dst.pitch / 4,
            dst.w,
            0,
            ax,
            bx,
            cx,
            0,
            ay,
            by,
            cy,
            0,
        ];
        self.dispatch(cb, ROTATE, &consts, dst.w, dst.h);
        Ok(())
    }

    /// One kernel over a `w` × `h` grid of invocations with `consts` from c0.x (whole vec4s).
    fn dispatch(&self, cb: &mut CmdBuf, which: usize, consts: &[u32], w: u32, h: u32) {
        let k = KERNELS[which];
        let iova = self.kernel_iova(which);
        debug_assert!(consts.len() % 4 == 0 && k.local_size == [64, 1, 1]);
        // the inputs may come from the CPU: drop stale UCHE lines (Mesa does this at the start of a batch)
        cb.event_write(CACHE_INVALIDATE);
        cb.wait_for_idle();
        // cs_restore_emit: the chip's "magic" registers, SP_NC_MODE_CNTL_2 (SP_PERFCTR_SHADER_MASK skipped: counters)
        cb.reg(REG_A6XX_SP_NC_MODE_CNTL_2, 0);
        cb.regs(self.chip.magic_raw);
        // cs_program_emit_regs
        let thrsz = if k.double_threadsize {
            THREAD128
        } else {
            THREAD64
        };
        let constlen = (consts.len() as u32 / 4).next_multiple_of(4);
        cb.reg(
            REG_A6XX_SP_MODE_CNTL,
            A6XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE | A6XX_SP_MODE_CNTL_ISAMMODE(ISAMMODE_GL),
        );
        cb.reg(
            REG_A6XX_SP_UPDATE_CNTL,
            A6XX_SP_UPDATE_CNTL_VS_STATE
                | A6XX_SP_UPDATE_CNTL_HS_STATE
                | A6XX_SP_UPDATE_CNTL_DS_STATE
                | A6XX_SP_UPDATE_CNTL_GS_STATE
                | A6XX_SP_UPDATE_CNTL_FS_STATE
                | A6XX_SP_UPDATE_CNTL_CS_STATE
                | A6XX_SP_UPDATE_CNTL_GFX_UAV,
        );
        cb.reg(
            REG_A6XX_SP_CS_CONST_CONFIG,
            A6XX_SP_CS_CONST_CONFIG_CONSTLEN(constlen) | A6XX_SP_CS_CONST_CONFIG_ENABLED,
        );
        let mut cntl0 = A6XX_SP_CS_CNTL_0_HALFREGFOOTPRINT((k.max_half_reg + 1) as u32)
            | A6XX_SP_CS_CNTL_0_FULLREGFOOTPRINT((k.max_reg + 1) as u32)
            | A6XX_SP_CS_CNTL_0_BRANCHSTACK(k.branchstack)
            | A6XX_SP_CS_CNTL_0_THREADSIZE(thrsz);
        if k.mergedregs {
            cntl0 |= A6XX_SP_CS_CNTL_0_MERGEDREGS;
        }
        cb.regs(&[
            (REG_A6XX_SP_CS_CNTL_0, cntl0),
            (
                REG_A6XX_SP_CS_CNTL_1,
                A6XX_SP_CS_CNTL_1_SHARED_SIZE(1) | A6XX_SP_CS_CNTL_1_CONSTANTRAMMODE(CONSTLEN_128),
            ),
        ]);
        cb.regs(&[
            (
                REG_A6XX_SP_CS_CONFIG,
                A6XX_SP_CS_CONFIG_ENABLED
                    | A6XX_SP_CS_CONFIG_NTEX(0)
                    | A6XX_SP_CS_CONFIG_NSAMP(0)
                    | A6XX_SP_CS_CONFIG_NUAV(0),
            ),
            (REG_A6XX_SP_CS_INSTR_SIZE, A6XX_SP_CS_INSTR_SIZE(k.instrlen)),
        ]);
        cb.regs(&[
            (
                REG_A6XX_SP_CS_CONST_CONFIG_0,
                A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID(k.wg_id_reg)
                    | A6XX_SP_CS_CONST_CONFIG_0_WGSIZECONSTID(INVALID_REG)
                    | A6XX_SP_CS_CONST_CONFIG_0_WGOFFSETCONSTID(INVALID_REG)
                    | A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID(k.local_id_reg),
            ),
            (
                REG_A6XX_SP_CS_WGE_CNTL,
                A6XX_SP_CS_WGE_CNTL_LINEARLOCALIDREGID(INVALID_REG)
                    | A6XX_SP_CS_WGE_CNTL_THREADSIZE(thrsz),
            ),
        ]);
        let [il, ih] = split(iova);
        cb.regs(&[(REG_A6XX_SP_CS_BASE, il), (REG_A6XX_SP_CS_BASE + 1, ih)]);
        // cs_program_emit: preload the code; emit_const: the arguments
        let preload = k.instrlen.min(self.chip.instr_cache_size);
        cb.pkt7(
            CP_LOAD_STATE6_FRAG,
            &[
                CP_LOAD_STATE6_0_STATE_TYPE(ST6_SHADER)
                    | CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT)
                    | CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER)
                    | CP_LOAD_STATE6_0_NUM_UNIT(preload),
                il,
                ih,
            ],
        );
        let mut p = Vec::with_capacity(3 + consts.len());
        p.extend_from_slice(&[
            CP_LOAD_STATE6_0_DST_OFF(0)
                | CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS)
                | CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT)
                | CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER)
                | CP_LOAD_STATE6_0_NUM_UNIT(consts.len() as u32 / 4),
            0,
            0,
        ]);
        p.extend_from_slice(consts);
        cb.pkt7(CP_LOAD_STATE6_FRAG, &p);
        // a6xx_emit_grid
        cb.set_marker(RM6_COMPUTE);
        let groups_x = w.div_ceil(k.local_size[0]);
        cb.regs(&[
            (
                REG_A6XX_SP_CS_NDRANGE_0,
                A6XX_SP_CS_NDRANGE_0_KERNELDIM(3)
                    | A6XX_SP_CS_NDRANGE_0_LOCALSIZEX(k.local_size[0] - 1)
                    | A6XX_SP_CS_NDRANGE_0_LOCALSIZEY(k.local_size[1] - 1)
                    | A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ(k.local_size[2] - 1),
            ),
            (
                REG_A6XX_SP_CS_NDRANGE_1,
                A6XX_SP_CS_NDRANGE_1_GLOBALSIZE_X(k.local_size[0] * groups_x),
            ),
            (REG_A6XX_SP_CS_NDRANGE_2, 0),
            (
                REG_A6XX_SP_CS_NDRANGE_3,
                A6XX_SP_CS_NDRANGE_3_GLOBALSIZE_Y(h),
            ),
            (REG_A6XX_SP_CS_NDRANGE_4, 0),
            (
                REG_A6XX_SP_CS_NDRANGE_5,
                A6XX_SP_CS_NDRANGE_5_GLOBALSIZE_Z(1),
            ),
            (REG_A6XX_SP_CS_NDRANGE_6, 0),
            (REG_A6XX_SP_CS_KERNEL_GROUP_X, 1),
            (REG_A6XX_SP_CS_KERNEL_GROUP_Y, 1),
            (REG_A6XX_SP_CS_KERNEL_GROUP_Z, 1),
        ]);
        cb.pkt7(
            CP_EXEC_CS,
            &[
                0,
                CP_EXEC_CS_1_NGROUPS_X(groups_x),
                CP_EXEC_CS_2_NGROUPS_Y(h),
                CP_EXEC_CS_3_NGROUPS_Z(1),
            ],
        );
        cb.wait_for_idle();
        // the stores out of UCHE before the kernel's fence
        cb.event_write_ts(CACHE_FLUSH_TS, self.scratch, 0);
        cb.wait_for_idle();
    }
}

fn check32(s: &Surface) -> Result<(), BlitError> {
    check_surface(s)?;
    if s.format == Format::Rgb565 {
        return Err(BlitError::Format);
    }
    if s.w == 0 || s.h == 0 {
        return Err(BlitError::EmptyRect);
    }
    Ok(())
}

const fn split(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: Surface = Surface {
        iova: 0x1_0000_0000,
        pitch: 512,
        w: 100,
        h: 50,
        format: Format::Xrgb8888,
    };

    #[test]
    fn kernels_are_laid_out_on_128_bytes() {
        let code = Compute::shader_code();
        let c = Compute::new(Chip::A615, 0x1000, 0);
        for (i, k) in KERNELS.iter().enumerate() {
            let at = (c.kernel_iova(i) - 0x1000) as usize / 4;
            assert_eq!(at % KERNEL_ALIGN_DW, 0);
            assert_eq!(&code[at..at + k.code.len()], k.code);
            assert!(k.instrlen as usize * 32 >= k.code.len());
        }
    }

    #[test]
    fn refuses_bad_shapes_without_appending() {
        let c = Compute::new(Chip::A615, 0x1000, 0);
        let mut cb = CmdBuf::new();
        let r565 = Surface {
            format: Format::Rgb565,
            ..S
        };
        assert_eq!(c.blend(&mut cb, &S, &r565, &S, 128), Err(BlitError::Format));
        let small = Surface { w: 99, ..S };
        assert_eq!(
            c.blend(&mut cb, &S, &small, &S, 128),
            Err(BlitError::OutOfBounds)
        );
        assert_eq!(
            c.rotate(&mut cb, &S, &S, Rotation::Deg90),
            Err(BlitError::OutOfBounds)
        );
        let nv = Nv12 {
            y: 0x2000,
            uv: 0x3000,
            y_pitch: 128,
            uv_pitch: 128,
            w: 100,
            h: 50,
        };
        assert_eq!(
            c.nv12_to_xrgb(&mut cb, &Nv12 { y: 0x2004, ..nv }, &S, Matrix::Bt601),
            Err(BlitError::Misaligned)
        );
        assert!(cb.as_slice().is_empty());
        c.nv12_to_xrgb(&mut cb, &nv, &S, Matrix::Bt601).unwrap();
        assert!(!cb.as_slice().is_empty());
    }
}
