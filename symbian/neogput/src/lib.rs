// SPDX-License-Identifier: Apache-2.0
//! `NEOGPUT.EXE` (GX7, docs `hardware/gpu.md`): every `neogpu` operation run on the Adreno into a buffer and compared
//! with its CPU reference, pixel by pixel. Prints `NEOGPUT <op>: ok` or `NEOGPUT <op>: FAIL (n px differ, max d)` per
//! operation (d: the largest difference of one channel), then `NEOGPUT: P ok, F failed` and `NEOGPUT ok` if none
//! failed; the exit code is the number of failures. On QEMU `virt` (chip id 0, the stub GPU runs no commands) every
//! command stream is still submitted and waited for, the comparison is skipped and the exit code is 0.
//!
//! Needs the GPU up first: `gpuinit` and the monitor's `gpu cp` on the phone.
#![no_std]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use e32::dprintln;
use e32::gpu::Gpu;
use e32::sys::gpu::param;
use e32::time::millis;
use neogpu::e32gpu::{Bo, E32Gpu};
use neogpu::reference;
use neogpu::{
    Blitter, BoRef, Chip, CmdBuf, Compute, Format, Matrix, Nv12, Rect, Rotation, Submit, Surface,
};

e32::main!(main);

/// A 16:9 picture the width of the panel: big enough to cover many workgroups and odd edges.
const W: u32 = 1080;
const H: u32 = 608;
const PITCH: u32 = 4352; // W × 4 rounded up to 64
const SURF: usize = (PITCH * H) as usize; // bytes of one XRGB surface
/// Every buffer holds one XRGB surface either way round (H × 4 = 2432 bytes a row turned).
const BIG: usize = if SURF > (2432 * W) as usize {
    SURF
} else {
    (2432 * W) as usize
};

struct Rig<'a> {
    gpu: E32Gpu<'a>,
    /// shader code, scratch
    shaders: Bo,
    scratch: Bo,
    a: Bo,
    b: Bo,
    dst: Bo,
    hw: bool,
    /// how long the last submit took, until its fence (ms)
    ms: u64,
}

/// The outcome of one comparison: pixels that differ, the largest channel difference.
#[derive(Default)]
struct Diff {
    n: u32,
    max: u32,
}

fn diff(got: &[u32], want: &[u32], mask: u32) -> Diff {
    let mut d = Diff::default();
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (g & mask, w & mask);
        if g != w {
            d.n += 1;
            for sh in [0, 8, 16, 24] {
                let (a, b) = ((g >> sh) & 0xff, (w >> sh) & 0xff);
                d.max = d.max.max(a.abs_diff(b));
            }
        }
    }
    d
}

/// xorshift noise, so every run checks the same pixels.
fn noise(seed: u32, n: usize) -> Vec<u32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
        .collect()
}

fn surface(bo: &Bo, w: u32, h: u32, format: Format) -> Surface {
    let pitch = (w * format.bytes_per_pixel()).next_multiple_of(64);
    Surface {
        iova: bo.iova,
        pitch,
        w,
        h,
        format,
    }
}

/// The rows of a surface's pixels out of a buffer (32-bit), `w` wide.
fn rows(bo: &mut Bo, s: &Surface) -> Vec<u32> {
    let stride = s.pitch as usize / 4;
    let words = bo.words();
    let mut out = Vec::with_capacity((s.w * s.h) as usize);
    for y in 0..s.h as usize {
        out.extend_from_slice(&words[y * stride..y * stride + s.w as usize]);
    }
    out
}

impl Rig<'_> {
    fn bos(&self) -> [BoRef; 5] {
        let w = |b: &Bo| BoRef {
            handle: b.handle,
            write: true,
        };
        [
            BoRef {
                handle: self.shaders.handle,
                write: false,
            },
            w(&self.scratch),
            w(&self.a),
            w(&self.b),
            w(&self.dst),
        ]
    }

    /// Submits `cb` and waits for its fence.
    fn run(&mut self, cb: &CmdBuf) -> Result<(), i32> {
        let bos = self.bos();
        let t0 = millis();
        let f = self.gpu.submit(cb.as_slice(), &bos).map_err(|e| e.0)?;
        self.gpu.wait(f).map_err(|e| e.0)?;
        self.ms = millis() - t0;
        Ok(())
    }
}

type Op = (&'static str, fn(&mut Rig) -> Result<Option<Diff>, i32>);

const OPS: &[Op] = &[
    ("fill_xrgb", fill_xrgb),
    ("fill_rgb565", fill_rgb565),
    ("copy_xrgb", copy_xrgb),
    ("scaled_copy", scaled_copy),
    ("blend", blend),
    ("nv12_bt601", nv12),
    ("rotate_90", |r| rotate(r, Rotation::Deg90)),
    ("rotate_180", |r| rotate(r, Rotation::Deg180)),
    ("rotate_270", |r| rotate(r, Rotation::Deg270)),
];

fn main() -> i32 {
    let gpu = match Gpu::open() {
        Ok(g) => g,
        Err(e) => {
            dprintln!("NEOGPUT: no NeoGpu driver ({})", e);
            return 1;
        }
    };
    let chip = gpu.param(param::CHIP_ID).unwrap_or(0);
    let hw = chip != 0;
    dprintln!("NEOGPUT: chip id {:#x}", chip);
    let mut rig = match setup(&gpu, hw) {
        Ok(r) => r,
        Err(e) => {
            dprintln!("NEOGPUT: setup failed ({})", e);
            return 1;
        }
    };
    let (mut ok, mut failed) = (0, 0);
    for (name, op) in OPS {
        match op(&mut rig) {
            Ok(_) if !hw => {
                ok += 1;
                dprintln!("NEOGPUT {}: skipped (no GPU; submitted)", name);
            }
            Ok(Some(d)) if d.n == 0 => {
                ok += 1;
                dprintln!("NEOGPUT {}: ok ({} ms on the GPU)", name, rig.ms);
            }
            Ok(Some(d)) => {
                failed += 1;
                dprintln!("NEOGPUT {}: FAIL ({} px differ, max {})", name, d.n, d.max);
            }
            Ok(None) => unreachable!(),
            Err(e) => {
                failed += 1;
                dprintln!("NEOGPUT {}: FAIL (error {})", name, e);
            }
        }
    }
    if !hw {
        dprintln!(
            "NEOGPUT: virt (chip id 0): hardware ops skipped, {} streams submitted",
            ok
        );
        return failed;
    }
    dprintln!("NEOGPUT: {} ok, {} failed", ok, failed);
    if failed == 0 {
        dprintln!("NEOGPUT ok");
    }
    failed
}

fn setup(gpu: &Gpu, hw: bool) -> Result<Rig<'_>, i32> {
    let e = |e: neogpu::Error| e.0;
    let code = Compute::shader_code();
    let mut shaders = Bo::new(gpu, code.len() * 4).map_err(e)?;
    shaders.words()[..code.len()].copy_from_slice(&code);
    Ok(Rig {
        gpu: E32Gpu::new(gpu, 64 * 1024).map_err(e)?,
        shaders,
        scratch: Bo::new(gpu, 4096).map_err(e)?,
        a: Bo::new(gpu, BIG).map_err(e)?,
        b: Bo::new(gpu, BIG).map_err(e)?,
        dst: Bo::new(gpu, BIG).map_err(e)?,
        hw,
        ms: 0,
    })
}

fn blitter(r: &Rig) -> Blitter {
    Blitter::new(Chip::A615, r.scratch.iova)
}

fn compute(r: &Rig) -> Compute {
    Compute::new(Chip::A615, r.shaders.iova, r.scratch.iova)
}

/// Fills `bo` (as surface `s`) with noise from `seed`; the pixels written, row by row.
fn fill_noise(bo: &mut Bo, s: &Surface, seed: u32) -> Vec<u32> {
    let n = noise(seed, (s.pitch / 4 * s.h) as usize);
    bo.words()[..n.len()].copy_from_slice(&n);
    let stride = s.pitch as usize / 4;
    (0..s.h as usize)
        .flat_map(|y| n[y * stride..y * stride + s.w as usize].iter().copied())
        .collect()
}

const RECT: Rect = Rect {
    x: 37,
    y: 11,
    w: 1000,
    h: 500,
};

fn inside(x: u32, y: u32) -> bool {
    (RECT.x..RECT.x + RECT.w).contains(&x) && (RECT.y..RECT.y + RECT.h).contains(&y)
}

fn fill_xrgb(r: &mut Rig) -> Result<Option<Diff>, i32> {
    let d = surface(&r.dst, W, H, Format::Xrgb8888);
    let before = fill_noise(&mut r.dst, &d, 1);
    let mut cb = CmdBuf::new();
    blitter(r)
        .fill(&mut cb, &d, RECT, 0xff20_4060)
        .map_err(|_| -6)?;
    r.run(&cb)?;
    if !r.hw {
        return Ok(None);
    }
    let want: Vec<u32> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .zip(&before)
        .map(|((x, y), &p)| if inside(x, y) { 0xff20_4060 } else { p })
        .collect();
    // XRGB: the X byte of a filled pixel is whatever the engine writes
    Ok(Some(diff(&rows(&mut r.dst, &d), &want, 0x00ff_ffff)))
}

/// UNORM8 → 5 or 6 bits, rounded to nearest, as the GPU converts.
fn unorm(v: u32, bits: u32) -> u32 {
    let max = (1 << bits) - 1;
    (v * max + 127) / 255
}

fn fill_rgb565(r: &mut Rig) -> Result<Option<Diff>, i32> {
    let d = surface(&r.dst, W, H, Format::Rgb565);
    r.dst.bytes()[..SURF].fill(0x5a);
    let mut cb = CmdBuf::new();
    blitter(r)
        .fill(&mut cb, &d, RECT, 0x00ff_8000)
        .map_err(|_| -6)?;
    r.run(&cb)?;
    if !r.hw {
        return Ok(None);
    }
    let px = unorm(0xff, 5) << 11 | unorm(0x80, 6) << 5 | unorm(0, 5);
    let bytes = r.dst.bytes();
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for y in 0..H {
        for x in 0..W {
            let at = (y * d.pitch + 2 * x) as usize;
            got.push(u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])));
            want.push(if inside(x, y) { px } else { 0x5a5a });
        }
    }
    Ok(Some(diff(&got, &want, 0xffff)))
}

fn copy_xrgb(r: &mut Rig) -> Result<Option<Diff>, i32> {
    let s = surface(&r.a, W, H, Format::Xrgb8888);
    let d = surface(&r.dst, W, H, Format::Xrgb8888);
    let src = fill_noise(&mut r.a, &s, 2);
    let before = fill_noise(&mut r.dst, &d, 3);
    let mut cb = CmdBuf::new();
    blitter(r).copy(&mut cb, &s, &d, RECT).map_err(|_| -6)?;
    r.run(&cb)?;
    if !r.hw {
        return Ok(None);
    }
    let want: Vec<u32> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .enumerate()
        .map(|(i, (x, y))| if inside(x, y) { src[i] } else { before[i] })
        .collect();
    Ok(Some(diff(&rows(&mut r.dst, &d), &want, 0x00ff_ffff)))
}

/// A 2× upscale with bilinear filtering, texel centres lined up, edges clamped; each channel rounded to nearest.
/// shortcut: an exact bilinear reference doesn't exist (the filter's weights are the hardware's): within 2 passes.
fn scaled_copy(r: &mut Rig) -> Result<Option<Diff>, i32> {
    let (sw, sh) = (W / 2, H / 2);
    let s = surface(&r.a, sw, sh, Format::Argb8888);
    let d = surface(&r.dst, W, H, Format::Xrgb8888);
    let src = fill_noise(&mut r.a, &s, 4);
    let mut cb = CmdBuf::new();
    let all = |w, h| Rect { x: 0, y: 0, w, h };
    blitter(r)
        .scaled_copy(&mut cb, &s, all(sw, sh), &d, all(W, H))
        .map_err(|_| -6)?;
    r.run(&cb)?;
    if !r.hw {
        return Ok(None);
    }
    // destination pixel x samples source x/2 - 1/4: weights 3/4, 1/4 towards the neighbour (clamped)
    let tap = |i: u32, n: u32| -> (u32, u32) {
        let s = i / 2;
        let other = if i % 2 == 0 {
            s.saturating_sub(1)
        } else {
            (s + 1).min(n - 1)
        };
        (s, other)
    };
    let mut want = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        let (y0, y1) = tap(y, sh);
        for x in 0..W {
            let (x0, x1) = tap(x, sw);
            let p = |xx: u32, yy: u32| src[(yy * sw + xx) as usize];
            let mut out = 0;
            for shf in [0, 8, 16] {
                let c = |v: u32| (v >> shf) & 0xff;
                let v = 9 * c(p(x0, y0)) + 3 * c(p(x1, y0)) + 3 * c(p(x0, y1)) + c(p(x1, y1));
                out |= ((v + 8) / 16) << shf;
            }
            want.push(out);
        }
    }
    let d = diff(&rows(&mut r.dst, &d), &want, 0x00ff_ffff);
    Ok(Some(if d.max <= 2 { Diff::default() } else { d }))
}

fn blend(r: &mut Rig) -> Result<Option<Diff>, i32> {
    let a = surface(&r.a, W, H, Format::Xrgb8888);
    let b = surface(&r.b, W, H, Format::Xrgb8888);
    let d = surface(&r.dst, W, H, Format::Xrgb8888);
    let pa = fill_noise(&mut r.a, &a, 5);
    let pb = fill_noise(&mut r.b, &b, 6);
    fill_noise(&mut r.dst, &d, 7);
    let mut cb = CmdBuf::new();
    compute(r).blend(&mut cb, &a, &b, &d, 96).map_err(|_| -6)?;
    r.run(&cb)?;
    if !r.hw {
        return Ok(None);
    }
    let mut want = vec![0; pa.len()];
    reference::blend_row(&mut want, &pa, &pb, 96);
    Ok(Some(diff(&rows(&mut r.dst, &d), &want, u32::MAX)))
}

fn nv12(r: &mut Rig) -> Result<Option<Diff>, i32> {
    let pitch = W.next_multiple_of(64);
    let src = Nv12 {
        y: r.a.iova,
        uv: r.b.iova,
        y_pitch: pitch,
        uv_pitch: pitch,
        w: W,
        h: H,
    };
    let n = (pitch * H / 4) as usize;
    let yw = noise(8, n);
    let uvw = noise(9, n / 2);
    r.a.words()[..n].copy_from_slice(&yw);
    r.b.words()[..n / 2].copy_from_slice(&uvw);
    let d = surface(&r.dst, W, H, Format::Xrgb8888);
    fill_noise(&mut r.dst, &d, 10);
    let mut cb = CmdBuf::new();
    compute(r)
        .nv12_to_xrgb(&mut cb, &src, &d, Matrix::Bt601)
        .map_err(|_| -6)?;
    r.run(&cb)?;
    if !r.hw {
        return Ok(None);
    }
    let yb: Vec<u8> = yw.iter().flat_map(|w| w.to_le_bytes()).collect();
    let uvb: Vec<u8> = uvw.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut want = vec![0; (W * H) as usize];
    let (p, w, h) = (pitch as usize, W as usize, H as usize);
    reference::nv12_to_xrgb(Matrix::Bt601, &yb, p, &uvb, p, w, h, &mut want, w);
    Ok(Some(diff(&rows(&mut r.dst, &d), &want, u32::MAX)))
}

fn rotate(r: &mut Rig, rot: Rotation) -> Result<Option<Diff>, i32> {
    let s = surface(&r.a, W, H, Format::Xrgb8888);
    let (dw, dh) = match rot {
        Rotation::Deg90 | Rotation::Deg270 => (H, W),
        _ => (W, H),
    };
    let d = surface(&r.dst, dw, dh, Format::Xrgb8888);
    let src = fill_noise(&mut r.a, &s, 11);
    fill_noise(&mut r.dst, &d, 12);
    let mut cb = CmdBuf::new();
    compute(r).rotate(&mut cb, &s, &d, rot).map_err(|_| -6)?;
    r.run(&cb)?;
    if !r.hw {
        return Ok(None);
    }
    let mut want = vec![0; (dw * dh) as usize];
    reference::rotate(
        &src,
        W as usize,
        W as usize,
        H as usize,
        &mut want,
        dw as usize,
        rot,
    );
    Ok(Some(diff(&rows(&mut r.dst, &d), &want, u32::MAX)))
}
