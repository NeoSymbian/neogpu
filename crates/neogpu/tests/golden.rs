// SPDX-License-Identifier: Apache-2.0
//! Each operation's dword stream against `tests/golden/<name>.txt` (`neogpu::dump` format: one hex dword per line
//! with its decoding). After an intended change: `BLESS=1 cargo test --test golden`, then review the diff.
use neogpu::{Blitter, Chip, CmdBuf, Format, Rect, Surface};

const SCRATCH: u64 = 0x1_0000_0f00;
// The Pixel 3a XL's panel as an XRGB scanout buffer (1080 × 4 bytes = 4320, rounded up to 64).
const FB: Surface = Surface {
    iova: 0x1_0010_0000,
    pitch: 4352,
    w: 1080,
    h: 2160,
    format: Format::Xrgb8888,
};
const ICON: Surface = Surface {
    iova: 0x1_0200_0000,
    pitch: 512,
    w: 128,
    h: 128,
    format: Format::Argb8888,
};
const R565: Surface = Surface {
    iova: 0x1_0300_0000,
    pitch: 2176,
    w: 1080,
    h: 2160,
    format: Format::Rgb565,
};

fn check(name: &str, cb: &CmdBuf) {
    let got = neogpu::dump(cb.as_slice());
    let path = format!("{}/tests/golden/{name}.txt", env!("CARGO_MANIFEST_DIR"));
    if std::env::var_os("BLESS").is_some() {
        std::fs::write(&path, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{path}: {e} (BLESS=1 to create)"));
    assert!(
        !got.contains("BAD HEADER"),
        "{name}: bad packet header\n{got}"
    );
    assert_eq!(got, want, "{name}: stream differs from {path}");
}

fn blitter() -> Blitter {
    Blitter::new(Chip::A615, SCRATCH)
}

#[test]
fn fill_xrgb() {
    let mut cb = CmdBuf::new();
    blitter()
        .fill(
            &mut cb,
            &FB,
            Rect {
                x: 0,
                y: 0,
                w: 1080,
                h: 96,
            },
            0xff20_4060,
        )
        .unwrap();
    check("fill_xrgb", &cb);
}

#[test]
fn fill_rgb565() {
    let mut cb = CmdBuf::new();
    blitter()
        .fill(
            &mut cb,
            &R565,
            Rect {
                x: 10,
                y: 20,
                w: 30,
                h: 40,
            },
            0x00ff_8000,
        )
        .unwrap();
    check("fill_rgb565", &cb);
}

#[test]
fn copy_xrgb() {
    let mut cb = CmdBuf::new();
    let back = Surface {
        iova: 0x1_0040_0000,
        ..FB
    };
    blitter()
        .copy(
            &mut cb,
            &back,
            &FB,
            Rect {
                x: 100,
                y: 200,
                w: 300,
                h: 400,
            },
        )
        .unwrap();
    check("copy_xrgb", &cb);
}

#[test]
fn scaled_copy_argb_to_xrgb() {
    let mut cb = CmdBuf::new();
    let src = Rect {
        x: 0,
        y: 0,
        w: 128,
        h: 128,
    };
    let dst = Rect {
        x: 476,
        y: 1016,
        w: 128,
        h: 256,
    };
    blitter()
        .scaled_copy(&mut cb, &ICON, src, &FB, dst)
        .unwrap();
    check("scaled_copy_argb_to_xrgb", &cb);
}

#[test]
fn cp_helpers() {
    let mut cb = CmdBuf::new();
    cb.mem_write(0x1_0000_0100, &[1, 2]);
    cb.event_write(adreno_regs::PC_CCU_INVALIDATE_COLOR);
    cb.fence(0x1_0000_0200, 7);
    cb.wait_for_idle();
    cb.wait_for_me();
    cb.indirect_buffer(0x1_0000_1000, 64);
    cb.set_marker(adreno_regs::RM6_BLIT2DSCALE);
    cb.pkt7(adreno_regs::CP_NOP, &[]);
    check("cp_helpers", &cb);
}

fn compute() -> neogpu::Compute {
    neogpu::Compute::new(Chip::A615, 0x1_0000_8000, SCRATCH)
}

#[test]
fn blend_xrgb() {
    let mut cb = CmdBuf::new();
    let a = Surface {
        iova: 0x1_0040_0000,
        ..FB
    };
    compute().blend(&mut cb, &a, &FB, &FB, 96).unwrap();
    check("blend_xrgb", &cb);
}

#[test]
fn nv12_to_xrgb() {
    let mut cb = CmdBuf::new();
    let src = neogpu::Nv12 {
        y: 0x1_0200_0000,
        uv: 0x1_0230_0000,
        y_pitch: 1088,
        uv_pitch: 1088,
        w: 1080,
        h: 608,
    };
    let dst = Surface { h: 608, ..FB };
    compute()
        .nv12_to_xrgb(&mut cb, &src, &dst, neogpu::Matrix::Bt601)
        .unwrap();
    check("nv12_to_xrgb", &cb);
}

#[test]
fn rotate_90() {
    let mut cb = CmdBuf::new();
    let src = Surface {
        iova: 0x1_0040_0000,
        pitch: 8640,
        w: 2160,
        h: 1080,
        format: Format::Xrgb8888,
    };
    compute()
        .rotate(&mut cb, &src, &FB, neogpu::Rotation::Deg90)
        .unwrap();
    check("rotate_90", &cb);
}
