// SPDX-License-Identifier: Apache-2.0
//! The compute kernels on the host: an interpreter for the ir3 subset `shaders/*.asm` use runs each kernel over every
//! invocation of the grid the command stream asks for, with the constants the stream loads, on a flat "GPU memory";
//! the result must equal `neogpu::reference` bit for bit. It also checks the hand-written delays: 3 cycles between an
//! ALU result and an ALU reader, 6 before a load, store or branch reads it (Mesa `ir3_delayslots` on a6xx), and a
//! `(sy)` between a load and its first reader. What it can't check is the hardware state around the kernel.
use neogpu::reference;
use neogpu::shaders;
use neogpu::{CmdBuf, Compute, Format, Matrix, Nv12, Rotation, Surface, pkt7_hdr};
use std::collections::HashMap;

const SHADERS: u64 = 0x10_0000;

#[derive(Clone, Copy, Debug)]
enum Src {
    Reg(usize),
    Const(usize),
    Imm(u32),
}

#[derive(Clone, Debug)]
struct Ins {
    sy: bool,
    cycles: usize,
    op: String,
    dst: Option<usize>,
    srcs: Vec<Src>,
    /// ldg/stg: base register pair and offset register
    mem: Option<(usize, usize)>,
    label: Option<String>,
}

fn reg(s: &str) -> usize {
    let s = s.trim();
    let (n, c) = s[1..]
        .split_once('.')
        .unwrap_or_else(|| panic!("register {s}"));
    let c = "xyzw".find(c).unwrap_or_else(|| panic!("component {s}"));
    n.parse::<usize>().unwrap() * 4 + c
}

fn src(s: &str) -> Src {
    let s = s.trim();
    match s.as_bytes()[0] {
        b'r' => Src::Reg(reg(s)),
        b'c' => Src::Const(reg(s)),
        _ => Src::Imm(if let Some(h) = s.strip_prefix("0x") {
            u32::from_str_radix(h, 16).unwrap()
        } else {
            s.parse::<i32>().unwrap() as u32
        }),
    }
}

/// `g[rA.x+(rB.x<<2)]` → (rA, rB)
fn gaddr(s: &str) -> (usize, usize) {
    let inner = s
        .trim()
        .strip_prefix("g[")
        .unwrap()
        .strip_suffix(']')
        .unwrap();
    let (base, off) = inner.split_once("+(").unwrap();
    let off = off.strip_suffix("<<2)").expect("u32 offsets only");
    (reg(base), reg(off))
}

struct Program {
    ins: Vec<Ins>,
    labels: HashMap<String, usize>,
}

fn parse(path: &str) -> Program {
    let text = std::fs::read_to_string(path).unwrap();
    let mut ins = Vec::new();
    let mut labels = HashMap::new();
    for line in text.lines() {
        let line = line.split(';').next().unwrap().trim();
        if line.is_empty() || line.starts_with('@') {
            continue;
        }
        if let Some(l) = line.strip_suffix(':') {
            labels.insert(l.to_string(), ins.len());
            continue;
        }
        let mut rest = line;
        let (mut sy, mut rpt) = (false, 0);
        while let Some(r) = rest.strip_prefix('(') {
            let (flag, tail) = r.split_once(')').unwrap();
            match flag {
                "sy" => sy = true,
                "jp" => {}
                f if f.starts_with("rpt") => rpt = f[3..].parse().unwrap(),
                f => panic!("flag {f}"),
            }
            rest = tail;
        }
        let (op, args) = rest.split_once(' ').unwrap_or((rest, ""));
        let mut i = Ins {
            sy,
            cycles: rpt + 1,
            op: op.to_string(),
            dst: None,
            srcs: Vec::new(),
            mem: None,
            label: None,
        };
        match op {
            "nop" | "end" => {}
            "br" => {
                let (p, l) = args.split_once(", #").unwrap();
                assert_eq!(p, "!p0.x");
                i.label = Some(l.to_string());
            }
            "ldg.a.u32" => {
                let (d, rest) = args.split_once(", ").unwrap();
                let (g, n) = rest.rsplit_once(", ").unwrap();
                assert_eq!(n, "1");
                i.dst = Some(reg(d));
                i.mem = Some(gaddr(g));
            }
            "stg.a.u32" => {
                let (g, rest) = args.split_once("], ").unwrap();
                let (v, n) = rest.split_once(", ").unwrap();
                assert_eq!(n, "1");
                i.mem = Some(gaddr(&format!("{g}]")));
                i.srcs.push(src(v));
            }
            _ => {
                let mut parts = args.split(", ");
                let d = parts.next().unwrap();
                i.dst = Some(if d == "p0.x" { usize::MAX } else { reg(d) });
                i.srcs = parts.map(src).collect();
            }
        }
        ins.push(i);
    }
    Program { ins, labels }
}

/// The hand-written delays, statically, on the straight-line order (the only branch skips forward to the end).
fn check_delays(p: &Program, name: &str) {
    let mut cycle = 0;
    // register -> (cycle written, by a load)
    let mut written: HashMap<usize, (usize, bool)> = HashMap::new();
    let mut synced_after = 0;
    for (n, i) in p.ins.iter().enumerate() {
        if i.sy {
            synced_after = cycle;
        }
        let mut reads: Vec<usize> = i
            .srcs
            .iter()
            .filter_map(|s| if let Src::Reg(r) = s { Some(*r) } else { None })
            .collect();
        if let Some((b, o)) = i.mem {
            reads.extend([b, b + 1, o]);
        }
        if i.op == "br" {
            reads.push(usize::MAX);
        }
        let needs = if i.mem.is_some() || i.op == "br" {
            6
        } else {
            3
        };
        for r in reads {
            if let Some(&(at, load)) = written.get(&r) {
                if load {
                    assert!(
                        synced_after > at,
                        "{name}: instruction {n} ({}) reads a load's result without (sy)",
                        i.op
                    );
                } else {
                    assert!(
                        cycle - at > needs,
                        "{name}: instruction {n} ({}) reads r{} {} cycles after it was written, needs {needs}",
                        i.op,
                        r / 4,
                        cycle - at - 1
                    );
                }
            }
        }
        if let Some(d) = i.dst {
            written.insert(d, (cycle, i.op.starts_with("ldg")));
        }
        cycle += i.cycles;
    }
}

fn s24(v: u32) -> i32 {
    ((v << 8) as i32) >> 8
}

/// Runs one invocation.
fn run(p: &Program, consts: &[u32], lid: u32, wg: [u32; 2], mem: &mut [u8]) {
    let mut r = [0u32; 49 * 4];
    let mut p0 = false;
    r[0] = lid;
    r[48 * 4] = wg[0];
    r[48 * 4 + 1] = wg[1];
    let mut pc = 0;
    loop {
        let i = &p.ins[pc];
        pc += 1;
        let v = |s: &Src| match *s {
            Src::Reg(x) => r[x],
            Src::Const(x) => consts[x],
            Src::Imm(x) => x,
        };
        let a: Vec<u32> = i.srcs.iter().map(v).collect();
        let out = match i.op.as_str() {
            "nop" => None,
            "end" => return,
            "br" => {
                if !p0 {
                    pc = p.labels[i.label.as_ref().unwrap()];
                }
                None
            }
            "mov.u32u32" => Some(a[0]),
            "shl.b" => Some(a[0] << (a[1] & 31)),
            "shr.b" => Some(a[0] >> (a[1] & 31)),
            "ashr.b" => Some(((a[0] as i32) >> (a[1] & 31)) as u32),
            "and.b" => Some(a[0] & a[1]),
            "or.b" => Some(a[0] | a[1]),
            "add.u" => Some(a[0].wrapping_add(a[1])),
            "sub.s" => Some(a[0].wrapping_sub(a[1])),
            "max.s" => Some((a[0] as i32).max(a[1] as i32) as u32),
            "min.s" => Some((a[0] as i32).min(a[1] as i32) as u32),
            "mul.u24" => Some((a[0] & 0xff_ffff).wrapping_mul(a[1] & 0xff_ffff)),
            "mul.s24" => Some(s24(a[0]).wrapping_mul(s24(a[1])) as u32),
            "mad.u24" => Some(
                (a[0] & 0xff_ffff)
                    .wrapping_mul(a[1] & 0xff_ffff)
                    .wrapping_add(a[2]),
            ),
            "mad.s24" => Some(s24(a[0]).wrapping_mul(s24(a[1])).wrapping_add(a[2] as i32) as u32),
            "cmps.u.lt" => {
                p0 = a[0] < a[1];
                None
            }
            "ldg.a.u32" | "stg.a.u32" => {
                let (b, o) = i.mem.unwrap();
                let at = (u64::from(r[b]) | u64::from(r[b + 1]) << 32) + (u64::from(r[o]) << 2);
                let at = at as usize;
                if i.op == "stg.a.u32" {
                    mem[at..at + 4].copy_from_slice(&a[0].to_le_bytes());
                    None
                } else {
                    Some(u32::from_le_bytes(mem[at..at + 4].try_into().unwrap()))
                }
            }
            op => panic!("no {op} in the interpreter"),
        };
        if let (Some(d), Some(x)) = (i.dst, out) {
            r[d] = x;
        }
    }
}

/// The kernel a stream runs (by its SP_CS_BASE), its constants and its grid, from the stream itself.
fn launch(cb: &CmdBuf) -> (u64, Vec<u32>, [u32; 2]) {
    let dw = cb.as_slice();
    let base_hdr = neogpu::pkt4_hdr(adreno_regs::REG_A6XX_SP_CS_BASE, 2);
    let b = dw.iter().position(|&h| h == base_hdr).unwrap();
    let base = u64::from(dw[b + 1]) | u64::from(dw[b + 2]) << 32;
    let mut consts = Vec::new();
    let mut grid = [0; 2];
    let mut i = 0;
    while i < dw.len() {
        let h = dw[i];
        let n = if h >> 28 == 7 { h & 0x3fff } else { h & 0x7f } as usize;
        let constants = adreno_regs::CP_LOAD_STATE6_0_STATE_TYPE(adreno_regs::ST6_CONSTANTS);
        if h >> 28 == 7
            && (h >> 16) & 0x7f == adreno_regs::CP_LOAD_STATE6_FRAG
            && dw[i + 1] & adreno_regs::CP_LOAD_STATE6_0_STATE_TYPE(3) == constants
        {
            consts = dw[i + 4..i + 1 + n].to_vec(); // ST6_CONSTANTS
        }
        if h == pkt7_hdr(adreno_regs::CP_EXEC_CS, 4) {
            grid = [dw[i + 2], dw[i + 3]];
        }
        i += 1 + n;
    }
    (base, consts, grid)
}

fn execute(cb: &CmdBuf, mem: &mut [u8]) {
    let (base, consts, grid) = launch(cb);
    let blob = Compute::shader_code();
    let at = ((base - SHADERS) / 4) as usize;
    let (name, _) = [
        ("blend", shaders::BLEND),
        ("nv12", shaders::NV12),
        ("rotate", shaders::ROTATE),
    ]
    .into_iter()
    .find(|(_, k)| blob[at..].starts_with(k.code))
    .expect("SP_CS_BASE points at no kernel");
    let path = format!("{}/../../shaders/{name}.asm", env!("CARGO_MANIFEST_DIR"));
    let p = parse(&path);
    check_delays(&p, name);
    for wy in 0..grid[1] {
        for wx in 0..grid[0] {
            for lid in 0..64 {
                run(&p, &consts, lid, [wx, wy], mem);
            }
        }
    }
}

/// Deterministic noise.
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

fn put(mem: &mut [u8], at: u64, words: &[u32]) {
    for (i, w) in words.iter().enumerate() {
        let a = at as usize + 4 * i;
        mem[a..a + 4].copy_from_slice(&w.to_le_bytes());
    }
}

fn get(mem: &[u8], at: u64, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| {
            let a = at as usize + 4 * i;
            u32::from_le_bytes(mem[a..a + 4].try_into().unwrap())
        })
        .collect()
}

fn surface(iova: u64, w: u32, h: u32) -> Surface {
    Surface {
        iova,
        pitch: (w * 4).next_multiple_of(64),
        w,
        h,
        format: Format::Xrgb8888,
    }
}

const W: u32 = 100; // not a multiple of the workgroup: the edge invocations must not write
const H: u32 = 7;

fn compute() -> Compute {
    Compute::new(neogpu::Chip::A615, SHADERS, 0x1000)
}

#[test]
fn blend_matches_neoui_render() {
    for t in [0, 1, 77, 128, 255, 256] {
        let mut mem = vec![0u8; 0x8_0000];
        let (a, b, d) = (
            surface(0x2_0000, W, H),
            surface(0x3_0000, W, H),
            surface(0x4_0000, W, H),
        );
        let stride = a.pitch as usize / 4;
        let (na, nb) = (
            noise(1 + t, stride * H as usize),
            noise(99 + t, stride * H as usize),
        );
        put(&mut mem, a.iova, &na);
        put(&mut mem, b.iova, &nb);
        put(&mut mem, d.iova, &vec![0xdead_beef; stride * H as usize]);
        let mut cb = CmdBuf::new();
        compute().blend(&mut cb, &a, &b, &d, t).unwrap();
        execute(&cb, &mut mem);
        let got = get(&mem, d.iova, stride * H as usize);
        let mut want = vec![0u32; W as usize];
        for y in 0..H as usize {
            let row = y * stride..y * stride + W as usize;
            reference::blend_row(&mut want, &na[row.clone()], &nb[row.clone()], t);
            assert_eq!(&got[row], &want[..], "t {t} row {y}");
            assert!(
                got[y * stride + W as usize..(y + 1) * stride]
                    .iter()
                    .all(|&p| p == 0xdead_beef),
                "wrote past the row"
            );
        }
    }
}

#[test]
fn blend_in_place() {
    let mut mem = vec![0u8; 0x8_0000];
    let (a, b) = (surface(0x2_0000, W, H), surface(0x3_0000, W, H));
    let n = a.pitch as usize / 4 * H as usize;
    let (na, nb) = (noise(5, n), noise(6, n));
    put(&mut mem, a.iova, &na);
    put(&mut mem, b.iova, &nb);
    let mut cb = CmdBuf::new();
    compute().blend(&mut cb, &a, &b, &a, 200).unwrap();
    execute(&cb, &mut mem);
    let mut want = vec![0u32; n];
    reference::blend_row(&mut want, &na, &nb, 200);
    let got = get(&mem, a.iova, n);
    for y in 0..H as usize {
        let row = y * a.pitch as usize / 4..y * a.pitch as usize / 4 + W as usize;
        assert_eq!(&got[row.clone()], &want[row]);
    }
}

#[test]
fn nv12_matches_files_yuv() {
    for m in [Matrix::Bt601, Matrix::Bt709] {
        let (w, h) = (W, H); // odd height: the last chroma row covers one luma row
        let mut mem = vec![0u8; 0x8_0000];
        let src = Nv12 {
            y: 0x2_0000,
            uv: 0x3_0000,
            y_pitch: 128,
            uv_pitch: 128,
            w,
            h,
        };
        let yb: Vec<u8> = noise(3, 128 * h as usize / 4 + 1)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let uvb: Vec<u8> = noise(4, 128 * h as usize / 4 + 1)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        mem[0x2_0000..0x2_0000 + yb.len()].copy_from_slice(&yb);
        mem[0x3_0000..0x3_0000 + uvb.len()].copy_from_slice(&uvb);
        let d = surface(0x4_0000, w, h);
        let mut cb = CmdBuf::new();
        compute().nv12_to_xrgb(&mut cb, &src, &d, m).unwrap();
        execute(&cb, &mut mem);
        let stride = d.pitch as usize / 4;
        let mut want = vec![0u32; stride * h as usize];
        reference::nv12_to_xrgb(
            m, &yb, 128, &uvb, 128, w as usize, h as usize, &mut want, stride,
        );
        let got = get(&mem, d.iova, stride * h as usize);
        for y in 0..h as usize {
            let row = y * stride..y * stride + w as usize;
            assert_eq!(&got[row.clone()], &want[row], "{m:?} row {y}");
        }
    }
}

#[test]
fn rotate_matches_reference() {
    for rot in [
        Rotation::Deg0,
        Rotation::Deg90,
        Rotation::Deg180,
        Rotation::Deg270,
    ] {
        let mut mem = vec![0u8; 0x8_0000];
        let src = surface(0x2_0000, W, H);
        let (dw, dh) = if matches!(rot, Rotation::Deg90 | Rotation::Deg270) {
            (H, W)
        } else {
            (W, H)
        };
        let dst = surface(0x4_0000, dw, dh);
        let ns = noise(7, src.pitch as usize / 4 * H as usize);
        put(&mut mem, src.iova, &ns);
        let mut cb = CmdBuf::new();
        compute().rotate(&mut cb, &src, &dst, rot).unwrap();
        execute(&cb, &mut mem);
        let ds = dst.pitch as usize / 4;
        let mut want = vec![0u32; ds * dh as usize];
        reference::rotate(
            &ns,
            src.pitch as usize / 4,
            W as usize,
            H as usize,
            &mut want,
            ds,
            rot,
        );
        let got = get(&mem, dst.iova, ds * dh as usize);
        for y in 0..dh as usize {
            let row = y * ds..y * ds + dw as usize;
            assert_eq!(&got[row.clone()], &want[row], "{rot:?} row {y}");
        }
    }
}
