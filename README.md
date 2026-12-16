# neogpu

The Adreno GPU user-side driver for [NeoSymbian](https://github.com/NeoSymbian) (stage GX7's foundation): `no_std`
Rust that builds PM4 command streams for the Adreno a6xx, starting with 2D blits (fills, copies, scaled copies) for
the compositor. The kernel side (GMU/CP bring-up, IOMMU, submit) lives in NeoSymbian/kernel; this repo only builds the
command buffers and hands them to a `Submit` implementation. The e32 GPU binding that implements it comes later.

| Path | What | Licence |
|---|---|---|
| `crates/adreno-regs` | a6xx register offsets, bitfield packers, enums and type-7 opcodes, generated from Mesa's register database (`src/generated.rs`, committed) | Apache-2.0; `generated.rs` MIT (Mesa's notice inside) |
| `crates/neogpu` | `CmdBuf` (type-4 writes and type-7 packets with the a6xx parity rules; `CP_MEM_WRITE`, `CP_EVENT_WRITE` fences, `CP_WAIT_FOR_IDLE`, `CP_INDIRECT_BUFFER`), the `Blitter` 2D planner, `dump` (a decoder for logs and golden files), the `Submit` trait | Apache-2.0 |
| `crates/neogpu/tests/golden` | each operation's dword stream, decoded, one dword per line | Apache-2.0 |
| `tools/gen-regs.py` | the generator: keeps CP, RBBM, UCHE, the 2D blitter (`RB_A2D_*`, `GRAS_A2D_*`, `TPL1_A2D_*`, `SP_A2D_*`), the CCU setup and a few PM4 packet layouts | Apache-2.0 |

## Chips

One `Chip` entry per supported Adreno, holding the facts the command streams depend on (from Mesa's
`freedreno_devices.py`); everything else is the common a6xx path.

| Chip | Device | Generation | State | Differences that matter here |
|---|---|---|---|---|
| A615 | Pixel 3a XL (SDM670) | a6xx gen1 | `Chip::A615`, golden-tested, not run on hardware yet | 1 CCU (sysmem CCU colour offset 64 KiB), `blit_wfi_quirk` |
| A630 | OnePlus 6T (SDM845) | a6xx gen1 | later | 2 CCUs (offset 128 KiB), `QCTDD04536579` (`RB_DBG_ECO_CNTL` bit 24 around blits), no `blit_wfi_quirk` |

## Where the sequences come from

Mesa (MIT, pinned in `fork/mesa`, tag mesa-26.3.2): register facts from `src/freedreno/registers/adreno/*.xml`;
the blit sequences from the gallium driver's `fd6_blitter.cc` (`handle_rgba_blit`, `emit_setup`,
`emit_blit_texture_setup`, `emit_blit_src`/`_dst`, `emit_blit_fini`, `fd6_clear_surface`, `emit_clear_color`) and
the quirks from turnip's `tu_clear_blit.cc` (`r2d_run`). Each function in `crates/neogpu/src/blit.rs` names the one
it follows. Mesa 26 renamed the 2D registers (`RB_2D_*` → `RB_A2D_*`, `SP_PS_2D_SRC*` → `TPL1_A2D_SRC_TEXTURE_*`,
`SP_2D_DST_FORMAT` → `SP_A2D_OUTPUT_INFO`); the generated names follow the XML.

## Build

```sh
cargo fmt --all --check && cargo clippy --all-targets -- -D warnings && cargo test   # host
cargo build -p adreno-regs -p neogpu --target thumbv7em-none-eabihf                  # the no_std check
cargo arm -p adreno-regs -p neogpu                                                   # the Symbian target
```

The toolchain is the nightly the Symbian workspaces pin (`rust-toolchain.toml`, as NeoSymbian/e32-rs);
`targets/armv8a-neosymbian-eabi.json` is a byte-identical copy of e32-rs's.

Regenerate the registers after a Mesa bump, then check the diff and the tests:

```sh
python3 tools/gen-regs.py ../fork/mesa > crates/adreno-regs/src/generated.rs
```

After an intended change to a command stream: `BLESS=1 cargo test --test golden` and review the golden diff.

Mesa's own decoder (`cffdump`) was not built: it reads `.rd` captures, needs GNU bison 3 (macOS ships 2.3) and a
meson + mako environment; `neogpu::dump` covers the golden files for now.
