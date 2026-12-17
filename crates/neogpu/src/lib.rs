// SPDX-License-Identifier: Apache-2.0
//! NeoSymbian's Adreno a6xx user-side driver core: a PM4 command-stream builder ([`CmdBuf`]), a 2D blit planner
//! ([`Blitter`]) that turns fills and copies of linear surfaces into the a6xx `CP_BLIT` register sequences Mesa uses,
//! and fixed compute kernels ([`Compute`]: blend, NV12 → XRGB, quarter turns) exact to the CPU references
//! ([`reference`]). Pure logic, no device access: a [`Submit`] implementation runs the result ([`e32gpu`] on the
//! Symbian target, feature `e32`).
#![no_std]

extern crate alloc;

mod blit;
mod compute;
#[cfg(feature = "e32")]
pub mod e32gpu;
mod pm4;
pub mod reference;
pub mod shaders;

pub use blit::{BlitError, Blitter, Chip, Format, Rect, Surface};
pub use compute::{Compute, Kernel, Matrix, Nv12, Rotation};
pub use pm4::{CmdBuf, dump, odd_parity, pkt4_hdr, pkt7_hdr};

/// A buffer object the command stream reads or writes, by the kernel's handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoRef {
    pub handle: u32,
    /// The GPU writes it (the kernel then orders later readers after this submit).
    pub write: bool,
}

/// The sequence number a submit signals when the GPU has finished it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fence(pub u32);

/// A submit failure: the kernel's error code (a Symbian `KErr*` value, negative).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error(pub i32);

/// The seam to the GPU: runs `ib` (an indirect buffer of PM4 packets) with `bos` resident.
pub trait Submit {
    /// # Errors
    /// The kernel refused or failed the submit.
    fn submit(&mut self, ib: &[u32], bos: &[BoRef]) -> Result<Fence, Error>;
}
