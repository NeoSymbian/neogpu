// SPDX-License-Identifier: Apache-2.0
//! [`Submit`] over `e32::gpu` (the NeoGpu LDD, uAPI v1): each command stream is copied into one write-combined
//! buffer this backend owns and submitted on queue 0.
use crate::{BoRef, Error, Fence, Submit};
use alloc::vec::Vec;
use e32::chunk::Chunk;
use e32::gpu::Gpu;
use e32::sys::gpu::{self as g, TNeoGpuSubmitBo, TNeoGpuSubmitCmd};

const KERR_OVERFLOW: i32 = -9;
const WAIT_NS: i64 = 5_000_000_000;

/// A buffer object of this channel: its handle, GPU address and CPU mapping.
#[derive(Debug)]
pub struct Bo {
    pub handle: u32,
    pub iova: u64,
    pub size: usize,
    map: Chunk,
}

impl Bo {
    /// A new write-combined buffer of `size` bytes (rounded up to 4 KB by the driver), zeroed.
    ///
    /// # Errors
    /// The driver's (`KErrNoMemory` …).
    pub fn new(gpu: &Gpu, size: usize) -> Result<Self, Error> {
        let handle = gpu.gem_new(size as u64, g::BO_WC).map_err(Error)?;
        let iova = gpu.iova(handle).map_err(Error)?;
        let map = gpu.map(handle).map_err(Error)?;
        Ok(Bo {
            handle,
            iova,
            size,
            map,
        })
    }

    /// The CPU view of the buffer as words (write-combined: write in order, read back slowly).
    pub fn words(&mut self) -> &mut [u32] {
        // SAFETY: the chunk maps the whole buffer while `self.map` lives; `&mut self` makes the view exclusive.
        unsafe { core::slice::from_raw_parts_mut(self.map.base().cast::<u32>(), self.size / 4) }
    }

    pub fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: as `words`.
        unsafe { core::slice::from_raw_parts_mut(self.map.base(), self.size) }
    }
}

/// The submit path: one IB buffer, reused once the previous submit has retired.
#[derive(Debug)]
pub struct E32Gpu<'a> {
    gpu: &'a Gpu,
    ib: Bo,
    last: Option<u32>,
}

impl<'a> E32Gpu<'a> {
    /// With an IB buffer of `ib_bytes`.
    ///
    /// # Errors
    /// The driver's.
    pub fn new(gpu: &'a Gpu, ib_bytes: usize) -> Result<Self, Error> {
        Ok(E32Gpu {
            gpu,
            ib: Bo::new(gpu, ib_bytes)?,
            last: None,
        })
    }

    /// Waits until `fence` has retired (`KErrTimedOut` after 5 s, `KErrAbort` if the GPU faulted on it).
    ///
    /// # Errors
    /// The driver's.
    pub fn wait(&self, fence: Fence) -> Result<(), Error> {
        self.gpu.wait_fence(0, fence.0, WAIT_NS).map_err(Error)
    }
}

impl Submit for E32Gpu<'_> {
    fn submit(&mut self, ib: &[u32], bos: &[BoRef]) -> Result<Fence, Error> {
        if ib.len() * 4 > self.ib.size {
            return Err(Error(KERR_OVERFLOW));
        }
        // shortcut: one IB buffer, so a submit waits for the last one; a ring of IBs when GX8 needs overlap
        if let Some(f) = self.last.take() {
            self.gpu.wait_fence(0, f, WAIT_NS).map_err(Error)?;
        }
        self.ib.words()[..ib.len()].copy_from_slice(ib);
        let mut list: Vec<TNeoGpuSubmitBo> = Vec::with_capacity(bos.len() + 1);
        list.push(TNeoGpuSubmitBo {
            i_flags: g::SUBMIT_BO_READ,
            i_handle: self.ib.handle,
            i_presumed: 0,
        });
        list.extend(bos.iter().map(|b| TNeoGpuSubmitBo {
            i_flags: if b.write {
                g::SUBMIT_BO_READ | g::SUBMIT_BO_WRITE
            } else {
                g::SUBMIT_BO_READ
            },
            i_handle: b.handle,
            i_presumed: 0,
        }));
        let cmd = TNeoGpuSubmitCmd {
            i_type: g::CMD_BUF,
            i_submit_idx: 0,
            i_submit_offset: 0,
            i_size: (ib.len() * 4) as u32,
            ..TNeoGpuSubmitCmd::default()
        };
        let f = self.gpu.submit(0, &list, &[cmd], &[], &[]).map_err(Error)?;
        self.last = Some(f);
        Ok(Fence(f))
    }
}
