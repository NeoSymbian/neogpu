// SPDX-License-Identifier: Apache-2.0
//! PM4 type-4 (register write) and type-7 (CP opcode) packets, as a6xx's CP parses them (Mesa
//! `src/freedreno/common/freedreno_pm4.h`).
use adreno_regs::*;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

/// Mesa's `pm4_odd_parity_bit`: the bit that makes `v` plus it have an odd number of ones.
pub const fn odd_parity(v: u32) -> u32 {
    (v.count_ones() & 1) ^ 1
}

/// Type-4 header: write `cnt` (1..=127) dwords to consecutive registers from `reg` (Mesa `pm4_pkt4_hdr`).
pub const fn pkt4_hdr(reg: u32, cnt: u32) -> u32 {
    CP_TYPE4_PKT | cnt | (odd_parity(cnt) << 7) | ((reg & 0x3ffff) << 8) | (odd_parity(reg) << 27)
}

/// Type-7 header: CP opcode `op` with a `cnt`-dword payload (Mesa `pm4_pkt7_hdr`).
pub const fn pkt7_hdr(op: u32, cnt: u32) -> u32 {
    CP_TYPE7_PKT | cnt | (odd_parity(cnt) << 15) | ((op & 0x7f) << 16) | (odd_parity(op) << 23)
}

const PKT4_MAX: usize = 0x7e; // Mesa asserts cnt < 0x7f
const PKT7_MAX: usize = 0x3fff;

const fn lo(v: u64) -> u32 {
    v as u32
}

const fn hi(v: u64) -> u32 {
    (v >> 32) as u32
}

/// A command stream being built: whole packets appended to a `Vec<u32>`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CmdBuf {
    dw: Vec<u32>,
}

impl CmdBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.dw
    }

    pub fn clear(&mut self) {
        self.dw.clear();
    }

    /// Writes `vals` to the registers `reg`, `reg + 1`, … in one type-4 packet.
    ///
    /// # Panics
    /// If `vals` is empty or longer than 126 dwords, or `reg` is 0 or wider than 18 bits (Mesa asserts the same).
    pub fn pkt4(&mut self, reg: u32, vals: &[u32]) {
        assert!(
            !vals.is_empty() && vals.len() <= PKT4_MAX,
            "pkt4 of {} dwords",
            vals.len()
        );
        assert!(reg != 0 && reg <= 0x3ffff, "pkt4 to register {reg:#x}");
        self.dw.push(pkt4_hdr(reg, vals.len() as u32));
        self.dw.extend_from_slice(vals);
    }

    pub fn reg(&mut self, reg: u32, val: u32) {
        self.pkt4(reg, &[val]);
    }

    /// Writes `(register, value)` pairs in order, one type-4 packet per run of consecutive registers (Mesa's
    /// `fd_ncrb` on A6XX, which has no `CP_NON_CONTEXT_REG_BUNCH`). A 64-bit register is two pairs, low first.
    pub fn regs(&mut self, writes: &[(u32, u32)]) {
        let mut rest = writes;
        while let Some(&(start, _)) = rest.first() {
            let run = rest
                .iter()
                .zip(start..)
                .take(PKT4_MAX)
                .take_while(|((r, _), want)| r == want)
                .count();
            let (head, tail) = rest.split_at(run);
            assert!(
                start != 0 && start <= 0x3ffff,
                "pkt4 to register {start:#x}"
            );
            self.dw.push(pkt4_hdr(start, run as u32));
            self.dw.extend(head.iter().map(|&(_, v)| v));
            rest = tail;
        }
    }

    /// A type-7 packet: opcode `op` and its payload.
    ///
    /// # Panics
    /// If the payload is longer than 0x3fff dwords.
    pub fn pkt7(&mut self, op: u32, payload: &[u32]) {
        assert!(
            payload.len() <= PKT7_MAX,
            "pkt7 of {} dwords",
            payload.len()
        );
        self.dw.push(pkt7_hdr(op, payload.len() as u32));
        self.dw.extend_from_slice(payload);
    }

    /// `CP_WAIT_FOR_IDLE`: wait until the GPU has finished all earlier work.
    pub fn wait_for_idle(&mut self) {
        self.pkt7(CP_WAIT_FOR_IDLE, &[]);
    }

    /// `CP_WAIT_FOR_ME`: wait until the micro-engine has caught up with the prefetch parser.
    pub fn wait_for_me(&mut self) {
        self.pkt7(CP_WAIT_FOR_ME, &[]);
    }

    /// `CP_MEM_WRITE`: the CP stores `data` at `iova`.
    ///
    /// # Panics
    /// If `data` is longer than 0x3ffd dwords.
    pub fn mem_write(&mut self, iova: u64, data: &[u32]) {
        assert!(
            data.len() <= PKT7_MAX - 2,
            "mem_write of {} dwords",
            data.len()
        );
        self.dw.push(pkt7_hdr(CP_MEM_WRITE, 2 + data.len() as u32));
        self.dw.extend_from_slice(&[lo(iova), hi(iova)]);
        self.dw.extend_from_slice(data);
    }

    /// `CP_EVENT_WRITE` of an event that takes no address (`PC_CCU_INVALIDATE_COLOR`, `DEBUG_LABEL` …).
    pub fn event_write(&mut self, event: u32) {
        self.pkt7(CP_EVENT_WRITE, &[CP_EVENT_WRITE_0_EVENT(event)]);
    }

    /// `CP_EVENT_WRITE` of a `*_TS` event: when it is done the GPU writes `value` to `iova` (Mesa a6xx
    /// `__event_write` with `needs_seqno`).
    pub fn event_write_ts(&mut self, event: u32, iova: u64, value: u32) {
        self.pkt7(
            CP_EVENT_WRITE,
            &[
                CP_EVENT_WRITE_0_EVENT(event) | CP_EVENT_WRITE_0_TIMESTAMP,
                lo(iova),
                hi(iova),
                value,
            ],
        );
    }

    /// Writes `seqno` to `iova` once everything before has landed in memory (Mesa `fd6_fence_write`:
    /// `CACHE_FLUSH_TS`).
    pub fn fence(&mut self, iova: u64, seqno: u32) {
        self.event_write_ts(CACHE_FLUSH_TS, iova, seqno);
    }

    /// `CP_INDIRECT_BUFFER`: run `dwords` dwords of packets at `iova`, then continue here.
    pub fn indirect_buffer(&mut self, iova: u64, dwords: u32) {
        self.pkt7(
            CP_INDIRECT_BUFFER,
            &[lo(iova), hi(iova), CP_INDIRECT_BUFFER_2_IB_SIZE(dwords)],
        );
    }

    /// `CP_SET_MARKER` in render-mode form (`RM6_*`, Mesa `fd6_set_render_mode`).
    pub fn set_marker(&mut self, mode: u32) {
        self.pkt7(CP_SET_MARKER, &[CP_SET_MARKER_0_MODE(mode)]);
    }
}

fn name_in(table: &[(u32, &'static str)], key: u32) -> Option<&'static str> {
    table
        .binary_search_by_key(&key, |&(k, _)| k)
        .ok()
        .map(|i| table[i].1)
}

/// One line per dword: `0x%08x  // decoded`, packet headers decoded with their parity checked, register writes
/// named. For golden files and logs.
pub fn dump(dw: &[u32]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < dw.len() {
        let h = dw[i];
        let (what, regs, n) = match h >> 28 {
            4 => {
                let (reg, cnt) = ((h >> 8) & 0x3ffff, h & 0x7f);
                let ok = h == pkt4_hdr(reg, cnt);
                let name = adreno_regs::reg_name(reg).unwrap_or("?");
                let bad = if ok { "" } else { " BAD HEADER" };
                (
                    alloc::format!("pkt4 {name} ({reg:#06x}) x{cnt}{bad}"),
                    Some(reg),
                    cnt,
                )
            }
            7 => {
                let (op, cnt) = ((h >> 16) & 0x7f, h & 0x3fff);
                let ok = h == pkt7_hdr(op, cnt);
                let name = name_in(PM4_NAMES, op).unwrap_or("?");
                let bad = if ok { "" } else { " BAD HEADER" };
                (
                    alloc::format!("pkt7 {name} ({op:#04x}) len {cnt}{bad}"),
                    None,
                    cnt,
                )
            }
            _ => (String::from("? not a type-4/7 header"), None, 0),
        };
        let _ = writeln!(out, "0x{h:08x}  // {what}");
        for j in 0..n {
            let Some(&v) = dw.get(i + 1 + j as usize) else {
                let _ = writeln!(out, "// truncated packet");
                return out;
            };
            match regs {
                Some(r) => {
                    let name = adreno_regs::reg_name(r + j).unwrap_or("?");
                    let _ = writeln!(out, "0x{v:08x}  //   {name}");
                }
                None => {
                    let _ = writeln!(out, "0x{v:08x}  //   [{j}]");
                }
            }
        }
        i += 1 + n as usize;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_match_mesa_parity_rules() {
        // Values Mesa's pm4_pkt7_hdr/pm4_pkt4_hdr produce (well-known from freedreno cmdstream dumps).
        assert_eq!(pkt7_hdr(CP_NOP, 0), 0x7010_8000);
        assert_eq!(pkt7_hdr(CP_WAIT_FOR_IDLE, 0), 0x7026_8000);
        assert_eq!(odd_parity(0), 1);
        assert_eq!(odd_parity(1), 0);
        assert_eq!(odd_parity(0b11), 1);
        assert_eq!(odd_parity(0x8000_0001), 1);
        // every header has odd parity in its count and register/opcode fields
        let h = pkt4_hdr(REG_A6XX_RB_A2D_BLT_CNTL, 3);
        assert_eq!((h & 0xff).count_ones() % 2, 1);
        assert_eq!(((h >> 8) & 0xfffff).count_ones() % 2, 1);
    }

    #[test]
    fn regs_merges_consecutive_registers() {
        let mut cb = CmdBuf::new();
        cb.regs(&[
            (0x8c00, 1),
            (0x8c01, 2),
            (0x8c17, 3),
            (0x8c18, 4),
            (0x8c19, 5),
        ]);
        assert_eq!(
            cb.as_slice(),
            &[pkt4_hdr(0x8c00, 2), 1, 2, pkt4_hdr(0x8c17, 3), 3, 4, 5]
        );
    }

    #[test]
    fn regs_splits_runs_longer_than_a_packet() {
        let writes: Vec<(u32, u32)> = (0..200).map(|i| (0x100 + i, i)).collect();
        let mut cb = CmdBuf::new();
        cb.regs(&writes);
        let dw = cb.as_slice();
        assert_eq!(dw[0], pkt4_hdr(0x100, 126));
        assert_eq!(dw[127], pkt4_hdr(0x100 + 126, 74));
        assert_eq!(dw.len(), 202);
    }

    #[test]
    fn dump_flags_bad_parity() {
        let s = dump(&[pkt7_hdr(CP_NOP, 0) ^ (1 << 15)]);
        assert!(s.contains("BAD HEADER"), "{s}");
    }
}
