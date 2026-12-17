#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate crates/adreno-regs/src/generated.rs from Mesa's rnndb register database.

The input XML (Mesa src/freedreno/registers, MIT, notice copied into the output) describes every Adreno generation;
this keeps only what an a6xx gen1 (A615/A618/A630) user-side driver needs: the A6XX registers whose names start with
REG_PREFIXES, the PM4 packets in PACKETS, and the enums those use. Values that the XML marks for other chips
(`variants="A7XX-"` …) are dropped.

    python3 tools/gen-regs.py ../fork/mesa > crates/adreno-regs/src/generated.rs
"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

CHIP = 6
FILES = ["adreno_common.xml", "adreno_pm4.xml", "a6xx_enums.xml", "a6xx.xml"]
# A6XX registers kept, by name prefix: CP, RBBM, UCHE, the 2D blitter and the CCU/RB setup the blitter needs, the
# compute state (SP_CS_*, the A6XX-only HLSQ_CS_*) and the A615's "magic" init registers Mesa writes before compute.
REG_PREFIXES = (
    "CP_",
    "RBBM_",
    "UCHE_",
    "RB_A2D_",
    "GRAS_A2D_",
    "TPL1_A2D_",
    "SP_A2D_",
    "RB_CCU_CNTL",
    "RB_DBG_ECO_CNTL",
    "SP_CS_",
    "HLSQ_CS_",
    "SP_MODE_CNTL",
    "SP_UPDATE_CNTL",
    "SP_NC_MODE_CNTL_2",
    "SP_CHICKEN_BITS",
    "SP_DBG_ECO_CNTL",
    "PC_MODE_CNTL",
    "PC_POWER_CNTL",
    "VFD_POWER_CNTL",
    "TPL1_DBG_ECO_CNTL",
    "GRAS_DBG_ECO_CNTL",
    "HLSQ_DBG_ECO_CNTL",
    "VPC_DBG_ECO_CNTL",
    "RB_RBP_CNTL",
)
REG_SKIP = ("PERFCTR", "PERFCOUNTER", "_PERF_", "BINDLESS")
# PM4 packet payload layouts kept (adreno_pm4.xml <domain>s).
PACKETS = (
    "CP_MEM_WRITE",
    "CP_EVENT_WRITE",
    "CP_SET_MARKER",
    "CP_BLIT",
    "CP_INDIRECT_BUFFER",
    "CP_REG_RMW",
    "CP_REG_TO_MEM",
    "CP_WAIT_REG_MEM",
    "CP_SET_DRAW_STATE",
    "CP_LOAD_STATE6",
    "CP_EXEC_CS",
)
# Enums kept even when no kept field uses them.
ENUMS = ("adreno_pm4_packet_type", "adreno_pm4_type3_packets", "vgt_event_type")


def tag(e):
    return e.tag.split("}")[-1]


def chip_ok(variants):
    """Whether a `variants` list like "A2XX-A4XX,A6XX" or "A6XX-" includes CHIP."""
    for part in variants.split(","):
        lo, dash, hi = part.partition("-")
        lo = int(lo[1])
        hi = (int(hi[1]) if hi else 99) if dash else lo
        if lo <= CHIP <= hi:
            return True
    return False


def keep(e, varset):
    """Variant filter: only `variants` against the chip varset count (others, e.g. set_marker_mode, stay)."""
    vs = e.get("varset", varset)
    return "variants" not in e.attrib or vs != "chip" or chip_ok(e.get("variants"))


class Db:
    def __init__(self, regdir):
        self.enums = {}  # name -> [(value name, value)]
        self.bitsets = {}  # name -> element
        self.roots = [ET.parse(regdir / "adreno" / f).getroot() for f in FILES]
        for root in self.roots:
            self.collect(root, "chip")

    def collect(self, e, varset):
        for c in e:
            if not keep(c, varset):
                continue
            t = tag(c)
            vs = c.get("varset", varset)
            if t == "enum":
                vals = [
                    (v.get("name"), int(v.get("value"), 0))
                    for v in c
                    if tag(v) == "value" and "value" in v.attrib and keep(v, vs)
                ]
                self.enums.setdefault(c.get("name"), vals)
            elif t == "bitset":
                self.bitsets.setdefault(c.get("name"), (c, vs))
            self.collect(c, vs)


def mask(low, high):
    return ((1 << (high - low + 1)) - 1) << low


def fields_of(db, reg, varset, width):
    """[(name or None, low, high, shr, type)] of a register, from its type= bitset, its own bitfields, or low/high."""
    out = []
    t = reg.get("type")
    if t in db.bitsets:
        bs, vs = db.bitsets[t]
        out += [f for f in bitfields(bs, vs)]
    out += bitfields(reg, varset)
    if (
        not out
        and (t is not None or "low" in reg.attrib)
        and t not in ("address", "waddress")
    ):
        out.append(
            (
                None,
                int(reg.get("low", "0")),
                int(reg.get("high", str(width - 1))),
                int(reg.get("shr", "0")),
                t,
            )
        )
    return out


def bitfields(e, varset):
    out = []
    for f in e:
        if tag(f) != "bitfield" or not keep(f, varset):
            continue
        if "pos" in f.attrib:
            low = high = int(f.get("pos"))
        else:
            low, high = int(f.get("low")), int(f.get("high"))
        out.append((f.get("name"), low, high, int(f.get("shr", "0")), f.get("type")))
    return out


class Out:
    def __init__(self, db):
        self.db = db
        self.lines = []
        self.names = set()
        self.used_enums = []
        self.reg_names = []  # (offset, name) for the decoder table

    def emit(self, s=""):
        self.lines.append(s)

    def unique(self, name):
        if name in self.names:
            raise SystemExit(f"duplicate generated name {name}")
        self.names.add(name)
        return name

    def field(self, prefix, f):
        name, low, high, shr, t = f
        full = self.unique(prefix if name is None else f"{prefix}_{name}")
        if t in self.db.enums and t not in self.used_enums:
            self.used_enums.append(t)
        m = mask(low, high)
        if t == "boolean":
            self.emit(f"pub const {full}: u32 = 0x{m:08x};")
            return
        v = "v"
        if shr:
            v = f"(v >> {shr})"
        if low:
            v = f"({v} << {low})"
        body = v if m == 0xFFFFFFFF else f"{v} & 0x{m:08x}"
        kind = f" ({t})" if t else ""
        self.emit(f"/// Bits {high}:{low}{kind}.")
        self.emit(f"pub const fn {full}(v: u32) -> u32 {{")
        self.emit(f"    {body}")
        self.emit("}")

    def array_fn(self, name, base, stride):
        index = "i" if stride == 1 else f"i * {stride}"
        self.emit(f"pub const fn {self.unique(name)}(i: u32) -> u32 {{")
        self.emit(f"    0x{base:04x} + {index}")
        self.emit("}")

    def reg(self, prefix, r, varset, offset, width, array=None):
        name = r.get("name")
        full = f"{prefix}_{name}"
        if array:
            base, stride = array
            self.array_fn("REG_" + full, base + offset, stride)
        else:
            self.emit(f"pub const {self.unique('REG_' + full)}: u32 = 0x{offset:04x};")
            self.reg_names.append((offset, full.removeprefix("A6XX_")))
            if width == 64:
                self.reg_names.append((offset + 1, full.removeprefix("A6XX_") + "_HI"))
        for f in fields_of(self.db, r, varset, width):
            self.field(full, f)

    def a6xx_domain(self, e, varset):
        for c in e:
            if not keep(c, varset):
                continue
            t = tag(c)
            vs = c.get("varset", varset)
            name = c.get("name", "")
            wanted = name.startswith(REG_PREFIXES) and not any(
                s in name for s in REG_SKIP
            )
            if t in ("reg32", "reg64") and wanted:
                self.reg(
                    "A6XX", c, vs, int(c.get("offset"), 0), 32 if t == "reg32" else 64
                )
            elif t == "array" and wanted and "offset" in c.attrib:
                base, stride = int(c.get("offset"), 0), int(c.get("stride"), 0)
                regs = [r for r in c if tag(r) in ("reg32", "reg64") and keep(r, vs)]
                if not regs:
                    self.array_fn("REG_A6XX_" + name, base, stride)
                for r in regs:
                    self.reg(
                        f"A6XX_{name}",
                        r,
                        vs,
                        int(r.get("offset"), 0),
                        32,
                        (base, stride),
                    )
            elif t == "stripe":
                self.a6xx_domain(c, vs)

    def packet(self, e, varset, prefix):
        for c in e:
            if not keep(c, varset):
                continue
            t = tag(c)
            vs = c.get("varset", varset)
            if t == "reg32":
                fs = fields_of(self.db, c, vs, 32)
                if fs:
                    self.emit(f"// dword {c.get('offset')}")
                for f in fs:
                    self.field(f"{prefix}_{c.get('name')}", f)
            elif t == "stripe":
                self.packet(c, vs, prefix)

    def enum(self, name):
        self.emit(f"// enum {name}")
        for vname, value in self.db.enums[name]:
            if vname in self.names:
                continue  # the same name in two enums (e.g. reused across generations): first wins
            self.names.add(vname)
            self.emit(f"pub const {vname}: u32 = 0x{value:x};")
        self.emit()


def license_text(regdir):
    root = ET.parse(regdir / "freedreno_copyright.xml").getroot()
    lic = next(e for e in root.iter() if tag(e) == "license")
    return lic.text.strip().splitlines()


def main():
    mesa = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parents[2] / "fork/mesa"
    )
    regdir = mesa / "src/freedreno/registers"
    db = Db(regdir)
    out = Out(db)

    out.emit("// Registers")
    for root in db.roots:
        for d in root:
            if tag(d) == "domain" and d.get("name") == "A6XX":
                out.a6xx_domain(d, d.get("varset", "chip"))
    out.emit()
    out.emit("// PM4 packet payloads (dword index in the name)")
    for root in db.roots:
        for d in root:
            if tag(d) == "domain" and d.get("name") in PACKETS and keep(d, "chip"):
                out.emit(f"// {d.get('name')}")
                out.packet(d, d.get("varset", "chip"), d.get("name"))
    out.emit()
    body = out.lines
    out.lines = []
    for name in list(ENUMS) + [e for e in out.used_enums if e not in ENUMS]:
        out.enum(name)
    enums = out.lines

    print(
        "// Generated by tools/gen-regs.py from Mesa's src/freedreno/registers/adreno/{"
        + ",".join(FILES)
        + "}. DO NOT EDIT."
    )
    print("//")
    print("// SPDX-License-Identifier: MIT")
    print(
        "// The register database is Copyright (C) 2013 Rob Clark, Ilia Mirkin and the freedreno contributors:"
    )
    print("//")
    for line in license_text(regdir):
        print(f"// {line}".rstrip())
    print()
    print("\n".join(enums))
    print("\n".join(body))
    print(
        "/// (dword offset, name) of every register above, sorted by offset: for command-stream dumps."
    )
    print("pub const REG_NAMES: &[(u32, &str)] = &[")
    for off, name in sorted(set(out.reg_names)):
        print(f'    (0x{off:04x}, "{name}"),')
    print("];")
    print()
    print(
        "/// (opcode, name) of the type-7 packets, sorted by opcode: for command-stream dumps."
    )
    print("pub const PM4_NAMES: &[(u32, &str)] = &[")
    seen = set()
    for name, value in sorted(
        db.enums["adreno_pm4_type3_packets"], key=lambda nv: nv[1]
    ):
        # an opcode reused under two names for a6xx: the first one listed
        if value not in seen:
            seen.add(value)
            print(f'    (0x{value:02x}, "{name}"),')
    print("];")


if __name__ == "__main__":
    main()
