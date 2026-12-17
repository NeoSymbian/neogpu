; SPDX-License-Identifier: Apache-2.0
; neogpu blend: dst = a * (256 - t) + b * t >> 8 per channel, alpha 0xff: neoui-render's layer::blend_row on 32-bit
; XRGB pixels, the same integer steps (red and blue in one multiply), so the result is bit-exact.
; One invocation per pixel, 64 a workgroup along x; groups = (ceil(w / 64), h, 1). dst may be a or b.
; Delays by hand: (rpt5)nop (6 cycles) after an ALU result another instruction reads, (sy) on a load's first reader.
; c0 = a iova lo, hi, b iova lo, hi
; c1 = dst iova lo, hi, width, t (0..=256)
; c2 = a stride, b stride, dst stride (pixels), s = 256 - t
; c3 = 0x00ff00ff, 0x0000ff00, 0xff000000, -
@localsize 64, 1, 1
@branchstack 1
@invocationid(r0.x)
@wgid(r48.x)
mov.u32u32 r0.y, r48.x
mov.u32u32 r0.z, r48.y
mov.u32u32 r1.x, c0.x
mov.u32u32 r1.y, c0.y
mov.u32u32 r1.z, c0.z
mov.u32u32 r1.w, c0.w
mov.u32u32 r2.x, c1.x
mov.u32u32 r2.y, c1.y
mov.u32u32 r2.z, c1.z
mov.u32u32 r2.w, c1.w
mov.u32u32 r3.x, c2.x
mov.u32u32 r3.y, c2.y
mov.u32u32 r3.z, c2.z
mov.u32u32 r3.w, c2.w
mov.u32u32 r4.x, c3.x
mov.u32u32 r4.y, c3.y
mov.u32u32 r4.z, c3.z
(rpt5)nop
shl.b r0.y, r0.y, 6
(rpt5)nop
add.u r0.y, r0.y, r0.x
(rpt5)nop
cmps.u.lt p0.x, r0.y, r2.z
mad.u24 r5.x, r0.z, r3.x, r0.y
mad.u24 r5.y, r0.z, r3.y, r0.y
mad.u24 r5.z, r0.z, r3.z, r0.y
(rpt5)nop
br !p0.x, #skip
(rpt5)nop
ldg.a.u32 r6.x, g[r1.x+(r5.x<<2)], 1
ldg.a.u32 r6.y, g[r1.z+(r5.y<<2)], 1
(sy)and.b r7.x, r6.x, r4.x
and.b r7.y, r6.y, r4.x
and.b r7.z, r6.x, r4.y
and.b r7.w, r6.y, r4.y
(rpt5)nop
mul.u24 r8.x, r7.x, r3.w
mul.u24 r8.y, r7.z, r3.w
(rpt5)nop
mad.u24 r8.x, r7.y, r2.w, r8.x
mad.u24 r8.y, r7.w, r2.w, r8.y
(rpt5)nop
shr.b r8.x, r8.x, 8
shr.b r8.y, r8.y, 8
(rpt5)nop
and.b r8.x, r8.x, r4.x
and.b r8.y, r8.y, r4.y
(rpt5)nop
or.b r8.x, r8.x, r8.y
(rpt5)nop
or.b r8.x, r8.x, r4.z
(rpt5)nop
stg.a.u32 g[r2.x+(r5.z<<2)], r8.x, 1
skip:
(jp)nop
end
nop
