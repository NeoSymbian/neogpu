; SPDX-License-Identifier: Apache-2.0
; neogpu rotate: dst(x, y) = src(ax*x + bx*y + cx, ay*x + by*y + cy), 32-bit pixels; any quarter turn or flip.
; One invocation per destination pixel, 64 a workgroup along x; groups = (ceil(w / 64), h, 1). ir3 for the A615,
; assembled by tools/ir3asm. Delays are by hand: 6 cycles (rpt5)nop after an ALU result another instruction reads,
; (sy) on the first reader of a load.
; c0 = src iova lo, hi, dst iova lo, hi
; c1 = src stride (pixels), dst stride (pixels), dst width, -
; c2 = ax, bx, cx, -   c3 = ay, by, cy, -   (signed)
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
mov.u32u32 r3.x, c2.x
mov.u32u32 r3.y, c2.y
mov.u32u32 r3.z, c2.z
mov.u32u32 r4.x, c3.x
mov.u32u32 r4.y, c3.y
mov.u32u32 r4.z, c3.z
(rpt5)nop
shl.b r0.y, r0.y, 6
(rpt5)nop
add.u r0.y, r0.y, r0.x
(rpt5)nop
cmps.u.lt p0.x, r0.y, r2.z
mad.s24 r3.w, r3.x, r0.y, r3.z
mad.s24 r4.w, r4.x, r0.y, r4.z
mad.u24 r5.y, r0.z, r2.y, r0.y
(rpt5)nop
mad.s24 r3.w, r3.y, r0.z, r3.w
mad.s24 r4.w, r4.y, r0.z, r4.w
br !p0.x, #skip
(rpt5)nop
mad.u24 r5.x, r4.w, r2.x, r3.w
(rpt5)nop
ldg.a.u32 r6.x, g[r1.x+(r5.x<<2)], 1
(sy)(rpt5)nop
stg.a.u32 g[r1.z+(r5.y<<2)], r6.x, 1
skip:
(jp)nop
end
nop
