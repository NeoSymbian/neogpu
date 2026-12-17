; SPDX-License-Identifier: Apache-2.0
; neogpu nv12: an NV12 picture (Y plane, interleaved UV plane at half size) into 32-bit XRGB pixels (X = 0), 1:1,
; chroma nearest: Files' neo-format-media yuv.rs Colour::px with the same integer steps, so the result is bit-exact.
;   l = (Y - 16) * 298 + 128, u = U - 128, v = V - 128
;   r = (l + rv*v) >> 8, g = (l - gu*u - gv*v) >> 8, b = (l + bu*u) >> 8, each clamped to 0..=255
; One invocation per pixel, 64 a workgroup along x; groups = (ceil(w / 64), h, 1). Bytes are read as aligned words
; (the planes and pitches must be 4-byte aligned). Delays by hand as in blend.asm.
; c0 = Y iova lo, hi, UV iova lo, hi
; c1 = dst iova lo, hi, width, -
; c2 = Y pitch, UV pitch (bytes), dst stride (pixels), -
; c3 = rv, gu, gv, bu (BT.601: 409, 100, 208, 516; BT.709: 459, 55, 136, 541)
; c4 = 298, 128, -, 255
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
mov.u32u32 r4.w, c3.w
mov.u32u32 r5.x, c4.x
mov.u32u32 r5.y, c4.y
mov.u32u32 r5.w, c4.w
(rpt5)nop
shl.b r0.y, r0.y, 6
shr.b r0.w, r0.z, 1
(rpt5)nop
add.u r0.y, r0.y, r0.x
(rpt5)nop
cmps.u.lt p0.x, r0.y, r2.z
mad.u24 r6.x, r0.z, r3.x, r0.y
shr.b r6.y, r0.y, 1
mad.u24 r6.z, r0.z, r3.z, r0.y
(rpt5)nop
shl.b r6.y, r6.y, 1
shr.b r7.x, r6.x, 2
and.b r7.y, r6.x, 3
(rpt5)nop
mad.u24 r6.w, r0.w, r3.y, r6.y
shl.b r7.y, r7.y, 3
(rpt5)nop
shr.b r7.z, r6.w, 2
and.b r7.w, r6.w, 3
(rpt5)nop
shl.b r7.w, r7.w, 3
br !p0.x, #skip
(rpt5)nop
ldg.a.u32 r8.x, g[r1.x+(r7.x<<2)], 1
ldg.a.u32 r8.y, g[r1.z+(r7.z<<2)], 1
(sy)shr.b r8.x, r8.x, r7.y
shr.b r8.y, r8.y, r7.w
(rpt5)nop
and.b r9.x, r8.x, r5.w
and.b r9.y, r8.y, r5.w
shr.b r8.y, r8.y, 8
(rpt5)nop
and.b r9.z, r8.y, r5.w
sub.s r9.x, r9.x, 16
sub.s r9.y, r9.y, r5.y
(rpt5)nop
sub.s r9.z, r9.z, r5.y
mad.s24 r10.x, r9.x, r5.x, r5.y
(rpt5)nop
mad.s24 r11.x, r4.x, r9.z, r10.x
mul.s24 r11.y, r4.y, r9.y
mad.s24 r11.z, r4.w, r9.y, r10.x
(rpt5)nop
mad.s24 r11.y, r4.z, r9.z, r11.y
ashr.b r11.x, r11.x, 8
ashr.b r11.z, r11.z, 8
(rpt5)nop
sub.s r11.y, r10.x, r11.y
max.s r11.x, r11.x, 0
max.s r11.z, r11.z, 0
(rpt5)nop
ashr.b r11.y, r11.y, 8
min.s r11.x, r11.x, r5.w
min.s r11.z, r11.z, r5.w
(rpt5)nop
max.s r11.y, r11.y, 0
shl.b r11.x, r11.x, 16
(rpt5)nop
min.s r11.y, r11.y, r5.w
or.b r11.x, r11.x, r11.z
(rpt5)nop
shl.b r11.y, r11.y, 8
(rpt5)nop
or.b r11.x, r11.x, r11.y
(rpt5)nop
stg.a.u32 g[r2.x+(r6.z<<2)], r11.x, 1
skip:
(jp)nop
end
nop
