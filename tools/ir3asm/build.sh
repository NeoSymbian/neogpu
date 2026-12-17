#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Builds tools/ir3asm against a host build of Mesa's ir3 libraries, then assembles shaders/*.asm into
# crates/neogpu/src/shaders.rs. Usage: tools/ir3asm/build.sh MESA_SRC MESA_BUILD
# MESA_BUILD comes from (bison >= 3 on PATH, meson + mako in a venv; macOS: brew install bison):
#   meson setup MESA_BUILD MESA_SRC -Dtools=freedreno -Dgallium-drivers=softpipe -Dvulkan-drivers= -Dplatforms= \
#     -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=true -Dgles1=disabled -Dgles2=disabled -Dllvm=disabled \
#     -Dbuild-tests=false        (opengl: without a GL or Vulkan driver NIR is built headers-only)
#   ninja -C MESA_BUILD src/freedreno/ir3/libfreedreno_ir3.a src/freedreno/isa/libir3encode.a \
#     src/freedreno/isa/libir3decode.a src/freedreno/common/libfreedreno_common.a src/compiler/nir/libnir.a \
#     src/compiler/libcompiler.a src/util/libmesa_util.a src/compiler/isaspec/libisaspec.a \
#     src/util/libmesa_util_simd.a src/c11/impl/libmesa_util_c11.a src/util/blake3/libblake3.a
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
M=$(cd "$1" && pwd)
B=$(cd "$2" && pwd)
OUT=${OUT:-$B/ir3asm}
inc=""
for d in src/freedreno/ir3 src/freedreno src/freedreno/common src/freedreno/isa src/freedreno/registers \
	src/freedreno/registers/adreno include src src/compiler/isaspec src/compiler/nir src/compiler src/util; do
	inc="$inc -I$M/$d -I$B/$d"
done
LIBS="src/freedreno/ir3/libfreedreno_ir3.a src/freedreno/isa/libir3encode.a src/freedreno/isa/libir3decode.a
	src/freedreno/common/libfreedreno_common.a src/compiler/isaspec/libisaspec.a src/compiler/nir/libnir.a
	src/compiler/libcompiler.a src/util/libmesa_util.a src/util/libmesa_util_simd.a src/c11/impl/libmesa_util_c11.a
	src/util/blake3/libblake3.a"
L=""
for l in $LIBS; do L="$L $B/$l"; done
case "$(uname)" in
Darwin) SYS="-L/opt/homebrew/lib -lzstd -lz -lc++" ;;
*) SYS="-lzstd -lz -lstdc++ -lm -lpthread" ;;
esac
# the archives twice: they reference each other
cc -std=c11 -O1 -DHAVE_PTHREAD -DHAVE_STRUCT_TIMESPEC $inc "$HERE/ir3asm.c" -o "$OUT" $L $L $SYS
cd "$ROOT"
ARGS=""
for f in shaders/*.asm; do n=$(basename "$f" .asm); ARGS="$ARGS $n=$f"; done
"$OUT" $ARGS > crates/neogpu/src/shaders.rs
rustfmt --edition 2024 crates/neogpu/src/shaders.rs
echo "crates/neogpu/src/shaders.rs: $(grep -c 'pub const' crates/neogpu/src/shaders.rs) kernels"
