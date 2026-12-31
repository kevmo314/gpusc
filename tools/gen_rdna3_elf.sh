#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat << 'EOF' > "$TMP/tpl.hip"
#define __global__ __attribute__((global))
extern "C" __global__ void main_shader(const unsigned int *cb0, const unsigned int *srv0, unsigned int *uav0) {
    unsigned int tid = __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x();
    uav0[tid] = srv0[tid] + cb0[0];
    asm volatile(".rept 2048\n\ts_nop 0\n\t.endr" ::: "v127", "s31");
}
EOF

/opt/rocm/bin/amdclang++ -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=gfx1100 -O2 "$TMP/tpl.hip" -o "$TMP/tpl.bundle" 2>/dev/null
/opt/rocm/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx1100 --input="$TMP/tpl.bundle" --output="$TMP/tpl.elf" --unbundle

python3 - "$TMP/tpl.elf" "$ROOT/src/rdna3_elf.bin" << 'PYEOF'
import sys, struct
elf = open(sys.argv[1], "rb").read()
e_shoff = struct.unpack_from("<Q", elf, 40)[0]
e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf, 58)
shstr_off = struct.unpack_from("<Q", elf, e_shoff + e_shstrndx * e_shentsize + 24)[0]
text_off = text_sz = 0
for i in range(e_shnum):
    sh = e_shoff + i * e_shentsize
    sh_name, sh_type, sh_flags, sh_addr, sh_off, sh_size = struct.unpack_from("<IIQQQQ", elf, sh)
    name = elf[shstr_off + sh_name : elf.index(b"\x00", shstr_off + sh_name)].decode()
    if name == ".text":
        text_off, text_sz = sh_off, sh_size
assert text_off > 0 and text_sz >= 8192
prefix = elf[:text_off]
suffix = elf[text_off + text_sz:]
open(sys.argv[2], "wb").write(prefix + suffix)
print(f"Generated {sys.argv[2]}: prefix={len(prefix)} B, text={text_sz} B (@0x{text_off:x}), suffix={len(suffix)} B, bin={len(prefix)+len(suffix)} B")
PYEOF
