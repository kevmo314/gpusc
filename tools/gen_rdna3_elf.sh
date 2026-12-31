#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat << 'EOF' > "$TMP/tpl.hip"
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
__shared__ unsigned int s_lds[16384];
extern "C" __global__ void main_shader(const unsigned int *cb0, const unsigned int *srv0, unsigned int *uav0, const unsigned long long *res_table) {
    unsigned int tid = __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x()
                     + __builtin_amdgcn_workgroup_id_y() + __builtin_amdgcn_workgroup_id_z()
                     + __builtin_amdgcn_workitem_id_y() + __builtin_amdgcn_workitem_id_z();
    s_lds[tid & 15u] = (unsigned int)(unsigned long long)res_table;
    __builtin_amdgcn_s_barrier();
    uav0[tid] = srv0[tid] + cb0[0] + s_lds[tid & 15u];
    asm volatile(".rept 8192\n\ts_nop 0\n\t.endr" ::: "v127", "s31");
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
text_off = text_sz = ro_off = 0
for i in range(e_shnum):
    sh = e_shoff + i * e_shentsize
    sh_name, sh_type, sh_flags, sh_addr, sh_off, sh_size = struct.unpack_from("<IIQQQQ", elf, sh)
    name = elf[shstr_off + sh_name : elf.index(b"\x00", shstr_off + sh_name)].decode()
    if name == ".text": text_off, text_sz = sh_off, sh_size
    if name == ".rodata": ro_off = sh_off
assert text_off > 0 and text_sz >= 32768
lds, priv, ka = struct.unpack_from("<III", elf, ro_off)
r3, r1, r2 = struct.unpack_from("<III", elf, ro_off + 0x2C)
# Find msgpack .group_segment_fixed_size (64 = 0x40) in note section
idx_lds_mp = elf.find(b".group_segment_fixed_size")
print(f"ro_off=0x{ro_off:x} lds={lds} priv={priv} ka={ka} r3=0x{r3:x} r1=0x{r1:x} r2=0x{r2:x} mp_lds_key=@0x{idx_lds_mp:x}")
prefix = elf[:text_off]
suffix = elf[text_off + text_sz:]
open(sys.argv[2], "wb").write(prefix + suffix)
print(f"Generated {sys.argv[2]}: prefix={len(prefix)} B, text={text_sz} B (@0x{text_off:x}), suffix={len(suffix)} B, bin={len(prefix)+len(suffix)} B")
PYEOF
/opt/rocm/llvm/bin/llvm-objdump -d --mcpu=gfx1100 "$TMP/tpl.elf" | head -n 20