#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cat << 'CU' > "$TMP/tpl.cu"
#include <stdint.h>
extern "C" __global__ void gpusc_main(const uint32_t* cb0, const uint32_t* srv0, uint32_t* uav0, uint32_t cnt, const uint64_t* res_table) {
    __syncthreads();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cnt) uav0[i] = srv0[i] + cb0[0] + uint32_t(res_table[0]);
}
CU
/usr/local/cuda/bin/nvcc -O3 -cubin -arch=sm_89 "$TMP/tpl.cu" -o "$TMP/tpl.cubin"
python3 - "$TMP/tpl.cubin" "$ROOT/src/sass_elf.bin" << 'PY'
import sys, struct
elf = open(sys.argv[1], "rb").read()
e_phoff, e_shoff = struct.unpack_from("<QQ", elf, 32)
e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", elf, 54)
shstr_off = struct.unpack_from("<Q", elf, e_shoff + e_shstrndx * e_shentsize + 24)[0]
text_i = text_off = text_sz = sym_off = 0
for i in range(e_shnum):
    sh = e_shoff + i * e_shentsize
    sh_name, sh_type, sh_flags, sh_addr, sh_off, sh_size, sh_link, sh_info = struct.unpack_from("<IIQQQQII", elf, sh)
    nm = elf[shstr_off+sh_name:elf.index(b"\x00", shstr_off+sh_name)].decode()
    if nm == ".text.gpusc_main": text_i, text_off, text_sz = i, sh_off, sh_size
    if nm == ".symtab": sym_off = sh_off
print(f"e_phoff=0x{e_phoff:x} e_shoff=0x{e_shoff:x} text=SH[{text_i}] off=0x{text_off:x} sz=0x{text_sz:x} sym=0x{sym_off:x}")
for off in range(0, text_off, 2):
    if elf[off:off+2] == b"\x04\x2f": print(f"  REGCOUNT @0x{off:x}: val={struct.unpack_from('<II', elf, off+4)}")
    if elf[off:off+2] == b"\x04\x1c": print(f"  EXIT_OFF @0x{off:x}: len={struct.unpack_from('<H', elf, off+2)[0]} vals={[hex(x) for x in struct.unpack_from('<II', elf, off+4)]}")
for si in range(20):
    st_name, st_info, st_other, st_shndx, st_val, st_size = struct.unpack_from("<IBBHQQ", elf, sym_off + si*24)
    if st_shndx == text_i and st_size == text_sz: print(f"  sym[{si}] @0x{sym_off + si*24:x} st_size={st_size}")
for pi in range(e_phnum):
    ph = e_phoff + pi * e_phentsize
    p_type, p_flags, p_off, p_va, p_pa, p_fsz, p_msz = struct.unpack_from("<IIQQQQQ", elf, ph)
    print(f"  PH[{pi}] @0x{ph:x} type={p_type} off=0x{p_off:x} fsz=0x{p_fsz:x} msz=0x{p_msz:x}")
prefix = elf[:text_off]
suffix = elf[text_off + text_sz:]
open(sys.argv[2], "wb").write(prefix + suffix)
print(f"SASS_PRE=0x{len(prefix):x} SASS_SUF={len(suffix)} SASS_PH_OFF=0x{e_phoff - e_shoff:x}")
PY
