#pragma once
#include "emit_rdna3.hpp"
#include "emit_ptx.hpp"

namespace gpusc {

static constexpr uint32_t AUTO_TMP_CAP = 24576;

struct Scratch {
    IrState      ir;
    Rdna3Emitter rdna3;
    PtxEmitter   ptx;
    alignas(4) uint8_t tmp_out[AUTO_TMP_CAP];

    HD GpuscStatus compile_one(const uint8_t* in_buf, const GpuscShaderJob& job,
                               uint32_t target, uint8_t* out_buf, uint32_t out_buf_cap,
                               uint64_t* out_cursor, GpuscShaderResult& res) {
        res = {};
        if (!job.input_size) { res.status = GPUSC_ERR_INVALID_ARG; return GPUSC_ERR_INVALID_ARG; }

        ir.ver = ir.nty = ir.nfn = ir.nval = ir.nbb = ir.ninst = ir.nmd = ir.md_ep = ir.md_res = ir.nres = ir.nbi = ir.err_det = 0;
        ir.nt[0] = ir.nt[1] = ir.nt[2] = 1; ir.ep_fn = -1;
        ir.nhdl = ir.nagg = ir.max_reg = ir.rpo_n = 0; ir.has_backedge = false;

        GpuscStatus st = parse_dxbc(in_buf + job.input_offset, job.input_size, ir.dxbc);
        if (st == GPUSC_OK) st = ir.decode_dxil();
        if (st != GPUSC_OK) { res.status = st; res.error_detail = ir.err_det; return st; }

        uint32_t out_len = 0, final_off = 0;
        st = (target == GPUSC_TARGET_RDNA3) ? rdna3.emit(ir, tmp_out, AUTO_TMP_CAP, out_len)
                                            : ptx.emit(ir, tmp_out, AUTO_TMP_CAP, out_len);
        if (st == GPUSC_OK) {
            uint32_t copy_len = (target == GPUSC_TARGET_PTX) ? (out_len + 1u) : out_len;
            uint32_t reserve  = (copy_len + 3u) & ~3u;
            uint64_t off = gpu_atomic_add64(out_cursor, uint64_t(reserve));
            if (off > out_buf_cap || reserve > out_buf_cap - off) st = GPUSC_ERR_OUTPUT_TOO_SMALL;
            else {
                final_off = uint32_t(off);
                if ((reinterpret_cast<uintptr_t>(out_buf) & 3u) == 0) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(tmp_out);
                    uint32_t* d32 = reinterpret_cast<uint32_t*>(out_buf + final_off);
                    uint32_t nw = copy_len >> 2;
                    for (uint32_t i = 0; i < nw; ++i) d32[i] = s32[i];
                    for (uint32_t i = nw << 2; i < copy_len; ++i) out_buf[final_off + i] = tmp_out[i];
                } else for (uint32_t i = 0; i < copy_len; ++i) out_buf[final_off + i] = tmp_out[i];
            }
        }
        res = {uint32_t(st), st == GPUSC_OK ? final_off : 0u, st == GPUSC_OK ? out_len : 0u,
               ir.dxbc.kind, ir.ninst, ir.max_reg, st == GPUSC_OK ? 0u : ir.err_det};
        return st;
    }
};

} // namespace gpusc
