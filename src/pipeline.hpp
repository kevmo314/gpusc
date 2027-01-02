#pragma once
#include "emit_rdna.hpp"
#include "emit_sass.hpp"

namespace gpusc {

static constexpr uint32_t AUTO_TMP_CAP = 196608;

struct Scratch {
    IrState ir;
    union { RdnaEmitter rdna; SassEmitter sass; };
    alignas(8) uint8_t tmp_out[AUTO_TMP_CAP];

    // Cost of shader `job` under `tune`, 0xFFFFFFFF if it does not compile
    HD_STAGE uint32_t try_one(const uint8_t* in_buf, const GpuscShaderJob& job, uint32_t target, const GpuscTune& tune) {
        uint32_t len = 0; if (!job.input_size || generate(in_buf, job, target, tune, len) != GPUSC_OK) return 0xFFFFFFFFu;
        uint64_t c = target <= GPUSC_TARGET_RDNA4 ? rdna.cost : sass.cost;
        // Registers beyond this let fewer waves / warps run at once
        uint32_t lim = target == GPUSC_TARGET_RDNA3 ? 96u : 64u; if (ir.max_reg > lim) c += c * (ir.max_reg - lim) / lim;
        return c < 0xFFFFFFFEull ? uint32_t(c) : 0xFFFFFFFEu;
    }

    HD_STAGE GpuscStatus generate(const uint8_t* in_buf, const GpuscShaderJob& job, uint32_t target, GpuscTune tune, uint32_t& out_len) {
        for (;;) { // once more without unrolling if that is what made the code too big
            GpuscStatus st = generate_once(in_buf, job, target, tune, out_len);
            if (st == GPUSC_OK || tune.unroll < 2u || !ir.unrolled) return st;
            tune.unroll = 1;
        }
    }

    HD_STAGE GpuscStatus generate_once(const uint8_t* in_buf, const GpuscShaderJob& job, uint32_t target, const GpuscTune& tune, uint32_t& out_len) {
        ir.ver = ir.nty = ir.nfn = ir.nval = ir.nbb = ir.ninst = ir.nop = ir.ncp = ir.nmd = ir.md_ep = ir.md_res = ir.nres = ir.nbi = ir.err_det = 0;
        ir.nt[0] = ir.nt[1] = ir.nt[2] = 1; ir.ep_fn = -1;
        ir.nhdl = ir.nagg = ir.nctr = ir.max_reg = ir.rpo_n = ir.lds_bytes = ir.alloca_bytes = ir.cglob_bytes = ir.next_slot = 0;
        ir.has_backedge = ir.has_barrier = ir.has_lds = ir.has_alloca = ir.has_cglob = ir.unrolled = false;

        ir.dxbc.kind = 0;
        GpuscStatus st = parse_dxbc(in_buf + job.input_offset, job.input_size, ir.dxbc);
        if (st == GPUSC_OK) st = ir.decode_dxil();
        if (st != GPUSC_OK) return st;
        ir.tn = tune; ir.nv = target > GPUSC_TARGET_RDNA4;
        ir.simplify();

        return (target <= GPUSC_TARGET_RDNA4) ? rdna.emit(ir, target, tmp_out, AUTO_TMP_CAP, out_len)
                                              : sass.emit(ir, target, tmp_out, AUTO_TMP_CAP, out_len);
    }

    HD GpuscStatus compile_one(const uint8_t* in_buf, const GpuscShaderJob& job,
                               uint32_t target, const GpuscTune& tune, uint8_t* out_buf, uint32_t out_buf_cap,
                               uint64_t* out_cursor, GpuscShaderResult& res) {
        res = {};
        if (!job.input_size) { res.status = GPUSC_ERR_INVALID_ARG; return GPUSC_ERR_INVALID_ARG; }
        uint32_t out_len = 0, final_off = 0;
        GpuscStatus st = generate(in_buf, job, target, tune, out_len);
        if (st == GPUSC_OK) {
            uint32_t align = (target <= GPUSC_TARGET_RDNA4) ? 4u : 16u;
            uint32_t reserve = (out_len + align - 1u) & ~(align - 1u);
            uint64_t off = gpu_atomic_add64(out_cursor, uint64_t(reserve));
            if (off > out_buf_cap || reserve > out_buf_cap - off) st = GPUSC_ERR_OUTPUT_TOO_SMALL;
            else {
                final_off = uint32_t(off);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(tmp_out);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(out_buf + final_off);
                for (uint32_t i = 0, nw = out_len >> 2; i < nw; ++i) d32[i] = s32[i];
            }
        }
        uint32_t tot_lds = ir.lds_bytes;
        if (ir.alloca_bytes) tot_lds = ((tot_lds + 7u) & ~7u) + ir.alloca_bytes * ir.nt[0] * ir.nt[1] * ir.nt[2];
        if (target >= GPUSC_TARGET_SM75 && ir.cglob_bytes) tot_lds = ((tot_lds + 7u) & ~7u) + ir.cglob_bytes;
        if (st == GPUSC_OK && tot_lds > 65536u) st = GPUSC_ERR_OUT_OF_SCRATCH;
        res = {uint32_t(st), st == GPUSC_OK ? final_off : 0u, st == GPUSC_OK ? out_len : 0u,
               ir.dxbc.kind, ir.ninst, ir.max_reg, st == GPUSC_OK ? tot_lds : 0u, st == GPUSC_OK ? 0u : ir.err_det};
        return st;
    }
};

// Cheapest of n settings; the lowest index wins ties
HD_FAST uint32_t best_tune(const uint32_t* costs, uint32_t n) {
    uint32_t b = 0; for (uint32_t i = 1; i < n; ++i) if (costs[i] < costs[b]) b = i;
    return b;
}

} // namespace gpusc
