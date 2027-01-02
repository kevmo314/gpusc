#pragma once
#include "bitstream.hpp"

namespace gpusc {

static constexpr uint32_t MAX_TYPES = 128, MAX_FIELDS = 16, MAX_VALS = 5120, MAX_FUNCS = 64;
static constexpr uint32_t MAX_BBS = 256, MAX_INSTS = 4608, MAX_OP_POOL = 24576, MAX_PHI = 32;
static constexpr uint32_t MAX_MD = 256, MAX_MDOPS = 16, MAX_RES = 48, MAX_HDL = 128, MAX_AGG = 512, MAX_CPOOL = 4096, MAX_SGRP = 63;

enum : uint8_t { T_VOID = 0, T_INT, T_F16, T_F32, T_F64, T_PTR, T_STRUCT, T_ARR, T_VEC, T_FN, T_OTHER };
enum : uint8_t { V_NONE = 0, V_FN, V_GLOB, V_CINT, V_CFLT, V_CNULL, V_CUNDEF, V_CAGG, V_CDATA, V_CADDR, V_INST };
enum : uint8_t { I_NONE = 0, I_BINOP, I_CAST, I_CMP, I_SEL, I_CALL, I_EXTVAL, I_PHI, I_BR, I_BRC, I_SW, I_RET, I_UNREACH, I_ALLOCA, I_GEP, I_LOAD, I_STORE, I_RMW, I_CMPXCHG };

struct Type { uint8_t kind, pad; uint16_t bw; uint32_t n, sub; uint16_t f[MAX_FIELDS]; };
struct Val  { uint8_t kind, reg, reg_hi, extra; uint16_t ty, sreg; uint32_t lo, hi; }; // sreg: scalar register / lane mask / predicate holding the value (0 = none)
struct Inst { uint8_t kind, op, n, fmf; uint16_t ty, bb, vid, fn; uint32_t op_off; };
struct Func { uint16_t ty, vid; uint8_t proto, dxop; };
struct BB   { uint32_t first, n; };
struct Res  { uint8_t cls, kind; uint16_t rid; uint32_t reg, space, rsize, stride, slot; };
struct Md   { uint8_t kind, n; uint32_t vid, ops[MAX_MDOPS]; };
struct Hdl  { uint32_t vid, idx_vid; int32_t ridx; uint8_t cls, kind, is_heap, pad; uint32_t stride; };
struct Agg  { uint32_t vid; uint8_t c[5], ch[4], pad[3]; };
struct CbGrp { uint32_t off; uint8_t sreg, n; };
struct Ctr  { uint32_t phi, inc, cmp, bound, init, step; uint8_t sreg, op, hdr, latch; }; // uniform loop counter kept in a scalar register

// Target-specific register allocation policy
struct RaCfg {
    uint32_t first_r, lim_r, max_tot, cb_max, extra_hw, round_m;
    bool     amd;                     // contiguous load/store groups + CBV scalars in SGPRs; otherwise 4-aligned quads only
    uint8_t  tid_reg;                 // register permanently holding SV_DispatchThreadID.x (0 = none)
    uint16_t sg_lo, sg_hi;            // SGPR range available for hoisted CBV scalars
    uint16_t mask_fuse, mask_lo, mask_n; // i1 lane masks: register for "next instruction" use, and general pool
    bool     maxmin;                  // the target has v_maxmin / v_minmax
};

struct IrState {
    Dxbc dxbc;
    uint32_t ver, nty, nfn, nval, nbb, ninst, nop, ncp, nmd, md_ep, md_res, nres, nt[3], err_det, nbi, rpo_n;
    uint32_t nhdl, nagg, max_reg, phi_base, ncb, ncbg, nctr, sg_end, phi_top, lds_bytes, alloca_bytes, cglob_bytes, next_slot;
    int32_t  ep_fn;
    union {
        struct { BlockInfo bi[MAX_BI]; AbbrevTable ab_mod, ab_cur, ab_cst; } dec;
        struct { uint16_t order[MAX_INSTS], last_use[MAX_VALS], dpos[MAX_VALS], bs[MAX_BBS], be[MAX_BBS]; uint16_t rp[MAX_BBS]; uint8_t sgrp[MAX_VALS], hint[MAX_VALS]; uint16_t phi_of[MAX_VALS], mate[MAX_VALS][2]; } ra;
    } tmp;
    Type ty[MAX_TYPES];
    Func fn[MAX_FUNCS];
    Val  val[MAX_VALS];
    uint16_t rpo[MAX_BBS];
    uint8_t  cb_reg[128], use_cnt[MAX_VALS];
    CbGrp    cbg[32];
    GpuscTune tn;
    uint8_t  ldep[MAX_BBS];          // loop depth, by position in rpo
    Ctr      ctr[4];
    uint32_t cb_off[128], op_pool[MAX_OP_POOL], cpool[MAX_CPOOL];
    uint16_t fma_skip[(MAX_INSTS + 15) >> 4];
    BB   bb[MAX_BBS];
    Inst inst[MAX_INSTS];
    Md   md[MAX_MD];
    Res  res[MAX_RES];
    uint64_t succ[MAX_BBS][4], bb_barrier[4];
    bool     unrolled;
    bool     nv;                             // code for NVIDIA
    uint8_t  w_adj[MAX_BBS];                 // log2 by which a block runs less often than its loop depth suggests, REST: left-over iterations, GLUE: around them
    bool has_backedge, has_barrier, has_lds, has_alloca, has_cglob;
    Hdl hdl[MAX_HDL];
    Agg agg[MAX_AGG];

    HD_FAST static void bs_set(uint64_t w[4], uint32_t b) { w[b >> 6] |= 1ull << (b & 63u); }
    HD_FAST static bool bs_get(const uint64_t w[4], uint32_t b) { return (w[b >> 6] & (1ull << (b & 63u))) != 0; }
    HD_FAST static uint32_t bs_pop_first(uint64_t w[4]) {
        for (uint32_t i = 0; i < 4; ++i) if (w[i]) { uint32_t b = ctz64(w[i]); w[i] &= w[i] - 1ull; return (i << 6) | b; }
        return 0xFFFFFFFFu;
    }
    HD_FAST void load_bi(uint32_t bid, AbbrevTable& dst) {
        dst.n = 0; for (uint32_t i = 0; i < nbi; ++i) if (tmp.dec.bi[i].bid == bid) { dst = tmp.dec.bi[i].tab; return; }
    }
    HD_FAST bool is_f(uint16_t t)   const { return t < nty && ty[t].kind == T_F32; }
    HD_FAST bool is_i64(uint16_t t) const { return t < nty && ty[t].kind == T_INT && ty[t].bw == 64; }
    HD_FAST bool is_64(uint16_t t)  const { return is_i64(t); }
    HD_FAST bool is_b(uint16_t t)   const { return t == 0xFFFEu || (t < nty && ty[t].kind == T_INT && ty[t].bw == 1); }
    HD_FAST bool bad_val_ty(uint16_t t) const {
        if (t >= nty || t == 0xFFFEu) return false;
        uint8_t k = ty[t].kind;
        if (k == T_F64 || k == T_F16) return true;
        if (k == T_INT && ty[t].bw != 1 && ty[t].bw != 32 && ty[t].bw != 64) return true;
        return false;
    }
    template <typename F> HD_FAST void for_each_op(const Inst& in, F&& fn) const {
        if (in.kind == I_PHI)       { for (uint32_t k = 0; k < in.n; ++k) fn(phi_v(in, k)); }
        else if (in.kind == I_SW)   { fn(iop(in, 0)); }
        else if (in.kind == I_BRC)  { fn(iop(in, 2)); }
        else if (in.kind == I_EXTVAL) { fn(iop(in, 0)); }
        else if (in.kind != I_BR && in.kind != I_RET && in.kind != I_UNREACH && in.kind != I_ALLOCA)
            for (uint32_t k = 0; k < in.n; ++k) fn(iop(in, k));
    }
    HD_FAST uint32_t iop(const Inst& in, uint32_t k) const { return op_pool[in.op_off + k]; }
    HD_FAST void set_op(const Inst& in, uint32_t k, uint32_t v) { op_pool[in.op_off + k] = v; }
    HD_FAST uint32_t phi_v(const Inst& in, uint32_t k)  const { return op_pool[in.op_off + k * 2u]; }
    HD_FAST uint32_t phi_bb(const Inst& in, uint32_t k) const { return op_pool[in.op_off + k * 2u + 1u]; }
    HD_FAST uint32_t sw_val(const Inst& in, uint32_t c) const { return op_pool[in.op_off + 2u + c * 2u]; }
    HD_FAST uint32_t sw_bb(const Inst& in, uint32_t c)  const { return op_pool[in.op_off + 3u + c * 2u]; }
    HD_FAST uint32_t cint(uint32_t v)  const { return (v < nval && val[v].kind == V_CINT) ? val[v].lo : 0; }
    HD_FAST uint64_t cint64(uint32_t v)const { return (v < nval && val[v].kind == V_CINT) ? (uint64_t(val[v].hi) << 32 | val[v].lo) : 0ull; }
    HD_FAST bool is_const(uint32_t v)  const { uint8_t k = v < nval ? val[v].kind : uint8_t(V_CNULL); return k >= V_CINT && k <= V_CUNDEF; }
    HD_FAST uint32_t cbits(uint32_t v) const { return (v < nval && (val[v].kind == V_CINT || val[v].kind == V_CFLT)) ? val[v].lo : 0u; }
    HD_FAST uint32_t cbits_hi(uint32_t v) const { return (v < nval && (val[v].kind == V_CINT || val[v].kind == V_CFLT)) ? val[v].hi : 0u; }
    HD_FAST int32_t find_hdl(uint32_t v) const { for (uint32_t i = 0; i < nhdl; ++i) if (hdl[i].vid == v) return int32_t(i); return -1; }
    HD_FAST int32_t find_agg(uint32_t v) const { for (uint32_t i = 0; i < nagg; ++i) if (agg[i].vid == v) return int32_t(i); return -1; }

    HD_STAGE uint32_t type_bytes(uint16_t tid) const {
        uint32_t mult = 1u;
        for (uint32_t d = 0; d < 8u && tid < nty; ++d) {
            const Type& t = ty[tid];
            if (t.kind == T_ARR || t.kind == T_VEC) { mult *= (t.n ? t.n : 1u); tid = uint16_t(t.sub); continue; }
            if (t.kind == T_STRUCT) {
                uint32_t s = 0;
                for (uint32_t i = 0; i < t.n && i < MAX_FIELDS; ++i) {
                    uint16_t ft = t.f[i]; uint32_t fm = 1u;
                    for (uint32_t d2 = 0; d2 < 4u && ft < nty && (ty[ft].kind == T_ARR || ty[ft].kind == T_VEC); ++d2) { fm *= (ty[ft].n ? ty[ft].n : 1u); ft = uint16_t(ty[ft].sub); }
                    uint32_t fb = (ft < nty && ((ty[ft].kind == T_INT && ty[ft].bw > 32) || ty[ft].kind == T_F64)) ? 8u : 4u;
                    s += fm * fb;
                }
                return mult * (s ? s : 4u);
            }
            return mult * (((t.kind == T_INT && t.bw > 32) || t.kind == T_F64) ? 8u : 4u);
        }
        return mult * 4u;
    }
    HD uint32_t field_off(uint16_t tid, uint32_t idx) const {
        if (tid >= nty) return 0;
        const Type& t = ty[tid];
        if (t.kind == T_ARR || t.kind == T_VEC) return idx * type_bytes(uint16_t(t.sub));
        if (t.kind == T_STRUCT) { uint32_t o = 0; for (uint32_t i = 0; i < idx && i < t.n && i < MAX_FIELDS; ++i) o += type_bytes(t.f[i]); return o; }
        return idx * type_bytes(tid);
    }

    HD_STAGE GpuscStatus bind_handle(const Inst& in) {
        if (in.vid == 0xFFFFu || nhdl >= MAX_HDL) return GPUSC_ERR_OUT_OF_SCRATCH;
        uint32_t op = cint(iop(in, 0));
        if (op == dxil::OP_CREATE_HANDLE) {
            if (in.n < 4) return GPUSC_ERR_BAD_BITCODE;
            uint8_t cls = uint8_t(cint(iop(in, 1))); uint16_t rid = uint16_t(cint(iop(in, 2)));
            int32_t ri = -1;
            for (uint32_t i = 0; i < nres; ++i) if (res[i].cls == cls && res[i].rid == rid) { ri = int32_t(i); break; }
            if (ri < 0) { err_det = op; return GPUSC_ERR_UNSUPPORTED_OP; }
            hdl[nhdl++] = {in.vid, iop(in, 3), ri, cls, res[ri].kind, 0, 0, res[ri].stride};
            return GPUSC_OK;
        }
        if (op == dxil::OP_CREATE_HDL_BIND) {
            if (in.n < 3) return GPUSC_ERR_BAD_BITCODE;
            uint32_t bv = iop(in, 1), lower = 0, space = 0, cls = 0;
            if (bv < nval && val[bv].kind == V_CAGG && val[bv].hi >= 4u) {
                uint32_t p = val[bv].lo;
                lower = cint(cpool[p]); space = cint(cpool[p + 2]); cls = cint(cpool[p + 3]);
            }
            int32_t ri = -1;
            for (uint32_t i = 0; i < nres; ++i)
                if (res[i].cls == cls && res[i].space == space && res[i].reg == lower) { ri = int32_t(i); break; }
            if (ri < 0) { err_det = op; return GPUSC_ERR_UNSUPPORTED_OP; }
            hdl[nhdl++] = {in.vid, iop(in, 2), ri, uint8_t(cls), res[ri].kind, 0, 0, res[ri].stride};
            return GPUSC_OK;
        }
        if (op == dxil::OP_ANNOTATE_HDL) {
            if (in.n < 3) return GPUSC_ERR_BAD_BITCODE;
            int32_t hi = find_hdl(iop(in, 1));
            if (hi < 0) { err_det = op; return GPUSC_ERR_UNSUPPORTED_OP; }
            Hdl h = hdl[hi]; h.vid = in.vid;
            uint32_t pv = iop(in, 2);
            if (pv < nval && val[pv].kind == V_CAGG && val[pv].hi >= 2u) {
                uint32_t w0 = cint(cpool[val[pv].lo]), w1 = cint(cpool[val[pv].lo + 1]);
                uint8_t rk = uint8_t(w0 & 0xFFu);
                if (rk) h.kind = rk;
                if ((rk == dxil::RK_STRUCT || rk == dxil::RK_CB) && w1) h.stride = w1;
                else if (rk == dxil::RK_RAW) h.stride = 4u;
            }
            hdl[nhdl++] = h;
            return GPUSC_OK;
        }
        err_det = op; return GPUSC_ERR_UNSUPPORTED_OP;
    }

    HD_FAST bool md_u32(uint32_t m1, uint32_t& out) const {
        if (!m1 || m1 > nmd || md[m1 - 1].kind != 2 || md[m1 - 1].vid >= nval) return false;
        const Val& v = val[md[m1 - 1].vid];
        if (v.kind == V_CINT || v.kind == V_CNULL) { out = (v.kind == V_CINT) ? v.lo : 0u; return true; }
        return false;
    }

    HD bool parse_consts(Bitstream& bs, uint32_t aw) {
        load_bi(dxil::BLK_CONST, tmp.dec.ab_cst); Record rec; uint32_t k = 0; uint16_t ct = 0;
        while (bs.next(aw, tmp.dec.ab_cst, k, rec)) {
            if (k == 0) return !bs.err;
            if (k == 3) continue;
            if (k == 1) { uint32_t b, s, e; if (!bs.enter(b, s, e)) return false; bs.pos = e; continue; }
            if (rec.code == dxil::CST_SETTYPE) { ct = rec.n ? uint16_t(rec.ops[0]) : 0; continue; }
            if (nval >= MAX_VALS) return false;
            Val& v = val[nval++]; v = {V_CAGG, 0, 0, 0, ct, 0, 0, 0};
            if (rec.code == dxil::CST_NULL) v.kind = V_CNULL;
            else if (rec.code == dxil::CST_UNDEF) v.kind = V_CUNDEF;
            else if (rec.code == dxil::CST_INT || rec.code == dxil::CST_WIDE) {
                v.kind = V_CINT;
                uint64_t sv = rec.n ? uint64_t(sign_rot(rec.ops[0])) : 0ull;
                v.lo = uint32_t(sv); v.hi = uint32_t(sv >> 32);
                if (is_b(ct)) { v.lo &= 1u; v.hi = 0; }
            } else if (rec.code == dxil::CST_FLT) {
                v.kind = V_CFLT;
                uint64_t fv = rec.n ? rec.ops[0] : 0ull;
                v.lo = uint32_t(fv); v.hi = uint32_t(fv >> 32);
            } else if (rec.code == dxil::CST_AGG) {
                v.kind = V_CAGG; v.lo = ncp; v.hi = rec.n;
                if (ncp + rec.n > MAX_CPOOL) return false;
                for (uint32_t i = 0; i < rec.n; ++i) cpool[ncp++] = uint32_t(rec.ops[i]);
            } else if (rec.code == dxil::CST_DATA) {
                if (ct < nty && (ty[ct].kind == T_ARR || ty[ct].kind == T_VEC) && is_64(uint16_t(ty[ct].sub))) return false;
                v.kind = V_CDATA; v.lo = ncp; v.hi = rec.n;
                if (ncp + rec.n > MAX_CPOOL) return false;
                for (uint32_t i = 0; i < rec.n; ++i) cpool[ncp++] = uint32_t(rec.ops[i]);
            } else if (rec.code == dxil::CST_CE_GEP && rec.n >= 5) {
                v.kind = V_CADDR;
                uint32_t oi = (rec.n & 1u) ? 1u : 0u;
                uint16_t ety = (rec.n & 1u) ? uint16_t(rec.ops[0]) : 0;
                uint32_t bvid = uint32_t(rec.ops[oi + 1]);
                uint32_t off = 0; uint8_t as = 3; uint32_t root = bvid;
                if (bvid < nval - 1u) {
                    const Val& bv = val[bvid]; as = bv.extra;
                    if (bv.kind == V_GLOB) { off = (as == 3) ? bv.lo : 0u; if (!ety) ety = uint16_t(bv.hi); }
                    else if (bv.kind == V_CADDR) { off = bv.lo; root = bv.hi; }
                }
                uint16_t cur_ty = ety;
                for (uint32_t p = oi + 2; p + 1 < rec.n; p += 2) {
                    uint32_t iv = uint32_t(rec.ops[p + 1]), idx = cint(iv);
                    if (p == oi + 2) off += idx * type_bytes(cur_ty);
                    else {
                        off += field_off(cur_ty, idx);
                        if (cur_ty < nty) {
                            if (ty[cur_ty].kind == T_ARR || ty[cur_ty].kind == T_VEC) cur_ty = uint16_t(ty[cur_ty].sub);
                            else if (ty[cur_ty].kind == T_STRUCT && idx < ty[cur_ty].n) cur_ty = ty[cur_ty].f[idx];
                        }
                    }
                }
                v.extra = as; v.lo = off; v.hi = root;
            }
        }
        return false;
    }

    HD_STAGE GpuscStatus decode_dxil() {
        if (dxbc.kind != dxil::SHADER_COMPUTE) return GPUSC_ERR_UNSUPPORTED_OP;
        if (!dxbc.bc || dxbc.bc_size < 8 || rd_u32(dxbc.bc) != 0xDEC04342u) return GPUSC_ERR_BAD_BITCODE;
        Bitstream bs; bs.init(dxbc.bc + 4, dxbc.bc_size - 4);
        uint32_t bid = 0, maw = 0, mend = 0, k = 0, next_fb = 0, nfb = 0, fb_pos[16], fb_aw[16], fb_fn[16];
        if (bs.bits(2) != dxil::AB_SUB || !bs.enter(bid, maw, mend) || bid != dxil::BLK_MOD) return GPUSC_ERR_BAD_BITCODE;
        tmp.dec.ab_mod.n = 0; Record rec; bool mod_end = false;
        auto skip_sub = [&]() -> bool { uint32_t x, y, z; if (!bs.enter(x, y, z)) return false; bs.pos = z; return true; };

        while (bs.next(maw, tmp.dec.ab_mod, k, rec)) {
            if (k == 0) { mod_end = true; break; }
            if (k == 3) continue;
            if (k == 1) {
                uint32_t sb, saw, send; if (!bs.enter(sb, saw, send)) return GPUSC_ERR_BAD_BITCODE;
                bool sub_end = false;
                if (sb == dxil::BLK_INFO) {
                    BlockInfo* cur = nullptr;
                    while (!bs.eof()) {
                        uint32_t aid = bs.bits(saw); if (bs.err) return GPUSC_ERR_BAD_BITCODE;
                        if (aid == dxil::AB_END) { bs.align32(); sub_end = true; break; }
                        if (aid == dxil::AB_SUB) { if (!skip_sub()) return GPUSC_ERR_BAD_BITCODE; }
                        else if (aid == dxil::AB_DEF) { AbbrevDef d; if (!bs.def_abbrev(d)) return GPUSC_ERR_BAD_BITCODE; if (cur && cur->tab.n < MAX_ABBREVS) cur->tab.defs[cur->tab.n++] = d; }
                        else if (aid == dxil::AB_UNAB) {
                            uint32_t rc = bs.vbr(6), rn = bs.vbr(6); uint64_t op0 = 0;
                            for (uint32_t i = 0; i < rn && !bs.err; ++i) { uint64_t v = bs.vbr64(6); if (!i) op0 = v; }
                            if (rc == 1 && rn >= 1) {
                                cur = nullptr; for (uint32_t i = 0; i < nbi; ++i) if (tmp.dec.bi[i].bid == op0) cur = &tmp.dec.bi[i];
                                if (!cur && nbi < MAX_BI) { cur = &tmp.dec.bi[nbi++]; cur->bid = uint32_t(op0); cur->tab.n = 0; }
                            }
                        } else return GPUSC_ERR_BAD_BITCODE;
                    }
                    if (!sub_end) return GPUSC_ERR_BAD_BITCODE;
                } else if (sb == dxil::BLK_TYPE || sb == dxil::BLK_VST || sb == dxil::BLK_META) {
                    load_bi(sb, tmp.dec.ab_cur); char pname[36] = {};
                    while (bs.next(saw, tmp.dec.ab_cur, k, rec)) {
                        if (k == 0) { sub_end = true; break; }
                        if (k == 3) continue;
                        if (k == 1) { if (!skip_sub()) return GPUSC_ERR_BAD_BITCODE; continue; }
                        if (sb == dxil::BLK_TYPE) {
                            if (rec.code == dxil::TY_NUM || rec.code == dxil::TY_SNAME) continue;
                            if (nty >= MAX_TYPES) return GPUSC_ERR_OUT_OF_SCRATCH;
                            Type& t = ty[nty++]; mem_zero(&t, sizeof(t)); t.kind = T_OTHER;
                            if (rec.code == dxil::TY_VOID) t.kind = T_VOID;
                            else if (rec.code == dxil::TY_FLOAT)  { t.kind = T_F32; t.bw = 32; }
                            else if (rec.code == dxil::TY_HALF)   { t.kind = T_F16; t.bw = 16; }
                            else if (rec.code == dxil::TY_DOUBLE) { t.kind = T_F64; t.bw = 64; }
                            else if (rec.code == dxil::TY_INT)    { t.kind = T_INT; t.bw = rec.n ? uint16_t(rec.ops[0]) : 32; }
                            else if (rec.code == dxil::TY_PTR)    { t.kind = T_PTR; t.sub = rec.n ? uint32_t(rec.ops[0]) : 0; }
                            else if (rec.code == dxil::TY_ARRAY || rec.code == dxil::TY_VEC) { t.kind = rec.code == dxil::TY_ARRAY ? T_ARR : T_VEC; t.n = rec.n >= 1 ? uint32_t(rec.ops[0]) : 0; t.sub = rec.n >= 2 ? uint32_t(rec.ops[1]) : 0; }
                            else if (rec.code == dxil::TY_SANON || rec.code == dxil::TY_SNAMED) { t.kind = T_STRUCT; for (uint32_t i = 1; i < rec.n && t.n < MAX_FIELDS; ++i) t.f[t.n++] = uint16_t(rec.ops[i]); }
                            else if (rec.code == dxil::TY_FN || rec.code == dxil::TY_FN_OLD) { t.kind = T_FN; uint32_t s = rec.code == dxil::TY_FN ? 1u : 2u; t.sub = rec.n > s ? uint32_t(rec.ops[s]) : 0; }
                        } else if (sb == dxil::BLK_VST) {
                            if (rec.code == dxil::VST_ENTRY && rec.n >= 7) {
                                uint32_t vid = uint32_t(rec.ops[0]);
                                if (vid < nval && val[vid].kind == V_FN && val[vid].lo < nfn)
                                    fn[val[vid].lo].dxop = (rec.ops[1]=='d' && rec.ops[2]=='x' && rec.ops[3]=='.' && rec.ops[4]=='o' && rec.ops[5]=='p' && rec.ops[6]=='.') ? 1 : 0;
                            }
                        } else {
                            if (rec.code == dxil::MD_STR || rec.code == dxil::MD_VAL || rec.code == dxil::MD_LOC ||
                                rec.code == dxil::MD_NODE || rec.code == dxil::MD_DNODE || rec.code == dxil::MD_OLDNODE) {
                                if (nmd >= MAX_MD) return GPUSC_ERR_OUT_OF_SCRATCH;
                                Md& m = md[nmd++]; mem_zero(&m, sizeof(m));
                                if (rec.code == dxil::MD_STR) m.kind = 1;
                                else if (rec.code == dxil::MD_VAL) { m.kind = 2; m.vid = rec.n >= 2 ? uint32_t(rec.ops[1]) : 0; }
                                else if (rec.code != dxil::MD_LOC) {
                                    if (rec.n > MAX_MDOPS) return GPUSC_ERR_OUT_OF_SCRATCH;
                                    m.kind = 3; for (uint32_t i = 0; i < rec.n; ++i) m.ops[m.n++] = uint32_t(rec.ops[i]);
                                }
                            } else if (rec.code == dxil::MD_NAME) {
                                uint32_t l = rec.n < 35u ? rec.n : 35u; for (uint32_t i = 0; i < l; ++i) pname[i] = char(rec.ops[i]); pname[l] = 0;
                            } else if (rec.code == dxil::MD_NAMED && rec.n >= 1) {
                                if (str_eq(pname, "dx.entryPoints")) md_ep = uint32_t(rec.ops[0]) + 1u;
                                else if (str_eq(pname, "dx.resources")) md_res = uint32_t(rec.ops[0]) + 1u;
                                pname[0] = 0;
                            }
                        }
                    }
                    if (!sub_end) return GPUSC_ERR_BAD_BITCODE;
                } else if (sb == dxil::BLK_CONST) {
                    if (!parse_consts(bs, saw)) return GPUSC_ERR_BAD_BITCODE;
                } else if (sb == dxil::BLK_FUNC) {
                    while (next_fb < nfn && fn[next_fb].proto) next_fb++;
                    if (nfb < 16u && next_fb < nfn) { fb_pos[nfb] = bs.pos; fb_aw[nfb] = saw; fb_fn[nfb++] = next_fb; }
                    next_fb++; bs.pos = send;
                } else bs.pos = send;
                continue;
            }
            if (rec.code == dxil::MOD_VER && rec.n) ver = uint32_t(rec.ops[0]);
            else if (rec.code == dxil::MOD_GV || rec.code == dxil::MOD_ALIAS) {
                if (nval >= MAX_VALS) return GPUSC_ERR_OUT_OF_SCRATCH;
                uint16_t gt = rec.n ? uint16_t(rec.ops[0]) : uint16_t(0);
                uint32_t fl = (rec.code == dxil::MOD_GV && rec.n >= 2) ? uint32_t(rec.ops[1]) : 0u;
                uint8_t  as = uint8_t(fl >> 2);
                uint16_t et = (!(fl & 2u) && gt < nty && ty[gt].kind == T_PTR) ? uint16_t(ty[gt].sub) : gt;
                uint32_t lo = 0, init_id = (rec.code == dxil::MOD_GV && rec.n >= 3) ? uint32_t(rec.ops[2]) : 0u;
                if (as == 3u) {
                    lds_bytes = (lds_bytes + 7u) & ~7u; lo = lds_bytes;
                    lds_bytes += type_bytes(et); has_lds = true;
                } else if (init_id > 0u) {
                    lo = init_id - 1u; has_cglob = true;
                }
                val[nval++] = {V_GLOB, 0, 0, as, gt, 0, lo, et};
            } else if (rec.code == dxil::MOD_FN && rec.n >= 3) {
                if (nfn >= MAX_FUNCS || nval >= MAX_VALS) return GPUSC_ERR_OUT_OF_SCRATCH;
                uint16_t ft = uint16_t(rec.ops[0]);
                if (ver == 0 && ft < nty && ty[ft].kind == T_PTR) ft = uint16_t(ty[ft].sub);
                fn[nfn] = {ft, uint16_t(nval), uint8_t(rec.ops[2] != 0), 0};
                val[nval++] = {V_FN, 0, 0, 0, ft, 0, nfn++, 0};
            }
        }
        if (!mod_end || bs.err) return GPUSC_ERR_BAD_BITCODE;

        auto md_node = [&](uint32_t id) -> const Md* { return (id && id <= nmd && md[id - 1].kind == 3) ? &md[id - 1] : nullptr; };
        if (const Md* e = md_node(md_ep)) {
            if (e->n >= 1 && e->ops[0] && e->ops[0] <= nmd && md[e->ops[0] - 1].kind == 2) {
                uint32_t fv = md[e->ops[0] - 1].vid; if (fv < nval && val[fv].kind == V_FN) ep_fn = int32_t(val[fv].lo);
            }
            if (const Md* pr = (e->n >= 5 ? md_node(e->ops[4]) : nullptr))
                for (uint32_t i = 0; i + 1 < pr->n; i += 2) {
                    uint32_t tg = 0;
                    if (md_u32(pr->ops[i], tg) && tg == 4u)
                        if (const Md* tm = md_node(pr->ops[i + 1])) for (uint32_t c = 0; c < 3 && c < tm->n; ++c) md_u32(tm->ops[c], nt[c]);
                }
        }

        next_slot = 1u;
        if (const Md* rt = md_node(md_res)) {
            for (uint32_t cls = 0; cls < 4 && cls < rt->n; ++cls) {
                const Md* lst = md_node(rt->ops[cls]); if (!lst) continue;
                for (uint32_t j = 0; j < lst->n; ++j) {
                    if (nres >= MAX_RES) return GPUSC_ERR_OUT_OF_SCRATCH;
                    const Md* it = md_node(lst->ops[j]); if (!it || it->n < 6) continue;
                    Res& r = res[nres++]; mem_zero(&r, sizeof(r)); r.cls = uint8_t(cls); r.rsize = 1u; uint32_t t = 0;
                    if (md_u32(it->ops[0], t)) r.rid = uint16_t(t);
                    if (md_u32(it->ops[3], t)) r.space = t;
                    if (md_u32(it->ops[4], t)) r.reg = t;
                    if (md_u32(it->ops[5], t)) r.rsize = t;
                    if (cls == dxil::RES_CBV) { r.kind = dxil::RK_CB; r.stride = (it->n >= 7 && md_u32(it->ops[6], t)) ? t : 256u; }
                    else if (cls == dxil::RES_SMP) { r.kind = dxil::RK_SMP; r.stride = 4u; }
                    else {
                        if (it->n >= 7 && md_u32(it->ops[6], t)) r.kind = uint8_t(t);
                        r.stride = 4u; uint32_t ei = (cls == dxil::RES_SRV) ? 8u : 10u;
                        if (const Md* ex = (it->n > ei ? md_node(it->ops[ei]) : nullptr))
                            for (uint32_t p = 0; p + 1 < ex->n; p += 2) { uint32_t tg = 0, tv = 0; if (md_u32(ex->ops[p], tg) && md_u32(ex->ops[p + 1], tv) && tg == 1u && tv) r.stride = tv; }
                    }
                    if (!r.rsize || r.rsize > 64u) return GPUSC_ERR_UNSUPPORTED_OP;
                    bool fast0 = (cls <= dxil::RES_CBV && r.space == 0u && r.reg == 0u && r.rsize == 1u &&
                                  (r.kind == dxil::RK_CB || r.kind == dxil::RK_RAW || r.kind == dxil::RK_STRUCT || r.kind == dxil::RK_TYPED));
                    r.slot = fast0 ? 0u : next_slot;
                    if (!fast0) next_slot += r.rsize;
                }
            }
        }
        if (!nfb) return GPUSC_ERR_BAD_BITCODE;
        uint32_t chosen = 0; for (uint32_t i = 0; i < nfb; ++i) if (int32_t(fb_fn[i]) == ep_fn) chosen = i;

        bs.pos = fb_pos[chosen]; load_bi(dxil::BLK_FUNC, tmp.dec.ab_cur);
        nbb = ninst = nop = 0; has_barrier = false;
        for (uint32_t w = 0; w < 4; ++w) bb_barrier[w] = 0;
        uint32_t cbb = 0; bool bbs = false, fn_end = false;
        uint16_t i1_ty = 0xFFFEu; for (uint32_t t = 0; t < nty; ++t) if (ty[t].kind == T_INT && ty[t].bw == 1) { i1_ty = uint16_t(t); break; }

        auto push_op = [&](uint32_t x) -> bool { if (nop >= MAX_OP_POOL) return false; op_pool[nop++] = x; return true; };

        while (bs.next(fb_aw[chosen], tmp.dec.ab_cur, k, rec)) {
            if (k == 0) { fn_end = true; break; }
            if (k == 3) continue;
            if (k == 1) {
                uint32_t sb, saw, send; if (!bs.enter(sb, saw, send)) return GPUSC_ERR_BAD_BITCODE;
                if (sb == dxil::BLK_CONST) { if (!parse_consts(bs, saw)) return GPUSC_ERR_BAD_BITCODE; } else bs.pos = send;
                continue;
            }
            if (rec.code == dxil::FN_DECLBB) {
                nbb = rec.n ? uint32_t(rec.ops[0]) : 0; if (!nbb || nbb > MAX_BBS) return GPUSC_ERR_OUT_OF_SCRATCH;
                for (uint32_t b = 0; b < nbb; ++b) bb[b] = {0, 0};
                continue;
            }
            if (cbb >= nbb || ninst >= MAX_INSTS) return GPUSC_ERR_OUT_OF_SCRATCH;
            if (!bbs) { bb[cbb] = {ninst, 0}; bbs = true; }

            Inst& in = inst[ninst]; in = {I_NONE, 0, 0, 0, 0, uint16_t(cbb), 0xFFFFu, 0, nop};
            uint32_t cv = nval; bool pv = false, term = false;
            auto rel = [&](uint64_t o, uint32_t& out) -> bool { uint32_t id = uint32_t(cv - uint32_t(o)); if (id >= MAX_VALS) return false; out = id; return true; };
            auto rel1 = [&](uint32_t& oi, uint32_t& out, uint16_t* out_ty = nullptr) -> bool {
                if (oi >= rec.n || !rel(rec.ops[oi++], out)) return false;
                if (out >= nval) { if (oi >= rec.n) return false; uint16_t ft = uint16_t(rec.ops[oi++]); if (out_ty) *out_ty = ft; }
                else if (out_ty) *out_ty = val[out].ty;
                return true;
            };

            switch (rec.code) {
                case dxil::FN_BINOP: case dxil::FN_CMP2: {
                    uint32_t oi = 0, a, b; uint16_t aty = 0;
                    if (!rel1(oi, a, &aty) || oi + 1 >= rec.n || !rel(rec.ops[oi++], b)) return GPUSC_ERR_BAD_BITCODE;
                    bool is_b = (rec.code == dxil::FN_BINOP);
                    in.kind = is_b ? I_BINOP : I_CMP; in.op = uint8_t(rec.ops[oi]);
                    if (is_b && oi + 1 < rec.n) in.fmf = uint8_t(rec.ops[oi + 1]);
                    in.ty = is_b ? aty : i1_ty;
                    if (!push_op(a) || !push_op(b)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 2; pv = true; break;
                }
                case dxil::FN_CAST: {
                    uint32_t oi = 0, a; if (!rel1(oi, a) || oi + 1 >= rec.n) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_CAST; in.ty = uint16_t(rec.ops[oi++]); in.op = uint8_t(rec.ops[oi]);
                    if (!push_op(a)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 1; pv = true; break;
                }
                case dxil::FN_VSEL: {
                    uint32_t oi = 0, tv, fv, c; uint16_t tty = 0;
                    if (!rel1(oi, tv, &tty) || oi + 1 >= rec.n || !rel(rec.ops[oi++], fv) || !rel(rec.ops[oi++], c)) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_SEL; in.ty = tty;
                    if (!push_op(c) || !push_op(tv) || !push_op(fv)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 3; pv = true; break;
                }
                case dxil::FN_CALL: {
                    if (rec.n < 3) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t oi = (rec.ops[1] & (1u << 15)) ? 3u : 2u, cal;
                    if (oi >= rec.n || !rel(rec.ops[oi++], cal) || cal >= nval || val[cal].kind != V_FN) return GPUSC_ERR_BAD_BITCODE;
                    uint16_t fi = uint16_t(val[cal].lo), ft = fn[fi].ty, rt = (ft < nty && ty[ft].kind == T_FN) ? uint16_t(ty[ft].sub) : 0;
                    in.kind = I_CALL; in.ty = rt; in.fn = fi;
                    while (oi < rec.n) {
                        uint32_t av; if (!rel(rec.ops[oi++], av)) return GPUSC_ERR_BAD_BITCODE;
                        if (!push_op(av)) return GPUSC_ERR_OUT_OF_SCRATCH;
                        in.n++;
                    }
                    if (fn[fi].dxop && in.n >= 2 && cint(iop(in, 0)) == dxil::OP_BARRIER && (cint(iop(in, 1)) & 1u)) {
                        bs_set(bb_barrier, cbb); has_barrier = true;
                    }
                    pv = (rt < nty && ty[rt].kind != T_VOID); break;
                }
                case dxil::FN_EXTVAL: {
                    uint32_t oi = 0, a; uint16_t aty = 0;
                    if (!rel1(oi, a, &aty) || oi >= rec.n) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t idx = uint32_t(rec.ops[oi]);
                    if (idx >= 4u) { err_det = dxil::FN_EXTVAL; return GPUSC_ERR_UNSUPPORTED_OP; }
                    uint16_t et = 0;
                    if (aty < nty) { const Type& at = ty[aty]; et = (at.kind == T_STRUCT && idx < at.n) ? at.f[idx] : (at.kind == T_ARR ? uint16_t(at.sub) : 0); }
                    in.kind = I_EXTVAL; in.ty = et;
                    if (!push_op(a) || !push_op(idx)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 2; pv = true; break;
                }
                case dxil::FN_PHI: {
                    if (!rec.n) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_PHI; in.ty = uint16_t(rec.ops[0]);
                    for (uint32_t i = 1; i + 1 < rec.n; i += 2) {
                        if (in.n >= MAX_PHI) return GPUSC_ERR_OUT_OF_SCRATCH;
                        int64_t id = int64_t(cv) - sign_rot(rec.ops[i]); if (id < 0 || id >= int64_t(MAX_VALS)) return GPUSC_ERR_BAD_BITCODE;
                        if (!push_op(uint32_t(id)) || !push_op(uint32_t(rec.ops[i + 1]))) return GPUSC_ERR_OUT_OF_SCRATCH;
                        in.n++;
                    }
                    pv = true; break;
                }
                case dxil::FN_ALLOCA: {
                    if (rec.n < 4) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t sz_v = uint32_t(rec.ops[2]);
                    if (sz_v < nval && (!is_const(sz_v) || cint(sz_v) != 1u)) { err_det = rec.code; return GPUSC_ERR_UNSUPPORTED_OP; }
                    uint16_t ety = uint16_t(rec.ops[0]);
                    uint32_t sz = type_bytes(ety);
                    alloca_bytes = (alloca_bytes + 7u) & ~7u;
                    uint32_t aoff = alloca_bytes; alloca_bytes += sz; has_alloca = true;
                    in.kind = I_ALLOCA; in.ty = ety; in.fn = uint16_t(aoff);
                    if (!push_op(ety) || !push_op(sz)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 0; pv = true; break;
                }
                case dxil::FN_GEP: {
                    if (rec.n < 4 || rec.n > 5) { err_det = rec.code; return GPUSC_ERR_UNSUPPORTED_OP; }
                    uint32_t oi = 2u, base = 0; uint16_t ety = uint16_t(rec.ops[1]);
                    if (!rel1(oi, base)) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t id0 = 0xFFFFFFFFu, id1 = 0xFFFFFFFFu;
                    if (oi < rec.n && !rel1(oi, id0)) return GPUSC_ERR_BAD_BITCODE;
                    if (oi < rec.n && !rel1(oi, id1)) return GPUSC_ERR_BAD_BITCODE;
                    if (id1 != 0xFFFFFFFFu && !is_const(id0)) { err_det = rec.code; return GPUSC_ERR_UNSUPPORTED_OP; }
                    uint32_t stride0 = type_bytes(ety);
                    uint32_t stride1 = (ety < nty && (ty[ety].kind == T_ARR || ty[ety].kind == T_VEC)) ? type_bytes(uint16_t(ty[ety].sub)) : 4u;
                    uint8_t as = 5;
                    if (base < nval) {
                        if (val[base].kind == V_GLOB || val[base].kind == V_CADDR) as = val[base].extra;
                        else if (val[base].kind == V_INST) {
                            const Inst& bi = inst[val[base].lo];
                            as = (bi.kind == I_ALLOCA) ? 5u : (bi.kind == I_GEP ? uint8_t(bi.fn) : 3u);
                        }
                    }
                    in.kind = I_GEP; in.ty = ety; in.fn = as;
                    uint32_t idx_v = (id1 != 0xFFFFFFFFu) ? id1 : id0, st = (id1 != 0xFFFFFFFFu) ? stride1 : stride0, foff = 0;
                    if (id1 != 0xFFFFFFFFu && is_const(id0)) foff += cint(id0) * stride0;
                    if (id1 != 0xFFFFFFFFu && ety < nty && ty[ety].kind == T_STRUCT && is_const(id1)) { foff += field_off(ety, cint(id1)); idx_v = 0xFFFFFFFFu; }
                    if (!push_op(base) || !push_op(idx_v) || !push_op(st) || !push_op(foff)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = (idx_v != 0xFFFFFFFFu) ? 2u : 1u; pv = true; break;
                }
                case dxil::FN_LOAD: {
                    uint32_t oi = 0, ptr = 0; if (!rel1(oi, ptr)) return GPUSC_ERR_BAD_BITCODE;
                    uint16_t lt = (oi < rec.n) ? uint16_t(rec.ops[oi]) : 0;
                    in.kind = I_LOAD; in.ty = lt;
                    if (!push_op(ptr)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 1; pv = true; break;
                }
                case dxil::FN_STORE: {
                    uint32_t oi = 0, ptr = 0, vv = 0; uint16_t vty = 0;
                    if (!rel1(oi, ptr) || !rel1(oi, vv, &vty)) return GPUSC_ERR_BAD_BITCODE;
                    if (bad_val_ty(vty)) { err_det = vty; return GPUSC_ERR_UNSUPPORTED_OP; }
                    in.kind = I_STORE; in.ty = vty;
                    if (!push_op(ptr) || !push_op(vv)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 2; break;
                }
                case dxil::FN_ATOMICRMW: {
                    uint32_t oi = 0, ptr = 0, vv = 0; if (!rel1(oi, ptr) || !rel(rec.ops[oi++], vv) || oi >= rec.n) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_RMW; in.op = uint8_t(rec.ops[oi]); in.ty = (vv < nval) ? val[vv].ty : 0;
                    if (!push_op(ptr) || !push_op(vv)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 2; pv = true; break;
                }
                case dxil::FN_CMPXCHG: {
                    uint32_t oi = 0, ptr = 0, cv2 = 0, nv = 0;
                    if (!rel1(oi, ptr) || !rel1(oi, cv2) || !rel(rec.ops[oi++], nv)) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_CMPXCHG; in.ty = (cv2 < nval) ? val[cv2].ty : 0;
                    if (!push_op(ptr) || !push_op(cv2) || !push_op(nv)) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = 3; pv = true; break;
                }
                case dxil::FN_BR:
                    if (rec.n == 1) { in.kind = I_BR; if (!push_op(uint32_t(rec.ops[0]))) return GPUSC_ERR_OUT_OF_SCRATCH; in.n = 1; }
                    else if (rec.n >= 3) {
                        uint32_t cv2; if (!rel(rec.ops[2], cv2)) return GPUSC_ERR_BAD_BITCODE;
                        in.kind = I_BRC; if (!push_op(uint32_t(rec.ops[0])) || !push_op(uint32_t(rec.ops[1])) || !push_op(cv2)) return GPUSC_ERR_OUT_OF_SCRATCH;
                        in.n = 3;
                    } else return GPUSC_ERR_BAD_BITCODE;
                    term = true; break;
                case dxil::FN_SWITCH: {
                    if (rec.n < 3) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t nc = (rec.n - 3u) / 2u, sv; if (nc > 255u) return GPUSC_ERR_OUT_OF_SCRATCH;
                    if (!rel(rec.ops[1], sv)) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_SW; in.ty = uint16_t(rec.ops[0]);
                    if (!push_op(sv) || !push_op(uint32_t(rec.ops[2]))) return GPUSC_ERR_OUT_OF_SCRATCH;
                    for (uint32_t c = 0; c < nc; ++c)
                        if (!push_op(uint32_t(rec.ops[3 + c * 2])) || !push_op(uint32_t(rec.ops[4 + c * 2]))) return GPUSC_ERR_OUT_OF_SCRATCH;
                    in.n = uint8_t(nc); term = true; break;
                }
                case dxil::FN_RET:     in.kind = I_RET; term = true; break;
                case dxil::FN_UNREACH: in.kind = I_UNREACH; term = true; break;
                default: err_det = rec.code; return GPUSC_ERR_UNSUPPORTED_OP;
            }
            if (pv && in.kind != I_ALLOCA && in.kind != I_GEP && bad_val_ty(in.ty)) { err_det = in.ty; return GPUSC_ERR_UNSUPPORTED_OP; }
            uint32_t ii = ninst++; bb[cbb].n++;
            if (pv) { if (nval >= MAX_VALS) return GPUSC_ERR_OUT_OF_SCRATCH; in.vid = uint16_t(nval); val[nval++] = {V_INST, 0, 0, (in.kind == I_ALLOCA ? uint8_t(5) : (in.kind == I_GEP ? uint8_t(in.fn) : uint8_t(0))), in.ty, 0, ii, 0}; }
            if (term) { cbb++; bbs = false; }
        }
        if (!fn_end || bs.err || cbb != nbb || !nbb) return GPUSC_ERR_BAD_BITCODE;

        for (uint32_t b = 0; b < nbb; ++b) {
            if (!bb[b].n) return GPUSC_ERR_BAD_BITCODE;
            uint32_t s = bb[b].first, e = s + bb[b].n, np = 0;
            for (uint32_t i = s; i < e; ++i) {
                const Inst& in = inst[i];
                if (in.kind == I_PHI) { np += is_64(in.ty) ? 2u : 1u; if (np > MAX_PHI) return GPUSC_ERR_OUT_OF_SCRATCH; for (uint32_t k = 0; k < in.n; ++k) if (phi_v(in, k) >= nval || phi_bb(in, k) >= nbb) return GPUSC_ERR_BAD_BITCODE; }
                else if (in.kind >= I_BINOP && in.kind <= I_CALL) { for (uint32_t k = 0; k < in.n; ++k) if (iop(in, k) >= nval) return GPUSC_ERR_BAD_BITCODE; }
                else if (in.kind == I_EXTVAL && iop(in, 0) >= nval) return GPUSC_ERR_BAD_BITCODE;
                else if (in.kind == I_BR && iop(in, 0) >= nbb) return GPUSC_ERR_BAD_BITCODE;
                else if (in.kind == I_BRC && (iop(in, 0) >= nbb || iop(in, 1) >= nbb || iop(in, 2) >= nval)) return GPUSC_ERR_BAD_BITCODE;
                else if (in.kind == I_SW) {
                    if (iop(in, 0) >= nval || iop(in, 1) >= nbb) return GPUSC_ERR_BAD_BITCODE;
                    for (uint32_t c = 0; c < in.n; ++c) if (sw_val(in, c) >= nval || sw_bb(in, c) >= nbb) return GPUSC_ERR_BAD_BITCODE;
                } else if (in.kind >= I_GEP && in.kind <= I_CMPXCHG) {
                    for (uint32_t k = 0; k < in.n; ++k) if (iop(in, k) >= nval) return GPUSC_ERR_BAD_BITCODE;
                }
            }
        }
        build_cfg();
        reassoc_fma();
        return lower_agg_phis();
    }

    // Successor sets, reverse post-order and back edges
    HD_STAGE void build_cfg() {
        for (uint32_t b = 0; b < nbb; ++b) {
            for (uint32_t w = 0; w < 4; ++w) succ[b][w] = 0;
            const Inst& t = inst[bb[b].first + bb[b].n - 1u];
            if (t.kind == I_BR) bs_set(succ[b], iop(t, 0));
            else if (t.kind == I_BRC) { bs_set(succ[b], iop(t, 0)); bs_set(succ[b], iop(t, 1)); }
            else if (t.kind == I_SW) { bs_set(succ[b], iop(t, 1)); for (uint32_t c = 0; c < t.n; ++c) bs_set(succ[b], sw_bb(t, c)); }
        }
        uint16_t stk[MAX_BBS], post[MAX_BBS], rpos[MAX_BBS]; uint64_t rem[MAX_BBS][4], vis[4] = {1ull, 0, 0, 0};
        uint32_t pn = 0; int32_t sp = 0;
        stk[0] = 0; for (uint32_t w = 0; w < 4; ++w) rem[0][w] = succ[0][w];
        while (sp >= 0) {
            uint32_t nx = bs_pop_first(rem[sp]);
            if (nx != 0xFFFFFFFFu) {
                if (nx < nbb && !bs_get(vis, nx)) { bs_set(vis, nx); stk[++sp] = uint16_t(nx); for (uint32_t w = 0; w < 4; ++w) rem[sp][w] = succ[nx][w]; }
            } else post[pn++] = stk[sp--];
        }
        rpo_n = 0; for (uint32_t i = 0; i < MAX_BBS; ++i) rpos[i] = 0xFFFFu;
        for (uint32_t i = 0; i < pn; ++i) { rpo[rpo_n] = post[pn - 1u - i]; rpos[rpo[rpo_n]] = uint16_t(rpo_n); rpo_n++; }
        has_backedge = false;
        for (uint32_t i = 0; i < rpo_n; ++i) {
            uint64_t sm[4] = {succ[rpo[i]][0], succ[rpo[i]][1], succ[rpo[i]][2], succ[rpo[i]][3]};
            for (uint32_t nx = bs_pop_first(sm); nx != 0xFFFFFFFFu; nx = bs_pop_first(sm)) if (rpos[nx] <= i) has_backedge = true;
        }
    }

    // DXC may merge equal constant-buffer rows loaded on different paths into a phi of aggregates.
    // Point every extractvalue of such a phi at one of the (identical, hoisted) loads; anything else is unsupported.
    // (a*b +- c*d) +- e  ->  a*b +- (c*d +- e), also through longer chains: every product then fuses into an FMA.
    // Only for operations the front end marked `fast`.
    HD_STAGE void reassoc_fma() {
        auto& upd = tmp.ra.phi_of; // loop phi updated by a value
        for (uint32_t i = 0; i < nval; ++i) { use_cnt[i] = 0; upd[i] = 0xFFFFu; }
        auto use = [&](uint32_t v) { if (v < nval && use_cnt[v] < 255) use_cnt[v]++; };
        for (uint32_t i = 0; i < ninst; ++i) { if (inst[i].kind == I_PHI) for (uint32_t k = 0; k < inst[i].n; ++k) use(phi_v(inst[i], k)); else for_each_op(inst[i], use); }
        for (uint32_t i = 0; i < ninst; ++i) if (inst[i].kind == I_PHI) for (uint32_t k = 0; k < inst[i].n; ++k) { uint32_t v = phi_v(inst[i], k); if (v < nval && val[v].kind == V_INST && val[v].lo > i) upd[v] = inst[i].vid; }
        // Single-use fast f32 operation of block b: 1 = add/sub, 2 = mul
        auto cls = [&](uint32_t v, uint32_t b) -> uint32_t {
            if (v >= nval || val[v].kind != V_INST || use_cnt[v] != 1u) return 0u;
            const Inst& d = inst[val[v].lo];
            if (d.kind != I_BINOP || d.bb != b || !is_f(d.ty) || is_64(d.ty) || !(d.fmf & 1u) || d.op > 2u) return 0u;
            return d.op == 2u ? 2u : 1u;
        };
        for (uint32_t i = 0; i < ninst; ++i) {
            if (inst[i].kind != I_BINOP || inst[i].op > 1u || !is_f(inst[i].ty) || is_64(inst[i].ty) || !(inst[i].fmf & 1u)) continue;
            uint32_t b = inst[i].bb;
            for (uint32_t side = 0; side < 2u; ++side) {
                uint32_t A = iop(inst[i], side), c = iop(inst[i], side ^ 1u);
                if (cls(A, b) != 1u || cls(c, b) == 2u) continue;
                // The chain has to end in a sum of two products, and `c` has to exist before its first sum
                uint32_t x = A, steps = 0; bool good = false;
                for (; steps < 8u; ++steps) {
                    const Inst& d = inst[val[x].lo]; uint32_t k0 = cls(iop(d, 0), b), k1 = cls(iop(d, 1), b);
                    if (k0 == 2u && k1 == 2u) { good = true; break; }
                    if (k0 == 2u && k1 == 1u) x = iop(d, 1); else if (k1 == 2u && k0 == 1u) x = iop(d, 0); else break;
                }
                if (!good || (!is_const(c) && val[c].kind == V_INST && inst[val[c].lo].bb == b && val[c].lo >= val[x].lo)) continue;
                uint32_t o = i, sd = side;
                for (uint32_t t = 0; t <= steps; ++t) { // o = A +- c with A = K +- M: sink c into A, lift the product M into o
                    Inst &O = inst[o], &D = inst[val[iop(O, sd)].lo]; uint32_t av = iop(O, sd);
                    uint32_t mk = cls(iop(D, 1), b) == 2u ? 1u : 0u;
                    if (mk && cls(iop(D, 0), b) == 2u) { // free choice: read the old value of the variable being updated last
                        uint32_t u = O.vid < nval ? upd[O.vid] : 0xFFFFu; const Inst& m1 = inst[val[iop(D, 1)].lo];
                        if (u == 0xFFFFu || (iop(m1, 0) != u && iop(m1, 1) != u)) mk = 0;
                    }
                    uint32_t K = iop(D, mk ^ 1u), M = iop(D, mk);
                    bool nA = O.op == 1u && sd == 1u, nc = O.op == 1u && sd == 0u; // signs of A and c in o
                    bool nK = nA != (D.op == 1u && mk == 0u), nM = nA != (D.op == 1u && mk == 1u), flip = nK && nc;
                    D.op = nK != nc ? 1u : 0u; set_op(D, 0, nK && !nc ? c : K); set_op(D, 1, nK && !nc ? K : c);
                    O.op = (nM || flip) ? 1u : 0u; set_op(O, 0, flip ? M : av); set_op(O, 1, flip ? av : M);
                    o = val[av].lo; sd = nK && !nc ? 1u : 0u;
                }
                break;
            }
        }
    }

    // A value only ever used by operations that can take in the one computing it is worth computing inside each of them.
    // Products: decided before anything that depends on the settings, which must not influence rounding
    HD_STAGE void split_shared(bool fp) {
        auto takes = [&](const Inst& u, uint32_t side, uint32_t b) { // operand `side` of u can be computed in place
            uint32_t v = iop(u, side); if (v >= nval || val[v].kind != V_INST) return false;
            const Inst& q = inst[val[v].lo]; if (q.kind != I_BINOP || q.bb != b || u.kind != I_BINOP || is_f(q.ty) != fp || is_f(u.ty) != fp) return false;
            return fp ? u.op < 2u && q.op == 2u && (u.fmf & q.fmf & 1u) : !is_b(u.ty) && !is_64(u.ty) && fuse_nv(u, q, side);
        };
        auto single = [&](const Inst& u, uint32_t side, uint32_t b) { return takes(u, side, b) && use_cnt[iop(u, side)] == 1u; };
        for (uint32_t b = 0; b < nbb; ++b) for (uint32_t i = bb[b].first; i < bb[b].first + bb[b].n; ++i) {
            const Inst m = inst[i]; if (m.kind != I_BINOP || m.vid >= nval || is_f(m.ty) != fp || (!fp && m.op < 2u)) continue;
            uint32_t n = use_cnt[m.vid], at[3], k = 0; if (n < 2u || n > 3u || ninst + n > MAX_INSTS || nval + n > MAX_VALS || nop + 2u * n > MAX_OP_POOL) continue;
            if (!fp && (single(m, 0, b) || single(m, 1, b))) continue;
            for (uint32_t j = i + 1u; j < bb[b].first + bb[b].n && k < n; ++j) {
                const Inst& u = inst[j]; if (u.kind != I_BINOP) continue;
                uint32_t x = iop(u, 0), y = iop(u, 1), sd = x == m.vid ? 0u : 1u; if ((x == m.vid) != (y == m.vid) && takes(u, sd, b) && !(fp ? takes(u, 1u - sd, b) : single(u, 1u - sd, b))) at[k++] = j;
            }
            if (k != n) continue;
            use_cnt[m.vid] = 1;
            for (uint32_t j = ninst; j-- > i + 1u;) { inst[j + n - 1u] = inst[j]; if (inst[j].vid < nval) val[inst[j].vid].lo = j + n - 1u; }
            for (uint32_t x = 0; x < nbb; ++x) if (bb[x].first > i) bb[x].first += n - 1u;
            ninst += n - 1u; bb[b].n += n - 1u;
            for (uint32_t c = 0; c < 2u; ++c) { uint32_t v = iop(m, c); if (v < nval) use_cnt[v] = uint8_t(use_cnt[v] + n - 1u > 255u ? 255u : use_cnt[v] + n - 1u); }
            for (uint32_t c = 1; c < n; ++c) {
                Inst q = m; q.op_off = nop; op_pool[nop++] = iop(m, 0); op_pool[nop++] = iop(m, 1); q.vid = uint16_t(nval); val[nval] = val[m.vid]; val[nval].lo = i + c; use_cnt[nval] = 1; inst[i + c] = q;
                const Inst& u = inst[at[c] + n - 1u]; set_op(u, iop(u, 0) == m.vid ? 0 : 1, nval++);
            }
            i += n - 1u;
        }
    }
    HD_STAGE void count_uses() {
        for (uint32_t i = 0; i < nval; ++i) use_cnt[i] = 0;
        for (uint32_t i = 0; i < ninst; ++i) for_each_op(inst[i], [&](uint32_t v) { if (v < nval && use_cnt[v] < 255u) use_cnt[v]++; });
    }
    HD_STAGE void drop_unused() {
        auto unuse = [&](uint32_t v) { if (v < nval && use_cnt[v] && use_cnt[v] < 255u) use_cnt[v]--; };
        for (uint32_t i = ninst; i-- > 0;) if (is_pure_alu(inst[i]) && inst[i].vid < nval && !use_cnt[inst[i].vid]) { for_each_op(inst[i], unuse); inst[i].kind = I_NONE; }
        uint32_t w = 0;
        for (uint32_t b = 0; b < nbb; ++b) {
            uint32_t s = bb[b].first, e = s + bb[b].n; bb[b].first = w;
            for (uint32_t i = s; i < e; ++i) if (inst[i].kind != I_NONE) { if (w != i) inst[w] = inst[i]; if (inst[w].vid < nval) val[inst[w].vid].lo = w; ++w; }
            bb[b].n = w - bb[b].first;
        }
        ninst = w;
    }
    // Value-preserving cleanup: recognise rotates, drop unused arithmetic, move loop-invariant arithmetic ahead of its loop
    HD_STAGE void simplify() {
        auto use = [&](uint32_t v) { if (v < nval && use_cnt[v] < 255u) use_cnt[v]++; };
        auto unuse = [&](uint32_t v) { if (v < nval && use_cnt[v] && use_cnt[v] < 255u) use_cnt[v]--; };
        auto def = [&](uint32_t v, uint32_t op) -> const Inst* { // v = x op constant
            if (v >= nval || val[v].kind != V_INST) return nullptr;
            const Inst& d = inst[val[v].lo]; return d.kind == I_BINOP && d.op == op && !is_64(d.ty) && is_const(iop(d, 1)) && !is_const(iop(d, 0)) ? &d : nullptr;
        };
        count_uses();
        // (x << c) | (x >> (32 - c))  ->  BINOP 14 = rotate left
        for (uint32_t i = 0; i < ninst; ++i) {
            Inst& in = inst[i]; if (in.kind != I_BINOP || (in.op != 0u && in.op != 11u && in.op != 12u) || in.ty >= nty || ty[in.ty].kind != T_INT || ty[in.ty].bw != 32u) continue;
            for (uint32_t s = 0; s < 2u; ++s) {
                const Inst *l = def(iop(in, s), 7u), *r = def(iop(in, s ^ 1u), 8u); if (!l || !r || iop(*l, 0) != iop(*r, 0)) continue;
                uint32_t c = cint(iop(*l, 1)); if (!c || c > 31u || cint(iop(*r, 1)) != 32u - c) continue;
                uint32_t a = iop(in, 0), b = iop(in, 1), x = iop(*l, 0), k = iop(*l, 1);
                in.op = 14; set_op(in, 0, x); set_op(in, 1, k); use(x); use(k); unuse(a); unuse(b); break;
            }
        }
        drop_unused();
        if (nv) split_shared(true);
        for (uint32_t b = 0; b < nbb; ++b) w_adj[b] = 0;
        if (has_backedge && tn.licm) hoist_invariants();
        if (nv) split_shared(false);
        if (has_backedge && tn.unroll > 1u && unroll_loops()) { unrolled = true; count_uses(); drop_unused(); }
    }

    // Unroll innermost counted loops of one block: `for (i = C; ..; ++i)` with a bound known at entry becomes
    //   guard: enough iterations? -> main: U copies per pass -> tail: any left? -> the original loop for the remainder
    // A product stays fusible only where it was before, so rounding does not depend on U
    static constexpr uint8_t REST = 0xFF, GLUE = 0xFE;
    static constexpr uint32_t UNROLL_BODY = 128, UNROLL_TOTAL = 320;
    HD_STAGE bool unroll_loops() {
        bool any = false; for (uint32_t b = 0, n0 = nbb; b < n0; ++b) if (bs_get(succ[b], b) && unroll(b)) { build_cfg(); any = true; }
        return any;
    }
    HD_STAGE bool unroll(uint32_t B) {
        uint32_t P = 0xFFFFu, np = 0; for (uint32_t j = 0; j < rpo_n; ++j) if (rpo[j] != B && bs_get(succ[rpo[j]], B)) { P = rpo[j]; ++np; }
        if (np != 1u || bs_get(bb_barrier, B)) return false;
        uint32_t f = bb[B].first, e = f + bb[B].n, t = e - 1u; if (inst[t].kind != I_BRC || iop(inst[t], 0) == iop(inst[t], 1)) return false;
        bool tb = iop(inst[t], 0) == B; uint32_t E = iop(inst[t], tb ? 1 : 0), cv = iop(inst[t], 2); if (is_const(cv) || val[cv].kind != V_INST) return false;
        const Inst& c = inst[val[cv].lo]; if (c.kind != I_CMP || c.bb != B || use_cnt[cv] != 1u) return false;
        uint32_t iv = iop(c, 0), bv = iop(c, 1), op = tb ? c.op : uint32_t(c.op) ^ (c.op < 34u ? 1u : 0u); // predicate for going on
        if (!tb && c.op >= 34u) op = c.op == 35u ? 36u : (c.op == 39u ? 40u : 0u);
        if (op != 33u && op != 36u && op != 40u) return false;
        auto here = [&](uint32_t v) { return !is_const(v) && val[v].kind == V_INST && inst[val[v].lo].bb == B; };
        if (!here(iv)) return false;
        const Inst& inc = inst[val[iv].lo]; if (inc.kind != I_BINOP || inc.op != 0u || cint(iop(inc, 1)) != 1u || !here(iop(inc, 0))) return false;
        uint32_t pv = iop(inc, 0), i0 = 0; uint16_t it = inst[val[pv].lo].ty; const Inst& ph = inst[val[pv].lo]; if (ph.kind != I_PHI || ph.n != 2u || it >= nty || ty[it].kind != T_INT || ty[it].bw != 32u) return false;
        for (uint32_t k = 0; k < 2u; ++k) { uint32_t v = phi_v(ph, k); if (phi_bb(ph, k) == B) { if (v != iv) return false; } else { if (!is_const(v)) return false; i0 = cint(v); } }
        if (i0 > 0xFFFFu) return false;
        // Constant-buffer reads and handles first go ahead of the loop, like its bound
        uint32_t at = bb[P].first + bb[P].n - 1u;
        if (at > bb[P].first && inst[at].kind == I_BRC && inst[at - 1u].kind == I_CMP && inst[at - 1u].vid == iop(inst[at], 2)) --at;
        if (at > f) return false;
        for (uint32_t i = f; i < e; ++i) {
            const Inst& d = inst[i]; bool cb = is_hoistable_cb(d, 0x10000u) || (d.kind == I_EXTVAL && is_entry_cb(d.vid)) || is_dxop(d, dxil::OP_CREATE_HANDLE) || is_dxop(d, dxil::OP_CREATE_HDL_BIND) || is_dxop(d, dxil::OP_ANNOTATE_HDL); if (!cb) continue;
            bool inv = true; for_each_op(d, [&](uint32_t v) { if (here(v)) inv = false; }); if (!inv) continue;
            Inst m = d; for (uint32_t j = i; j > at; --j) { inst[j] = inst[j - 1u]; if (inst[j].vid < nval) val[inst[j].vid].lo = j; }
            m.bb = uint16_t(P); inst[at] = m; val[m.vid].lo = at; ++at;
            for (uint32_t b = 0; b < nbb; ++b) if (bb[b].first >= at && bb[b].first <= i) bb[b].first++;
            bb[P].n++; bb[B].n--; bb[B].first = ++f; // everything between the two blocks moved up by one as well
            for (uint32_t b = 0; b < nbb; ++b) if (b != B && b != P && bb[b].first == f) return false;
        }
        t = e - 1u; if (here(bv) || is_64(val[bv].ty)) return false;
        uint32_t nphi = 0, cnt = 0, nb = e - f;
        for (uint32_t i = f; i < t; ++i) { const Inst& d = inst[i]; if (d.kind == I_PHI) { if (d.n != 2u || ty[d.ty].kind == T_STRUCT) return false; ++nphi; } else { if (d.kind == I_ALLOCA || d.n > MAX_AOPS) return false; ++cnt; } }
        bool fixed = is_const(bv); uint32_t N = fixed ? cint(bv) - i0 : 0u; if (fixed && (cint(bv) <= i0 || N > 0xFFFFFFu)) return false;
        uint32_t U = tn.unroll; while (U > 1u && (cnt * U > UNROLL_TOTAL || N % U)) U >>= 1; if (U < 2u || nb > UNROLL_BODY || nphi > MAX_PHI) return false;
        // Values used after the loop; they will leave it through phis of a block L of their own
        uint16_t out[MAX_PHI] = {}, lv[MAX_PHI]; uint32_t nout = 0, n0 = ninst; bool ok = true;
        auto slot = [&](uint32_t v) { uint32_t k = 0; while (k < nout && out[k] != v) ++k; return k; };
        for (uint32_t i = 0; i < n0; ++i) if (inst[i].bb != B) for_each_op(inst[i], [&](uint32_t v) {
            if (!here(v) || slot(v) < nout) return;
            if (v == cv || nout == MAX_PHI || ty[inst[val[v].lo].ty].kind == T_STRUCT) ok = false; else out[nout++] = uint16_t(v);
        });
        if (!ok) return false;
        uint32_t ops = 0; for (uint32_t i = f; i < t; ++i) ops += inst[i].kind == I_PHI ? 10u : inst[i].n * U;
        if (nbb + 4u > MAX_BBS || ninst + cnt * U + nphi + nout + 2u * U + 16u > MAX_INSTS || nval + 2u * cnt * U + nphi + nout + 3u * U + 32u > MAX_VALS || nop + ops + 4u * nout + 4u * U + 64u > MAX_OP_POOL) return false;
        for (uint32_t i = f; i < t; ++i) if (inst[i].kind == I_BINOP && inst[i].op == 2u && use_cnt[inst[i].vid] != 1u) inst[i].fmf |= 0x80u;

        uint16_t boolt = inst[val[cv].lo].ty; uint32_t cur = 0;
        auto K = [&](uint32_t v) { val[nval] = {V_CINT, 0, 0, 0, it, 0, v, 0}; return nval++; };
        auto open = [&]() { cur = nbb++; bb[cur] = {ninst, 0}; w_adj[cur] = GLUE; for (uint32_t w = 0; w < 4u; ++w) if (w == (cur >> 6)) bb_barrier[w] &= ~(1ull << (cur & 63u)); return cur; };
        auto put = [&](uint8_t kind, uint32_t o, uint16_t y, uint32_t n, uint32_t a, uint32_t b, uint32_t z = 0) {
            inst[ninst] = {kind, uint8_t(o), uint8_t(n), 0, y, uint16_t(cur), 0xFFFFu, 0, nop}; op_pool[nop] = a; op_pool[nop + 1u] = b; op_pool[nop + 2u] = z; nop += n; bb[cur].n++;
            uint32_t r = 0xFFFFFFFFu; if (kind <= I_PHI) { r = nval; val[nval++] = {V_INST, 0, 0, 0, y, 0, ninst, 0}; inst[ninst].vid = uint16_t(r); use_cnt[r] = 1; }
            ++ninst; return r;
        };
        auto retarget = [&](uint32_t from, uint32_t to) { const Inst& q = inst[bb[P].first + bb[P].n - 1u]; if (q.kind == I_BR) set_op(q, 0, to); else if (q.kind == I_BRC) { for (uint32_t k = 0; k < 2u; ++k) if (iop(q, k) == from) set_op(q, k, to); } else { if (iop(q, 1) == from) set_op(q, 1, to); for (uint32_t k = 0; k < q.n; ++k) if (sw_bb(q, k) == from) op_pool[q.op_off + 3u + k * 2u] = to; } };
        uint32_t G = P, M = nbb + (fixed ? 0u : 1u), last = bv;
        if (!fixed) {
            G = open(); uint32_t n = i0 ? put(I_BINOP, 0, it, 2, bv, K(0u - i0)) : bv; last = put(I_BINOP, 10, it, 2, n, K(0u - U)); if (i0) last = put(I_BINOP, 0, it, 2, last, K(i0));
            uint32_t r = put(I_BINOP, 0, it, 2, bv, K(0u - i0 - U)), g = put(I_CMP, 36, boolt, 2, r, K(0x7FFFFFFFu - i0 - 2u * U)); put(I_BRC, 0, 0, 3, M, B, g);
        }
        retarget(B, fixed ? M : G); open();
        uint16_t mp[UNROLL_BODY]; uint32_t j = nval, idx[16]; for (uint32_t k = 0; k < 16u; ++k) idx[k] = 0xFFFFFFFFu;
        auto phi = [&](uint16_t y, uint32_t init) { inst[ninst] = {I_PHI, 0, 2, 0, y, uint16_t(M), uint16_t(nval), 0, nop}; op_pool[nop] = init; op_pool[nop + 1u] = G; op_pool[nop + 2u] = 0; op_pool[nop + 3u] = M; nop += 4u; bb[M].n++; val[nval] = {V_INST, 0, 0, 0, y, 0, ninst, 0}; use_cnt[nval] = 1; ++ninst; return nval++; };
        uint32_t ij = phi(it, K(i0 + U - 1u)); j = ij; uint32_t mphi = ninst;
        for (uint32_t i = f; i < t; ++i) if (inst[i].kind == I_PHI && inst[i].vid != pv) { const Inst d = inst[i]; mp[i - f] = uint16_t(phi(d.ty, phi_v(d, phi_bb(d, 0) == B ? 1 : 0))); }
        for (uint32_t k = 0; k < U; ++k) {
            auto at_i = [&](uint32_t m) { if (idx[m] == 0xFFFFFFFFu) idx[m] = m == U - 1u ? j : put(I_BINOP, 0, it, 2, j, K(m - (U - 1u))); return idx[m]; }; // i + m
            auto look = [&](uint32_t v) { return v == pv ? at_i(k) : (v == iv ? at_i(k + 1u) : (here(v) ? uint32_t(mp[val[v].lo - f]) : v)); };
            for (uint32_t i = f; i < t; ++i) {
                const Inst d = inst[i]; if (d.kind == I_PHI || d.vid == iv || d.vid == cv) continue;
                uint32_t a[MAX_AOPS];
                if (d.kind == I_EXTVAL) { a[0] = look(iop(d, 0)); for (uint32_t q = 1; q < d.n || q < 2u; ++q) a[q] = iop(d, q); }
                else for (uint32_t q = 0; q < d.n; ++q) a[q] = d.kind == I_GEP && q >= 2u ? iop(d, q) : look(iop(d, q));
                if (d.kind == I_BINOP && (d.op == 0u || d.op == 2u) && d.ty == it && is_const(a[1]) && val[a[0]].kind == V_INST) { // (x * c) * c
                    const Inst& q = inst[val[a[0]].lo]; if (q.kind == I_BINOP && q.op == d.op && q.bb == M && is_const(iop(q, 1))) { a[0] = iop(q, 0); a[1] = K(d.op ? cint(a[1]) * cint(iop(q, 1)) : cint(a[1]) + cint(iop(q, 1))); }
                }
                uint32_t n = d.n; if (d.kind == I_EXTVAL && n < 2u) n = 2u; if (d.kind == I_GEP && n < 4u) { for (uint32_t q = n; q < 4u; ++q) a[q] = iop(d, q); n = 4u; }
                Inst x = d; x.bb = uint16_t(M); x.op_off = nop; if (x.kind == I_BINOP) x.fn = uint16_t(k + 1u);
                for (uint32_t q = 0; q < n; ++q) op_pool[nop++] = a[q];
                if (d.vid < nval) { val[nval] = val[d.vid]; val[nval].lo = ninst; use_cnt[nval] = use_cnt[d.vid]; mp[i - f] = uint16_t(nval); x.vid = uint16_t(nval++); }
                inst[ninst++] = x; bb[M].n++;
            }
            uint16_t nx[MAX_PHI + 1u]; uint32_t q = 0;
            for (uint32_t i = f; i < t; ++i) if (inst[i].kind == I_PHI && inst[i].vid != pv) nx[q++] = uint16_t(look(phi_v(inst[i], phi_bb(inst[i], 0) == B ? 0 : 1)));
            if (k + 1u == U) {
                for (uint32_t r = 0; r < nout; ++r) lv[r] = uint16_t(look(out[r]));
                for (uint32_t r = 0; r < q; ++r) set_op(inst[mphi + r], 2, nx[r]);
            }
            q = 0; for (uint32_t i = f; i < t; ++i) if (inst[i].kind == I_PHI && inst[i].vid != pv) mp[i - f] = nx[q++];
        }
        uint32_t jn = put(I_BINOP, 0, it, 2, j, K(U)); set_op(inst[val[ij].lo], 2, jn);
        uint32_t mc = put(I_CMP, 36, boolt, 2, jn, bv); put(I_BRC, 0, 0, 3, M, M + 1u, mc);
        uint32_t lg = 0; while ((2u << lg) <= U) ++lg; w_adj[M] = uint8_t(lg); w_adj[B] = REST;
        if (!fixed) {
            open(); uint32_t g = put(I_CMP, 33, boolt, 2, last, bv); put(I_BRC, 0, 0, 3, B, M + 2u, g);
            for (uint32_t i = f; i < t; ++i) if (inst[i].kind == I_PHI) {
                uint32_t p = phi_bb(inst[i], 0) == B ? 1u : 0u, o = nop; for (uint32_t k = 0; k < 4u; ++k) op_pool[nop + k] = op_pool[inst[i].op_off + k];
                op_pool[o + p * 2u + 1u] = G; op_pool[o + 4u] = inst[i].vid == pv ? last : mp[i - f]; op_pool[o + 5u] = cur; nop += 6u; inst[i].op_off = o; inst[i].n = 3;
            }
        }
        uint32_t X = cur, L = open(), v0 = nval;
        for (uint32_t k = 0; k < nout; ++k) { // the original loop is unreachable when the count divides evenly
            uint32_t v = put(I_PHI, 0, inst[val[out[k]].lo].ty, 4, lv[k], X, out[k]); op_pool[nop - 1u] = B; inst[val[v].lo].n = fixed ? 1 : 2;
        }
        put(I_BR, 0, 0, 1, E, 0); set_op(inst[t], tb ? 1 : 0, L);
        auto leave = [&](uint32_t& v) { if (here(v)) v = v0 + slot(v); };
        for (uint32_t i = 0; i < n0; ++i) {
            const Inst& u = inst[i]; uint32_t* o = op_pool + u.op_off; if (u.bb == B) continue;
            if (u.kind == I_PHI) { for (uint32_t k = 0; k < u.n; ++k) { leave(o[2u * k]); if (o[2u * k + 1u] == B) o[2u * k + 1u] = L; } }
            else if (u.kind == I_BRC) leave(o[2]);
            else if (u.kind == I_SW || u.kind == I_EXTVAL) leave(o[0]);
            else if (u.kind != I_BR && u.kind != I_RET && u.kind != I_UNREACH && u.kind != I_ALLOCA) for (uint32_t k = 0; k < u.n; ++k) leave(o[k]);
        }
        return true;
    }
    // Constant-buffer values are read at shader entry, wherever the load stands
    HD_FAST bool is_entry_cb(uint32_t v) const { const Inst& d = inst[val[v].lo]; return d.kind == I_EXTVAL && val[iop(d, 0)].kind == V_INST && is_hoistable_cb(inst[val[iop(d, 0)].lo], 0x10000u); }
    HD_STAGE void hoist_invariants() {
        uint32_t left = tn.licm;
        for (uint32_t hi = rpo_n; hi-- > 1u && left;) { // inner loops first
            uint32_t h = rpo[hi], pre = 0xFFFFu, np = 0; uint64_t body[4] = {}; bool any = false;
            for (uint32_t j = 0; j < rpo_n; ++j) if (bs_get(succ[rpo[j]], h)) { if (j >= hi) { bs_set(body, rpo[j]); any = true; } else { pre = rpo[j]; ++np; } }
            if (!any || np != 1u) continue;
            bs_set(body, h); bool ok = true;
            for (bool ch = true; ch && ok;) {
                ch = false;
                for (uint32_t j = rpo_n; j-- > 0;) {
                    uint32_t b = rpo[j]; if (bs_get(body, b)) continue;
                    bool in_b = false; for (uint32_t k = 0; k < 4u; ++k) { uint64_t x = succ[b][k] & body[k]; if (k == (h >> 6)) x &= ~(1ull << (h & 63u)); if (x) in_b = true; }
                    if (in_b) { if (j < hi) { ok = false; break; } bs_set(body, b); ch = true; } // entered other than through h
                }
            }
            if (!ok) continue;
            // Insert before the branch ending the block ahead of the loop, and before the comparison feeding it
            uint32_t at = bb[pre].first + bb[pre].n - 1u, cv = 0xFFFFFFFFu;
            if (inst[at].kind == I_BRC && at > bb[pre].first && inst[at - 1u].kind == I_CMP && inst[at - 1u].vid == iop(inst[at], 2)) cv = inst[--at].vid;
            auto outside = [&](uint32_t v) { return v != cv && (v >= nval || val[v].kind != V_INST || !bs_get(body, inst[val[v].lo].bb) || is_entry_cb(v)); };
            auto inv = [&](const Inst& d) { bool r = true; for_each_op(d, [&](uint32_t v) { if (!outside(v)) r = false; }); return r; };
            auto fmul = [&](const Inst& d) { return d.kind == I_BINOP && d.op == 2u && is_f(d.ty) && (d.fmf & 1u); };
            auto move = [&](uint32_t i) { // to position `at`
                Inst t = inst[i]; for (uint32_t j = i; j > at; --j) { inst[j] = inst[j - 1u]; if (inst[j].vid < nval) val[inst[j].vid].lo = j; }
                uint32_t from = t.bb; t.bb = uint16_t(pre); inst[at] = t; val[t.vid].lo = at; ++at; --left;
                for (uint32_t b = 0; b < nbb; ++b) if (bb[b].first >= at && bb[b].first <= i) bb[b].first++;
                bb[pre].n++; bb[from].n--;
            };
            for (uint32_t ri = hi; ri < rpo_n && left; ++ri) {
                uint32_t b = rpo[ri]; if (!bs_get(body, b) || bb[b].first <= at) continue;
                if (b != h) { // only blocks every iteration runs: without b no branch leads back to h
                    uint64_t seen[4] = {}, todo[4] = {}; bs_set(todo, h); bool skips = false;
                    for (uint32_t x = bs_pop_first(todo); x != 0xFFFFFFFFu && !skips; x = bs_pop_first(todo)) {
                        bs_set(seen, x); if (bs_get(succ[x], h)) skips = true;
                        for (uint32_t k = 0; k < 4u; ++k) todo[k] |= succ[x][k] & body[k] & ~seen[k];
                        todo[b >> 6] &= ~(1ull << (b & 63u));
                    }
                    if (skips) continue;
                }
                for (uint32_t i = bb[b].first; i < bb[b].first + bb[b].n && left; ++i) {
                    const Inst& d = inst[i]; if (!is_pure_alu(d) || d.kind == I_CMP || d.vid >= nval || is_b(d.ty)) continue;
                    if (inv(d)) {
                        // A single-use multiply or shift may fuse into a later add; moving it alone would change rounding or gain nothing
                        bool mul = d.kind == I_BINOP && (d.op == 2u || d.op == 7u) && use_cnt[d.vid] == 1u, stay = false;
                        for (uint32_t j = i + 1u; mul && j < bb[b].first + bb[b].n; ++j) if (inst[j].kind == I_BINOP && inst[j].op < 2u) for (uint32_t k = 0; k < 2u; ++k) if (iop(inst[j], k) == d.vid) stay = true;
                        if (d.op == 2u && !is_f(d.ty)) stay = false; // integer: exact either way, and a multiply costs more than the add left behind
                        if (stay && d.op == 2u) { // the other operand is the multiply that gets fused
                            for (uint32_t j = i + 1u; j < bb[b].first + bb[b].n; ++j) if (inst[j].kind == I_BINOP && inst[j].op < 2u && iop(inst[j], 1) == d.vid && iop(inst[j], 0) != d.vid) {
                                uint32_t o = iop(inst[j], 0); if (o < nval && val[o].kind == V_INST && use_cnt[o] == 1u && inst[val[o].lo].bb == b && (inst[j].fmf & 1u) && fmul(inst[val[o].lo])) stay = false;
                            }
                        }
                        if (!stay) move(i);
                        continue;
                    }
                    if (d.kind == I_SEL && left > 1u) { // with the comparison deciding it
                        uint32_t c = iop(d, 0); const Inst* q = c < nval && val[c].kind == V_INST ? &inst[val[c].lo] : nullptr;
                        if (q && q->kind == I_CMP && q->bb == b && use_cnt[c] == 1u && inv(*q) && outside(iop(d, 1)) && outside(iop(d, 2))) { move(val[c].lo); move(i); }
                        continue;
                    }
                    if (d.kind != I_BINOP || d.op > 1u || left < 3u) continue;
                    uint32_t m[2], n = 0; bool good = true; // an add whose operands are invariant or such multiplies: take all of them
                    for (uint32_t k = 0; k < 2u; ++k) {
                        uint32_t v = iop(d, k); if (outside(v)) continue;
                        if (v == cv || v >= nval || use_cnt[v] != 1u) { good = false; continue; }
                        const Inst& q = inst[val[v].lo]; if (q.kind != I_BINOP || (q.op != 2u && q.op != 7u) || q.bb != b || (is_f(q.ty) && !fmul(q)) || !inv(q)) { good = false; continue; }
                        m[n++] = v;
                    }
                    if (!good) continue;
                    for (uint32_t k = 0; k < n; ++k) move(val[m[k]].lo);
                    move(i);
                }
            }
        }
    }

    HD_STAGE GpuscStatus lower_agg_phis() {
        for (uint32_t i = 0; i < ninst; ++i) {
            const Inst& ev = inst[i]; if (ev.kind != I_EXTVAL) continue;
            uint32_t v = iop(ev, 0), root = 0xFFFFFFFFu, stk[16], seen[16], sp = 0, ns = 0;
            if (val[v].kind != V_INST || inst[val[v].lo].kind != I_PHI) continue;
            stk[sp++] = v; seen[ns++] = v; bool ok = true;
            while (sp && ok) {
                uint32_t x = stk[--sp]; if (x >= nval || val[x].kind != V_INST) { ok = false; break; }
                const Inst& d = inst[val[x].lo];
                if (d.kind != I_PHI) {
                    if (!is_hoistable_cb(d, 0x10000u) || (root != 0xFFFFFFFFu && (cint(iop(d, 2)) != cint(iop(inst[val[root].lo], 2)) || d.ty != inst[val[root].lo].ty))) ok = false;
                    else if (root == 0xFFFFFFFFu) root = x;
                    continue;
                }
                for (uint32_t k = 0; k < d.n && ok; ++k) {
                    uint32_t y = phi_v(d, k); bool dup = false; for (uint32_t q = 0; q < ns; ++q) if (seen[q] == y) dup = true;
                    if (dup) continue;
                    if (ns == 16u) { ok = false; break; }
                    seen[ns++] = y; stk[sp++] = y;
                }
            }
            if (!ok || root == 0xFFFFFFFFu) { err_det = dxil::FN_PHI; return GPUSC_ERR_UNSUPPORTED_OP; }
            op_pool[ev.op_off] = root;
        }
        return GPUSC_OK;
    }

    HD_FAST bool is_skipped(uint32_t ii) const { return (fma_skip[ii >> 4] & (1u << (ii & 15u))) != 0; }
    HD_FAST void mark_skip(uint32_t ii)        { fma_skip[ii >> 4] |= uint16_t(1u << (ii & 15u)); }
    HD_FAST bool is_hoistable_cb(const Inst& in, uint32_t cb_max) const {
        if (in.kind != I_CALL || in.n < 3 || in.fn >= nfn || !fn[in.fn].dxop ||
            cint(iop(in, 0)) != dxil::OP_CBUF_LEGACY || !is_const(iop(in, 2)) || cint(iop(in, 2)) >= cb_max) return false;
        // Only hoist CBV slot 0 (fast-path single CBV) and 32-bit CBV returns
        if (in.ty < nty && ty[in.ty].kind == T_STRUCT && ty[in.ty].n && is_64(ty[in.ty].f[0])) return false;
        uint32_t hv = iop(in, 1);
        if (hv < nval && val[hv].kind == V_INST) {
            const Inst& hi = inst[val[hv].lo];
            if (hi.kind == I_CALL && hi.n >= 4 && cint(iop(hi, 0)) == dxil::OP_CREATE_HANDLE)
                return cint(iop(hi, 1)) == dxil::RES_CBV && cint(iop(hi, 2)) == 0u && is_const(iop(hi, 3)) && cint(iop(hi, 3)) == 0u;
        }
        return false;
    }

    // log2 of the assumed execution count of the block at RPO position i: 8 iterations per loop
    HD_FAST uint32_t weight(uint32_t i) const { uint32_t d = 3u * ldep[i], a = w_adj[rpo[i]]; a = a == REST ? 2u : (a == GLUE ? 0u : a); return d > a ? d - a : 0u; }
    HD_FAST uint32_t cost_weight(uint32_t i) const { return w_adj[rpo[i]] >= GLUE ? 63u : weight(i); } // 63: not counted
    HD_FAST bool is_pure_alu(const Inst& in) const {
        if (in.kind == I_BINOP || in.kind == I_CAST || in.kind == I_CMP || in.kind == I_SEL) return true;
        if (in.kind != I_CALL || !in.n || in.fn >= nfn || !fn[in.fn].dxop) return false;
        uint32_t op = cint(iop(in, 0));
        return op >= dxil::OP_FABS && op <= dxil::OP_DOT4;
    }
    // Three-operand integer forms: canonical VOP3 opcode of `(a fm b) in c`, 0 if none. fm=0xFF: can `in` absorb anything?
    HD_FAST static uint32_t fuse_op(uint32_t in_op, uint32_t fm_op) {
        if (fm_op == 0xFFu) return in_op == 0 || in_op == 7 || in_op == 11 || in_op == 12;
        if (in_op == 0)  return fm_op == 2 ? 0x2FEu : fm_op == 7 ? 0x246u : (fm_op == 0 ? 0x255u : (fm_op == 12 ? 0x245u : 0u));
        if (in_op == 7)  return fm_op == 0 ? 0x247u : 0u;
        if (in_op == 11) return fm_op == 7 ? 0x256u : (fm_op == 10 ? 0x257u : (fm_op == 11 ? 0x258u : 0u));
        return (in_op == 12 && fm_op == 12) ? 0x240u : 0u;
    }
    // x * C that is one or two shifts/adds: no better as a multiply-add
    HD_FAST bool is_shift_add(const Inst& fm) const {
        uint32_t c = is_const(iop(fm, 1)) ? cint(iop(fm, 1)) : 0u; if (!c) return is_const(iop(fm, 1));
        while (!(c & 1u)) c >>= 1;
        return ((c - 1u) & (c - 2u)) == 0u || c == 1u;
    }
    // Is this `a * b + c` with the multiply fused, needing a 64-bit multiply-add?
    HD_STAGE bool is_mad64(const Inst& in) const {
        if (in.kind != I_BINOP || in.op != 0u || is_f(in.ty) || is_64(in.ty)) return false;
        for (uint32_t k = 0; k < 2u; ++k) { uint32_t v = iop(in, k); if (v < nval && val[v].kind == V_INST && is_skipped(val[v].lo)) { const Inst& m = inst[val[v].lo]; return m.kind == I_BINOP && m.op == 2u && !is_u24(m); } }
        return false;
    }
    HD_FAST bool is_u24(const Inst& m) const { return umax(iop(m, 0)) < (1u << 24) && umax(iop(m, 1)) < (1u << 24); }
    // min/max pairs: canonical VOP3 opcode of `outer(inner(a, b), c)`, 0 if none. f: 0 = f32, 1 = i32, 2 = u32
    HD_FAST static uint32_t minmax3_op(uint32_t outer, uint32_t inner) {
        uint32_t f = (outer - dxil::OP_FMAX) >> 1, mo = (outer - dxil::OP_FMAX) & 1u, mi = (inner - dxil::OP_FMAX) & 1u;
        if (((inner - dxil::OP_FMAX) >> 1) != f) return 0u;
        if (mo == mi) return (mo ? 0x219u : 0x21Cu) + f;
        return (f == 0u ? 0x25Eu : (f == 1u ? 0x264u : 0x262u)) + (mo ? 0u : 1u);
    }
    HD_FAST bool is_minmax(const Inst& in) const {
        if (in.kind != I_CALL || in.n != 3u || in.fn >= nfn || !fn[in.fn].dxop || is_64(in.ty)) return false;
        uint32_t op = cint(iop(in, 0)); return op >= dxil::OP_FMAX && op <= dxil::OP_UMIN;
    }
    HD_FAST static bool inline_imm(uint32_t v) { return v <= 64u || v >= 0xFFFFFFF0u || v == 0x3F000000u || v == 0xBF000000u || v == 0x3F800000u || v == 0xBF800000u || v == 0x40000000u || v == 0xC0000000u || v == 0x40800000u || v == 0xC0800000u || v == 0x3E22F983u; }
    // Can outer `in` absorb min/max `im`? Without v_maxmin (RDNA2) a mixed pair needs constant, ordered bounds (v_med3).
    HD_STAGE bool can_minmax3(const Inst& in, const Inst& im, uint32_t side, bool has_maxmin) const {
        uint32_t o = cint(iop(in, 0)), i = cint(iop(im, 0)), c = iop(in, 2u - side); if (!minmax3_op(o, i)) return false;
        uint32_t k = is_const(iop(im, 2)) ? iop(im, 2) : iop(im, 1); bool two = is_const(c) && is_const(k); uint32_t cv = two ? cbits(c) : 0u, kv = two ? cbits(k) : 0u;
        if (((o ^ i) & 1u) == 0u || has_maxmin) return true;
        bool omin = ((o - dxil::OP_FMAX) & 1u) != 0u; uint32_t lo = omin ? kv : cv, hi = omin ? cv : kv; if (!two) return false;
        if (o >= dxil::OP_UMAX) return lo <= hi;
        if (o >= dxil::OP_IMAX) return int32_t(lo) <= int32_t(hi);
        // f32: only min(max(x, lo), hi) keeps the result for NaN
        auto key = [](uint32_t v) -> int32_t { return (v & 0x80000000u) ? int32_t(0x80000000u - v) : int32_t(v); };
        return omin && (lo & 0x7FFFFFFFu) <= 0x7F800000u && (hi & 0x7FFFFFFFu) <= 0x7F800000u && key(lo) <= key(hi);
    }
    // Does `in`, including anything fused into it, read v?
    HD_STAGE bool reads_fused(const Inst& in, uint32_t v) const {
        bool hit = false;
        for_each_op(in, [&](uint32_t o) {
            if (o == v) hit = true;
            if (o >= nval || val[o].kind != V_INST || !is_skipped(val[o].lo)) return;
            for_each_op(inst[val[o].lo], [&](uint32_t q) {
                if (q == v) hit = true;
                if (q < nval && val[q].kind == V_INST && is_skipped(val[q].lo)) for_each_op(inst[val[q].lo], [&](uint32_t t) { if (t == v) hit = true; });
            });
        });
        return hit;
    }
    // Operands of an instruction fused at position p stay live until p
    HD_STAGE void extend_fused(const Inst& im, uint32_t p) {
        auto& lu = tmp.ra.last_use;
        for_each_op(im, [&](uint32_t o) {
            if (o >= nval) return;
            if (p > lu[o]) lu[o] = uint16_t(p);
            if (val[o].kind == V_INST && is_skipped(val[o].lo)) for_each_op(inst[val[o].lo], [&](uint32_t q) { if (q < nval && p > lu[q]) lu[q] = uint16_t(p); });
        });
    }
    // Upper bound of a 32-bit value read as unsigned
    HD_STAGE uint32_t umax(uint32_t v) const {
        uint32_t op[6], c[6], n = 0; uint64_t m = 0xFFFFFFFFull;
        for (; n < 6u; ++n) {
            if (is_const(v)) { m = cint(v); break; }
            if (v >= nval || val[v].kind != V_INST) break;
            const Inst& d = inst[val[v].lo];
            if (d.kind == I_CAST && d.op == 1u && is_b(val[iop(d, 0)].ty)) { m = 1; break; }
            if (d.kind == I_CALL && d.n && d.fn < nfn && fn[d.fn].dxop) {
                uint32_t k = cint(iop(d, 0));
                if (k == dxil::OP_GTID && d.n >= 2u && cint(iop(d, 1)) < 3u) m = nt[cint(iop(d, 1))] - 1u;
                else if (k == dxil::OP_FTID) m = uint64_t(nt[0]) * nt[1] * nt[2] - 1u;
                else if (k == dxil::OP_CNTB) m = 32u;
                else if (k == dxil::OP_UBFE && d.n >= 4u && is_const(iop(d, 1))) m = (1ull << (cint(iop(d, 1)) & 31u)) - 1u;
                break;
            }
            if (d.kind != I_BINOP || is_f(d.ty) || is_64(d.ty) || !is_const(iop(d, 1))) break;
            uint32_t k = cint(iop(d, 1));
            if (d.op == 10u) { m = k; break; }
            if (d.op == 5u && k) { m = k - 1u; break; }
            if (d.op != 0u && d.op != 2u && d.op != 7u && d.op != 8u && !(d.op == 3u && k)) break;
            op[n] = d.op; c[n] = k; v = iop(d, 0);
        }
        while (n--) {
            uint32_t k = c[n];
            if (op[n] == 0u) m += k; else if (op[n] == 2u) m *= k; else if (op[n] == 7u) m <<= (k & 31u); else if (op[n] == 8u) m >>= (k & 31u); else m /= k;
            if (m > 0xFFFFFFFFull) m = 0xFFFFFFFFull;
        }
        return uint32_t(m);
    }
    // x / C and x % C in one block: the remainder becomes BINOP 13 = x - q * C, with q the quotient's value id
    HD_STAGE void pair_divrem() {
        auto is_dr = [&](const Inst& d) { return d.kind == I_BINOP && d.op >= 3u && d.op <= 6u && !is_f(d.ty) && !is_64(d.ty) && d.vid < nval && is_const(iop(d, 1)) && !is_const(iop(d, 0)); };
        for (uint32_t i = 0; i < ninst; ++i) {
            if (!is_dr(inst[i])) continue;
            uint32_t c = cint(iop(inst[i], 1)); if (!(c & (c - 1u))) continue; // powers of two are cheaper apart
            bool used = false;
            for (uint32_t j = i + 1u; j < ninst && j < i + 64u && inst[j].bb == inst[i].bb; ++j) {
                Inst &a = inst[i], &b = inst[j];
                if (is_dr(b) && (a.op + 2u == b.op || b.op + 2u == a.op) && iop(a, 0) == iop(b, 0) && cint(iop(a, 1)) == cint(iop(b, 1))) {
                    if (a.op >= 5u) { // remainder first: swap the two, unless something in between needs it
                        if (used) continue;
                        uint8_t t = a.op; a.op = b.op; b.op = t; uint16_t x = a.vid; a.vid = b.vid; b.vid = x; val[a.vid].lo = i; val[b.vid].lo = j;
                    }
                    b.op = 13; set_op(b, 1, a.vid); break;
                }
                if (b.kind == I_PHI) break;
                for_each_op(b, [&](uint32_t o) { if (o == a.vid) used = true; });
            }
        }
    }
    // NVIDIA three-operand forms: IADD3, LEA, IMAD and arbitrary LOP3 tables
    HD_FAST bool fuse_nv(const Inst& in, const Inst& fm, uint32_t side) const {
        if (in.op == 1) return (fm.op == 2u && (!side || is_const(iop(fm, 1)))) || (fm.op == 7u && is_const(iop(fm, 1)));
        if (in.op == 0) return fm.op <= 2 || (fm.op == 7 && is_const(iop(fm, 1))) || (fm.op == 8 && is_const(iop(fm, 1)) && (cint(iop(fm, 1)) & 31u) && !is_const(iop(in, 0)) && !is_const(iop(in, 1)));
        return in.op >= 10 && in.op <= 12 && fm.op >= 10 && fm.op <= 12;
    }
    // Byte value `v` is provably a multiple of 4
    HD bool is_mul4(uint32_t v) const {
        for (uint32_t d = 0; d < 4u && v < nval; ++d) {
            if (is_const(v)) return (cint(v) & 3u) == 0u;
            if (val[v].kind != V_INST) return false;
            const Inst& in = inst[val[v].lo];
            if (in.kind != I_BINOP || is_f(in.ty)) return false;
            uint32_t a = iop(in, 0), b = iop(in, 1);
            if (!is_const(b)) return false;
            if (in.op == 7) return (cint(b) & 31u) >= 2u;
            if (in.op == 2 || in.op == 10) { if ((cint(b) & 3u) == 0u) return true; v = a; continue; }
            if (in.op == 0 || in.op == 1 || in.op == 11 || in.op == 12) { if (cint(b) & 3u) return false; v = a; continue; }
            return false;
        }
        return false;
    }
    HD_FAST bool is_dxop(const Inst& in, uint32_t op) const { return in.kind == I_CALL && in.n && in.fn < nfn && fn[in.fn].dxop && cint(iop(in, 0)) == op; }
    HD_FAST uint8_t cb_sreg(uint32_t off4) const {
        for (uint32_t g = 0; g < ncbg; ++g) if (off4 >= cbg[g].off && off4 < cbg[g].off + cbg[g].n) return uint8_t(cbg[g].sreg + (off4 - cbg[g].off));
        return 0;
    }
    // Constant offset (in dwords) of an extractvalue of a hoistable CBV0 load, or 0xFFFFFFFF
    HD_FAST uint32_t cb_ext_off(const Inst& in, uint32_t cb_max) const {
        if (in.kind != I_EXTVAL) return 0xFFFFFFFFu;
        uint32_t a = iop(in, 0), c = iop(in, 1);
        if (c >= 4u || a >= nval || val[a].kind != V_INST || !is_hoistable_cb(inst[val[a].lo], cb_max)) return 0xFFFFFFFFu;
        return cint(iop(inst[val[a].lo], 2)) * 4u + c;
    }

    // Re-linearise the CFG so that loops are contiguous and single-successor chains fall through.
    // Keeps the DFS order if the graph is irreducible.
    HD_STAGE void order_blocks() {
        if (rpo_n < 3u) return;
        uint16_t ps[MAX_BBS], np[MAX_BBS], lh[MAX_BBS], ord[MAX_BBS], left[MAX_BBS]; uint64_t body[4];
        for (uint32_t i = 0; i < nbb; ++i) ps[i] = lh[i] = 0xFFFFu, np[i] = left[i] = 0;
        for (uint32_t i = 0; i < rpo_n; ++i) ps[rpo[i]] = uint16_t(i);
        // lh[b]: innermost loop header of b (headers visited outermost first, so inner loops overwrite); left[h]: blocks of h's loop not placed yet
        for (uint32_t i = 0; i < rpo_n; ++i) {
            uint32_t h = rpo[i]; bool any = false; for (uint32_t w = 0; w < 4; ++w) body[w] = 0;
            for (uint32_t j = i; j < rpo_n; ++j) if (bs_get(succ[rpo[j]], h)) { bs_set(body, rpo[j]); any = true; }
            if (!any) continue;
            bs_set(body, h);
            for (bool ch = true; ch;) {
                ch = false;
                for (uint32_t j = rpo_n; j-- > 0;) {
                    uint32_t b = rpo[j]; if (bs_get(body, b)) continue;
                    for (uint32_t w = 0; w < 4; ++w) {
                        uint64_t x = succ[b][w] & body[w]; if (w == (h >> 6)) x &= ~(1ull << (h & 63u));
                        if (x) { if (j < i) return; bs_set(body, b); ch = true; break; }
                    }
                }
            }
            for (uint32_t j = i; j < rpo_n; ++j) if (bs_get(body, rpo[j])) lh[rpo[j]] = uint16_t(h);
            np[h] = 1; // temporarily: is a header
        }
        uint16_t par[MAX_BBS]; // enclosing loop of each header
        for (uint32_t i = 0; i < nbb; ++i) { par[i] = 0xFFFFu; }
        for (uint32_t i = 0; i < rpo_n; ++i) {
            uint32_t h = rpo[i]; if (!np[h]) continue;
            // the enclosing loop is the innermost earlier header whose loop contains h
            for (uint32_t j = i; j-- > 0;) {
                uint32_t g = rpo[j]; if (!np[g]) continue;
                bool in_g = false; // h in loop(g) iff some block reachable... use lh chain of h's forward predecessors
                for (uint32_t k = 0; k < i && !in_g; ++k) if (bs_get(succ[rpo[k]], h)) { uint32_t q = lh[rpo[k]]; while (q != 0xFFFFu && q != g) q = par[q]; in_g = q == g; }
                if (in_g && !loop_has(g, h, ps)) in_g = false;
                if (in_g) { par[h] = uint16_t(g); break; }
            }
        }
        for (uint32_t i = 0; i < nbb; ++i) np[i] = 0;
        for (uint32_t i = 0; i < rpo_n; ++i) {
            for (uint32_t q = lh[rpo[i]]; q != 0xFFFFu; q = par[q]) left[q]++;
            uint64_t sm[4]; for (uint32_t w = 0; w < 4; ++w) sm[w] = succ[rpo[i]][w];
            for (uint32_t b = bs_pop_first(sm); b != 0xFFFFFFFFu; b = bs_pop_first(sm)) if (ps[b] > i) np[b]++;
        }
        uint16_t fp[MAX_BBS]; for (uint32_t i = 0; i < nbb; ++i) fp[i] = np[i];
        uint64_t ready[4] = {}; uint32_t cur = 0xFFFFu, last = 0xFFFFu;
        for (uint32_t i = 0; i < rpo_n; ++i) if (!np[rpo[i]]) bs_set(ready, rpo[i]); // every forward predecessor is placed
        for (uint32_t n = 0; n < rpo_n; ++n) {
            uint32_t best = 0xFFFFu, bs_ = 0;
            while (cur != 0xFFFFu && !left[cur]) cur = par[cur];
            uint64_t sm[4]; for (uint32_t w = 0; w < 4; ++w) sm[w] = ready[w];
            for (uint32_t b = bs_pop_first(sm); b != 0xFFFFFFFFu; b = bs_pop_first(sm)) {
                bool in_l = cur == 0xFFFFu; for (uint32_t q = lh[b]; q != 0xFFFFu && !in_l; q = par[q]) in_l = q == cur;
                uint32_t sc = 1u + (in_l ? 8u : 0u) + ((last != 0xFFFFu && bs_get(succ[last], b)) ? (fp[b] == 1u ? 3u : 2u) : 0u);
                if (sc > bs_) { bs_ = sc; best = b; }
            }
            if (best == 0xFFFFu || (!n && best != rpo[0])) return;
            ready[best >> 6] &= ~(1ull << (best & 63u)); ord[n] = uint16_t(best); last = best; if (lh[best] != 0xFFFFu) cur = lh[best];
            for (uint32_t q = lh[best]; q != 0xFFFFu; q = par[q]) left[q]--;
            for (uint32_t w = 0; w < 4; ++w) sm[w] = succ[best][w];
            for (uint32_t j = bs_pop_first(sm); j != 0xFFFFFFFFu; j = bs_pop_first(sm)) if (ps[j] > ps[best] && !--np[j]) bs_set(ready, j);
        }
        for (uint32_t i = 0; i < rpo_n; ++i) rpo[i] = ord[i];
    }
    // Is block b inside the natural loop headed by g? (b reaches a latch of g without leaving through g)
    HD_STAGE bool loop_has(uint32_t g, uint32_t b, const uint16_t ps[MAX_BBS]) const {
        uint64_t seen[4] = {}, work[4] = {}; bs_set(work, b); bs_set(seen, b);
        for (uint32_t x = bs_pop_first(work); x != 0xFFFFFFFFu; x = bs_pop_first(work)) {
            if (bs_get(succ[x], g) && ps[x] >= ps[g]) return true;
            for (uint32_t w = 0; w < 4; ++w) { uint64_t nx = succ[x][w] & ~seen[w]; if (w == (g >> 6)) nx &= ~(1ull << (g & 63u)); seen[w] |= nx; work[w] |= nx; }
        }
        return false;
    }

    // Detect simple natural loop with strict preheader/latch/merge dominance
    // Pack every statically addressed CBV0 scalar into SGPRs using as few s_load_b{32..512} as possible
    HD_STAGE void assign_cb_sgprs(const RaCfg& cfg, uint32_t nseq) {
        uint32_t off[96], n = 0;
        for (uint32_t p = 0; p < nseq; ++p) {
            uint32_t o = cb_ext_off(inst[tmp.ra.order[p]], cfg.cb_max); if (o == 0xFFFFFFFFu) continue;
            uint32_t i = 0; while (i < n && off[i] < o) ++i;
            if (i < n && off[i] == o) continue;
            if (n == 96u) break;
            for (uint32_t j = n++; j > i; --j) off[j] = off[j - 1u];
            off[i] = o;
        }
        uint32_t s = cfg.sg_lo;
        for (uint32_t i = 0; i < n && ncbg < 32u;) {
            uint32_t sz = 16u, c = 0, base = s;
            for (; sz; sz >>= 1) {
                c = 0; while (i + c < n && off[i + c] < off[i] + sz) ++c;
                uint32_t al = sz > 4u ? 4u : sz; base = (s + al - 1u) & ~(al - 1u);
                if (base + sz <= cfg.sg_hi && off[i] + sz - 1u <= off[n - 1u] && c * 2u > sz) break;
            }
            if (!sz) break;
            cbg[ncbg++] = {off[i], uint8_t(base), uint8_t(sz)}; s = base + sz; i += c;
        }
        sg_end = s;
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[tmp.ra.order[p]]; uint32_t o = cb_ext_off(in, cfg.cb_max);
            if (o != 0xFFFFFFFFu && in.vid < nval) val[in.vid].sreg = cb_sreg(o);
        }
    }

    // Keep block-local i1 values as lane masks / predicates instead of materialising 0/1 integers
    HD_STAGE void assign_masks(const RaCfg& cfg, uint32_t nseq) {
        auto& order = tmp.ra.order; auto& ok = tmp.ra.sgrp; uint16_t mfree[16];
        for (uint32_t i = 0; i < 16u; ++i) mfree[i] = 0;
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            if (in.vid < nval && !is_skipped(order[p]) && (in.kind == I_CMP || (in.kind == I_BINOP && is_b(in.ty) && in.op >= 10 && in.op <= 12))) ok[in.vid] = 1;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            auto good = [&](uint32_t k) { return in.kind == I_BRC || (in.kind == I_SEL && k == 0u) || (in.kind == I_BINOP && is_b(in.ty) && in.op >= 10 && in.op <= 12) ||
                                                 (in.kind == I_CAST && !is_64(in.ty) && (in.op == 1 || in.op == 2 || in.op == 5)); };
            uint32_t k = 0;
            for_each_op(in, [&](uint32_t v) { if (v < nval && ok[v] && (val[v].kind != V_INST || inst[val[v].lo].bb != in.bb || !good(k))) ok[v] = 0; ++k; });
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            if (in.vid >= nval || !ok[in.vid] || !use_cnt[in.vid]) continue;
            uint32_t lu = tmp.ra.last_use[in.vid];
            if (lu == p + 1u && use_cnt[in.vid] == 1u) { const Inst& nx = inst[order[lu]]; if (nx.kind == I_BRC || (nx.kind == I_SEL && iop(nx, 0) == in.vid)) { val[in.vid].sreg = cfg.mask_fuse; continue; } }
            for (uint32_t m = 0; m < cfg.mask_n && m < 16u; ++m) if (mfree[m] <= p) { mfree[m] = uint16_t(lu + 1u); val[in.vid].sreg = uint16_t(cfg.mask_lo + m); break; }
        }
        for (uint32_t i = 0; i < nval; ++i) ok[i] = 0;
    }

    // Find buffer stores whose components can be computed straight into consecutive registers.
    // While allocation runs, a grouped store carries its group id in `fmf` and its width in the top bits of `bb`.
    HD_STAGE uint32_t form_store_groups(const RaCfg& cfg, uint32_t nseq) {
        uint32_t ng = 0;
        for (uint32_t p = 0; p < nseq; ++p) {
            Inst& in = inst[tmp.ra.order[p]];
            if (!is_dxop(in, dxil::OP_BUF_STORE) && !is_dxop(in, dxil::OP_RAW_STORE)) continue;
            in.fmf = 0; if (in.n < 9 || ng >= MAX_SGRP) continue;
            uint32_t m = cint(iop(in, 8)), n = m == 3u ? 2u : (m == 7u ? 3u : (m == 15u ? 4u : 0u)), nv = 0; bool good = n != 0u;
            uint32_t place = 0;
            for (uint32_t k = 0; k < n && good; ++k) {
                uint32_t v = iop(in, 4 + k); if (v >= nval || is_64(val[v].ty)) { good = false; break; }
                if (is_const(v)) continue;
                bool ok = val[v].kind == V_INST && !val[v].sreg && !tmp.ra.sgrp[v];
                if (ok) { const Inst& d = inst[val[v].lo]; ok = d.bb == in.bb && is_pure_alu(d) && !is_skipped(val[v].lo); }
                for (uint32_t j = 0; j < k; ++j) if (iop(in, 4 + j) == v) ok = false;
                if (ok) { place |= 1u << k; nv++; }
            }
            if (!good || (!cfg.amd && nv < 1u)) continue;
            if (!nv) { // plain copy: nothing to do if a load already produced the operands side by side
                uint32_t v0 = iop(in, 4); bool agg_src = !is_const(v0) && val[v0].kind == V_INST && inst[val[v0].lo].kind == I_EXTVAL;
                for (uint32_t k = 0; k < n && agg_src; ++k) {
                    uint32_t v = iop(in, 4 + k); if (is_const(v) || val[v].sreg || val[v].kind != V_INST) { agg_src = false; break; }
                    const Inst& d = inst[val[v].lo]; agg_src = d.kind == I_EXTVAL && iop(d, 0) == iop(inst[val[v0].lo], 0) && iop(d, 1) == iop(inst[val[v0].lo], 1) + k;
                }
                if (agg_src) continue;
            }
            for (uint32_t k = 0; k < n; ++k) if (place & (1u << k)) tmp.ra.sgrp[iop(in, 4 + k)] = uint8_t(1u + ng * 4u + k);
            in.fmf = uint8_t(++ng); in.bb = uint16_t(in.bb | (n << 12));
        }
        return ng;
    }

    HD_STAGE bool alloc_regs(const RaCfg& cfg) {
        pair_divrem();
        const uint32_t first_r = cfg.first_r, lim_r = cfg.lim_r, max_tot = cfg.max_tot, cb_max = cfg.cb_max;
        auto& order = tmp.ra.order; auto& last_use = tmp.ra.last_use; auto& dpos = tmp.ra.dpos;
        auto& bs = tmp.ra.bs; auto& be = tmp.ra.be; auto& rp = tmp.ra.rp;
        uint16_t rfree[256]; uint32_t nseq = 0, max_phi = 0;
        for (uint32_t i = 0; i < nval; ++i) { last_use[i] = dpos[i] = 0; use_cnt[i] = val[i].reg = val[i].reg_hi = 0; val[i].sreg = 0; tmp.ra.sgrp[i] = tmp.ra.hint[i] = 0; tmp.ra.phi_of[i] = 0xFFFFu; }
        for (uint32_t i = 0; i < ((ninst + 15u) >> 4); ++i) fma_skip[i] = 0;
        for (uint32_t i = 0; i < nbb; ++i) rp[i] = 0xFFFFu;
        for (uint32_t c = 0; c < nctr; ++c) {
            val[ctr[c].phi].sreg = val[ctr[c].inc].sreg = ctr[c].sreg;
            mark_skip(val[ctr[c].inc].lo); mark_skip(val[ctr[c].cmp].lo);
        }
        if (cfg.amd) for (uint32_t i = 0; i < ninst; ++i) if (inst[i].vid < nval) {
            uint32_t c = inst[i].n >= 2 ? cint(iop(inst[i], 1)) : 0u;
            if (is_dxop(inst[i], dxil::OP_GID) || (is_dxop(inst[i], dxil::OP_TID) && c && c < 3u && nt[c] == 1u)) val[inst[i].vid].sreg = uint16_t(13u + (c < 3u ? c : 0u));
        }

        // Build RPO order[] with local 2-way ILP interleaving inside pure-ALU BB segments
        auto& upd = tmp.ra.phi_of;
        for (uint32_t i = 0; i < ninst && has_backedge; ++i) if (inst[i].kind == I_PHI) for (uint32_t k = 0; k < inst[i].n; ++k) { uint32_t v = phi_v(inst[i], k); if (v < nval && val[v].kind == V_INST && val[v].lo > i) upd[v] = inst[i].vid; }
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri], s = bb[b].first, e = s + bb[b].n, np = 0;
            rp[b] = uint16_t(ri); bs[ri] = uint16_t(nseq);
            for (uint32_t q = s; q < e; ++q) { // dpos (scratch here): uses within the block, top bit = feeds a fusable add
                const Inst& qi = inst[q]; if (qi.kind < I_BINOP || qi.kind > I_CALL) continue;
                bool add = qi.kind == I_BINOP && qi.op < 2u && is_f(qi.ty) && (qi.fmf & 1u);
                for (uint32_t m = 0; m < qi.n; ++m) { uint32_t v = iop(qi, m); if (v < nval && (dpos[v] & 0x7FFFu) < 0x7FFFu) dpos[v] = uint16_t((dpos[v] + 1u) | (add ? 0x8000u : 0u)); }
            }
            uint32_t i = s;
            while (i < e) {
                if (inst[i].kind == I_PHI) np += is_64(inst[i].ty) ? 2u : 1u;
                // Keep final CMP+BRC/SEL pair intact; only schedule pure-ALU runs of length 3..32
                uint32_t seg_end = i;
                while (seg_end < e && seg_end - i < tn.window && is_pure_alu(inst[seg_end])) seg_end++;
                // Don't detach a trailing CMP from its following BRC/SEL
                if (!tn.free_cmp && seg_end > i && seg_end < e && inst[seg_end - 1u].kind == I_CMP &&
                    (inst[seg_end].kind == I_BRC || inst[seg_end].kind == I_SEL)) seg_end--;
                uint32_t sn = seg_end - i;
                if (sn >= 3u && sn <= 32u) {
                    // Per-instruction masks over the segment: operands defined in it, multiplies that will fuse into their only user
                    uint32_t dep[32], rdm[32], fus = 0, phi_u = 0, done_m = 0, now = 0; int pri[32]; uint8_t rdy[32], ht[32];
                    for (uint32_t c = 0; c < sn; ++c) {
                        const Inst& ci = inst[i + c];
                        if (ci.kind == I_BINOP && ci.op == 2 && is_f(ci.ty) && (ci.fmf & 1u) && ci.vid < nval && dpos[ci.vid] == 0x8001u) fus |= 1u << c;
                    }
                    auto is_phi_v = [&](uint32_t v) -> bool { return v < nval && val[v].kind == V_INST && inst[val[v].lo].kind == I_PHI; };
                    for (uint32_t c = 0; c < sn; ++c) {
                        const Inst& ci = inst[i + c]; dep[c] = 0;
                        for (uint32_t a = 0; a < ci.n; ++a) {
                            uint32_t ov = iop(ci, a); if (ov >= nval || val[ov].kind != V_INST) continue;
                            uint32_t oii = val[ov].lo; if (inst[oii].kind == I_PHI) phi_u |= 1u << c;
                            if (oii < i || oii >= seg_end) continue;
                            dep[c] |= 1u << (oii - i);
                            if ((fus >> (oii - i) & 1u) && (is_phi_v(iop(inst[oii], 0)) || is_phi_v(iop(inst[oii], 1)))) phi_u |= 1u << c;
                        }
                    }
                    auto readers = [&](uint32_t x) -> uint32_t { // instructions reading x, directly or through a fused multiply
                        uint32_t dir = 0, r = 0;
                        for (uint32_t d = 0; d < sn; ++d) for (uint32_t a = 0; a < inst[i + d].n; ++a) if (iop(inst[i + d], a) == x) dir |= 1u << d;
                        for (uint32_t d = 0; d < sn; ++d) if (dep[d] & fus & dir) r |= 1u << d;
                        return r | dir;
                    };
                    uint32_t up_m = 0, up_r[4], nup = 0;
                    for (uint32_t c = 0; c < sn && has_backedge; ++c) if (inst[i + c].vid < nval && upd[inst[i + c].vid] != 0xFFFFu) { if (nup < 4u) up_r[nup] = readers(upd[inst[i + c].vid]); ++nup; up_m |= 1u << c; }
                    for (uint32_t c = 0; c < sn; ++c) { rdm[c] = 0; rdy[c] = ht[c] = 0; }
                    for (uint32_t c = sn; c-- > 0;) {
                        if (!(fus >> c & 1u)) ht[c]++;
                        for (uint32_t m = dep[c]; m; m &= m - 1u) { uint32_t d = ctz64(m); rdm[d] |= 1u << c; if (ht[c] > ht[d]) ht[d] = ht[c]; }
                        uint32_t h = (tn.seed * 0x9E3779B9u) ^ ((i + c) * 0x85EBCA6Bu); h = (h ^ (h >> 15)) * 0x2C1B3C6Du; h ^= h >> 16;
                        pri[c] = int(ht[c]) * tn.w_height + ((phi_u >> c & 1u) ? tn.w_phi : 0) - ((fus >> c & 1u) ? tn.w_fuse : 0) + int(h % (tn.w_noise + 1u));
                    }
                    for (uint32_t k = 0; k < sn; ++k) {
                        uint32_t best = 0xFFFFFFFFu; int best_sc = -0x7FFFFFFF;
                        for (uint32_t c = 0, u = 0; c < sn; ++c) {
                            uint32_t bit = 1u << c, ui = u; if (up_m & bit) ++u;
                            if ((done_m & bit) || (dep[c] & ~done_m)) continue;
                            int sc = pri[c] - (rdy[c] > now ? int(rdy[c] - now) * tn.w_lat : 0);
                            if (tn.w_kill) for (uint32_t m = dep[c]; m; m &= m - 1u) if (!(rdm[ctz64(m)] & ~done_m & ~bit)) sc += tn.w_kill;
                            // Overwrite a loop variable only after the remaining reads of its old value
                            if ((up_m & bit) && ((ui < 4u ? up_r[ui] : readers(upd[inst[i + c].vid])) & ~done_m & ~bit)) sc -= tn.w_upd;
                            if (sc > best_sc) { best_sc = sc; best = c; }
                        }
                        if (best == 0xFFFFFFFFu) { best = 0; while (done_m >> best & 1u) ++best; }
                        done_m |= 1u << best;
                        order[nseq++] = uint16_t(i + best);
                        if (!(fus >> best & 1u)) { now++; for (uint32_t m = rdm[best]; m; m &= m - 1u) rdy[ctz64(m)] = uint8_t(now + tn.lat); }
                    }
                    i = seg_end;
                } else {
                    order[nseq++] = uint16_t(i++);
                }
            }
            for (uint32_t q = s; q < e; ++q) if (inst[q].kind >= I_BINOP && inst[q].kind <= I_CALL) for (uint32_t m = 0; m < inst[q].n; ++m) { uint32_t v = iop(inst[q], m); if (v < nval) dpos[v] = 0; }
            be[ri] = uint16_t(nseq - 1); if (np > max_phi) max_phi = np;
        }
        for (uint32_t i = 0; i < nval && has_backedge; ++i) upd[i] = 0xFFFFu;
        // Track dynamic resource index vid per handle so its liveness extends to every consuming op
        uint32_t hdl_v[MAX_HDL], hdl_iv[MAX_HDL], nh_tr = 0;
        auto find_hdl_iv = [&](uint32_t hv) -> uint32_t {
            for (uint32_t j = 0; j < nh_tr; ++j) if (hdl_v[j] == hv) return hdl_iv[j];
            return 0xFFFFu;
        };
        auto note_use = [&](uint32_t v, uint32_t p) {
            if (v < nval) { if (p > last_use[v]) last_use[v] = uint16_t(p); if (use_cnt[v] < 255) use_cnt[v]++; }
        };
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            if (in.kind == I_PHI) {
                for (uint32_t k = 0; k < in.n; ++k) {
                    uint32_t v = phi_v(in, k); uint16_t pr = rp[phi_bb(in, k)];
                    if (pr == 0xFFFFu) { note_use(v, 0); continue; }
                    if (v < nval && val[v].kind == V_INST && !is_64(in.ty)) tmp.ra.phi_of[v] = in.vid;
                    note_use(v, be[pr]); // copied at the end of the predecessor
                    if (be[pr] > last_use[v]) last_use[v] = be[pr];
                    if (in.vid < nval && be[pr] > last_use[in.vid]) last_use[in.vid] = be[pr];
                }
            } else {
                for_each_op(in, [&](uint32_t v) { note_use(v, p); });
            }
            if (in.kind == I_CALL && in.n >= 2 && in.fn < nfn && fn[in.fn].dxop) {
                uint32_t cop = cint(iop(in, 0));
                if (cop == dxil::OP_CREATE_HANDLE && in.n >= 4 && nh_tr < MAX_HDL) { hdl_v[nh_tr] = in.vid; hdl_iv[nh_tr++] = iop(in, 3); }
                else if (cop == dxil::OP_CREATE_HDL_BIND && in.n >= 3 && nh_tr < MAX_HDL) { hdl_v[nh_tr] = in.vid; hdl_iv[nh_tr++] = iop(in, 2); }
                else if (cop == dxil::OP_ANNOTATE_HDL && in.n >= 2 && nh_tr < MAX_HDL) { hdl_v[nh_tr] = in.vid; hdl_iv[nh_tr++] = find_hdl_iv(iop(in, 1)); }
                else { uint32_t iv = find_hdl_iv(iop(in, 1)); if (iv != 0xFFFFu) note_use(iv, p); }
            }
            if (in.vid < nval) dpos[in.vid] = is_hoistable_cb(in, cb_max) ? 0 : uint16_t(p);
            if (in.kind == I_EXTVAL && in.vid < nval && iop(in, 0) < nval) {
                bool hcb = val[iop(in, 0)].kind == V_INST && is_hoistable_cb(inst[val[iop(in, 0)].lo], cb_max);
                dpos[in.vid] = hcb ? 0 : dpos[iop(in, 0)];
            }
        }
        // FMA fusion (must check within original BB, update last_use in scheduled order[])
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            if (cfg.amd && is_minmax(in) && !is_skipped(order[p])) {
                for (uint32_t side = 0; side < 2u; ++side) {
                    uint32_t mv = iop(in, 1u + side); if (mv >= nval || val[mv].kind != V_INST || use_cnt[mv] != 1u) continue;
                    const Inst& im = inst[val[mv].lo]; if (!is_minmax(im) || im.bb != in.bb || is_skipped(val[mv].lo) || !can_minmax3(in, im, side, cfg.maxmin)) continue;
                    bool nested = false; for (uint32_t k = 1; k < 3u; ++k) { uint32_t o = iop(im, k); if (o < nval && val[o].kind == V_INST && is_skipped(val[o].lo)) nested = true; }
                    if (nested) continue;
                    mark_skip(val[mv].lo); extend_fused(im, p); break;
                }
                continue;
            }
            if (cfg.amd && is_dxop(in, dxil::OP_SAT) && in.n >= 2u) { // the clamp output modifier on the operation producing the value
                uint32_t mv = iop(in, 1); if (mv >= nval || val[mv].kind != V_INST || use_cnt[mv] != 1u) continue;
                const Inst& im = inst[val[mv].lo];
                if (im.kind != I_BINOP || !is_f(im.ty) || !(im.fmf & 1u) || im.bb != in.bb || im.op > 3u || (im.op == 3u && is_const(iop(im, 0))) || is_skipped(val[mv].lo)) continue;
                mark_skip(val[mv].lo); extend_fused(im, p); continue;
            }
            if (!cfg.amd && in.kind == I_BINOP && is_b(in.ty) && in.op >= 10 && in.op <= 12) { // fold a comparison into the and/or/xor using it
                for (uint32_t side = 0; side < 2u; ++side) {
                    uint32_t mv = iop(in, side); if (mv >= nval || val[mv].kind != V_INST || use_cnt[mv] != 1u) continue;
                    const Inst& c = inst[val[mv].lo]; if (c.kind != I_CMP || c.bb != in.bb || is_64(val[iop(c, 0)].ty)) continue;
                    mark_skip(val[mv].lo);
                    for (uint32_t k = 0; k < 2u; ++k) if (iop(c, k) < nval && p > last_use[iop(c, k)]) last_use[iop(c, k)] = uint16_t(p);
                    break;
                }
                continue;
            }
            if (in.kind == I_BINOP && (cfg.amd ? fuse_op(in.op, 0xFFu) != 0u : (in.op < 2u || (in.op >= 10 && in.op <= 12))) && !is_f(in.ty) && !is_b(in.ty) && !is_64(in.ty) && !is_skipped(order[p])) {
                for (uint32_t side = 0; side < 2u; ++side) {
                    uint32_t mv = iop(in, side); if ((side && in.op == 7) || mv >= nval || val[mv].kind != V_INST || use_cnt[mv] != 1u) continue;
                    uint32_t mi = val[mv].lo; const Inst& fm = inst[mi];
                    if (fm.kind != I_BINOP || fm.bb != in.bb || is_skipped(mi) || !(cfg.amd ? fuse_op(in.op, fm.op) != 0u && !(fm.op == 2 && is_shift_add(fm)) : fuse_nv(in, fm, side))) continue;
                    bool nested = false;
                    for (int k = 0; k < 2; ++k) { uint32_t o = iop(fm, k); if (o < nval && val[o].kind == V_INST && is_skipped(val[o].lo)) nested = true; }
                    if (nested) continue;
                    mark_skip(mi);
                    for (int k = 0; k < 2; ++k) if (iop(fm, k) < nval && p > last_use[iop(fm, k)]) last_use[iop(fm, k)] = uint16_t(p);
                    break;
                }
                continue;
            }
            if (in.kind != I_BINOP || !is_f(in.ty) || (in.op != 0 && in.op != 1) || !(in.fmf & 1u)) continue;
            for (int side = 0; side < 2; ++side) {
                uint32_t mv = iop(in, side);
                if (mv < nval && val[mv].kind == V_INST && use_cnt[mv] == 1u) {
                    uint32_t mi = val[mv].lo; const Inst& fm = inst[mi];
                    if (fm.kind == I_BINOP && fm.op == 2 && is_f(fm.ty) && (fm.fmf & 0x81u) == 1u && fm.fn == in.fn && fm.bb == in.bb && !is_skipped(mi)) {
                        mark_skip(mi);
                        for (int k = 0; k < 2; ++k) if (iop(fm, k) < nval && p > last_use[iop(fm, k)]) last_use[iop(fm, k)] = uint16_t(p);
                        break;
                    }
                }
            }
        }
        for (uint32_t q = 0; q < nseq; ++q) { // |x| as an operand modifier, if all its uses are f32 additions, subtractions and multiplies
            const Inst& f = inst[order[q]]; if (!is_dxop(f, dxil::OP_FABS) || f.vid >= nval) continue;
            uint32_t x = iop(f, 1), n = 0, lp = 0; if (is_const(x) || (val[x].kind == V_INST && is_skipped(val[x].lo))) continue;
            for (uint32_t p = q + 1u; p < nseq && n < use_cnt[f.vid] && inst[order[p]].bb == f.bb; ++p) {
                const Inst& in = inst[order[p]]; if (in.kind != I_BINOP || is_skipped(order[p]) || !is_f(in.ty) || in.op > 2u) continue;
                if (!cfg.amd) { bool fma = false; for (uint32_t k = 0; k < 2u; ++k) { uint32_t v = iop(in, k); if (v < nval && val[v].kind == V_INST && is_skipped(val[v].lo) && inst[val[v].lo].kind == I_BINOP) fma = true; } if (fma) continue; }
                for (uint32_t k = 0; k < 2u; ++k) {
                    uint32_t v = iop(in, k); if (v == f.vid) { ++n; lp = p; }
                    if (v < nval && val[v].kind == V_INST && is_skipped(val[v].lo) && inst[val[v].lo].kind == I_BINOP) for (uint32_t j = 0; j < 2u; ++j) if (iop(inst[val[v].lo], j) == f.vid) { ++n; lp = p; }
                }
            }
            if (n && n == use_cnt[f.vid] && (n == 1u || !cfg.maxmin)) { mark_skip(order[q]); if (lp > last_use[x]) last_use[x] = uint16_t(lp); }
        }
        // Sound loop-backedge PHI coalescing: check ALL instructions, other header PHIs, nested loops, and multi-inst ops
        uint16_t coal_to[MAX_PHI]; uint32_t coal_src[MAX_PHI], ncoal = 0;
        if (has_backedge) {
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint32_t b = rpo[ri];
                for (uint32_t i = bb[b].first, e = i + bb[b].n; i < e && inst[i].kind == I_PHI; ++i) {
                    const Inst& phi = inst[i];
                    if (phi.vid >= nval || is_64(phi.ty) || ncoal >= MAX_PHI) continue;
                    // Count backedges targeting this header
                    uint32_t nbe = 0, bk = 0;
                    for (uint32_t k = 0; k < phi.n; ++k) { uint16_t pr = rp[phi_bb(phi, k)]; if (pr != 0xFFFFu && pr >= ri) { nbe++; bk = k; } }
                    if (nbe != 1u) continue;
                    uint16_t pr = rp[phi_bb(phi, bk)];
                    uint32_t sv = phi_v(phi, bk);
                    if (sv >= nval || val[sv].kind != V_INST || is_skipped(val[sv].lo)) continue;
                    const Inst& svi = inst[val[sv].lo];
                    uint32_t sv_def = dpos[sv];
                    if (sv_def < bs[ri] || sv_def > be[pr]) continue;
                    // Forbid coalescing if sv is a multi-inst op (I_CALL or div/rem) that reads phi.vid, or if inner backedge crosses sv_def
                    bool conflict = false;
                    if (svi.kind == I_CALL || (svi.kind == I_BINOP && ((svi.op >= 3 && svi.op <= 6) || svi.op == 13 || (cfg.amd && is_mad64(svi)))))
                        if (reads_fused(svi, phi.vid)) conflict = true;
                    for (uint32_t bi = ri; bi <= pr && !conflict; ++bi) {
                        uint64_t sm[4] = {succ[rpo[bi]][0], succ[rpo[bi]][1], succ[rpo[bi]][2], succ[rpo[bi]][3]};
                        for (uint32_t nx = bs_pop_first(sm); nx != 0xFFFFFFFFu; nx = bs_pop_first(sm))
                            if (rp[nx] <= bi && !(bi == pr && nx == b)) conflict = true; // nested loop inside [ri..pr]
                    }
                    // Conflicting uses of phi.vid: every PHI, and the instructions from sv_def to its last use
                    for (uint32_t r2 = 0; r2 < rpo_n && !conflict; ++r2)
                        for (uint32_t q = bb[rpo[r2]].first, qe = q + bb[rpo[r2]].n; q < qe && inst[q].kind == I_PHI; ++q) {
                            if (q == i || is_skipped(q)) continue;
                            for (uint32_t m = 0; m < inst[q].n; ++m)
                                if (phi_v(inst[q], m) == phi.vid) {
                                    uint16_t mpr = rp[phi_bb(inst[q], m)];
                                    if (mpr != 0xFFFFu && mpr >= rp[svi.bb]) conflict = true;
                                }
                        }
                    for (uint32_t q = sv_def + 1u; q < nseq && q <= last_use[phi.vid] && !conflict; ++q)
                        if (inst[order[q]].kind != I_PHI && !is_skipped(order[q]) && reads_fused(inst[order[q]], phi.vid)) conflict = true;
                    for (uint32_t c = 0; c < ncoal; ++c) if (coal_to[c] == phi.vid || coal_src[c] == sv) conflict = true;
                    if (!conflict) { coal_src[ncoal] = sv; coal_to[ncoal] = phi.vid; ncoal++; }
                }
            }
        }
        // Values live into a loop stay live to its end. One pass over the values per batch of back edges: each value is loaded once
        for (bool ch = has_backedge; ch;) {
            uint16_t eh[64], et[64]; uint32_t ne = 0, hi = 0; bool split = false; ch = false;
            auto extend = [&]() {
                for (uint32_t v = 0; v < nval; ++v) {
                    uint32_t dp = dpos[v], lu = last_use[v], l0 = lu; if (dp >= hi || lu <= dp) continue;
                    for (bool more = true; more;) { more = false; for (uint32_t k = 0; k < ne; ++k) if (dp < eh[k] && lu >= eh[k] && lu < et[k]) { lu = et[k]; more = true; } }
                    if (lu != l0) { last_use[v] = uint16_t(lu); ch = true; }
                }
                ne = hi = 0;
            };
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint64_t sm[4] = {succ[rpo[ri]][0], succ[rpo[ri]][1], succ[rpo[ri]][2], succ[rpo[ri]][3]};
                for (uint32_t nx = bs_pop_first(sm); nx != 0xFFFFFFFFu; nx = bs_pop_first(sm)) {
                    uint32_t h = rp[nx]; if (h > ri) continue;
                    if (ne == 64u) { extend(); split = true; } // the batches may affect each other: go round again
                    eh[ne] = bs[h]; et[ne++] = be[ri]; if (bs[h] > hi) hi = bs[h];
                }
            }
            extend(); ch = ch && split;
        }

        for (uint32_t ri = 0; ri < rpo_n; ++ri) ldep[ri] = 0;
        for (uint32_t h = 0; h < rpo_n && has_backedge; ++h) {
            uint32_t l = 0xFFFFFFFFu; for (uint32_t ri = h; ri < rpo_n; ++ri) if (bs_get(succ[rpo[ri]], rpo[h])) l = ri;
            for (uint32_t ri = h; l != 0xFFFFFFFFu && ri <= l; ++ri) if (ldep[ri] < 4u) ldep[ri]++;
        }
        nagg = ncb = ncbg = 0; sg_end = cfg.sg_lo; for (uint32_t r = 0; r < lim_r; ++r) rfree[r] = 0;
        if (cfg.sg_hi > cfg.sg_lo) assign_cb_sgprs(cfg, nseq);
        if (cfg.mask_n) assign_masks(cfg, nseq);
        uint32_t nsg = form_store_groups(cfg, nseq);
        uint8_t sg_base[MAX_SGRP]; uint16_t sg_end_p[MAX_SGRP];
        for (uint32_t g = 0; g < nsg; ++g) sg_base[g] = 0;
        for (uint32_t p = 0; p < nseq && nsg; ++p) if ((is_dxop(inst[order[p]], dxil::OP_BUF_STORE) || is_dxop(inst[order[p]], dxil::OP_RAW_STORE)) && inst[order[p]].fmf) sg_end_p[inst[order[p]].fmf - 1u] = uint16_t(p);
        // Values read by one instruction (fused parts included), innermost loops first
        bool banks = !cfg.amd && (tn.nv & 1u); uint32_t want = 2u;
        if (banks) {
            for (uint32_t i = 0; i < nval; ++i) tmp.ra.mate[i][0] = tmp.ra.mate[i][1] = 0xFFFFu;
            for (uint32_t d = 5; d-- > 0;) for (uint32_t ri = 0; ri < rpo_n; ++ri) if (ldep[ri] == d) for (uint32_t p = bs[ri]; p <= be[ri]; ++p) {
                const Inst& in = inst[order[p]]; if (is_skipped(order[p]) || in.kind < I_BINOP || (!is_pure_alu(in) && in.kind != I_BINOP)) continue;
                uint32_t o[4], n = 0;
                auto put = [&](uint32_t v) { if (v >= nval || is_const(v) || n >= 4u) return; for (uint32_t k = 0; k < n; ++k) if (o[k] == v) return; o[n++] = v; };
                for_each_op(in, [&](uint32_t v) { if (v < nval && val[v].kind == V_INST && is_skipped(val[v].lo)) for_each_op(inst[val[v].lo], put); else put(v); });
                for (uint32_t a = 0; a < n; ++a) for (uint32_t b = 0; b < n; ++b) if (a != b) { uint16_t* m = tmp.ra.mate[o[a]]; if (m[0] == o[b] || m[1] == o[b]) continue; if (m[0] == 0xFFFFu) m[0] = uint16_t(o[b]); else if (m[1] == 0xFFFFu) m[1] = uint16_t(o[b]); }
            }
        }
        // Register parity that avoids the partners already placed; 2 = no preference
        auto parity = [&](uint32_t v) -> uint32_t {
            for (uint32_t k = 0; k < 2u && banks; ++k) { uint32_t m = tmp.ra.mate[v][k]; if (m < nval && val[m].reg) return (val[m].reg & 1u) ^ 1u; }
            return 2u;
        };
        uint32_t hi = first_r, last_par = 1u, rot = first_r;
        auto grab = [&](uint32_t cur, uint32_t end_u) -> uint8_t {
            if (end_u < cur) end_u = cur;
            // Alternate even/odd destinations so neighbouring instructions can dual-issue (VOPD)
            if (want < 2u) for (uint32_t r = first_r + ((first_r ^ want) & 1u); r < lim_r && r <= hi + 1u; r += 2u)
                if (rfree[r] <= cur) { rfree[r] = uint16_t(end_u + 1u); if (r + 1u > hi) hi = r + 1u; return uint8_t(r); }
            if (tn.ra == 2u) for (uint32_t k = 0, r = rot; k < hi - first_r; ++k) {
                if (++r >= hi) r = first_r;
                if (rfree[r] <= cur) { rfree[r] = uint16_t(end_u + 1u); rot = r; return uint8_t(r); }
            }
            if (cfg.amd && !tn.ra) for (uint32_t r = first_r; r < lim_r && r <= hi; ++r)
                if ((r & 1u) != last_par && rfree[r] <= cur) { rfree[r] = uint16_t(end_u + 1u); if (r + 1u > hi) hi = r + 1u; last_par = r & 1u; return uint8_t(r); }
            for (uint32_t r = first_r; r < lim_r; ++r)
                if (rfree[r] <= cur) { rfree[r] = uint16_t(end_u + 1u); if (r + 1u > hi) hi = r + 1u; return uint8_t(r); }
            return 0;
        };
        auto grab2 = [&](uint32_t cur, uint32_t end_u) -> uint8_t {
            if (end_u < cur) end_u = cur;
            for (uint32_t r = (first_r + 1u) & ~1u; r + 1u < lim_r; r += 2u)
                if (rfree[r] <= cur && rfree[r + 1u] <= cur) {
                    rfree[r] = rfree[r + 1u] = uint16_t(end_u + 1u); if (r + 2u > hi) hi = r + 2u; return uint8_t(r);
                }
            return 0;
        };
        // Lowest run of n registers free from `cur`
        auto find_run = [&](uint32_t cur, uint32_t n, uint32_t al) -> uint32_t {
            for (uint32_t r = (first_r + al - 1u) & ~(al - 1u); r + n <= lim_r; r += al) {
                uint32_t k = 0; while (k < n && rfree[r + k] <= cur) ++k;
                if (k == n) { if (r + n > hi) hi = r + n; return r; }
            }
            return 0;
        };
        auto alloc_agg = [&](uint32_t p, uint32_t vid, uint32_t cur_pos, bool hoist, uint32_t cb_base) -> bool {
            if (nagg >= MAX_AGG) return false;
            uint32_t ai = nagg++; mem_zero(&agg[ai], sizeof(Agg)); agg[ai].vid = vid;
            uint16_t ce[5] = {}; uint32_t fv[5] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
            bool c64[5] = {};
            for (uint32_t q = p + 1; q < nseq && q <= last_use[vid]; ++q) {
                const Inst& ej = inst[order[q]];
                if (ej.kind == I_EXTVAL && iop(ej, 0) == vid && iop(ej, 1) < 5u && ej.vid < nval && !val[ej.vid].sreg) {
                    uint32_t c = iop(ej, 1); if (fv[c] == 0xFFFFu) { fv[c] = ej.vid; c64[c] = is_64(ej.ty); }
                    uint16_t eu = last_use[ej.vid] > q ? last_use[ej.vid] : uint16_t(q);
                    if (eu > ce[c]) ce[c] = eu;
                }
            }
            if (cfg.amd && !hoist && !c64[0] && !c64[1] && !c64[2] && !c64[3]) {
                uint32_t lo = 4, top = 0;
                for (uint32_t c = 0; c < 4u; ++c) if (fv[c] != 0xFFFFu) { if (c < lo) lo = c; top = c; }
                uint32_t n = lo < 4u ? top - lo + 1u : 0u, r = n >= 2u ? find_run(cur_pos, n, 1u) : 0u;
                if (r) {
                    for (uint32_t c = lo; c <= top && c < 4u; ++c) {
                        uint32_t g = r + c - lo;
                        rfree[g] = uint16_t((ce[c] < cur_pos ? cur_pos : ce[c]) + 1u); agg[ai].c[c] = uint8_t(g);
                        if (fv[c] != 0xFFFFu) val[fv[c]].reg = uint8_t(g);
                    }
                    if (fv[4] != 0xFFFFu) { uint8_t r4 = grab(cur_pos, ce[4]); if (!r4) return false; agg[ai].c[4] = r4; val[fv[4]].reg = r4; }
                    return true;
                }
            }
            if (!cfg.amd && !hoist && !c64[0] && !c64[1] && !c64[2] && !c64[3] &&
                fv[0] != 0xFFFFu && fv[1] != 0xFFFFu && fv[2] != 0xFFFFu && fv[3] == 0xFFFFu) {
                if (uint32_t r = find_run(cur_pos, 3u, 4u)) {
                    for (uint32_t k = 0; k < 3u; ++k) { rfree[r + k] = uint16_t((ce[k] < cur_pos ? cur_pos : ce[k]) + 1u); agg[ai].c[k] = uint8_t(r + k); val[fv[k]].reg = uint8_t(r + k); }
                    if (fv[4] != 0xFFFFu) { uint8_t r4 = grab(cur_pos, ce[4]); if (!r4) return false; agg[ai].c[4] = r4; val[fv[4]].reg = r4; }
                    return true;
                }
            }
            if (!cfg.amd && !hoist && !c64[0] && !c64[1] && !c64[2] && !c64[3] &&
                fv[0] != 0xFFFFu && fv[1] != 0xFFFFu && fv[2] != 0xFFFFu && fv[3] != 0xFFFFu) {
                for (uint32_t r = (first_r + 3u) & ~3u; r + 3u < lim_r; r += 4u) {
                    if (rfree[r] <= cur_pos && rfree[r+1] <= cur_pos && rfree[r+2] <= cur_pos && rfree[r+3] <= cur_pos) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            rfree[r+k] = uint16_t((ce[k] < cur_pos ? cur_pos : ce[k]) + 1u);
                            agg[ai].c[k] = uint8_t(r + k); val[fv[k]].reg = uint8_t(r + k);
                        }
                        if (r + 4u > hi) hi = r + 4u;
                        if (fv[4] != 0xFFFFu) { uint8_t r4 = grab(cur_pos, ce[4]); if (!r4) return false; agg[ai].c[4] = r4; val[fv[4]].reg = r4; }
                        return true;
                    }
                }
            }
            if (!hoist && !c64[0] && !c64[1] && fv[0] != 0xFFFFu && fv[1] != 0xFFFFu && fv[2] == 0xFFFFu && fv[3] == 0xFFFFu) {
                uint8_t r = grab2(cur_pos, ce[0] > ce[1] ? ce[0] : ce[1]);
                if (r) {
                    agg[ai].c[0] = r; agg[ai].c[1] = uint8_t(r + 1u);
                    val[fv[0]].reg = r; val[fv[1]].reg = uint8_t(r + 1u);
                    if (fv[4] != 0xFFFFu) { uint8_t r4 = grab(cur_pos, ce[4]); if (!r4) return false; agg[ai].c[4] = r4; val[fv[4]].reg = r4; }
                    return true;
                }
            }
            for (uint32_t c = 0; c < 5u; ++c) {
                if (fv[c] == 0xFFFFu) continue;
                if (c < 4u && c64[c]) {
                    uint8_t r = grab2(cur_pos, ce[c]); if (!r) return false;
                    agg[ai].c[c] = r; agg[ai].ch[c] = uint8_t(r + 1u);
                    val[fv[c]].reg = r; val[fv[c]].reg_hi = uint8_t(r + 1u);
                    continue;
                }
                uint8_t r = 0;
                if (hoist && c < 4u) {
                    uint32_t off4 = cb_base + c;
                    for (uint32_t j = 0; j < ncb; ++j) if (cb_off[j] == off4) { r = cb_reg[j]; break; }
                    if (r) { if (ce[c] + 1u > rfree[r]) rfree[r] = uint16_t(ce[c] + 1u); }
                    else { r = grab(0, ce[c]); if (!r || ncb >= 128u) return false; cb_off[ncb] = off4; cb_reg[ncb++] = r; }
                } else { r = grab(cur_pos, ce[c]); if (!r) return false; }
                agg[ai].c[c] = r; val[fv[c]].reg = r;
            }
            return true;
        };

        if (!cfg.amd) { // constant-buffer scalars: neighbours side by side in aligned registers so that wide loads can fetch them
            uint32_t n = 0;
            for (uint32_t p = 0; p < nseq && n < 120u; ++p) {
                uint32_t o = cb_ext_off(inst[order[p]], cb_max), i = 0; if (o == 0xFFFFFFFFu) continue;
                while (i < n && cb_off[i] < o) ++i;
                if (i < n && cb_off[i] == o) continue;
                for (uint32_t j = n++; j > i; --j) cb_off[j] = cb_off[j - 1u];
                cb_off[i] = o;
            }
            for (uint32_t i = 0; i < n;) {
                uint32_t o = cb_off[i], c = 1, r = 0; while (i + c < n && cb_off[i + c] < (o & ~3u) + 4u) ++c;
                uint32_t w = c == 4u || (c == 3u && n < 124u) ? 4u : (i + 1u < n && !(o & 1u) && cb_off[i + 1u] == o + 1u ? 2u : 1u);
                if (w == 4u && c == 3u) { // fetch the unused fourth scalar too
                    uint32_t b = o & ~3u, k = 0; while (k < 3u && cb_off[i + k] == b + k) ++k;
                    for (uint32_t j = n++; j > i + k; --j) cb_off[j] = cb_off[j - 1u];
                    cb_off[i + k] = b + k;
                }
                if (w > 1u && !(r = find_run(0, w, w))) w = 1u;
                if (w == 1u && !(r = grab(0, 0))) return false;
                for (uint32_t k = 0; k < w; ++k) { rfree[r + k] = 1; cb_reg[i + k] = uint8_t(r + k); }
                i += w;
            }
            ncb = n;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            if (in.vid != 0xFFFFu && is_hoistable_cb(in, cb_max) && !alloc_agg(p, in.vid, 0, true, cint(iop(in, 2)) * 4u)) return false;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            uint32_t ii = order[p]; const Inst& in = inst[ii];
            // A 64-bit multiply-add overwrites two registers: use the next one too if it is free right now
            if (cfg.amd && p) if (const Inst& pi = inst[order[p - 1u]]; pi.vid < nval && !is_skipped(order[p - 1u]) && val[pi.vid].reg >= first_r && !is_64(pi.ty) && pi.kind == I_BINOP && !is_f(pi.ty) && (pi.op == 5 || pi.op == 6 || pi.op == 13 || is_mad64(pi))) {
                uint32_t q = val[pi.vid].reg + 1u;
                if (q < lim_r && rfree[q] < p) { rfree[q] = uint16_t(p); val[pi.vid].reg_hi = uint8_t(q); if (q + 1u > hi) hi = q + 1u; }
            }
            if (nsg && (is_dxop(in, dxil::OP_BUF_STORE) || is_dxop(in, dxil::OP_RAW_STORE)) && in.fmf && !sg_base[in.fmf - 1u]) {
                uint32_t n = in.bb >> 12, r = find_run(p, n, cfg.amd ? 1u : (n == 2u ? 2u : 4u)); sg_base[in.fmf - 1u] = r ? uint8_t(r) : uint8_t(0xFFu);
                for (uint32_t q = 0; r && q < n; ++q) rfree[r + q] = uint16_t(p + 1u);
            }
            if (in.vid == 0xFFFFu || in.vid >= nval || is_skipped(ii) || val[in.vid].sreg) continue;
            if (cfg.tid_reg && is_dxop(in, dxil::OP_TID) && cint(iop(in, 1)) == 0u) { val[in.vid].reg = cfg.tid_reg; continue; }
            if (!cfg.amd && is_dxop(in, dxil::OP_GID) && cint(iop(in, 1)) == 0u) { val[in.vid].reg = 1; continue; }
            if ((in.kind == I_CALL && in.ty < nty && ty[in.ty].kind == T_STRUCT) || in.kind == I_CMPXCHG) {
                if (!is_hoistable_cb(in, cb_max) && !alloc_agg(p, in.vid, p, false, 0)) return false;
                continue;
            }
            if (in.kind == I_EXTVAL) {
                int32_t ai = find_agg(iop(in, 0));
                uint32_t ix = iop(in, 1);
                if (ai >= 0 && ix < 5u && agg[ai].c[ix]) { val[in.vid].reg = agg[ai].c[ix]; if (ix < 4u) val[in.vid].reg_hi = agg[ai].ch[ix]; continue; }
            }
            if (val[in.vid].reg) continue;
            // Coalesce backedge update directly into its loop PHI's register
            bool coalesced = false;
            for (uint32_t c = 0; c < ncoal; ++c) {
                if (coal_src[c] == in.vid && val[coal_to[c]].reg) {
                    uint8_t pr = val[coal_to[c]].reg;
                    val[in.vid].reg = pr;
                    if (last_use[in.vid] + 1u > rfree[pr]) rfree[pr] = uint16_t(last_use[in.vid] + 1u);
                    coalesced = true; break;
                }
            }
            if (coalesced) continue;
            // Place operands of a multi-component store in consecutive registers
            if (uint32_t sg = tmp.ra.sgrp[in.vid]) {
                uint32_t g = (sg - 1u) >> 2, k = (sg - 1u) & 3u;
                if (!sg_base[g]) {
                    uint32_t n = inst[order[sg_end_p[g]]].bb >> 12, r = find_run(p, n, cfg.amd ? 1u : (n == 2u ? 2u : 4u));
                    sg_base[g] = r ? uint8_t(r) : uint8_t(0xFFu);
                    for (uint32_t q = 0; r && q < n; ++q) rfree[r + q] = uint16_t(sg_end_p[g] + 1u);
                }
                if (sg_base[g] != 0xFFu) {
                    uint8_t r = uint8_t(sg_base[g] + k); val[in.vid].reg = r;
                    if (last_use[in.vid] + 1u > rfree[r]) rfree[r] = uint16_t(last_use[in.vid] + 1u);
                    continue;
                }
            }
            // Accumulate in place (v_fmac) when the addend dies here
            if (cfg.amd && in.kind == I_BINOP && in.op == 0 && is_f(in.ty)) {
                uint32_t a = iop(in, 0), b = iop(in, 1), c = 0xFFFFu;
                if (val[a].kind == V_INST && is_skipped(val[a].lo)) c = b; else if (val[b].kind == V_INST && is_skipped(val[b].lo)) c = a;
                if (c < nval && val[c].kind == V_INST && !val[c].sreg && val[c].reg >= first_r && last_use[c] == p && rfree[val[c].reg] == p + 1u) {
                    uint8_t r = val[c].reg; val[in.vid].reg = r; rfree[r] = uint16_t((last_use[in.vid] > p ? last_use[in.vid] : p) + 1u); continue;
                }
            }
            if (is_64(in.ty)) {
                uint8_t r = grab2(p, last_use[in.vid]); if (!r) return false;
                val[in.vid].reg = r; val[in.vid].reg_hi = uint8_t(r + 1u);
            } else {
                // Share one register between a phi and its inputs where their lifetimes allow, so no copy is needed
                uint32_t x = tmp.ra.phi_of[in.vid]; uint8_t r = tmp.ra.hint[in.vid];
                want = parity(in.vid);
                if (!r || rfree[r] > p) r = x < nval ? tmp.ra.hint[x] : uint8_t(0);
                if (r && rfree[r] <= p) { rfree[r] = uint16_t((last_use[in.vid] > p ? last_use[in.vid] : p) + 1u); last_par = r & 1u; }
                else if (!(r = grab(p, last_use[in.vid]))) return false;
                want = 2u; val[in.vid].reg = r;
                for (uint32_t d = 0; d < 4u && x < nval && !tmp.ra.hint[x]; ++d) { tmp.ra.hint[x] = r; x = tmp.ra.phi_of[x]; }
            }
        }
        for (uint32_t g = 0; g < nsg; ++g) { Inst& si = inst[order[sg_end_p[g]]]; si.bb &= 0x0FFFu; si.fmf = sg_base[g] == 0xFFu ? uint8_t(0) : sg_base[g]; }
        phi_base = hi; phi_top = hi + max_phi;
        if (phi_base + max_phi > max_tot) return false;
        uint32_t tot = phi_base + max_phi + cfg.extra_hw;
        if (cfg.round_m > 1u) { tot = (tot + cfg.round_m - 1u) & ~(cfg.round_m - 1u); if (tot < 16u) tot = 16u; if (tot > 255u) tot = 255u; }
        max_reg = tot;
        return true;
    }

    HD_STAGE uint32_t gather_phis(uint32_t src_bb, uint32_t dst_bb, uint8_t dr[MAX_PHI], uint32_t svid[MAX_PHI], uint8_t is_hi[MAX_PHI], bool& needs_tmp) const {
        uint32_t s = bb[dst_bb].first, e = s + bb[dst_bb].n, np = 0; needs_tmp = false;
        for (uint32_t i = s; i < e && inst[i].kind == I_PHI; ++i) {
            if (inst[i].ty < nty && ty[inst[i].ty].kind == T_STRUCT) continue;
            for (uint32_t k = 0; k < inst[i].n; ++k) if (phi_bb(inst[i], k) == src_bb && !val[inst[i].vid].sreg) {
                uint32_t sv = phi_v(inst[i], k);
                if (is_const(sv) || val[sv].sreg || val[sv].reg != val[inst[i].vid].reg) { dr[np] = val[inst[i].vid].reg; svid[np] = sv; is_hi[np] = 0; np++; }
                if (is_64(inst[i].ty) && np < MAX_PHI && (is_const(sv) || val[sv].reg_hi != val[inst[i].vid].reg_hi)) { dr[np] = val[inst[i].vid].reg_hi; svid[np] = sv; is_hi[np] = 1; np++; }
                break;
            }
        }
        for (uint32_t i = 0; i < np && !needs_tmp; ++i)
            if (!is_const(svid[i]) && !val[svid[i]].sreg) {
                uint8_t sr = is_hi[i] ? val[svid[i]].reg_hi : val[svid[i]].reg;
                for (uint32_t j = 0; j < i; ++j) if (dr[j] == sr) { needs_tmp = true; break; }
            }
        return np;
    }
};

} // namespace gpusc
