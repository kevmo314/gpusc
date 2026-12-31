#pragma once
#include "bitstream.hpp"

namespace gpusc {

static constexpr uint32_t MAX_TYPES = 128, MAX_FIELDS = 16, MAX_VALS = 5120, MAX_FUNCS = 64;
static constexpr uint32_t MAX_BBS = 256, MAX_INSTS = 4608, MAX_OP_POOL = 24576, MAX_PHI = 32;
static constexpr uint32_t MAX_MD = 256, MAX_MDOPS = 16, MAX_RES = 48, MAX_HDL = 128, MAX_AGG = 512, MAX_CPOOL = 4096;

enum : uint8_t { T_VOID = 0, T_INT, T_F16, T_F32, T_F64, T_PTR, T_STRUCT, T_ARR, T_VEC, T_FN, T_OTHER };
enum : uint8_t { V_NONE = 0, V_FN, V_GLOB, V_CINT, V_CFLT, V_CNULL, V_CUNDEF, V_CAGG, V_CDATA, V_CADDR, V_INST };
enum : uint8_t { I_NONE = 0, I_BINOP, I_CAST, I_CMP, I_SEL, I_CALL, I_EXTVAL, I_PHI, I_BR, I_BRC, I_SW, I_RET, I_UNREACH, I_ALLOCA, I_GEP, I_LOAD, I_STORE, I_RMW, I_CMPXCHG };

struct Type { uint8_t kind, pad; uint16_t bw; uint32_t n, sub; uint16_t f[MAX_FIELDS]; };
struct Val  { uint8_t kind, reg, reg_hi, extra; uint16_t ty, pad; uint32_t lo, hi; };
struct Inst { uint8_t kind, op, n, fmf; uint16_t ty, bb, vid, fn; uint32_t op_off; };
struct Func { uint16_t ty, vid; uint8_t proto, dxop; };
struct BB   { uint32_t first, n; };
struct Res  { uint8_t cls, kind; uint16_t rid; uint32_t reg, space, rsize, stride, slot; };
struct Md   { uint8_t kind, n; uint32_t vid, ops[MAX_MDOPS]; };
struct Hdl  { uint32_t vid, idx_vid; int32_t ridx; uint8_t cls, kind, is_heap, pad; uint32_t stride; };
struct Agg  { uint32_t vid; uint8_t c[5], ch[4], pad[3]; };

struct IrState {
    Dxbc dxbc;
    uint32_t ver, nty, nfn, nval, nbb, ninst, nop, ncp, nmd, md_ep, md_res, nres, nt[3], err_det, nbi, rpo_n;
    uint32_t nhdl, nagg, max_reg, phi_base, ncb, lds_bytes, alloca_bytes, cglob_bytes, next_slot;
    int32_t  ep_fn;
    union {
        struct { BlockInfo bi[MAX_BI]; AbbrevTable ab_mod, ab_cur, ab_cst; } dec;
        struct { uint16_t order[MAX_INSTS], last_use[MAX_VALS], dpos[MAX_VALS], bs[MAX_BBS], be[MAX_BBS]; uint16_t rp[MAX_BBS]; } ra;
    } tmp;
    Type ty[MAX_TYPES];
    Func fn[MAX_FUNCS];
    Val  val[MAX_VALS];
    uint16_t rpo[MAX_BBS];
    uint8_t  cb_reg[128], use_cnt[MAX_VALS];
    uint32_t cb_off[128], op_pool[MAX_OP_POOL], cpool[MAX_CPOOL];
    uint16_t fma_skip[(MAX_INSTS + 15) >> 4];
    BB   bb[MAX_BBS];
    Inst inst[MAX_INSTS];
    Md   md[MAX_MD];
    Res  res[MAX_RES];
    uint64_t succ[MAX_BBS][4], bb_barrier[4];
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
            for (uint32_t w = 0; w < 4; ++w) succ[b][w] = 0;
            const Inst& t = inst[e - 1];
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

    HD_FAST bool is_pure_alu(const Inst& in) const {
        return in.kind == I_BINOP || in.kind == I_CAST || in.kind == I_CMP || in.kind == I_SEL;
    }

    // Detect simple natural loop with strict preheader/latch/merge dominance
    HD_STAGE bool find_simple_loop(uint32_t& out_pre, uint32_t& out_h, uint32_t& out_l, uint32_t& out_m) const {
        if (!has_backedge || has_barrier || nbb > 64u) return false;
        uint16_t rp[MAX_BBS]; for (uint32_t i = 0; i < nbb; ++i) rp[i] = 0xFFFFu;
        for (uint32_t ri = 0; ri < rpo_n; ++ri) rp[rpo[ri]] = uint16_t(ri);
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t l = rpo[ri];
            uint64_t sm[4] = {succ[l][0], succ[l][1], succ[l][2], succ[l][3]};
            for (uint32_t h = bs_pop_first(sm); h != 0xFFFFFFFFu; h = bs_pop_first(sm)) {
                if (rp[h] > ri) continue;
                uint32_t span = ri - rp[h];
                if (span > 1u) continue;
                if (span == 1u && bs_get(succ[h], h)) continue; // disallow H self-edge in 2-block loop
                uint32_t m = 0xFFFFFFFFu; bool ok = true;
                for (uint32_t bi = rp[h]; bi <= ri && ok; ++bi) {
                    uint32_t b = rpo[bi];
                    const Inst& t = inst[bb[b].first + bb[b].n - 1u];
                    if (t.kind != I_BR && t.kind != I_BRC) { ok = false; break; }
                    uint64_t bm[4] = {succ[b][0], succ[b][1], succ[b][2], succ[b][3]};
                    for (uint32_t s = bs_pop_first(bm); s != 0xFFFFFFFFu; s = bs_pop_first(bm)) {
                        if (s == h || s == l) continue;
                        if (m == 0xFFFFFFFFu) m = s; else if (m != s) { ok = false; break; }
                    }
                }
                if (!ok || m == 0xFFFFFFFFu || rp[m] <= ri) continue;
                // Require unique outside preheader `pre` with unconditional I_BR -> h, no outside entry to l, no outside entry to m
                uint32_t pre = 0xFFFFFFFFu; bool clean = true;
                for (uint32_t pb = 0; pb < nbb && clean; ++pb) {
                    if (pb == h || pb == l) continue;
                    if (bs_get(succ[pb], m) || (l != h && bs_get(succ[pb], l))) clean = false;
                    if (bs_get(succ[pb], h)) {
                        if (pre != 0xFFFFFFFFu || inst[bb[pb].first + bb[pb].n - 1u].kind != I_BR) clean = false;
                        else pre = pb;
                    }
                }
                if (clean && pre != 0xFFFFFFFFu) { out_pre = pre; out_h = h; out_l = l; out_m = m; return true; }
            }
        }
        return false;
    }

    HD_STAGE bool alloc_regs(uint32_t first_r, uint32_t lim_r, uint32_t max_tot, bool align4_agg, uint32_t cb_max, uint32_t extra_hw, uint32_t round_m) {
        auto& order = tmp.ra.order; auto& last_use = tmp.ra.last_use; auto& dpos = tmp.ra.dpos;
        auto& bs = tmp.ra.bs; auto& be = tmp.ra.be; auto& rp = tmp.ra.rp;
        uint16_t rfree[256]; uint32_t nseq = 0, max_phi = 0;
        for (uint32_t i = 0; i < nval; ++i) { last_use[i] = dpos[i] = 0; use_cnt[i] = val[i].reg = val[i].reg_hi = 0; }
        for (uint32_t i = 0; i < ((ninst + 15u) >> 4); ++i) fma_skip[i] = 0;
        for (uint32_t i = 0; i < nbb; ++i) rp[i] = 0xFFFFu;

        // Build RPO order[] with local 2-way ILP interleaving inside pure-ALU BB segments
        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri], s = bb[b].first, e = s + bb[b].n, np = 0;
            rp[b] = uint16_t(ri); bs[ri] = uint16_t(nseq);
            uint32_t i = s;
            while (i < e) {
                if (inst[i].kind == I_PHI) np += is_64(inst[i].ty) ? 2u : 1u;
                // Keep final CMP+BRC/SEL pair intact; only schedule pure-ALU runs of length 3..32
                uint32_t seg_end = i;
                while (seg_end < e && is_pure_alu(inst[seg_end])) seg_end++;
                // Don't detach a trailing CMP from its following BRC/SEL
                if (seg_end > i && seg_end < e && inst[seg_end - 1u].kind == I_CMP &&
                    (inst[seg_end].kind == I_BRC || inst[seg_end].kind == I_SEL)) seg_end--;
                uint32_t sn = seg_end - i;
                if (sn >= 3u && sn <= 32u) {
                    auto is_fusable_fmul = [&](uint32_t idx) -> bool {
                        const Inst& fm = inst[idx];
                        if (fm.kind != I_BINOP || fm.op != 2 || !is_f(fm.ty) || !(fm.fmf & 1u)) return false;
                        uint32_t u = 0; bool feed = false;
                        for (uint32_t q = i; q < e; ++q) {
                            const Inst& qi = inst[q];
                            if (qi.kind >= I_BINOP && qi.kind <= I_CALL)
                                for (uint32_t m = 0; m < qi.n; ++m) if (iop(qi, m) == fm.vid) { u++; if (qi.kind == I_BINOP && (qi.op == 0 || qi.op == 1) && is_f(qi.ty) && (qi.fmf & 1u)) feed = true; }
                        }
                        return u == 1u && feed;
                    };
                    uint32_t done_m = 0, last_vid = 0xFFFFu;
                    for (uint32_t k = 0; k < sn; ++k) {
                        uint32_t best = 0xFFFFFFFFu; int best_sc = -9;
                        for (uint32_t c = 0; c < sn; ++c) {
                            if (done_m & (1u << c)) continue;
                            const Inst& ci = inst[i + c];
                            bool ready = true, uses_last = false, uses_phi = false;
                            for (uint32_t a = 0; a < ci.n; ++a) {
                                uint32_t ov = iop(ci, a);
                                if (ov == last_vid) uses_last = true;
                                if (ov < nval && val[ov].kind == V_INST) {
                                    uint32_t oii = val[ov].lo;
                                    if (inst[oii].kind == I_PHI) uses_phi = true;
                                    if (oii >= i && oii < seg_end) {
                                        if (!(done_m & (1u << (oii - i)))) { ready = false; break; }
                                        if (is_fusable_fmul(oii)) {
                                            for (uint32_t m = 0; m < 2; ++m) {
                                                uint32_t fv = iop(inst[oii], m);
                                                if (fv < nval && val[fv].kind == V_INST && inst[val[fv].lo].kind == I_PHI) uses_phi = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if (!ready) continue;
                            int sc = (uses_last ? 0 : 2) + (uses_phi ? 1 : 0) - (is_fusable_fmul(i + c) ? 1 : 0);
                            if (sc > best_sc) { best_sc = sc; best = c; if (sc == 3) break; }
                        }
                        if (best == 0xFFFFFFFFu) { for (uint32_t c = 0; c < sn; ++c) if (!(done_m & (1u << c))) { best = c; break; } }
                        done_m |= (1u << best);
                        order[nseq++] = uint16_t(i + best);
                        if (!is_fusable_fmul(i + best)) last_vid = inst[i + best].vid;
                    }
                    i = seg_end;
                } else {
                    order[nseq++] = uint16_t(i++);
                }
            }
            be[ri] = uint16_t(nseq - 1); if (np > max_phi) max_phi = np;
        }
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
                    uint32_t v = phi_v(in, k); note_use(v, p);
                    uint16_t pr = rp[phi_bb(in, k)]; if (pr == 0xFFFFu) continue;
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
            if (in.kind != I_BINOP || !is_f(in.ty) || (in.op != 0 && in.op != 1) || !(in.fmf & 1u)) continue;
            for (int side = 0; side < 2; ++side) {
                uint32_t mv = iop(in, side);
                if (mv < nval && val[mv].kind == V_INST && use_cnt[mv] == 1u) {
                    uint32_t mi = val[mv].lo; const Inst& fm = inst[mi];
                    if (fm.kind == I_BINOP && fm.op == 2 && is_f(fm.ty) && (fm.fmf & 1u) && fm.bb == in.bb && !is_skipped(mi)) {
                        mark_skip(mi);
                        for (int k = 0; k < 2; ++k) if (iop(fm, k) < nval && p > last_use[iop(fm, k)]) last_use[iop(fm, k)] = uint16_t(p);
                        break;
                    }
                }
            }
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
                    if (svi.kind == I_CALL || (svi.kind == I_BINOP && svi.op >= 3 && svi.op <= 6))
                        for_each_op(svi, [&](uint32_t ov) { if (ov == phi.vid) conflict = true; });
                    for (uint32_t bi = ri; bi <= pr && !conflict; ++bi) {
                        uint64_t sm[4] = {succ[rpo[bi]][0], succ[rpo[bi]][1], succ[rpo[bi]][2], succ[rpo[bi]][3]};
                        for (uint32_t nx = bs_pop_first(sm); nx != 0xFFFFFFFFu; nx = bs_pop_first(sm))
                            if (rp[nx] <= bi && !(bi == pr && nx == b)) conflict = true; // nested loop inside [ri..pr]
                    }
                    // Scan ALL instructions in function for conflicting uses of phi.vid
                    for (uint32_t q = 0; q < nseq && !conflict; ++q) {
                        uint32_t qi_idx = order[q]; const Inst& qi = inst[qi_idx];
                        if (is_skipped(qi_idx)) continue;
                        if (qi.kind == I_PHI) {
                            if (qi_idx == i) continue;
                            for (uint32_t m = 0; m < qi.n; ++m)
                                if (phi_v(qi, m) == phi.vid) {
                                    uint16_t mpr = rp[phi_bb(qi, m)];
                                    if (mpr != 0xFFFFu && mpr >= rp[svi.bb]) conflict = true;
                                }
                        } else if (q > sv_def) {
                            for_each_op(qi, [&](uint32_t ov) {
                                if (ov == phi.vid) conflict = true;
                                if (ov < nval && val[ov].kind == V_INST && is_skipped(val[ov].lo)) {
                                    const Inst& fm = inst[val[ov].lo];
                                    if (iop(fm, 0) == phi.vid || iop(fm, 1) == phi.vid) conflict = true;
                                }
                            });
                        }
                    }
                    for (uint32_t c = 0; c < ncoal; ++c) if (coal_to[c] == phi.vid || coal_src[c] == sv) conflict = true;
                    if (!conflict) { coal_src[ncoal] = sv; coal_to[ncoal] = phi.vid; ncoal++; }
                }
            }
        }
        for (bool ch = has_backedge; ch;) {
            ch = false;
            for (uint32_t ri = 0; ri < rpo_n; ++ri) {
                uint64_t sm[4] = {succ[rpo[ri]][0], succ[rpo[ri]][1], succ[rpo[ri]][2], succ[rpo[ri]][3]};
                for (uint32_t nx = bs_pop_first(sm); nx != 0xFFFFFFFFu; nx = bs_pop_first(sm)) {
                    uint32_t h = rp[nx]; if (h > ri) continue;
                    for (uint32_t v = 0; v < nval; ++v)
                        if (dpos[v] < bs[h] && last_use[v] >= bs[h] && last_use[v] < be[ri]) { last_use[v] = be[ri]; ch = true; }
                }
            }
        }

        nagg = ncb = 0; for (uint32_t r = 0; r < lim_r; ++r) rfree[r] = 0;
        uint32_t hi = first_r;
        auto grab = [&](uint32_t cur, uint32_t end_u) -> uint8_t {
            if (end_u < cur) end_u = cur;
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
        auto alloc_agg = [&](uint32_t p, uint32_t vid, uint32_t cur_pos, bool hoist, uint32_t cb_base) -> bool {
            if (nagg >= MAX_AGG) return false;
            uint32_t ai = nagg++; mem_zero(&agg[ai], sizeof(Agg)); agg[ai].vid = vid;
            uint16_t ce[5] = {}; uint32_t fv[5] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
            bool c64[5] = {};
            for (uint32_t q = p + 1; q < nseq; ++q) {
                const Inst& ej = inst[order[q]];
                if (ej.kind == I_EXTVAL && iop(ej, 0) == vid && iop(ej, 1) < 5u && ej.vid < nval) {
                    uint32_t c = iop(ej, 1); if (fv[c] == 0xFFFFu) { fv[c] = ej.vid; c64[c] = is_64(ej.ty); }
                    uint16_t eu = last_use[ej.vid] > q ? last_use[ej.vid] : uint16_t(q);
                    if (eu > ce[c]) ce[c] = eu;
                }
            }
            if (align4_agg && !hoist && !c64[0] && !c64[1] && !c64[2] && !c64[3] &&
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

        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            if (in.vid != 0xFFFFu && is_hoistable_cb(in, cb_max) && !alloc_agg(p, in.vid, 0, true, cint(iop(in, 2)) * 4u)) return false;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            uint32_t ii = order[p]; const Inst& in = inst[ii];
            if (in.vid == 0xFFFFu || in.vid >= nval || is_skipped(ii)) continue;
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
            if (is_64(in.ty)) {
                uint8_t r = grab2(p, last_use[in.vid]); if (!r) return false;
                val[in.vid].reg = r; val[in.vid].reg_hi = uint8_t(r + 1u);
            } else {
                uint8_t r = grab(p, last_use[in.vid]); if (!r) return false;
                val[in.vid].reg = r;
            }
        }
        phi_base = hi;
        if (phi_base + max_phi > max_tot) return false;
        uint32_t tot = phi_base + max_phi + extra_hw;
        if (round_m > 1u) { tot = (tot + round_m - 1u) & ~(round_m - 1u); if (tot < 16u) tot = 16u; if (tot > 255u) tot = 255u; }
        max_reg = tot;
        return true;
    }

    HD_STAGE uint32_t gather_phis(uint32_t src_bb, uint32_t dst_bb, uint8_t dr[MAX_PHI], uint32_t svid[MAX_PHI], uint8_t is_hi[MAX_PHI], bool& needs_tmp) const {
        uint32_t s = bb[dst_bb].first, e = s + bb[dst_bb].n, np = 0; needs_tmp = false;
        for (uint32_t i = s; i < e && inst[i].kind == I_PHI; ++i)
            for (uint32_t k = 0; k < inst[i].n; ++k) if (phi_bb(inst[i], k) == src_bb) {
                uint32_t sv = phi_v(inst[i], k);
                if (is_const(sv) || val[sv].reg != val[inst[i].vid].reg) { dr[np] = val[inst[i].vid].reg; svid[np] = sv; is_hi[np] = 0; np++; }
                if (is_64(inst[i].ty) && np < MAX_PHI && (is_const(sv) || val[sv].reg_hi != val[inst[i].vid].reg_hi)) { dr[np] = val[inst[i].vid].reg_hi; svid[np] = sv; is_hi[np] = 1; np++; }
                break;
            }
        for (uint32_t i = 0; i < np && !needs_tmp; ++i)
            if (!is_const(svid[i])) {
                uint8_t sr = is_hi[i] ? val[svid[i]].reg_hi : val[svid[i]].reg;
                for (uint32_t j = 0; j < i; ++j) if (dr[j] == sr) { needs_tmp = true; break; }
            }
        return np;
    }
};

} // namespace gpusc
