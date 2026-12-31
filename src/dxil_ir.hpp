#pragma once
#include "bitstream.hpp"

namespace gpusc {

static constexpr uint32_t MAX_TYPES = 128, MAX_FIELDS = 12, MAX_VALS = 1024, MAX_FUNCS = 64;
static constexpr uint32_t MAX_BBS = 64, MAX_INSTS = 768, MAX_IOPS = 12, MAX_PHI = 8;
static constexpr uint32_t MAX_MD = 256, MAX_MDOPS = 14, MAX_RES = 24, MAX_HDL = 32, MAX_AGG = 128;

enum : uint8_t { T_VOID = 0, T_INT, T_F16, T_F32, T_F64, T_PTR, T_STRUCT, T_ARR, T_VEC, T_FN, T_OTHER };
enum : uint8_t { V_NONE = 0, V_FN, V_GLOB, V_CINT, V_CFLT, V_CNULL, V_CUNDEF, V_CAGG, V_INST };
enum : uint8_t { I_NONE = 0, I_BINOP, I_CAST, I_CMP, I_SEL, I_CALL, I_EXTVAL, I_PHI, I_BR, I_BRC, I_SW, I_RET, I_UNREACH };

struct Type { uint8_t kind, n; uint16_t bw; uint32_t sub; uint16_t f[MAX_FIELDS]; };
struct Val  { uint8_t kind, reg; uint16_t ty; uint32_t lo; };
struct Inst { uint8_t kind, op, n, fmf; uint16_t ty, bb, vid, fn; uint32_t ops[MAX_IOPS]; uint16_t pbbs[MAX_PHI]; };
struct Func { uint16_t ty, vid; uint8_t proto, dxop; };
struct BB   { uint32_t first, n; };
struct Res  { uint8_t cls, kind; uint16_t rid; uint32_t reg, space, rsize, stride; };
struct Md   { uint8_t kind, n; uint32_t vid, ops[MAX_MDOPS]; };

struct IrState {
    Dxbc dxbc;
    uint32_t ver, nty, nfn, nval, nbb, ninst, nmd, md_ep, md_res, nres, nt[3], err_det, nbi, rpo_n, nhdl, nagg, max_reg, phi_base, ncb, cb_off[128];
    int32_t  ep_fn;
    BlockInfo bi[MAX_BI];
    AbbrevTable ab_mod, ab_cur, ab_cst;
    Type ty[MAX_TYPES];
    Func fn[MAX_FUNCS];
    Val  val[MAX_VALS];
    uint8_t rpo[MAX_BBS], cb_reg[128], use_cnt[MAX_VALS];
    uint16_t fma_skip[MAX_INSTS >> 4];
    BB   bb[MAX_BBS];
    Inst inst[MAX_INSTS];
    Md   md[MAX_MD];
    Res  res[MAX_RES];
    uint64_t succ[MAX_BBS], bb_barrier;
    bool has_backedge;
    struct { uint32_t vid; int32_t ridx; } hdl[MAX_HDL];
    struct { uint32_t vid; uint8_t c[4]; } agg[MAX_AGG];

    HD_FAST void load_bi(uint32_t bid, AbbrevTable& dst) {
        dst.n = 0; for (uint32_t i = 0; i < nbi; ++i) if (bi[i].bid == bid) { dst = bi[i].tab; return; }
    }
    HD_FAST bool is_f(uint16_t t) const { return t < nty && ty[t].kind == T_F32; }
    HD_FAST bool is_b(uint16_t t) const { return t == 0xFFFEu || (t < nty && ty[t].kind == T_INT && ty[t].bw == 1); }
    HD_FAST bool bad_scalar_ty(uint16_t t) const {
        if (t >= nty || t == 0xFFFEu) return false;
        uint8_t k = ty[t].kind; return k == T_F64 || k == T_F16 || (k == T_INT && ty[t].bw != 1 && ty[t].bw != 32);
    }
    HD_FAST uint32_t cint(uint32_t v) const { return (v < nval && val[v].kind == V_CINT) ? val[v].lo : 0; }
    HD_FAST bool is_const(uint32_t v) const { uint8_t k = v < nval ? val[v].kind : uint8_t(V_CNULL); return k >= V_CINT && k <= V_CUNDEF; }
    HD_FAST uint32_t cbits(uint32_t v) const { return (v < nval && (val[v].kind == V_CINT || val[v].kind == V_CFLT)) ? val[v].lo : 0u; }
    HD_FAST int32_t find_hdl(uint32_t v) const { for (uint32_t i = 0; i < nhdl; ++i) if (hdl[i].vid == v) return hdl[i].ridx; return -1; }
    HD_FAST int32_t find_agg(uint32_t v) const { for (uint32_t i = 0; i < nagg; ++i) if (agg[i].vid == v) return int32_t(i); return -1; }
    HD GpuscStatus bind_handle(const Inst& in) {
        if (in.n < 4 || in.vid == 0xFFFFu || nhdl >= MAX_HDL) return GPUSC_ERR_OUT_OF_SCRATCH;
        uint8_t cls = uint8_t(cint(in.ops[1])); uint16_t rid = uint16_t(cint(in.ops[2])); int32_t ri = -1;
        for (uint32_t i = 0; i < nres; ++i) if (res[i].cls == cls && res[i].rid == rid) { ri = int32_t(i); break; }
        if (ri < 0 || res[ri].rsize != 1u || res[ri].space != 0u || cint(in.ops[3]) != res[ri].reg) { err_det = dxil::OP_CREATE_HANDLE; return GPUSC_ERR_UNSUPPORTED_OP; }
        hdl[nhdl++] = {in.vid, ri}; return GPUSC_OK;
    }
    HD_FAST bool md_u32(uint32_t m1, uint32_t& out) const {
        if (!m1 || m1 > nmd || md[m1 - 1].kind != 2 || md[m1 - 1].vid >= nval) return false;
        const Val& v = val[md[m1 - 1].vid];
        if (v.kind == V_CINT || v.kind == V_CNULL) { out = (v.kind == V_CINT) ? v.lo : 0u; return true; }
        return false;
    }
    HD bool parse_consts(Bitstream& bs, uint32_t aw) {
        load_bi(dxil::BLK_CONST, ab_cst); Record rec; uint32_t k = 0; uint16_t ct = 0;
        while (bs.next(aw, ab_cst, k, rec)) {
            if (k == 0) return !bs.err;
            if (k == 3) continue;
            if (k == 1) { uint32_t b, s, e; if (!bs.enter(b, s, e)) return false; bs.pos = e; continue; }
            if (rec.code == dxil::CST_SETTYPE) { ct = rec.n ? uint16_t(rec.ops[0]) : 0; continue; }
            if (nval >= MAX_VALS) return false;
            Val& v = val[nval++]; v = {V_CAGG, 0, ct, 0};
            if (rec.code == dxil::CST_NULL) v.kind = V_CNULL;
            else if (rec.code == dxil::CST_UNDEF) v.kind = V_CUNDEF;
            else if (rec.code == dxil::CST_INT || rec.code == dxil::CST_WIDE) { v.kind = V_CINT; v.lo = rec.n ? uint32_t(sign_rot(rec.ops[0])) : 0; if (is_b(ct)) v.lo &= 1u; }
            else if (rec.code == dxil::CST_FLT) { v.kind = V_CFLT; v.lo = rec.n ? uint32_t(rec.ops[0]) : 0; }
        }
        return false;
    }

    HD_STAGE GpuscStatus decode_dxil() {
        if (dxbc.kind != dxil::SHADER_COMPUTE) return GPUSC_ERR_UNSUPPORTED_OP;
        if (!dxbc.bc || dxbc.bc_size < 8 || rd_u32(dxbc.bc) != 0xDEC04342u) return GPUSC_ERR_BAD_BITCODE;
        Bitstream bs; bs.init(dxbc.bc + 4, dxbc.bc_size - 4);
        uint32_t bid = 0, maw = 0, mend = 0, k = 0, next_fb = 0, nfb = 0, fb_pos[16], fb_aw[16], fb_fn[16];
        if (bs.bits(2) != dxil::AB_SUB || !bs.enter(bid, maw, mend) || bid != dxil::BLK_MOD) return GPUSC_ERR_BAD_BITCODE;
        ab_mod.n = 0; Record rec; bool mod_end = false;
        auto skip_sub = [&]() -> bool { uint32_t x, y, z; if (!bs.enter(x, y, z)) return false; bs.pos = z; return true; };

        while (bs.next(maw, ab_mod, k, rec)) {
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
                                cur = nullptr; for (uint32_t i = 0; i < nbi; ++i) if (bi[i].bid == op0) cur = &bi[i];
                                if (!cur && nbi < MAX_BI) { cur = &bi[nbi++]; cur->bid = uint32_t(op0); cur->tab.n = 0; }
                            }
                        } else return GPUSC_ERR_BAD_BITCODE;
                    }
                    if (!sub_end) return GPUSC_ERR_BAD_BITCODE;
                } else if (sb == dxil::BLK_TYPE || sb == dxil::BLK_VST || sb == dxil::BLK_META) {
                    load_bi(sb, ab_cur); char pname[36] = {};
                    while (bs.next(saw, ab_cur, k, rec)) {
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
                            else if (rec.code == dxil::TY_ARRAY || rec.code == dxil::TY_VEC) { t.kind = rec.code == dxil::TY_ARRAY ? T_ARR : T_VEC; t.n = rec.n >= 1 ? uint8_t(rec.ops[0]) : 0; t.sub = rec.n >= 2 ? uint32_t(rec.ops[1]) : 0; }
                            else if (rec.code == dxil::TY_SANON || rec.code == dxil::TY_SNAMED) { t.kind = T_STRUCT; for (uint32_t i = 1; i < rec.n && t.n < MAX_FIELDS; ++i) t.f[t.n++] = uint16_t(rec.ops[i]); }
                            else if (rec.code == dxil::TY_FN || rec.code == dxil::TY_FN_OLD) { t.kind = T_FN; uint32_t s = rec.code == dxil::TY_FN ? 1u : 2u; t.sub = rec.n > s ? uint32_t(rec.ops[s]) : 0; }
                        } else if (sb == dxil::BLK_VST) {
                            if (rec.code == dxil::VST_ENTRY && rec.n >= 7) {
                                uint32_t vid = uint32_t(rec.ops[0]);
                                if (vid < nval && val[vid].kind == V_FN && val[vid].lo < nfn)
                                    fn[val[vid].lo].dxop = (rec.ops[1]=='d' && rec.ops[2]=='x' && rec.ops[3]=='.' && rec.ops[4]=='o' && rec.ops[5]=='p' && rec.ops[6]=='.') ? 1 : 0;
                            }
                        } else {
                            if ((rec.code == dxil::MD_STR || rec.code == dxil::MD_VAL || rec.code == dxil::MD_LOC ||
                                 rec.code == dxil::MD_NODE || rec.code == dxil::MD_DNODE || rec.code == dxil::MD_OLDNODE) && nmd < MAX_MD) {
                                Md& m = md[nmd++]; mem_zero(&m, sizeof(m));
                                if (rec.code == dxil::MD_STR) m.kind = 1;
                                else if (rec.code == dxil::MD_VAL) { m.kind = 2; m.vid = rec.n >= 2 ? uint32_t(rec.ops[1]) : 0; }
                                else if (rec.code != dxil::MD_LOC) { m.kind = 3; for (uint32_t i = 0; i < rec.n && m.n < MAX_MDOPS; ++i) m.ops[m.n++] = uint32_t(rec.ops[i]); }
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
                val[nval++] = {V_GLOB, 0, rec.n ? uint16_t(rec.ops[0]) : uint16_t(0), 0};
            } else if (rec.code == dxil::MOD_FN && rec.n >= 3) {
                if (nfn >= MAX_FUNCS || nval >= MAX_VALS) return GPUSC_ERR_OUT_OF_SCRATCH;
                uint16_t ft = uint16_t(rec.ops[0]);
                if (ver == 0 && ft < nty && ty[ft].kind == T_PTR) ft = uint16_t(ty[ft].sub);
                fn[nfn] = {ft, uint16_t(nval), uint8_t(rec.ops[2] != 0), 0};
                val[nval++] = {V_FN, 0, ft, nfn++};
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
        if (nt[1] != 1u || nt[2] != 1u) return GPUSC_ERR_UNSUPPORTED_OP;

        uint32_t cls_cnt[4] = {};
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
                    if (++cls_cnt[cls] > 1u || r.space || r.reg || r.rsize != 1u) return GPUSC_ERR_UNSUPPORTED_OP;
                    if (cls == dxil::RES_CBV) { r.kind = dxil::RK_CB; r.stride = (it->n >= 7 && md_u32(it->ops[6], t)) ? t : 256u; }
                    else if (cls == dxil::RES_SRV || cls == dxil::RES_UAV) {
                        if (it->n >= 7 && md_u32(it->ops[6], t)) r.kind = uint8_t(t);
                        r.stride = 4u; uint32_t ei = (cls == dxil::RES_SRV) ? 8u : 10u;
                        if (const Md* ex = (it->n > ei ? md_node(it->ops[ei]) : nullptr))
                            for (uint32_t p = 0; p + 1 < ex->n; p += 2) { uint32_t tg = 0, tv = 0; if (md_u32(ex->ops[p], tg) && md_u32(ex->ops[p + 1], tv) && tg == 1u && tv) r.stride = tv; }
                    }
                }
            }
        }
        if (!nfb) return GPUSC_ERR_BAD_BITCODE;
        uint32_t chosen = 0; for (uint32_t i = 0; i < nfb; ++i) if (int32_t(fb_fn[i]) == ep_fn) chosen = i;

        bs.pos = fb_pos[chosen]; load_bi(dxil::BLK_FUNC, ab_cur);
        nbb = ninst = 0; bb_barrier = 0;
        uint32_t cbb = 0; bool bbs = false, fn_end = false;
        uint16_t i1_ty = 0xFFFEu; for (uint32_t t = 0; t < nty; ++t) if (ty[t].kind == T_INT && ty[t].bw == 1) { i1_ty = uint16_t(t); break; }

        while (bs.next(fb_aw[chosen], ab_cur, k, rec)) {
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

            Inst& in = inst[ninst]; mem_zero(&in, sizeof(in)); in.bb = uint16_t(cbb); in.vid = 0xFFFFu;
            uint32_t cv = nval; bool pv = false, term = false;
            auto rel = [&](uint64_t o, uint32_t& out) -> bool { int64_t id = int64_t(cv) - int64_t(o); if (id < 0 || id >= int64_t(MAX_VALS)) return false; out = uint32_t(id); return true; };
            auto rel1 = [&](uint32_t& oi, uint32_t& out) -> bool { if (oi >= rec.n || !rel(rec.ops[oi++], out)) return false; if (out >= nval && oi < rec.n) oi++; return true; };

            switch (rec.code) {
                case dxil::FN_BINOP: case dxil::FN_CMP2: {
                    uint32_t oi = 0, a, b; if (!rel1(oi, a) || oi + 1 >= rec.n || !rel(rec.ops[oi++], b)) return GPUSC_ERR_BAD_BITCODE;
                    bool is_b = (rec.code == dxil::FN_BINOP);
                    in.kind = is_b ? I_BINOP : I_CMP; in.op = uint8_t(rec.ops[oi]);
                    if (is_b && oi + 1 < rec.n) in.fmf = uint8_t(rec.ops[oi + 1]);
                    in.ty = is_b ? (a < nval ? val[a].ty : 0) : i1_ty; in.ops[0] = a; in.ops[1] = b; in.n = 2; pv = true; break;
                }
                case dxil::FN_CAST: {
                    uint32_t oi = 0, a; if (!rel1(oi, a) || oi + 1 >= rec.n) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_CAST; in.ty = uint16_t(rec.ops[oi++]); in.op = uint8_t(rec.ops[oi]); in.ops[0] = a; in.n = 1; pv = true; break;
                }
                case dxil::FN_VSEL: {
                    uint32_t oi = 0, tv, fv, c; if (!rel1(oi, tv) || oi + 1 >= rec.n || !rel(rec.ops[oi++], fv) || !rel(rec.ops[oi++], c)) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_SEL; in.ty = tv < nval ? val[tv].ty : 0; in.ops[0] = c; in.ops[1] = tv; in.ops[2] = fv; in.n = 3; pv = true; break;
                }
                case dxil::FN_CALL: {
                    if (rec.n < 3) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t oi = (rec.ops[1] & (1u << 15)) ? 3u : 2u, cal;
                    if (oi >= rec.n || !rel(rec.ops[oi++], cal) || cal >= nval || val[cal].kind != V_FN) return GPUSC_ERR_BAD_BITCODE;
                    uint16_t fi = uint16_t(val[cal].lo), ft = fn[fi].ty, rt = (ft < nty && ty[ft].kind == T_FN) ? uint16_t(ty[ft].sub) : 0;
                    in.kind = I_CALL; in.ty = rt; in.fn = fi;
                    while (oi < rec.n) { if (in.n >= MAX_IOPS) return GPUSC_ERR_OUT_OF_SCRATCH; if (!rel(rec.ops[oi++], in.ops[in.n++])) return GPUSC_ERR_BAD_BITCODE; }
                    if (fn[fi].dxop && in.n >= 2 && cint(in.ops[0]) == dxil::OP_BARRIER && (cint(in.ops[1]) & 1u)) bb_barrier |= (1ull << cbb);
                    pv = (rt < nty && ty[rt].kind != T_VOID); break;
                }
                case dxil::FN_EXTVAL: {
                    if (rec.n < 2) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t a, idx = uint32_t(rec.ops[1]); if (!rel(rec.ops[0], a)) return GPUSC_ERR_BAD_BITCODE;
                    if (idx >= 4u) { err_det = dxil::FN_EXTVAL; return GPUSC_ERR_UNSUPPORTED_OP; }
                    uint16_t et = 0;
                    if (a < nval && val[a].ty < nty) { const Type& at = ty[val[a].ty]; et = (at.kind == T_STRUCT && idx < at.n) ? at.f[idx] : (at.kind == T_ARR ? uint16_t(at.sub) : 0); }
                    in.kind = I_EXTVAL; in.ty = et; in.ops[0] = a; in.ops[1] = idx; in.n = 2;
                    pv = true; break;
                }
                case dxil::FN_PHI: {
                    if (!rec.n) return GPUSC_ERR_BAD_BITCODE;
                    in.kind = I_PHI; in.ty = uint16_t(rec.ops[0]);
                    for (uint32_t i = 1; i + 1 < rec.n; i += 2) {
                        if (in.n >= MAX_PHI) return GPUSC_ERR_OUT_OF_SCRATCH;
                        int64_t id = int64_t(cv) - sign_rot(rec.ops[i]); if (id < 0 || id >= int64_t(MAX_VALS)) return GPUSC_ERR_BAD_BITCODE;
                        in.ops[in.n] = uint32_t(id); in.pbbs[in.n++] = uint16_t(rec.ops[i + 1]);
                    }
                    pv = true; break;
                }
                case dxil::FN_BR:
                    if (rec.n == 1) { in.kind = I_BR; in.ops[0] = uint32_t(rec.ops[0]); in.n = 1; }
                    else if (rec.n >= 3) { in.kind = I_BRC; in.ops[0] = uint32_t(rec.ops[0]); in.ops[1] = uint32_t(rec.ops[1]); if (!rel(rec.ops[2], in.ops[2])) return GPUSC_ERR_BAD_BITCODE; in.n = 3; }
                    else return GPUSC_ERR_BAD_BITCODE;
                    term = true; break;
                case dxil::FN_SWITCH: {
                    if (rec.n < 3) return GPUSC_ERR_BAD_BITCODE;
                    uint32_t nc = (rec.n - 3u) / 2u; if (nc > MAX_PHI || 2u + nc > MAX_IOPS) { err_det = rec.code; return GPUSC_ERR_UNSUPPORTED_OP; }
                    in.kind = I_SW; in.ty = uint16_t(rec.ops[0]); if (!rel(rec.ops[1], in.ops[0])) return GPUSC_ERR_BAD_BITCODE;
                    in.ops[1] = uint32_t(rec.ops[2]);
                    for (uint32_t c = 0; c < nc; ++c) { in.ops[2 + c] = uint32_t(rec.ops[3 + c * 2]); in.pbbs[c] = uint16_t(rec.ops[4 + c * 2]); }
                    in.n = uint8_t(2 + nc); term = true; break;
                }
                case dxil::FN_RET:     in.kind = I_RET; term = true; break;
                case dxil::FN_UNREACH: in.kind = I_UNREACH; term = true; break;
                default: err_det = rec.code; return GPUSC_ERR_UNSUPPORTED_OP;
            }
            if (pv && bad_scalar_ty(in.ty)) { err_det = in.ty; return GPUSC_ERR_UNSUPPORTED_OP; }
            uint32_t ii = ninst++; bb[cbb].n++;
            if (pv) { if (nval >= MAX_VALS) return GPUSC_ERR_OUT_OF_SCRATCH; in.vid = uint16_t(nval); val[nval++] = {V_INST, 0, in.ty, ii}; }
            if (term) { cbb++; bbs = false; }
        }
        if (!fn_end || bs.err || cbb != nbb || !nbb) return GPUSC_ERR_BAD_BITCODE;

        for (uint32_t b = 0; b < nbb; ++b) {
            if (!bb[b].n) return GPUSC_ERR_BAD_BITCODE;
            uint32_t s = bb[b].first, e = s + bb[b].n, np = 0;
            for (uint32_t i = s; i < e; ++i) {
                const Inst& in = inst[i];
                if (in.kind == I_PHI) { if (++np > MAX_PHI) return GPUSC_ERR_OUT_OF_SCRATCH; for (uint32_t k = 0; k < in.n; ++k) if (in.ops[k] >= nval || in.pbbs[k] >= nbb) return GPUSC_ERR_BAD_BITCODE; }
                else if (in.kind >= I_BINOP && in.kind <= I_CALL) { for (uint32_t k = 0; k < in.n; ++k) if (in.ops[k] >= nval) return GPUSC_ERR_BAD_BITCODE; }
                else if (in.kind == I_EXTVAL && in.ops[0] >= nval) return GPUSC_ERR_BAD_BITCODE;
                else if (in.kind == I_BR && in.ops[0] >= nbb) return GPUSC_ERR_BAD_BITCODE;
                else if (in.kind == I_BRC && (in.ops[0] >= nbb || in.ops[1] >= nbb || in.ops[2] >= nval)) return GPUSC_ERR_BAD_BITCODE;
                else if (in.kind == I_SW) {
                    if (in.ops[0] >= nval || in.ops[1] >= nbb) return GPUSC_ERR_BAD_BITCODE;
                    for (uint32_t c = 0; c + 2 < in.n; ++c) if (in.ops[2 + c] >= nval || in.pbbs[c] >= nbb) return GPUSC_ERR_BAD_BITCODE;
                }
            }
            succ[b] = 0; const Inst& t = inst[e - 1];
            if (t.kind == I_BR) succ[b] |= 1ull << t.ops[0];
            else if (t.kind == I_BRC) succ[b] |= (1ull << t.ops[0]) | (1ull << t.ops[1]);
            else if (t.kind == I_SW) { succ[b] |= 1ull << t.ops[1]; for (uint32_t c = 0; c + 2 < t.n; ++c) succ[b] |= 1ull << t.pbbs[c]; }
        }
        uint8_t stk[MAX_BBS], post[MAX_BBS], rpos[MAX_BBS]; uint64_t rem[MAX_BBS], vis = 1ull; uint32_t pn = 0; int32_t sp = 0;
        stk[0] = 0; rem[0] = succ[0];
        while (sp >= 0) {
            if (rem[sp]) { uint32_t nx = ctz64(rem[sp]); rem[sp] &= rem[sp] - 1ull; if (nx < nbb && !(vis & (1ull << nx))) { vis |= 1ull << nx; stk[++sp] = uint8_t(nx); rem[sp] = succ[nx]; } }
            else post[pn++] = stk[sp--];
        }
        rpo_n = 0; for (uint32_t i = 0; i < MAX_BBS; ++i) rpos[i] = 255;
        for (uint32_t i = 0; i < pn; ++i) { rpo[rpo_n] = post[pn - 1u - i]; rpos[rpo[rpo_n]] = uint8_t(rpo_n); rpo_n++; }
        has_backedge = false;
        for (uint32_t i = 0; i < rpo_n; ++i) for (uint64_t sm = succ[rpo[i]]; sm; sm &= sm - 1ull) if (rpos[ctz64(sm)] <= i) has_backedge = true;
        return GPUSC_OK;
    }

    HD_FAST bool is_skipped(uint32_t ii) const { return (fma_skip[ii >> 4] & (1u << (ii & 15u))) != 0; }
    HD_FAST void mark_skip(uint32_t ii)        { fma_skip[ii >> 4] |= uint16_t(1u << (ii & 15u)); }
    HD_FAST bool is_hoistable_cb(const Inst& in, uint32_t cb_max) const {
        return in.kind == I_CALL && in.n >= 3 && in.fn < nfn && fn[in.fn].dxop &&
               cint(in.ops[0]) == dxil::OP_CBUF_LEGACY && is_const(in.ops[2]) && cint(in.ops[2]) < cb_max;
    }

    HD bool alloc_regs(uint32_t first_r, uint32_t lim_r, uint32_t max_tot, bool align4_agg, uint32_t cb_max, uint32_t extra_hw, uint32_t round_m) {
        uint16_t order[MAX_INSTS], last_use[MAX_VALS], dpos[MAX_VALS], rfree[256], bs[MAX_BBS], be[MAX_BBS];
        uint8_t rp[MAX_BBS]; uint32_t nseq = 0, max_phi = 0;
        for (uint32_t i = 0; i < nval; ++i) { last_use[i] = dpos[i] = 0; use_cnt[i] = val[i].reg = 0; }
        for (uint32_t i = 0; i < (MAX_INSTS >> 4); ++i) fma_skip[i] = 0;
        for (uint32_t i = 0; i < MAX_BBS; ++i) rp[i] = 255;

        for (uint32_t ri = 0; ri < rpo_n; ++ri) {
            uint32_t b = rpo[ri], s = bb[b].first, e = s + bb[b].n, np = 0;
            rp[b] = uint8_t(ri); bs[ri] = uint16_t(nseq);
            for (uint32_t i = s; i < e; ++i) { order[nseq++] = uint16_t(i); if (inst[i].kind == I_PHI) np++; }
            be[ri] = uint16_t(nseq - 1); if (np > max_phi) max_phi = np;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            for (uint32_t k = 0; k < in.n; ++k) {
                uint32_t v = in.ops[k];
                if (v < nval) { if (p > last_use[v]) last_use[v] = uint16_t(p); if (use_cnt[v] < 255) use_cnt[v]++; }
            }
            if (in.vid < nval) dpos[in.vid] = is_hoistable_cb(in, cb_max) ? 0 : uint16_t(p);
            if (in.kind == I_EXTVAL && in.vid < nval && in.ops[0] < nval) {
                bool hcb = val[in.ops[0]].kind == V_INST && is_hoistable_cb(inst[val[in.ops[0]].lo], cb_max);
                dpos[in.vid] = hcb ? 0 : dpos[in.ops[0]];
            }
            if (in.kind == I_PHI) for (uint32_t k = 0; k < in.n; ++k) {
                uint8_t pr = rp[in.pbbs[k]]; if (pr == 255) continue;
                if (be[pr] > last_use[in.ops[k]]) last_use[in.ops[k]] = be[pr];
                if (in.vid < nval && be[pr] > last_use[in.vid]) last_use[in.vid] = be[pr];
            }
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = inst[order[p]];
            if (in.kind != I_BINOP || !is_f(in.ty) || (in.op != 0 && in.op != 1) || !(in.fmf & 1u)) continue;
            for (int side = 0; side < 2; ++side) {
                uint32_t mv = in.ops[side];
                if (mv < nval && val[mv].kind == V_INST && use_cnt[mv] == 1u) {
                    uint32_t mi = val[mv].lo; const Inst& fm = inst[mi];
                    if (fm.kind == I_BINOP && fm.op == 2 && is_f(fm.ty) && (fm.fmf & 1u) && fm.bb == in.bb && !is_skipped(mi)) {
                        mark_skip(mi);
                        for (int k = 0; k < 2; ++k) if (fm.ops[k] < nval && p > last_use[fm.ops[k]]) last_use[fm.ops[k]] = uint16_t(p);
                        break;
                    }
                }
            }
        }
        for (bool ch = has_backedge; ch;) {
            ch = false;
            for (uint32_t ri = 0; ri < rpo_n; ++ri)
                for (uint64_t sm = succ[rpo[ri]]; sm; sm &= sm - 1ull) {
                    uint32_t h = rp[ctz64(sm)]; if (h > ri) continue;
                    for (uint32_t v = 0; v < nval; ++v)
                        if (dpos[v] < bs[h] && last_use[v] >= bs[h] && last_use[v] < be[ri]) { last_use[v] = be[ri]; ch = true; }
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
        auto alloc_agg = [&](uint32_t p, uint32_t vid, uint32_t cur_pos, bool hoist, uint32_t cb_base) -> bool {
            if (nagg >= MAX_AGG) return false;
            uint32_t ai = nagg++; agg[ai] = {vid, {0, 0, 0, 0}};
            uint16_t ce[4] = {}; uint32_t fv[4] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
            for (uint32_t q = p + 1; q < nseq; ++q) {
                const Inst& ej = inst[order[q]];
                if (ej.kind == I_EXTVAL && ej.ops[0] == vid && ej.ops[1] < 4u && ej.vid < nval) {
                    uint32_t c = ej.ops[1]; if (fv[c] == 0xFFFFu) fv[c] = ej.vid;
                    uint16_t eu = last_use[ej.vid] > q ? last_use[ej.vid] : uint16_t(q);
                    if (eu > ce[c]) ce[c] = eu;
                }
            }
            if (align4_agg && !hoist && fv[0] != 0xFFFFu && fv[1] != 0xFFFFu && fv[2] != 0xFFFFu && fv[3] != 0xFFFFu) {
                for (uint32_t r = (first_r + 3u) & ~3u; r + 3u < lim_r; r += 4u) {
                    if (rfree[r] <= cur_pos && rfree[r+1] <= cur_pos && rfree[r+2] <= cur_pos && rfree[r+3] <= cur_pos) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            rfree[r+k] = uint16_t((ce[k] < cur_pos ? cur_pos : ce[k]) + 1u);
                            agg[ai].c[k] = uint8_t(r + k); val[fv[k]].reg = uint8_t(r + k);
                        }
                        if (r + 4u > hi) hi = r + 4u;
                        return true;
                    }
                }
            }
            for (uint32_t c = 0; c < 4u; ++c) {
                if (fv[c] == 0xFFFFu) continue;
                uint8_t r = 0;
                if (hoist) {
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
            if (in.vid != 0xFFFFu && is_hoistable_cb(in, cb_max) && !alloc_agg(p, in.vid, 0, true, cint(in.ops[2]) * 4u)) return false;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            uint32_t ii = order[p]; const Inst& in = inst[ii];
            if (in.vid == 0xFFFFu || in.vid >= nval || is_skipped(ii)) continue;
            if (in.kind == I_CALL && in.ty < nty && ty[in.ty].kind == T_STRUCT) {
                if (!is_hoistable_cb(in, cb_max) && !alloc_agg(p, in.vid, p, false, 0)) return false;
                continue;
            }
            if (in.kind == I_EXTVAL) {
                int32_t ai = find_agg(in.ops[0]);
                if (ai >= 0 && in.ops[1] < 4u && agg[ai].c[in.ops[1]]) { val[in.vid].reg = agg[ai].c[in.ops[1]]; continue; }
            }
            if (val[in.vid].reg) continue;
            uint8_t r = grab(p, last_use[in.vid]); if (!r) return false;
            val[in.vid].reg = r;
        }
        phi_base = hi;
        if (phi_base + max_phi > max_tot) return false;
        uint32_t tot = phi_base + max_phi + extra_hw;
        if (round_m > 1u) { tot = (tot + round_m - 1u) & ~(round_m - 1u); if (tot < 16u) tot = 16u; if (tot > 255u) tot = 255u; }
        max_reg = tot;
        return true;
    }

    HD uint32_t gather_phis(uint32_t src_bb, uint32_t dst_bb, uint8_t dr[MAX_PHI], uint32_t svid[MAX_PHI], bool& needs_tmp) const {
        uint32_t s = bb[dst_bb].first, e = s + bb[dst_bb].n, np = 0; needs_tmp = false;
        for (uint32_t i = s; i < e && inst[i].kind == I_PHI; ++i)
            for (uint32_t k = 0; k < inst[i].n; ++k) if (inst[i].pbbs[k] == src_bb) { dr[np] = val[inst[i].vid].reg; svid[np++] = inst[i].ops[k]; break; }
        for (uint32_t i = 0; i < np && !needs_tmp; ++i)
            if (!is_const(svid[i])) for (uint32_t j = 0; j < i; ++j) if (dr[j] == val[svid[i]].reg) { needs_tmp = true; break; }
        return np;
    }
};

} // namespace gpusc
