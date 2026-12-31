#pragma once
#include "dxil_ir.hpp"

namespace gpusc {

struct Rdna3Emitter {
    uint32_t* buf;
    uint32_t  cap, len, phi_base, vcc_vid, ncb, cb_off[128];
    uint8_t   cb_reg[128], use_cnt[MAX_VALS];
    uint16_t  fma_skip[MAX_INSTS >> 4], v_age[128], vcc_age, valu_seq, valu_ready;
    bool      ov;
    GpuscStatus st;

    HD_FAST void w(uint32_t x) { if (len < cap) buf[len++] = x; else ov = true; }
    HD_FAST void w2(uint32_t a, uint32_t b) { w(a); w(b); }
    HD_FAST bool is_skipped(uint32_t ii) const { return (fma_skip[ii >> 4] & (1u << (ii & 15u))) != 0; }
    HD_FAST void mark_skip(uint32_t ii)        { fma_skip[ii >> 4] |= uint16_t(1u << (ii & 15u)); }

    HD_FAST void reset_alu() { valu_ready = uint16_t(valu_seq - 1u); }
    HD_FAST void chk_alu(uint32_t s0, uint32_t s1 = 0, uint32_t s2 = 0) {
        uint32_t d = 99, ss[3] = {s0, s1, s2};
        for (int i = 0; i < 3; ++i) {
            uint32_t s = ss[i];
            uint16_t ag = (s & 0x100u) ? ((s & 0xFFu) < 128u ? v_age[s & 0xFFu] : 0u) : (s == 0x6Au ? vcc_age : 0u);
            if (ag > valu_ready) { uint32_t a = uint32_t(valu_seq - ag); if (a < d) d = a; }
        }
        if (d >= 1u && d <= 4u) { w(0xBF870000u | d); valu_ready = uint16_t(valu_seq - d); }
    }
    HD_FAST void wr_v(uint32_t vd, bool wr_vcc = false) {
        if (vd < 128u) v_age[vd] = valu_seq;
        if (wr_vcc) vcc_age = valu_seq;
        valu_seq++;
    }

    HD_FAST int32_t inline_src(uint32_t imm) const {
        if (imm <= 64u) return int32_t(0x80u + imm);
        int32_t s = int32_t(imm);
        if (s >= -16 && s <= -1) return int32_t(0xC0u - uint32_t(s));
        switch (imm) {
            case 0x3F000000u: return 0xF0; case 0xBF000000u: return 0xF1; case 0x3F800000u: return 0xF2; case 0xBF800000u: return 0xF3;
            case 0x40000000u: return 0xF4; case 0xC0000000u: return 0xF5; case 0x40800000u: return 0xF6; case 0xC0800000u: return 0xF7;
            default: return -1;
        }
    }

    HD_FAST void s_load(uint32_t op, uint32_t sd, uint32_t sbase, uint32_t off) {
        w2(0xF4000000u | (op << 18) | ((sd & 0x7Fu) << 6) | ((sbase >> 1) & 0x3Fu), 0xF8000000u | (off & 0xFFFFFFu));
    }
    HD_FAST void s_wait_lgkm() { w(0xBF89FC07u); }
    HD_FAST void s_wait_vm()   { w(0xBF8903F7u); }
    HD_FAST void s_wait_vs()   { w(0xBC7C0000u); }
    HD_FAST void s_depctr()    { w(0xBF880FFFu); }
    HD_FAST void s_barrier()   { w(0xBFBD0000u); }
    HD_FAST void s_gl0_inv()   { w2(0xE0AC0000u, 0u); }
    HD_FAST void s_endpgm()    { w(0xBFB00000u); }
    HD_FAST void s_and_imm(uint32_t sd, uint32_t s0, uint32_t imm) { w2(0x8B00FF00u | ((sd & 0x7Fu) << 16) | (s0 & 0x7Fu), imm); }
    HD_FAST void s_mov_s(uint32_t sd, uint32_t s0) { if (s0 == 0x6Au) chk_alu(0x6Au); if (sd == 0x6Au) vcc_age = 0; w(0xBE800000u | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu)); }
    HD_FAST void sop2(uint32_t op, uint32_t sd, uint32_t a, uint32_t b) { if (a == 0x6Au || b == 0x6Au) chk_alu(0x6Au); w(0x80000000u | (op << 23) | ((sd & 0x7Fu) << 16) | ((b & 0xFFu) << 8) | (a & 0xFFu)); }
    HD_FAST void go(uint32_t b, uint32_t m) { sop2(0x18, 20 + b, 20 + b, m); }
    HD_FAST uint32_t s_br(uint32_t op) { uint32_t p = len; w(op); return p; }
    HD_FAST void patch_br(uint32_t pos, uint32_t target) { if (!ov && pos < cap) buf[pos] = (buf[pos] & 0xFFFF0000u) | uint16_t(int16_t(int32_t(target) - int32_t(pos) - 1)); }

    HD_FAST void v_mov_imm(uint32_t vd, uint32_t imm) {
        int32_t inl = inline_src(imm);
        if (inl >= 0) w(0x7E000200u | ((vd & 0xFFu) << 17) | uint32_t(inl)); else w2(0x7E0002FFu | ((vd & 0xFFu) << 17), imm);
        wr_v(vd);
    }
    HD_FAST void v_mov_s(uint32_t vd, uint32_t s) { chk_alu(s); w(0x7E000200u | ((vd & 0xFFu) << 17) | (s & 0x7Fu)); wr_v(vd); }
    HD_FAST void vop1(uint32_t op, uint32_t vd, uint32_t vs) { chk_alu(0x100u | vs); w(0x7E000100u | ((vd & 0xFFu) << 17) | ((op & 0xFFu) << 9) | (vs & 0xFFu)); wr_v(vd); }
    HD_FAST void vop1_tr(uint32_t op, uint32_t vd, uint32_t vs) { vop1(op, vd, vs); s_depctr(); if (vd < 128u) v_age[vd] = 0; }
    HD_FAST void vop2_s0(uint32_t op, uint32_t vd, uint32_t src0, uint32_t vs1) { chk_alu(src0, 0x100u | vs1); w((op << 25) | ((vd & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); wr_v(vd); }
    HD_FAST void vop2(uint32_t op, uint32_t vd, uint32_t vs0, uint32_t vs1) { vop2_s0(op, vd, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void vop3(uint32_t op10, uint32_t vd, uint32_t s0, uint32_t s1, uint32_t s2 = 0, uint32_t sd = 0, uint32_t w1_hi = 0) {
        chk_alu(s0, s1, s2);
        w2(0xD4000000u | (op10 << 16) | ((sd & 0x7Fu) << 8) | (vd & 0xFFu), w1_hi | ((s2 & 0x1FFu) << 18) | ((s1 & 0x1FFu) << 9) | (s0 & 0x1FFu));
        wr_v(vd, sd == 0x6Au);
    }
    HD_FAST void vcmp_s0(uint32_t op8, uint32_t src0, uint32_t vs1) { chk_alu(src0, 0x100u | vs1); w(0x7C000000u | ((op8 & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); vcc_age = valu_seq++; }
    HD_FAST void vcmp(uint32_t op8, uint32_t vs0, uint32_t vs1) { vcmp_s0(op8, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void v_mov(uint32_t vd, uint32_t vs) { if (vd != vs) vop1(0x01, vd, vs); }
    HD_FAST void v_mul_lo_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32C, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_mul_hi_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32D, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_fma_f32(uint32_t vd, uint32_t a, uint32_t b, uint32_t c, uint32_t neg = 0) { vop3(0x213, vd, 0x100u + a, 0x100u + b, 0x100u + c, 0, neg); }
    HD_FAST void v_cndmask(uint32_t vd, uint32_t vf, uint32_t vt) { vop3(0x101, vd, 0x100u + vf, 0x100u + vt, 0x6Au); }
    HD_FAST void g_load(uint32_t vd, uint32_t va, uint32_t off = 0)  { w2(0xDC520000u | (off & 0x1FFFu), ((vd & 0xFFu) << 24) | 0x007C0000u | (va & 0xFFu)); }
    HD_FAST void g_store(uint32_t va, uint32_t vd, uint32_t off = 0) { w2(0xDC6A0000u | (off & 0x1FFFu), 0x007C0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu)); }
    HD_FAST void g_load128(uint32_t vd, uint32_t va)  { w2(0xDC5E0000u, ((vd & 0xFFu) << 24) | 0x007C0000u | (va & 0xFFu)); }
    HD_FAST void g_store128(uint32_t va, uint32_t vd) { w2(0xDC760000u, 0x007C0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu)); }

    HD_FAST void addr64(uint32_t sbase, uint32_t wreg) { vop2_s0(0x18, 4, 0x82u, wreg); vop3(0x300, 4, sbase, 0x104u, 0, 0x6Au); vop3(0x120, 5, sbase + 1, 0x80u, 0x6Au, 0x7Cu); }
    HD_FAST uint32_t load_v(const IrState& ir, uint32_t vid, uint32_t tmp) { if (ir.is_const(vid)) { v_mov_imm(tmp, ir.cbits(vid)); return tmp; } return ir.val[vid].reg; }
    HD_FAST int32_t try_src0(const IrState& ir, uint32_t vid) const { return ir.is_const(vid) ? inline_src(ir.cbits(vid)) : int32_t(0x100u | ir.val[vid].reg); }
    HD_FAST bool is_hoistable_cb(const IrState& ir, const Inst& in) const {
        return in.kind == I_CALL && in.n >= 3 && in.fn < ir.nfn && ir.fn[in.fn].dxop &&
               ir.cint(in.ops[0]) == dxil::OP_CBUF_LEGACY && ir.is_const(in.ops[2]) && ir.cint(in.ops[2]) < 0x80000u;
    }

    HD bool alloc_regs(IrState& ir) {
        uint16_t order[MAX_INSTS], last_use[MAX_VALS], dpos[MAX_VALS], rfree[118], bs[MAX_BBS], be[MAX_BBS];
        uint8_t rp[MAX_BBS]; uint32_t nseq = 0, max_phi = 0;
        for (uint32_t i = 0; i < ir.nval; ++i) { last_use[i] = dpos[i] = 0; use_cnt[i] = ir.val[i].reg = 0; }
        for (uint32_t i = 0; i < (MAX_INSTS >> 4); ++i) fma_skip[i] = 0;
        for (uint32_t i = 0; i < MAX_BBS; ++i) rp[i] = 255;

        for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
            uint32_t b = ir.rpo[ri], s = ir.bb[b].first, e = s + ir.bb[b].n, np = 0;
            rp[b] = uint8_t(ri); bs[ri] = uint16_t(nseq);
            for (uint32_t i = s; i < e; ++i) { order[nseq++] = uint16_t(i); if (ir.inst[i].kind == I_PHI) np++; }
            be[ri] = uint16_t(nseq - 1); if (np > max_phi) max_phi = np;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = ir.inst[order[p]];
            for (uint32_t k = 0; k < in.n; ++k) {
                uint32_t v = in.ops[k];
                if (v < ir.nval) { if (p > last_use[v]) last_use[v] = uint16_t(p); if (use_cnt[v] < 255) use_cnt[v]++; }
            }
            if (in.vid < ir.nval) dpos[in.vid] = is_hoistable_cb(ir, in) ? 0 : uint16_t(p);
            if (in.kind == I_EXTVAL && in.vid < ir.nval && in.ops[0] < ir.nval) {
                bool hcb = ir.val[in.ops[0]].kind == V_INST && is_hoistable_cb(ir, ir.inst[ir.val[in.ops[0]].lo]);
                dpos[in.vid] = hcb ? 0 : dpos[in.ops[0]];
            }
            if (in.kind == I_PHI) for (uint32_t k = 0; k < in.n; ++k) {
                uint8_t pr = rp[in.pbbs[k]]; if (pr == 255) continue;
                if (be[pr] > last_use[in.ops[k]]) last_use[in.ops[k]] = be[pr];
                if (in.vid < ir.nval && be[pr] > last_use[in.vid]) last_use[in.vid] = be[pr];
            }
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = ir.inst[order[p]];
            if (in.kind != I_BINOP || !ir.is_f(in.ty) || (in.op != 0 && in.op != 1) || !(in.fmf & 1u)) continue;
            for (int side = 0; side < 2; ++side) {
                uint32_t mv = in.ops[side];
                if (mv < ir.nval && ir.val[mv].kind == V_INST && use_cnt[mv] == 1u) {
                    uint32_t mi = ir.val[mv].lo; const Inst& fm = ir.inst[mi];
                    if (fm.kind == I_BINOP && fm.op == 2 && ir.is_f(fm.ty) && (fm.fmf & 1u) && fm.bb == in.bb && !is_skipped(mi)) {
                        mark_skip(mi);
                        for (int k = 0; k < 2; ++k) if (fm.ops[k] < ir.nval && p > last_use[fm.ops[k]]) last_use[fm.ops[k]] = uint16_t(p);
                        break;
                    }
                }
            }
        }
        for (bool ch = ir.has_backedge; ch;) {
            ch = false;
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri)
                for (uint64_t sm = ir.succ[ir.rpo[ri]]; sm; sm &= sm - 1ull) {
                    uint32_t h = rp[ctz64(sm)]; if (h > ri) continue;
                    for (uint32_t v = 0; v < ir.nval; ++v)
                        if (dpos[v] < bs[h] && last_use[v] >= bs[h] && last_use[v] < be[ri]) { last_use[v] = be[ri]; ch = true; }
                }
        }

        ir.nagg = ncb = 0; for (uint32_t r = 0; r < 118; ++r) rfree[r] = 0;
        uint32_t hi = 8;
        auto grab = [&](uint32_t cur, uint32_t end_u) -> uint8_t {
            if (end_u < cur) end_u = cur;
            for (uint32_t r = 8; r < 116; ++r)
                if (rfree[r] <= cur) { rfree[r] = uint16_t(end_u + 1u); if (r + 1u > hi) hi = r + 1u; return uint8_t(r); }
            return 0;
        };
        auto alloc_agg = [&](uint32_t p, uint32_t vid, uint32_t cur_pos, bool hoist, uint32_t cb_base) -> bool {
            if (ir.nagg >= MAX_AGG) return false;
            uint32_t ai = ir.nagg++; ir.agg[ai] = {vid, {0, 0, 0, 0}, {0, 0, 0, 0}};
            uint16_t ce[4] = {}; uint32_t fv[4] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
            for (uint32_t q = p + 1; q < nseq; ++q) {
                const Inst& ej = ir.inst[order[q]];
                if (ej.kind == I_EXTVAL && ej.ops[0] == vid && ej.ops[1] < 4u && ej.vid < ir.nval) {
                    uint32_t c = ej.ops[1]; if (fv[c] == 0xFFFFu) fv[c] = ej.vid;
                    uint16_t eu = last_use[ej.vid] > q ? last_use[ej.vid] : uint16_t(q);
                    if (eu > ce[c]) ce[c] = eu;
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
                ir.agg[ai].c[c] = r; ir.val[fv[c]].reg = r;
            }
            return true;
        };

        for (uint32_t p = 0; p < nseq; ++p) {
            const Inst& in = ir.inst[order[p]];
            if (in.vid != 0xFFFFu && is_hoistable_cb(ir, in) && !alloc_agg(p, in.vid, 0, true, ir.cint(in.ops[2]) * 4u)) return false;
        }
        for (uint32_t p = 0; p < nseq; ++p) {
            uint32_t ii = order[p]; const Inst& in = ir.inst[ii];
            if (in.vid == 0xFFFFu || in.vid >= ir.nval || is_skipped(ii)) continue;
            if (in.kind == I_CALL && in.ty < ir.nty && ir.ty[in.ty].kind == T_STRUCT) {
                if (!is_hoistable_cb(ir, in) && !alloc_agg(p, in.vid, p, false, 0)) return false;
                continue;
            }
            if (in.kind == I_EXTVAL) {
                int32_t ai = ir.find_agg(in.ops[0]);
                if (ai >= 0 && in.ops[1] < 4u && ir.agg[ai].c[in.ops[1]]) { ir.val[in.vid].reg = ir.agg[ai].c[in.ops[1]]; continue; }
            }
            if (ir.val[in.vid].reg) continue;
            uint8_t r = grab(p, last_use[in.vid]); if (!r) return false;
            ir.val[in.vid].reg = r;
        }
        phi_base = hi;
        if (phi_base + max_phi > 128u) return false;
        ir.max_reg = phi_base + max_phi; return true;
    }

    HD uint32_t buf_widx(const IrState& ir, const Res& r, uint32_t iv, uint32_t ov_v) {
        uint32_t idx = load_v(ir, iv, 6);
        if (r.kind == dxil::RK_RAW) { vop2_s0(0x19, 6, 0x82u, idx); return 6; }
        uint32_t sw = (r.stride >> 2) ? (r.stride >> 2) : 1u;
        if (sw != 1u) {
            if ((sw & (sw - 1u)) == 0u) { uint32_t sh = 0; while ((1u << sh) < sw) sh++; vop2_s0(0x18, 6, 0x80u + sh, idx); }
            else { v_mov_imm(1, sw); v_mul_lo_u32(6, idx, 1); }
        } else v_mov(6, idx);
        if (!ir.is_const(ov_v) || ir.cint(ov_v) != 0u) { vop2_s0(0x19, 7, 0x82u, load_v(ir, ov_v, 7)); vop2(0x25, 6, 6, 7); }
        return 6;
    }

    HD void emit_atan(uint32_t vd, uint32_t vs) {
        v_mov(4, vs); v_mov_imm(1, 0x7FFFFFFFu); vop2(0x1B, 6, 4, 1);
        vcmp_s0(0x11, 0xF2u, 6); vop1_tr(0x2A, 7, 6); v_cndmask(6, 6, 7); vop2(0x08, 7, 6, 6);
        static constexpr uint32_t C[6] = {0xBC40075Au, 0x3D57AA85u, 0xBDEE6F12u, 0x3E46308Bu, 0xBEAA4EB9u, 0x3F7FFE82u};
        v_mov_imm(2, C[0]); for (int i = 1; i < 6; ++i) { v_mov_imm(1, C[i]); v_fma_f32(2, 2, 7, 1); }
        vop2(0x08, 2, 2, 6); v_mov_imm(1, 0x3FC90FDBu); vop2(0x04, 1, 1, 2); v_cndmask(2, 2, 1);
        v_mov_imm(1, 0x80000000u); vop2(0x1B, 1, 4, 1); vop2(0x1C, vd, 2, 1);
    }

    HD void emit_udiv_rem(uint32_t vd, uint32_t va, uint32_t vb, bool rem) {
        v_mov(4, va); v_mov(5, vb);
        vop1(0x06, 6, 5); vop1_tr(0x2A, 6, 6); v_mov_imm(1, 0x4F7FFFFEu); vop2(0x08, 6, 6, 1); vop1(0x07, 6, 6);
        v_mul_lo_u32(7, 5, 6); vop2_s0(0x26, 7, 0x80u, 7); v_mul_hi_u32(1, 6, 7); vop2(0x25, 6, 6, 1);
        v_mul_hi_u32(6, 4, 6); v_mul_lo_u32(7, 6, 5); vop2(0x26, 7, 4, 7);
        for (int c = 0; c < 2; ++c) { vcmp(0x4E, 7, 5); vop2_s0(0x25, 1, 0x81u, 6); v_cndmask(6, 6, 1); vop2(0x26, 1, 7, 5); v_cndmask(7, 7, 1); }
        v_mov(vd, rem ? 7 : 6);
    }

    HD void emit_sdiv_rem(uint32_t vd, uint32_t va, uint32_t vb, bool rem) {
        v_mov(4, va); v_mov(5, vb);
        if (!rem) { vop2(0x1D, 1, 4, 5); vcmp_s0(0x44, 0x80u, 1); } else vcmp_s0(0x44, 0x80u, 4);
        s_mov_s(19, 0x6Au);
        vop2_s0(0x1A, 2, 0x9Fu, 4); vop2(0x1D, 4, 4, 2); vop2(0x26, 4, 4, 2);
        vop2_s0(0x1A, 2, 0x9Fu, 5); vop2(0x1D, 5, 5, 2); vop2(0x26, 5, 5, 2);
        emit_udiv_rem(vd, 4, 5, rem);
        vop2_s0(0x26, 1, 0x80u, vd); s_mov_s(0x6Au, 19); v_cndmask(vd, vd, 1);
    }

    HD_STAGE void emit_call(IrState& ir, const Inst& in) {
        if (!in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = 0xF000u | in.fn; return; }
        uint32_t op = ir.cint(in.ops[0]), vd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0;

        if (op >= dxil::OP_EXP && op <= dxil::OP_FBSHI && op != dxil::OP_CNTB) {
            static constexpr uint8_t U1[14] = {0xA5,0x20,0xA7,0xB3,0xAE,0x23,0x24,0x22,0x21,0x38,0,0x3A,0x39,0x3B};
            uint8_t enc = U1[op - dxil::OP_EXP]; uint32_t a = load_v(ir, in.ops[1], 1);
            if (enc & 0x80u) vop1_tr(enc & 0x7Fu, vd, a); else vop1(enc, vd, a);
            return;
        }
        switch (op) {
            case dxil::OP_CREATE_HANDLE: st = ir.bind_handle(in); break;
            case dxil::OP_TID:  if (ir.cint(in.ops[1])) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; } else v_mov(vd, 3); break;
            case dxil::OP_GID:  if (ir.cint(in.ops[1])) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; } else v_mov_s(vd, 15); break;
            case dxil::OP_GTID: if (ir.cint(in.ops[1])) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; } else v_mov(vd, 0); break;
            case dxil::OP_FTID: v_mov(vd, 0); break;
            case dxil::OP_CBUF_LEGACY: case dxil::OP_BUF_LOAD: case dxil::OP_RAW_LOAD: {
                bool is_cb = (op == dxil::OP_CBUF_LEGACY);
                int32_t ri = (in.n >= (is_cb ? 3u : 4u)) ? ir.find_hdl(in.ops[1]) : -1, ai = ir.find_agg(in.vid);
                if (ri < 0 || ai < 0 || (!is_cb && ir.res[ri].kind != dxil::RK_STRUCT && ir.res[ri].kind != dxil::RK_RAW)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (is_hoistable_cb(ir, in)) break;
                const uint8_t* c = ir.agg[ai].c;
                uint32_t sbase = is_cb ? 4u : ((ir.res[ri].cls == dxil::RES_UAV) ? 8u : 6u);
                uint32_t bw = is_cb ? (vop2_s0(0x18, 6, 0x82u, load_v(ir, in.ops[2], 6)), 6u) : buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]);
                addr64(sbase, bw);
                if (c[0] && c[1] == c[0] + 1u && c[2] == c[0] + 2u && c[3] == c[0] + 3u) { g_load128(c[0], 4); s_wait_vm(); }
                else { bool any = false; for (uint32_t k = 0; k < 4; ++k) if (c[k]) { g_load(c[k], 4, k * 4u); any = true; } if (any) s_wait_vm(); }
                break;
            }
            case dxil::OP_BUF_STORE: case dxil::OP_RAW_STORE: {
                int32_t ri = (in.n >= 9) ? ir.find_hdl(in.ops[1]) : -1;
                if (ri < 0 || (ir.res[ri].kind != dxil::RK_STRUCT && ir.res[ri].kind != dxil::RK_RAW)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t bw = buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]), m = ir.cint(in.ops[8]);
                addr64(8, bw);
                if (m == 0xFu && !ir.is_const(in.ops[4]) && !ir.is_const(in.ops[5]) && !ir.is_const(in.ops[6]) && !ir.is_const(in.ops[7])) {
                    uint32_t r0 = ir.val[in.ops[4]].reg;
                    if (ir.val[in.ops[5]].reg == r0 + 1u && ir.val[in.ops[6]].reg == r0 + 2u && ir.val[in.ops[7]].reg == r0 + 3u) { g_store128(4, r0); break; }
                }
                for (uint32_t k = 0; k < 4; ++k) if (m & (1u << k)) g_store(4, load_v(ir, in.ops[4 + k], 7), k * 4u);
                break;
            }
            case dxil::OP_ATOMIC: case dxil::OP_CMPXCHG: {
                int32_t ri = (in.n >= 7) ? ir.find_hdl(in.ops[1]) : -1;
                if (ri < 0) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (op == dxil::OP_CMPXCHG) {
                    addr64(8, buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]));
                    v_mov(6, load_v(ir, in.ops[6], 1)); v_mov(7, load_v(ir, in.ops[5], 2));
                    w2(0xDCD24000u, (((vd ? vd : 1u) & 0xFFu) << 24) | 0x007C0604u);
                } else {
                    static constexpr uint32_t AOP[9] = {0xDCD64000u,0xDCF24000u,0xDCF64000u,0xDCFA4000u,0xDCE24000u,0xDCEA4000u,0xDCE64000u,0xDCEE4000u,0xDCCE4000u};
                    uint32_t aop = ir.cint(in.ops[2]); if (aop >= 9u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                    addr64(8, buf_widx(ir, ir.res[ri], in.ops[3], in.ops[4]));
                    uint32_t vv = load_v(ir, in.ops[6], 7);
                    w2(AOP[aop], (((vd ? vd : 1u) & 0xFFu) << 24) | 0x007C0000u | ((vv & 0xFFu) << 8) | 4u);
                }
                s_wait_vm(); break;
            }
            case dxil::OP_BARRIER: s_wait_vs(); s_wait_vm(); s_barrier(); s_gl0_inv(); reset_alu(); break;
            case dxil::OP_FABS:  { uint32_t a = load_v(ir, in.ops[1], 1); v_mov_imm(2, 0x7FFFFFFFu); vop2(0x1B, vd, a, 2); break; }
            case dxil::OP_SAT:   { uint32_t a = load_v(ir, in.ops[1], 1); vop2_s0(0x10, vd, 0x80u, a); vop2_s0(0x0F, vd, 0xF2u, vd); break; }
            case dxil::OP_SIN: case dxil::OP_COS: { uint32_t a = load_v(ir, in.ops[1], 1); v_mov_imm(2, 0x3E22F983u); vop2(0x08, 1, a, 2); vop1(0x20, 1, 1); vop1_tr(op == dxil::OP_SIN ? 0x35u : 0x36u, vd, 1); break; }
            case dxil::OP_TAN:   { uint32_t a = load_v(ir, in.ops[1], 1); v_mov_imm(2, 0x3E22F983u); vop2(0x08, 1, a, 2); vop1(0x20, 1, 1); vop1_tr(0x35, 6, 1); vop1_tr(0x36, 7, 1); vop1_tr(0x2A, 7, 7); vop2(0x08, vd, 6, 7); break; }
            case dxil::OP_ATAN:  emit_atan(vd, load_v(ir, in.ops[1], 1)); break;
            case dxil::OP_ASIN: case dxil::OP_ACOS: {
                uint32_t a = load_v(ir, in.ops[1], 1);
                vop2(0x08, 6, a, a); vop2_s0(0x04, 6, 0xF2u, 6); v_mov_imm(2, 0x2B8CBCCCu); vop2(0x10, 6, 6, 2); vop1_tr(0x2E, 6, 6); vop2(0x08, 1, a, 6);
                if (op == dxil::OP_ASIN) emit_atan(vd, 1); else { emit_atan(1, 1); v_mov_imm(2, 0x3FC90FDBu); vop2(0x04, vd, 2, 1); }
                break;
            }
            case dxil::OP_CNTB: vop3(0x31E, vd, 0x100u + load_v(ir, in.ops[1], 1), 0x80u); break;
            case dxil::OP_FMIN: case dxil::OP_FMAX: case dxil::OP_IMIN: case dxil::OP_IMAX: case dxil::OP_UMIN: case dxil::OP_UMAX: {
                static constexpr uint8_t M[6] = {0x10, 0x0F, 0x12, 0x11, 0x14, 0x13};
                uint32_t a = load_v(ir, in.ops[1], 1), b = load_v(ir, in.ops[2], 2); vop2(M[op - dxil::OP_FMAX], vd, a, b); break;
            }
            case dxil::OP_FMAD: case dxil::OP_FMA: { uint32_t a = load_v(ir, in.ops[1], 1), b = load_v(ir, in.ops[2], 2), c = load_v(ir, in.ops[3], 6); v_fma_f32(vd, a, b, c); break; }
            case dxil::OP_IMAD: case dxil::OP_UMAD: { uint32_t a = load_v(ir, in.ops[1], 1), b = load_v(ir, in.ops[2], 2); v_mul_lo_u32(1, a, b); uint32_t c = load_v(ir, in.ops[3], 2); vop2(0x25, vd, 1, c); break; }
            case dxil::OP_DOT2: case dxil::OP_DOT3: case dxil::OP_DOT4: {
                uint32_t n = op - dxil::OP_DOT2 + 2u, a = load_v(ir, in.ops[1], 1), b = load_v(ir, in.ops[1 + n], 2); vop2(0x08, vd, a, b);
                for (uint32_t i = 1; i < n; ++i) { a = load_v(ir, in.ops[1 + i], 1); b = load_v(ir, in.ops[1 + n + i], 2); v_fma_f32(vd, a, b, vd); }
                break;
            }
            case dxil::OP_ISNAN: { uint32_t a = load_v(ir, in.ops[1], 1); vcmp(0x18, a, a); vop3(0x101, vd, 0x80u, 0x81u, 0x6Au); break; }
            case dxil::OP_ISINF: case dxil::OP_ISFIN: {
                uint32_t a = load_v(ir, in.ops[1], 1); v_mov_imm(2, 0x7FFFFFFFu); vop2(0x1B, 6, a, 2);
                v_mov_imm(2, 0x7F800000u); vcmp(op == dxil::OP_ISINF ? 0x4Au : 0x49u, 6, 2); vop3(0x101, vd, 0x80u, 0x81u, 0x6Au); break;
            }
            case dxil::OP_BFI: {
                uint32_t wr = load_v(ir, in.ops[1], 1), or_ = load_v(ir, in.ops[2], 2);
                vop2_s0(0x18, 6, 0x81u, wr); vop2_s0(0x26, 6, 0x81u, 6); vop2(0x18, 6, or_, 6);
                uint32_t v3 = load_v(ir, in.ops[3], 7); vop2(0x18, 7, or_, v3);
                uint32_t v4 = load_v(ir, in.ops[4], 1); vop3(0x212, vd, 0x106u, 0x107u, 0x100u + v4); break;
            }
            case dxil::OP_IBFE: case dxil::OP_UBFE: {
                uint32_t a = load_v(ir, in.ops[3], 6), b = load_v(ir, in.ops[2], 2), c = load_v(ir, in.ops[1], 1);
                vop3(op == dxil::OP_IBFE ? 0x211u : 0x210u, vd, 0x100u + a, 0x100u + b, 0x100u + c); break;
            }
            default: st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; break;
        }
    }

    HD void emit_phi_copies(const IrState& ir, uint32_t src_bb, uint32_t dst_bb, uint32_t cond_mode) {
        uint32_t s = ir.bb[dst_bb].first, e = s + ir.bb[dst_bb].n, np = 0, svid[MAX_PHI];
        uint8_t dr[MAX_PHI]; bool needs_tmp = false;
        for (uint32_t i = s; i < e && ir.inst[i].kind == I_PHI; ++i)
            for (uint32_t k = 0; k < ir.inst[i].n; ++k) if (ir.inst[i].pbbs[k] == src_bb) { dr[np] = ir.val[ir.inst[i].vid].reg; svid[np++] = ir.inst[i].ops[k]; break; }
        for (uint32_t i = 0; i < np && !needs_tmp; ++i)
            if (!ir.is_const(svid[i])) for (uint32_t j = 0; j < i; ++j) if (dr[j] == ir.val[svid[i]].reg) { needs_tmp = true; break; }
        if (!needs_tmp) {
            for (uint32_t i = 0; i < np; ++i) {
                if (!cond_mode) { if (ir.is_const(svid[i])) v_mov_imm(dr[i], ir.cbits(svid[i])); else v_mov(dr[i], ir.val[svid[i]].reg); }
                else {
                    int32_t s0 = try_src0(ir, svid[i]);
                    if (s0 >= 0) vop3(0x101, dr[i], cond_mode == 2 ? uint32_t(s0) : (0x100u + dr[i]), cond_mode == 1 ? uint32_t(s0) : (0x100u + dr[i]), 0x6Au);
                    else { uint32_t sr = load_v(ir, svid[i], 1); v_cndmask(dr[i], cond_mode == 1 ? dr[i] : sr, cond_mode == 1 ? sr : dr[i]); }
                }
            }
            return;
        }
        for (uint32_t i = 0; i < np; ++i) v_mov(phi_base + i, load_v(ir, svid[i], phi_base + i));
        for (uint32_t i = 0; i < np; ++i) {
            if (!cond_mode) v_mov(dr[i], phi_base + i);
            else v_cndmask(dr[i], cond_mode == 1 ? dr[i] : (phi_base + i), cond_mode == 1 ? (phi_base + i) : dr[i]);
        }
    }

    HD_STAGE void emit_inst(IrState& ir, uint32_t ii) {
        if (is_skipped(ii)) return;
        const Inst& in = ir.inst[ii];
        uint32_t vd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0, prev_vcc = vcc_vid;
        vcc_vid = 0xFFFFu;

        switch (in.kind) {
            case I_BINOP: {
                if (ir.is_f(in.ty) && (in.op == 0 || in.op == 1) && (in.fmf & 1u)) {
                    for (int side = 0; side < 2; ++side) {
                        uint32_t mv = in.ops[side];
                        if (mv < ir.nval && ir.val[mv].kind == V_INST && is_skipped(ir.val[mv].lo)) {
                            const Inst& fm = ir.inst[ir.val[mv].lo];
                            uint32_t ma = load_v(ir, fm.ops[0], 1), mb = load_v(ir, fm.ops[1], 2), mc = load_v(ir, in.ops[1 - side], 6);
                            v_fma_f32(vd, ma, mb, mc, in.op == 1 ? (side == 0 ? 0x80000000u : 0x20000000u) : 0u); return;
                        }
                    }
                }
                if (ir.is_f(in.ty)) {
                    if (in.op == 0 || in.op == 2) {
                        uint32_t op2 = (in.op == 0) ? 0x03u : 0x08u;
                        int32_t s0 = ir.is_const(in.ops[0]) ? inline_src(ir.cbits(in.ops[0])) : -1;
                        int32_t s1 = ir.is_const(in.ops[1]) ? inline_src(ir.cbits(in.ops[1])) : -1;
                        if (s0 >= 0 && !ir.is_const(in.ops[1]))      vop2_s0(op2, vd, uint32_t(s0), ir.val[in.ops[1]].reg);
                        else if (s1 >= 0 && !ir.is_const(in.ops[0])) vop2_s0(op2, vd, uint32_t(s1), ir.val[in.ops[0]].reg);
                        else { uint32_t a = load_v(ir, in.ops[0], 1), b = load_v(ir, in.ops[1], 2); vop2(op2, vd, a, b); }
                    } else if (in.op == 1) {
                        uint32_t a = load_v(ir, in.ops[0], 1), b = load_v(ir, in.ops[1], 2); vop2(0x04, vd, a, b);
                    } else if (in.op == 3 || in.op == 4) {
                        uint32_t a = load_v(ir, in.ops[0], 1), b = load_v(ir, in.ops[1], 2);
                        v_mov(4, a); v_mov(5, b); vop1_tr(0x2A, 6, 5);
                        v_mov_imm(1, 0x80000000u); vop2(0x1D, 7, 5, 1); v_mov_imm(2, 0x40000000u);
                        v_fma_f32(7, 7, 6, 2); vop2(0x08, 6, 6, 7); vop2(0x08, 6, 4, 6); vop3(0x227, vd, 0x106u, 0x105u, 0x104u);
                    } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                } else {
                    static constexpr uint8_t IOP[13] = {0x25, 0x26, 0, 0, 0, 0, 0, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D};
                    if (in.op == 0 || (in.op >= 7 && in.op <= 12)) {
                        int32_t s1 = ir.is_const(in.ops[1]) ? inline_src(ir.cbits(in.ops[1])) : -1;
                        if (s1 >= 0 && !ir.is_const(in.ops[0])) { vop2_s0(IOP[in.op], vd, uint32_t(s1), ir.val[in.ops[0]].reg); break; }
                    }
                    uint32_t a = load_v(ir, in.ops[0], 1), b = load_v(ir, in.ops[1], 2);
                    if (in.op == 2) v_mul_lo_u32(vd, a, b);
                    else if (in.op == 3 || in.op == 5) emit_udiv_rem(vd, a, b, in.op == 5);
                    else if (in.op == 4 || in.op == 6) emit_sdiv_rem(vd, a, b, in.op == 6);
                    else if (in.op >= 7 && in.op <= 9) vop2(IOP[in.op], vd, b, a);
                    else if (in.op < 13 && IOP[in.op]) vop2(IOP[in.op], vd, a, b);
                    else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                }
                break;
            }
            case I_CAST: {
                uint32_t s = load_v(ir, in.ops[0], 1);
                bool sb = ir.is_b(ir.val[in.ops[0]].ty), db = ir.is_b(in.ty);
                if (in.op >= 3 && in.op <= 6) { static constexpr uint8_t CV[4] = {0x07, 0x08, 0x06, 0x05}; vop1(CV[in.op - 3], vd, s); }
                else if ((in.op == 0 && db) || (in.op == 1 && sb)) vop2_s0(0x1B, vd, 0x81u, s);
                else if (in.op == 2 && sb) vop2_s0(0x26, vd, 0x80u, s);
                else if (in.op == 11) v_mov(vd, s);
                else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                break;
            }
            case I_CMP: {
                uint32_t cop = 0;
                if (in.op < 16u) { static constexpr uint8_t FC[16] = {0x10,0x12,0x14,0x16,0x11,0x13,0x15,0x17,0x18,0x1A,0x1C,0x1E,0x19,0x1B,0x1D,0x1F}; cop = FC[in.op]; }
                else if (in.op >= 32u && in.op <= 41u) { static constexpr uint8_t IC[10] = {0x4A,0x4D,0x4C,0x4E,0x49,0x4B,0x44,0x46,0x41,0x43}; cop = IC[in.op - 32u]; }
                else { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                if (ir.is_const(in.ops[0]) && !ir.is_const(in.ops[1])) {
                    uint32_t bits = ir.cbits(in.ops[0]); int32_t il = inline_src(bits);
                    vcmp_s0(cop, il >= 0 ? uint32_t(il) : 0xFFu, ir.val[in.ops[1]].reg); if (il < 0) w(bits);
                } else if (ir.is_const(in.ops[1]) && !ir.is_const(in.ops[0])) {
                    uint32_t bits = ir.cbits(in.ops[1]); int32_t il = inline_src(bits);
                    vcmp_s0((cop & ~5u) | ((cop & 1u) << 2) | ((cop & 4u) >> 2), il >= 0 ? uint32_t(il) : 0xFFu, ir.val[in.ops[0]].reg); if (il < 0) w(bits);
                } else { uint32_t a = load_v(ir, in.ops[0], 1), b = load_v(ir, in.ops[1], 2); vcmp(cop, a, b); }
                bool fused = (in.vid < MAX_VALS && use_cnt[in.vid] == 1u && ii + 1 < ir.ninst && ir.inst[ii + 1].bb == in.bb) &&
                             ((ir.inst[ii + 1].kind == I_BRC && ir.inst[ii + 1].ops[2] == in.vid) || (ir.inst[ii + 1].kind == I_SEL && ir.inst[ii + 1].ops[0] == in.vid));
                if (fused) vcc_vid = in.vid; else vop3(0x101, vd, 0x80u, 0x81u, 0x6Au);
                break;
            }
            case I_SEL: {
                if (in.ops[0] != prev_vcc) vcmp_s0(0x4D, 0x80u, load_v(ir, in.ops[0], 6));
                uint32_t fv = load_v(ir, in.ops[2], 2), tv = load_v(ir, in.ops[1], 1);
                v_cndmask(vd, fv, tv); break;
            }
            case I_CALL: emit_call(ir, in); break;
            case I_EXTVAL: case I_PHI: break;
            case I_BR: emit_phi_copies(ir, in.bb, in.ops[0], 0); if (ir.nbb > 1) go(in.ops[0], 0x7Eu); break;
            case I_BRC:
                if (in.ops[2] != prev_vcc) vcmp_s0(0x4D, 0x80u, load_v(ir, in.ops[2], 6));
                emit_phi_copies(ir, in.bb, in.ops[0], 1); emit_phi_copies(ir, in.bb, in.ops[1], 2);
                go(in.ops[0], 0x6Au); sop2(0x22, 18, 0x7Eu, 0x6Au); go(in.ops[1], 18); break;
            case I_SW: {
                v_mov(4, load_v(ir, in.ops[0], 6)); s_mov_s(18, 0x7Eu);
                for (uint32_t c = 0; c + 2 < in.n; ++c) {
                    v_mov_imm(7, ir.cint(in.ops[2 + c])); vcmp(0x4A, 4, 7); sop2(0x22, 18, 18, 0x6Au);
                    emit_phi_copies(ir, in.bb, in.pbbs[c], 1); go(in.pbbs[c], 0x6Au);
                }
                s_mov_s(0x6Au, 18); emit_phi_copies(ir, in.bb, in.ops[1], 1); go(in.ops[1], 0x6Au); break;
            }
            case I_RET: case I_UNREACH: if (ir.nbb > 1) sop2(0x22, 16, 16, 0x7Eu); break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; break;
        }
    }

    HD_STAGE GpuscStatus emit(IrState& ir, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint32_t*>(out_bytes);
        cap = out_cap_bytes >> 2; len = 0; ov = false; st = GPUSC_OK; vcc_vid = 0xFFFFu; ir.nhdl = 0;
        if (!alloc_regs(ir)) return GPUSC_ERR_OUT_OF_SCRATCH;
        valu_seq = 1; valu_ready = 0; vcc_age = 0;
        for (uint32_t i = 0; i < ir.max_reg; ++i) v_age[i] = 0;

        s_load(0, 2, 0, 0x24); s_load(2, 4, 0, 0x00); s_load(1, 8, 0, 0x10); s_wait_lgkm();
        s_and_imm(2, 2, 0xFFFFu); v_mov_imm(1, 0x3FFu); vop2(0x1B, 0, 0, 1);
        v_mov_s(1, 15); v_mov_s(2, 2); v_mul_lo_u32(3, 1, 2); vop2(0x25, 3, 3, 0);

        uint8_t pend[4]; uint32_t npend = 0;
        auto flush_cb = [&]() { if (!npend) return; s_wait_lgkm(); for (uint32_t k = 0; k < npend; ++k) v_mov_s(pend[k], 10 + k); npend = 0; };
        for (uint32_t i = 0; i < ncb; ++i) { s_load(0, 10 + npend, 4, cb_off[i] * 4u); pend[npend++] = cb_reg[i]; if (npend == 4u) flush_cb(); }
        flush_cb();

        if (ir.nbb == 1) {
            for (uint32_t i = 0; i < ir.ninst && st == GPUSC_OK; ++i) emit_inst(ir, i);
            s_endpgm();
        } else {
            uint8_t rpos[MAX_BBS]; uint32_t bb_pos[MAX_BBS], back_ri = ir.rpo_n;
            for (uint32_t i = 0; i < MAX_BBS; ++i) { rpos[i] = 255; bb_pos[i] = 0; }
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) rpos[ir.rpo[ri]] = uint8_t(ri);
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri)
                for (uint64_t sm = ir.succ[ir.rpo[ri]]; sm; sm &= sm - 1ull) { uint32_t v = ctz64(sm); if (rpos[v] <= ri && rpos[v] < back_ri) back_ri = rpos[v]; }
            s_mov_s(16, 0x7Eu); s_mov_s(20, 0x7Eu);
            for (uint32_t ri = 1; ri < ir.rpo_n; ++ri) w(0xBE800080u | ((20u + ir.rpo[ri]) << 16));
            uint32_t loop_top = len;
            for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUSC_OK; ++ri) {
                if (ri == back_ri) loop_top = len;
                uint32_t b = ir.rpo[ri]; bb_pos[b] = len; reset_alu();
                uint32_t br_defer = 0xFFFFFFFFu;
                if (ir.has_backedge && (ir.bb_barrier & (1ull << b))) { w(0xBF070000u | (16u << 8) | (20u + b)); br_defer = s_br(0xBFA20000u); }
                s_mov_s(0x7Eu, 20u + b); w(0xBE800080u | ((20u + b) << 16));
                uint32_t br_skip = s_br(0xBFA50000u);
                for (uint32_t i = ir.bb[b].first, e = i + ir.bb[b].n; i < e && st == GPUSC_OK; ++i) emit_inst(ir, i);
                patch_br(br_skip, len); reset_alu();
                if (br_defer != 0xFFFFFFFFu) { patch_br(br_defer, len); reset_alu(); }
                if (!ir.bb_barrier) {
                    uint32_t ih = 0xFFFFFFFFu;
                    for (uint64_t sm = ir.succ[b]; sm; sm &= sm - 1ull) { uint32_t v = ctz64(sm); if (rpos[v] <= ri && (ih == 0xFFFFFFFFu || rpos[v] > rpos[ih])) ih = v; }
                    if (ih != 0xFFFFFFFFu) { w(0xBF078000u | (20u + ih)); patch_br(s_br(0xBFA20000u), bb_pos[ih]); }
                }
            }
            if (ir.has_backedge) { w(0xBF078000u | 16u); patch_br(s_br(0xBFA20000u), loop_top); }
            s_endpgm();
        }
        if (st != GPUSC_OK) return st;
        if (ov) return GPUSC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 4u; return GPUSC_OK;
    }
};

} // namespace gpusc
