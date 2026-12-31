#pragma once
#include "dxil_ir.hpp"

namespace gpusc {

struct RdnaEmitter {
    uint32_t* buf;
    uint32_t  cap, len, vcc_vid, arch, cglob_fix_n, cglob_fix_pos[64], cglob_fix_off[64];
    uint16_t  v_age[256], vcc_age, valu_seq, valu_ready;
    uint8_t   vcc_src; // RDNA4 VCC hazard: 1=VALU wrote VCC, 2=SALU wrote VCC
    bool      ov, big_cfg, is_3d;
    GpuscStatus st;

    HD_FAST bool is_r2() const { return arch == GPUSC_TARGET_RDNA2; }
    HD_FAST bool is_r4() const { return arch == GPUSC_TARGET_RDNA4; }
    HD_FAST void w(uint32_t x) { if (len < cap) buf[len++] = x; else ov = true; }
    HD_FAST void w2(uint32_t a, uint32_t b) { w(a); w(b); }

    HD_FAST void reset_alu() { valu_ready = uint16_t(valu_seq - 1u); vcc_src = 0; }
    HD_FAST void wait_vcc_r4() { if (is_r4() && vcc_src) { w(vcc_src == 1 ? 0xBF88FFFDu : 0xBF88FFFEu); vcc_src = 0; } }
    HD_FAST void chk_alu(uint32_t s0, uint32_t s1 = 0, uint32_t s2 = 0) {
        if (s0 == 0x6Au || s1 == 0x6Au || s2 == 0x6Au) wait_vcc_r4();
        if (is_r2()) return;
        uint32_t d = 99, ss[3] = {s0, s1, s2};
        for (int i = 0; i < 3; ++i) {
            uint32_t s = ss[i];
            uint16_t ag = (s & 0x100u) ? ((s & 0xFFu) < 256u ? v_age[s & 0xFFu] : 0u) : (s == 0x6Au ? vcc_age : 0u);
            if (ag > valu_ready) { uint32_t a = uint32_t(valu_seq - ag); if (a < d) d = a; }
        }
        if (d >= 1u && d <= 4u) { w(0xBF870000u | d); valu_ready = uint16_t(valu_seq - d); }
    }
    HD_FAST void wr_v(uint32_t vd, bool wr_vcc = false) {
        if (vd < 256u) v_age[vd] = valu_seq;
        if (wr_vcc) { vcc_age = valu_seq; vcc_src = 1; }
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
        w2(0xF4000000u | (op << (is_r4() ? 13u : 18u)) | ((sd & 0x7Fu) << 6) | ((sbase >> 1) & 0x3Fu),
           (is_r2() ? 0xFA000000u : 0xF8000000u) | (off & 0xFFFFFFu));
    }
    HD_FAST void s_wait_lgkm() { w(is_r4() ? 0xBFC70000u : (is_r2() ? 0xBF8CC07Fu : 0xBF89FC07u)); }
    HD_FAST void s_wait_vm()   { w(is_r4() ? 0xBFC00000u : (is_r2() ? 0xBF8C3F70u : 0xBF8903F7u)); }
    HD_FAST void s_wait_vs()   { w(is_r4() ? 0xBFC10000u : (is_r2() ? 0xBBFD0000u : 0xBC7C0000u)); }
    HD_FAST void s_depctr()    { w(is_r2() ? 0xBFA30FFFu : 0xBF880FFFu); }
    HD_FAST void s_barrier()   { if (is_r4()) w2(0xBE804EC1u, 0xBF94FFFFu); else w(is_r2() ? 0xBF8A0000u : 0xBFBD0000u); }
    HD_FAST void s_gl0_inv()   { if (is_r4()) { w(0xEE0AC07Cu); w(0x00080000u); w(0u); } else w2(is_r2() ? 0xE1C40000u : 0xE0AC0000u, 0u); }
    HD_FAST void s_endpgm()    { w(is_r2() ? 0xBF810000u : 0xBFB00000u); }
    HD_FAST void s_getpc(uint32_t sd) { w((is_r2() ? 0xBE801F00u : 0xBE804700u) | ((sd & 0x7Fu) << 16)); }
    HD_FAST void s_and_imm(uint32_t sd, uint32_t s0, uint32_t imm) { w2((is_r2() ? 0x8700FF00u : 0x8B00FF00u) | ((sd & 0x7Fu) << 16) | (s0 & 0x7Fu), imm); }
    HD_FAST void s_lshr_imm(uint32_t sd, uint32_t s0, uint32_t sh) { w((is_r2() ? 0x8F800000u : 0x85000000u) | ((sd & 0x7Fu) << 16) | ((0x80u + sh) << 8) | (s0 & 0x7Fu)); }
    HD_FAST void s_mov_s(uint32_t sd, uint32_t s0) {
        if (s0 == 0x6Au) chk_alu(0x6Au);
        if (sd == 0x6Au) { vcc_age = 0; vcc_src = 2; }
        w((is_r2() ? 0xBE800300u : 0xBE800000u) | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu));
    }
    HD_FAST void s_and_saveexec(uint32_t sd, uint32_t s0) {
        if (s0 == 0x6Au) chk_alu(0x6Au);
        w((is_r2() ? 0xBE802400u : 0xBE802000u) | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu));
    }
    HD_FAST void sop2(uint32_t op, uint32_t sd, uint32_t a, uint32_t b) {
        if (a == 0x6Au || b == 0x6Au) chk_alu(0x6Au);
        if (sd == 0x6Au) { vcc_age = 0; vcc_src = 2; }
        if (is_r2()) op = (op == 0x16u) ? 0x0Eu : (op == 0x18u ? 0x10u : (op == 0x22u ? 0x14u : op));
        w(0x80000000u | (op << 23) | ((sd & 0x7Fu) << 16) | ((b & 0xFFu) << 8) | (a & 0xFFu));
    }
    HD_FAST void go(uint32_t b, uint32_t m) {
        if (big_cfg) { v_mov_imm(1, b); vop3(0x101, 8, 0x108u, 0x101u, m); }
        else sop2(0x18, 20 + b, 20 + b, m);
    }
    HD_FAST uint32_t s_br(uint32_t kind) {
        // kind: 0=scc1, 1=execz, 2=execnz, 3=scc0
        uint32_t op = (kind == 0) ? (is_r2() ? 0xBF850000u : 0xBFA20000u)
                    : (kind == 1) ? (is_r2() ? 0xBF880000u : 0xBFA50000u)
                    : (kind == 2) ? (is_r2() ? 0xBF890000u : 0xBFA60000u)
                                  : (is_r2() ? 0xBF840000u : 0xBFA10000u);
        uint32_t p = len; w(op); return p;
    }
    HD_FAST void patch_br(uint32_t pos, uint32_t target) {
        int32_t d = int32_t(target) - int32_t(pos) - 1;
        if (d < -32768 || d > 32767) { st = GPUSC_ERR_OUT_OF_SCRATCH; return; }
        if (!ov && pos < cap) buf[pos] = (buf[pos] & 0xFFFF0000u) | uint16_t(int16_t(d));
    }

    HD_FAST void v_mov_imm(uint32_t vd, uint32_t imm) {
        int32_t inl = inline_src(imm);
        if (inl >= 0) w(0x7E000200u | ((vd & 0xFFu) << 17) | uint32_t(inl)); else w2(0x7E0002FFu | ((vd & 0xFFu) << 17), imm);
        wr_v(vd);
    }
    HD_FAST void v_mov_s(uint32_t vd, uint32_t s) { chk_alu(s); w(0x7E000200u | ((vd & 0xFFu) << 17) | (s & 0x7Fu)); wr_v(vd); }
    HD_FAST void vop1(uint32_t op, uint32_t vd, uint32_t vs) { chk_alu(0x100u | vs); w(0x7E000100u | ((vd & 0xFFu) << 17) | ((op & 0xFFu) << 9) | (vs & 0xFFu)); wr_v(vd); }
    HD_FAST void vop1_tr(uint32_t op, uint32_t vd, uint32_t vs) { vop1(op, vd, vs); s_depctr(); if (vd < 256u) v_age[vd] = 0; }
    HD_FAST void vop2_s0(uint32_t op, uint32_t vd, uint32_t src0, uint32_t vs1) {
        if (is_r2()) { if (op == 0x18u) op = 0x1Au; else if (op == 0x19u) op = 0x16u; else if (op == 0x1Au) op = 0x18u; }
        else if (is_r4()) { if (op == 0x0Fu) op = 0x15u; else if (op == 0x10u) op = 0x16u; }
        chk_alu(src0, 0x100u | vs1);
        w((op << 25) | ((vd & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); wr_v(vd);
    }
    HD_FAST void vop2(uint32_t op, uint32_t vd, uint32_t vs0, uint32_t vs1) { vop2_s0(op, vd, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void vop3(uint32_t op10, uint32_t vd, uint32_t s0, uint32_t s1, uint32_t s2 = 0, uint32_t sd = 0, uint32_t w1_hi = 0) {
        if (is_r2()) {
            switch (op10) {
                case 0x32Cu: op10 = 0x169u; break; case 0x32Du: op10 = 0x16Au; break;
                case 0x213u: op10 = 0x14Bu; break; case 0x227u: op10 = 0x15Fu; break;
                case 0x210u: op10 = 0x148u; break; case 0x211u: op10 = 0x149u; break; case 0x212u: op10 = 0x14Au; break;
                case 0x31Eu: op10 = 0x364u; break; case 0x300u: op10 = 0x30Fu; break; case 0x301u: op10 = 0x310u; break;
                case 0x120u: op10 = 0x128u; break; case 0x121u: op10 = 0x129u; break;
                default: break;
            }
            if (sd == 0x7Cu) sd = 0x7Du;
        }
        chk_alu(s0, s1, s2);
        w2(0xD4000000u | (op10 << 16) | ((sd & 0x7Fu) << 8) | (vd & 0xFFu), w1_hi | ((s2 & 0x1FFu) << 18) | ((s1 & 0x1FFu) << 9) | (s0 & 0x1FFu));
        wr_v(vd, sd == 0x6Au);
    }
    HD_FAST void vcmp_s0(uint32_t op8, uint32_t src0, uint32_t vs1) {
        if (is_r2()) {
            if (op8 >= 0x10u && op8 <= 0x1Fu) op8 -= 0x10u;
            else if (op8 >= 0x40u && op8 <= 0x47u) op8 = 0x80u + (op8 - 0x40u);
            else if (op8 >= 0x48u && op8 <= 0x4Fu) op8 = 0xC0u + (op8 - 0x48u);
        }
        chk_alu(src0, 0x100u | vs1);
        w(0x7C000000u | ((op8 & 0xFFu) << 17) | ((vs1 & 0xFFu) << 9) | (src0 & 0x1FFu)); vcc_age = valu_seq++; vcc_src = 1;
    }
    HD_FAST void vcmp(uint32_t op8, uint32_t vs0, uint32_t vs1) { vcmp_s0(op8, 0x100u | (vs0 & 0xFFu), vs1); }
    HD_FAST void v_mov(uint32_t vd, uint32_t vs) { if (vd != vs) vop1(0x01, vd, vs); }
    HD_FAST void v_mul_lo_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32C, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_mul_hi_u32(uint32_t vd, uint32_t a, uint32_t b) { vop3(0x32D, vd, 0x100u + a, 0x100u + b); }
    HD_FAST void v_fma_f32(uint32_t vd, uint32_t a, uint32_t b, uint32_t c, uint32_t neg = 0) {
        if (!neg && vd == c) vop2(0x2B, vd, a, b);
        else vop3(0x213, vd, 0x100u + a, 0x100u + b, 0x100u + c, 0, neg);
    }
    HD_FAST void v_cndmask(uint32_t vd, uint32_t vf, uint32_t vt) { vop3(0x101, vd, 0x100u + vf, 0x100u + vt, 0x6Au); }

    HD_FAST void ds_load(uint32_t vd, uint32_t va, bool b64 = false)  { w2(b64 ? 0xD9D80000u : 0xD8D80000u, ((vd & 0xFFu) << 24) | (va & 0xFFu)); s_wait_lgkm(); }
    HD_FAST void ds_store(uint32_t va, uint32_t vd, bool b64 = false) { w2(b64 ? 0xD9340000u : 0xD8340000u, ((vd & 0xFFu) << 8) | (va & 0xFFu)); }
    HD_FAST void ds_rmw(uint32_t op, uint32_t vd, uint32_t va, uint32_t vv, bool b64 = false) {
        // LLVM RMW: 0=xchg, 1=add, 2=sub, 3=and, 5=or, 6=xor, 7=max, 8=min, 9=umax, 10=umin
        static constexpr uint8_t OP[11] = {0xB4, 0x80, 0x84, 0xA4, 0, 0xA8, 0xAC, 0x98, 0x94, 0xA0, 0x9C};
        uint32_t d = vd ? vd : 1u, hi = (b64 ? 0xD9000000u : 0xD8000000u) | (uint32_t(OP[op]) << 16);
        w2(hi, ((d & 0xFFu) << 24) | ((vv & 0xFFu) << 8) | (va & 0xFFu)); s_wait_lgkm();
    }
    HD_FAST void ds_cmpxchg(uint32_t vd, uint32_t va, uint32_t vc, uint32_t vv, bool b64 = false) {
        uint32_t d = vd ? vd : 1u;
        // RDNA2 ds_cmpst_rtn: data0=cmp, data1=new; RDNA3/4 ds_cmpstore_rtn: data0=new, data1=cmp
        uint32_t d0 = is_r2() ? vc : vv, d1 = is_r2() ? vv : vc;
        w2(b64 ? 0xD9C00000u : 0xD8C00000u, ((d & 0xFFu) << 24) | ((d1 & 0xFFu) << 16) | ((d0 & 0xFFu) << 8) | (va & 0xFFu));
        s_wait_lgkm();
    }

    HD_FAST void g_load(uint32_t vd, uint32_t va, uint32_t off = 0, bool b64 = false) {
        if (is_r4())      { w(b64 ? 0xEE05407Cu : 0xEE05007Cu); w(vd & 0xFFu); w((va & 0xFFu) | ((off & 0xFFFFFFu) << 8)); }
        else if (is_r2()) w2((b64 ? 0xDC348000u : 0xDC308000u) | (off & 0xFFFu), ((vd & 0xFFu) << 24) | 0x007D0000u | (va & 0xFFu));
        else              w2((b64 ? 0xDC560000u : 0xDC520000u) | (off & 0x1FFFu), ((vd & 0xFFu) << 24) | 0x007C0000u | (va & 0xFFu));
    }
    HD_FAST void g_store(uint32_t va, uint32_t vd, uint32_t off = 0, bool b64 = false) {
        if (is_r4())      { w(b64 ? 0xEE06C07Cu : 0xEE06807Cu); w((vd & 0xFFu) << 23); w((va & 0xFFu) | ((off & 0xFFFFFFu) << 8)); }
        else if (is_r2()) w2((b64 ? 0xDC748000u : 0xDC708000u) | (off & 0xFFFu), 0x007D0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu));
        else              w2((b64 ? 0xDC6E0000u : 0xDC6A0000u) | (off & 0x1FFFu), 0x007C0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu));
    }
    HD_FAST void g_load128(uint32_t vd, uint32_t va) {
        if (is_r4())      { w(0xEE05C07Cu); w(vd & 0xFFu); w(va & 0xFFu); }
        else if (is_r2()) w2(0xDC388000u, ((vd & 0xFFu) << 24) | 0x007D0000u | (va & 0xFFu));
        else              w2(0xDC5E0000u, ((vd & 0xFFu) << 24) | 0x007C0000u | (va & 0xFFu));
    }
    HD_FAST void g_store128(uint32_t va, uint32_t vd) {
        if (is_r4())      { w(0xEE07407Cu); w((vd & 0xFFu) << 23); w(va & 0xFFu); }
        else if (is_r2()) w2(0xDC788000u, 0x007D0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu));
        else              w2(0xDC760000u, 0x007C0000u | ((vd & 0xFFu) << 8) | (va & 0xFFu));
    }
    HD_FAST void g_atomic(uint32_t aop, uint32_t vd, uint32_t va, uint32_t vv, bool cas = false, bool b64 = false) {
        uint32_t d = vd ? vd : 1u;
        if (b64) {
            if (is_r4()) {
                static constexpr uint32_t A4[9] = {0xEE10C07Cu,0xEE12807Cu,0xEE12C07Cu,0xEE13007Cu,0xEE11807Cu,0xEE12007Cu,0xEE11C07Cu,0xEE12407Cu,0xEE10407Cu};
                w(cas ? 0xEE10807Cu : A4[aop]); w(0x00100000u | ((vv & 0xFFu) << 23) | (d & 0xFFu)); w(va & 0xFFu);
            } else if (is_r2()) {
                static constexpr uint32_t A2[9] = {0xDD498000u,0xDD658000u,0xDD698000u,0xDD6D8000u,0xDD558000u,0xDD5D8000u,0xDD598000u,0xDD618000u,0xDD418000u};
                w2(cas ? 0xDD458000u : A2[aop], ((d & 0xFFu) << 24) | 0x007D0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
            } else {
                static constexpr uint32_t A3[9] = {0xDD0E4000u,0xDD2A4000u,0xDD2E4000u,0xDD324000u,0xDD1A4000u,0xDD224000u,0xDD1E4000u,0xDD264000u,0xDD064000u};
                w2(cas ? 0xDD0A4000u : A3[aop], ((d & 0xFFu) << 24) | 0x007C0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
            }
            return;
        }
        if (is_r4()) {
            static constexpr uint32_t A4[9] = {0xEE0D407Cu,0xEE0F007Cu,0xEE0F407Cu,0xEE0F807Cu,0xEE0E007Cu,0xEE0E807Cu,0xEE0E407Cu,0xEE0EC07Cu,0xEE0CC07Cu};
            w(cas ? 0xEE0D007Cu : A4[aop]); w(0x00100000u | ((vv & 0xFFu) << 23) | (d & 0xFFu)); w(va & 0xFFu);
        } else if (is_r2()) {
            static constexpr uint32_t A2[9] = {0xDCC98000u,0xDCE58000u,0xDCE98000u,0xDCED8000u,0xDCD58000u,0xDCDD8000u,0xDCD98000u,0xDCE18000u,0xDCC18000u};
            w2(cas ? 0xDCC58000u : A2[aop], ((d & 0xFFu) << 24) | 0x007D0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
        } else {
            static constexpr uint32_t A3[9] = {0xDCD64000u,0xDCF24000u,0xDCF64000u,0xDCFA4000u,0xDCE24000u,0xDCEA4000u,0xDCE64000u,0xDCEE4000u,0xDCCE4000u};
            w2(cas ? 0xDCD24000u : A3[aop], ((d & 0xFFu) << 24) | 0x007C0000u | ((vv & 0xFFu) << 8) | (va & 0xFFu));
        }
    }

    HD_FAST void addr64(uint32_t sbase, uint32_t wreg) { vop2_s0(0x18, 4, 0x82u, wreg); vop3(0x300, 4, sbase, 0x104u, 0, 0x6Au); vop3(0x120, 5, sbase + 1, 0x80u, 0x6Au, 0x7Cu); }
    HD_FAST void add64_v(uint32_t dlo, uint32_t dhi, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
        vop3(0x300, dlo, 0x100u + alo, 0x100u + blo, 0, 0x6Au);
        vop3(0x120, dhi, 0x100u + ahi, 0x100u + bhi, 0x6Au, 0x7Cu);
    }
    HD_FAST void sub64_v(uint32_t dlo, uint32_t dhi, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
        vop3(0x301, dlo, 0x100u + alo, 0x100u + blo, 0, 0x6Au);
        vop3(0x121, dhi, 0x100u + ahi, 0x100u + bhi, 0x6Au, 0x7Cu);
    }
    HD_FAST void neg64_v(uint32_t dlo, uint32_t dhi, uint32_t alo, uint32_t ahi) {
        vop3(0x301, dlo, 0x80u, 0x100u + alo, 0, 0x6Au);
        vop3(0x121, dhi, 0x80u, 0x100u + ahi, 0x6Au, 0x7Cu);
    }

    HD_FAST uint32_t load_v(const IrState& ir, uint32_t vid, uint32_t tmp) { if (ir.is_const(vid)) { v_mov_imm(tmp, ir.cbits(vid)); return tmp; } return ir.val[vid].reg; }
    HD_FAST uint32_t load_vh(const IrState& ir, uint32_t vid, uint32_t tmp) { if (ir.is_const(vid)) { v_mov_imm(tmp, ir.cbits_hi(vid)); return tmp; } return ir.val[vid].reg_hi; }

    HD void emit_gtid(uint32_t vd, uint32_t c) {
        if (!is_3d) { if (c == 0) v_mov(vd, 0); else v_mov_imm(vd, 0); return; }
        if (c == 0)      { v_mov_imm(1, 0x3FFu); vop2(0x1B, vd, 0, 1); }
        else if (c == 1) { vop2_s0(0x19, vd, 0x8Au, 0); v_mov_imm(1, 0x3FFu); vop2(0x1B, vd, vd, 1); }
        else             { vop2_s0(0x19, vd, 0x94u, 0); v_mov_imm(1, 0x3FFu); vop2(0x1B, vd, vd, 1); }
    }
    HD void emit_gid(uint32_t vd, uint32_t c) {
        if (!is_r4()) v_mov_s(vd, 13u + (c < 3u ? c : 0u));
        else if (c == 0) v_mov_s(vd, 0x75u);
        else if (c == 1) { s_and_imm(10, 0x73u, 0xFFFFu); v_mov_s(vd, 10); }
        else             { s_lshr_imm(10, 0x73u, 16u); v_mov_s(vd, 10); }
    }
    HD void emit_ftid(const IrState& ir, uint32_t vd) {
        if (!is_3d) { v_mov(vd, 0); return; }
        emit_gtid(6, 2); v_mov_imm(1, ir.nt[1]); v_mul_lo_u32(6, 6, 1);
        emit_gtid(7, 1); vop2(0x25, 6, 6, 7);
        v_mov_imm(1, ir.nt[0]); v_mul_lo_u32(6, 6, 1);
        emit_gtid(7, 0); vop2(0x25, vd, 6, 7);
    }

    // Load 64-bit buffer base pointer into v[4:5] and add byte offset (wreg * 4)
    HD_STAGE void buf_addr64(const IrState& ir, const Hdl& h, uint32_t wreg) {
        bool fast0 = !h.is_heap && h.ridx >= 0 && ir.res[h.ridx].slot == 0u && ir.is_const(h.idx_vid) && ir.cint(h.idx_vid) == ir.res[h.ridx].reg;
        if (fast0) {
            uint32_t sbase = (h.cls == dxil::RES_CBV) ? 4u : ((h.cls == dxil::RES_UAV) ? 8u : 6u);
            addr64(sbase, wreg); return;
        }
        s_load(1, 10, 0, 0x18); s_wait_lgkm();
        uint32_t base_slot = (h.ridx >= 0) ? ir.res[h.ridx].slot : 0u;
        uint32_t base_reg  = (h.ridx >= 0) ? ir.res[h.ridx].reg  : 0u;
        v_mov(1, load_v(ir, h.idx_vid, 1));
        if (base_reg) { v_mov_imm(2, base_reg); vop2(0x26, 1, 1, 2); }
        if (base_slot) { v_mov_imm(2, base_slot); vop2(0x25, 1, 1, 2); }
        vop2_s0(0x18, 1, 0x83u, 1);
        vop3(0x300, 4, 10, 0x101u, 0, 0x6Au); vop3(0x120, 5, 11, 0x80u, 0x6Au, 0x7Cu);
        g_load(4, 4, 0, true); s_wait_vm();
        vop2_s0(0x18, 1, 0x82u, wreg);
        vop3(0x300, 4, 0x104u, 0x101u, 0, 0x6Au); vop3(0x120, 5, 0x105u, 0x80u, 0x6Au, 0x7Cu);
    }

    HD_STAGE uint32_t buf_widx(const IrState& ir, const Hdl& h, uint32_t iv, uint32_t ov_v) {
        uint32_t idx = load_v(ir, iv, 6);
        if (h.kind == dxil::RK_RAW) { vop2_s0(0x19, 6, 0x82u, idx); return 6; }
        if (h.kind == dxil::RK_TYPED) { vop2_s0(0x18, 6, 0x82u, idx); return 6; }
        uint32_t sw = (h.stride >> 2) ? (h.stride >> 2) : 1u;
        if (sw != 1u) {
            if ((sw & (sw - 1u)) == 0u) { uint32_t sh = 0; while ((1u << sh) < sw) sh++; vop2_s0(0x18, 6, 0x80u + sh, idx); }
            else { v_mov_imm(1, sw); v_mul_lo_u32(6, idx, 1); }
        } else v_mov(6, idx);
        if (ov_v < ir.nval && (!ir.is_const(ov_v) || ir.cint(ov_v) != 0u)) { vop2_s0(0x19, 7, 0x82u, load_v(ir, ov_v, 7)); vop2(0x25, 6, 6, 7); }
        return 6;
    }

    // Compute LDS or per-thread alloca byte address into v6; returns false for constant globals (as=0)
    HD_STAGE bool ptr_addr(const IrState& ir, uint32_t pvid, uint32_t& out_as, uint32_t& out_cglob_vid, uint32_t& out_coff) {
        out_as = 3; out_cglob_vid = 0xFFFFu; out_coff = 0;
        if (pvid >= ir.nval) return false;
        const Val& pv = ir.val[pvid];
        if (pv.kind == V_GLOB) {
            out_as = pv.extra;
            if (out_as == 0) { out_cglob_vid = pvid; return false; }
            v_mov_imm(6, pv.lo); return true;
        }
        if (pv.kind == V_CADDR) {
            out_as = pv.extra; out_coff = pv.lo;
            if (out_as == 0) { out_cglob_vid = pv.hi; return false; }
            v_mov_imm(6, pv.lo); return true;
        }
        if (pv.kind == V_INST) {
            const Inst& pi = ir.inst[pv.lo];
            if (pi.kind == I_ALLOCA) {
                out_as = 5; emit_ftid(ir, 6); v_mov_imm(1, ir.alloca_bytes); v_mul_lo_u32(6, 6, 1);
                v_mov_imm(1, ((ir.lds_bytes + 7u) & ~7u) + pi.fn); vop2(0x25, 6, 6, 1); return true;
            }
            if (pi.kind == I_GEP) {
                out_as = pi.fn;
                if (out_as == 0) {
                    uint32_t bv = ir.iop(pi, 0);
                    out_cglob_vid = (bv < ir.nval && ir.val[bv].kind == V_CADDR) ? ir.val[bv].hi : bv;
                    out_coff = ir.iop(pi, 3);
                    if (pi.n >= 2 && ir.is_const(ir.iop(pi, 1))) out_coff += ir.cint(ir.iop(pi, 1)) * ir.iop(pi, 2);
                    else if (pi.n >= 2) {
                        uint32_t iv = load_v(ir, ir.iop(pi, 1), 6), str = ir.iop(pi, 2);
                        if (str == 4u) vop2_s0(0x18, 6, 0x82u, iv);
                        else { v_mov_imm(1, str); v_mul_lo_u32(6, iv, 1); }
                        if (out_coff) { v_mov_imm(1, out_coff); vop2(0x25, 6, 6, 1); }
                        out_coff = 0xFFFFFFFFu;
                    }
                    return false;
                }
                v_mov(6, pv.reg); return true;
            }
        }
        v_mov(6, pv.reg); return true;
    }

    HD_STAGE void emit_atan(uint32_t vd, uint32_t vs) {
        v_mov(4, vs); v_mov_imm(1, 0x7FFFFFFFu); vop2(0x1B, 6, 4, 1);
        vcmp_s0(0x11, 0xF2u, 6); vop1_tr(0x2A, 7, 6); v_cndmask(6, 6, 7); vop2(0x08, 7, 6, 6);
        static constexpr uint32_t C[6] = {0xBC40075Au, 0x3D57AA85u, 0xBDEE6F12u, 0x3E46308Bu, 0xBEAA4EB9u, 0x3F7FFE82u};
        v_mov_imm(2, C[0]); for (int i = 1; i < 6; ++i) { v_mov_imm(1, C[i]); v_fma_f32(2, 2, 7, 1); }
        vop2(0x08, 2, 2, 6); v_mov_imm(1, 0x3FC90FDBu); vop2(0x04, 1, 1, 2); v_cndmask(2, 2, 1);
        v_mov_imm(1, 0x80000000u); vop2(0x1B, 1, 4, 1); vop2(0x1C, vd, 2, 1);
    }

    HD_STAGE void emit_udiv_rem(uint32_t vd, uint32_t va, uint32_t vb, bool rem) {
        v_mov(4, va); v_mov(5, vb);
        vop1(0x06, 6, 5); vop1_tr(0x2A, 6, 6); v_mov_imm(1, 0x4F7FFFFEu); vop2(0x08, 6, 6, 1); vop1(0x07, 6, 6);
        v_mul_lo_u32(7, 5, 6); vop2_s0(0x26, 7, 0x80u, 7); v_mul_hi_u32(1, 6, 7); vop2(0x25, 6, 6, 1);
        v_mul_hi_u32(6, 4, 6); v_mul_lo_u32(7, 6, 5); vop2(0x26, 7, 4, 7);
        for (int c = 0; c < 2; ++c) { vcmp(0x4E, 7, 5); vop2_s0(0x25, 1, 0x81u, 6); v_cndmask(6, 6, 1); vop2(0x26, 1, 7, 5); v_cndmask(7, 7, 1); }
        v_mov(vd, rem ? 7 : 6);
    }

    HD_STAGE void emit_sdiv_rem(uint32_t vd, uint32_t va, uint32_t vb, bool rem) {
        v_mov(4, va); v_mov(5, vb);
        if (!rem) { vop2(0x1D, 1, 4, 5); vcmp_s0(0x44, 0x80u, 1); } else vcmp_s0(0x44, 0x80u, 4);
        s_mov_s(91, 0x6Au);
        vop2_s0(0x1A, 2, 0x9Fu, 4); vop2(0x1D, 4, 4, 2); vop2(0x26, 4, 4, 2);
        vop2_s0(0x1A, 2, 0x9Fu, 5); vop2(0x1D, 5, 5, 2); vop2(0x26, 5, 5, 2);
        emit_udiv_rem(vd, 4, 5, rem);
        vop2_s0(0x26, 1, 0x80u, vd); s_mov_s(0x6Au, 91); v_cndmask(vd, vd, 1);
    }

    HD_STAGE void emit_div64(uint32_t dlo, uint32_t dhi, uint32_t al, uint32_t ah, uint32_t bl, uint32_t bh, bool sgn, bool rem) {
        v_mov(4, al); v_mov(5, ah); v_mov(6, bl); v_mov(7, bh);
        if (sgn) {
            if (!rem) { vop2(0x1D, 1, 5, 7); vcmp_s0(0x44, 0x80u, 1); } else vcmp_s0(0x44, 0x80u, 5);
            s_mov_s(91, 0x6Au);
            vcmp_s0(0x44, 0x80u, 5); s_mov_s(10, 0x6Au);
            neg64_v(1, 2, 4, 5); s_mov_s(0x6Au, 10); v_cndmask(4, 4, 1); v_cndmask(5, 5, 2);
            vcmp_s0(0x44, 0x80u, 7); s_mov_s(10, 0x6Au);
            neg64_v(1, 2, 6, 7); s_mov_s(0x6Au, 10); v_cndmask(6, 6, 1); v_cndmask(7, 7, 2);
        }
        v_mov_imm(1, 0); v_mov_imm(2, 0);
        s_mov_s(10, 0xC0u); // 64
        uint32_t lp = len; reset_alu();
        vop3(0x300, 4, 0x104u, 0x104u, 0, 0x6Au);
        vop3(0x120, 5, 0x105u, 0x105u, 0x6Au, 0x6Au);
        vop3(0x120, 1, 0x101u, 0x101u, 0x6Au, 0x6Au);
        vop3(0x120, 2, 0x102u, 0x102u, 0x6Au, 0x7Cu);
        vop3(0x301, dlo, 0x101u, 0x106u, 0, 0x6Au);
        vop3(0x121, dhi, 0x102u, 0x107u, 0x6Au, 0x6Au);
        v_cndmask(1, dlo, 1); v_cndmask(2, dhi, 2);
        vop2_s0(0x1C, dlo, 0x81u, 4); v_cndmask(4, dlo, 4);
        w(0x808A810Au); // s_sub_u32 s10, s10, 1
        w(0xBF07800Au); // s_cmp_lg_u32 s10, 0
        patch_br(s_br(0), lp); reset_alu();
        if (rem) { v_mov(dlo, 1); v_mov(dhi, 2); } else { v_mov(dlo, 4); v_mov(dhi, 5); }
        if (sgn) { neg64_v(1, 2, dlo, dhi); s_mov_s(0x6Au, 91); v_cndmask(dlo, dlo, 1); v_cndmask(dhi, dhi, 2); }
    }

    HD_STAGE void emit_call(IrState& ir, const Inst& in) {
        if (!in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = 0xF000u | in.fn; return; }
        uint32_t op = ir.cint(ir.iop(in, 0)), vd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0;

        bool allow64 = (op == dxil::OP_ATOMIC || op == dxil::OP_CMPXCHG || op == dxil::OP_BUF_LOAD || op == dxil::OP_RAW_LOAD ||
                        op == dxil::OP_BUF_STORE || op == dxil::OP_RAW_STORE || op == dxil::OP_CBUF_LEGACY ||
                        op == dxil::OP_CREATE_HANDLE || op == dxil::OP_CREATE_HDL_BIND || op == dxil::OP_ANNOTATE_HDL);
        if (!allow64 && (ir.is_64(in.ty) || (in.n >= 2 && ir.is_64(ir.val[ir.iop(in, 1)].ty)))) {
            st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return;
        }

        if (op >= dxil::OP_EXP && op <= dxil::OP_FBSHI && op != dxil::OP_CNTB) {
            static constexpr uint8_t U1[14] = {0xA5,0x20,0xA7,0xB3,0xAE,0x23,0x24,0x22,0x21,0x38,0,0x3A,0x39,0x3B};
            uint8_t enc = U1[op - dxil::OP_EXP]; uint32_t a = load_v(ir, ir.iop(in, 1), 1);
            if (enc & 0x80u) vop1_tr(enc & 0x7Fu, vd, a); else vop1(enc, vd, a);
            return;
        }
        switch (op) {
            case dxil::OP_CREATE_HANDLE: case dxil::OP_CREATE_HDL_BIND:
            case dxil::OP_CREATE_HDL_HEAP: case dxil::OP_ANNOTATE_HDL:
                st = ir.bind_handle(in); break;
            case dxil::OP_TID: {
                uint32_t c = ir.cint(ir.iop(in, 1));
                if (!is_3d && c == 0) { v_mov(vd, 3); break; }
                emit_gid(6, c); v_mov_imm(2, ir.nt[c < 3 ? c : 0]); v_mul_lo_u32(6, 6, 2); emit_gtid(2, c); vop2(0x25, vd, 6, 2); break;
            }
            case dxil::OP_GID:  emit_gid(vd, ir.cint(ir.iop(in, 1))); break;
            case dxil::OP_GTID: emit_gtid(vd, ir.cint(ir.iop(in, 1))); break;
            case dxil::OP_FTID: emit_ftid(ir, vd); break;
            case dxil::OP_CBUF_LEGACY: case dxil::OP_BUF_LOAD: case dxil::OP_RAW_LOAD: {
                bool is_cb = (op == dxil::OP_CBUF_LEGACY);
                int32_t hi = (in.n >= (is_cb ? 3u : 4u)) ? ir.find_hdl(ir.iop(in, 1)) : -1, ai = ir.find_agg(in.vid);
                if (hi < 0 || ai < 0) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                const Hdl& h = ir.hdl[hi];
                if (!is_cb && h.kind != dxil::RK_RAW && h.kind != dxil::RK_STRUCT && h.kind != dxil::RK_TYPED) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (ir.is_hoistable_cb(in, 0x80000u)) break;
                const Agg& ag = ir.agg[ai];
                if (ag.c[4]) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t bw = is_cb ? (vop2_s0(0x18, 6, 0x82u, load_v(ir, ir.iop(in, 2), 6)), 6u) : buf_widx(ir, h, ir.iop(in, 2), ir.iop(in, 3));
                buf_addr64(ir, h, bw);
                bool b64 = (ag.ch[0] || ag.ch[1] || ag.ch[2] || ag.ch[3]);
                if (!b64 && ag.c[0] && ag.c[1] == ag.c[0] + 1u && ag.c[2] == ag.c[0] + 2u && ag.c[3] == ag.c[0] + 3u) { g_load128(ag.c[0], 4); s_wait_vm(); }
                else if (!b64 && ag.c[0] && ag.c[1] == ag.c[0] + 1u && !ag.c[2] && !ag.c[3]) { g_load(ag.c[0], 4, 0, true); s_wait_vm(); }
                else {
                    bool any = false;
                    for (uint32_t k = 0; k < 4; ++k) if (ag.c[k]) { g_load(ag.c[k], 4, ag.ch[k] ? k * 8u : k * 4u, ag.ch[k] != 0); any = true; }
                    if (any) s_wait_vm();
                }
                break;
            }
            case dxil::OP_BUF_STORE: case dxil::OP_RAW_STORE: {
                int32_t hi = (in.n >= 9) ? ir.find_hdl(ir.iop(in, 1)) : -1;
                if (hi < 0) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                const Hdl& h = ir.hdl[hi];
                if (h.kind != dxil::RK_RAW && h.kind != dxil::RK_STRUCT && h.kind != dxil::RK_TYPED) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t bw = buf_widx(ir, h, ir.iop(in, 2), ir.iop(in, 3)), m = ir.cint(ir.iop(in, 8));
                buf_addr64(ir, h, bw);
                bool b64 = ir.is_64(ir.val[ir.iop(in, 4)].ty);
                if (!b64 && m == 0xFu && !ir.is_const(ir.iop(in, 4)) && !ir.is_const(ir.iop(in, 5)) && !ir.is_const(ir.iop(in, 6)) && !ir.is_const(ir.iop(in, 7))) {
                    uint32_t r0 = ir.val[ir.iop(in, 4)].reg;
                    if (ir.val[ir.iop(in, 5)].reg == r0 + 1u && ir.val[ir.iop(in, 6)].reg == r0 + 2u && ir.val[ir.iop(in, 7)].reg == r0 + 3u) { g_store128(4, r0); break; }
                }
                for (uint32_t k = 0; k < 4; ++k) if (m & (1u << k)) {
                    if (b64) { v_mov(6, load_v(ir, ir.iop(in, 4 + k), 6)); v_mov(7, load_vh(ir, ir.iop(in, 4 + k), 7)); g_store(4, 6, k * 8u, true); }
                    else g_store(4, load_v(ir, ir.iop(in, 4 + k), 7), k * 4u, false);
                }
                break;
            }
            case dxil::OP_ATOMIC: case dxil::OP_CMPXCHG: {
                int32_t hi = (in.n >= 7) ? ir.find_hdl(ir.iop(in, 1)) : -1;
                if (hi < 0) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                const Hdl& h = ir.hdl[hi];
                if (h.kind != dxil::RK_RAW && h.kind != dxil::RK_STRUCT && h.kind != dxil::RK_TYPED) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                bool b64 = ir.is_64(in.ty);
                if (op == dxil::OP_CMPXCHG) {
                    buf_addr64(ir, h, buf_widx(ir, h, ir.iop(in, 2), ir.iop(in, 3)));
                    if (b64) {
                        v_mov(1, 4); v_mov(2, 5); // save 64-bit address in v[1:2]
                        v_mov(4, load_v(ir, ir.iop(in, 6), 4)); v_mov(5, load_vh(ir, ir.iop(in, 6), 5));
                        v_mov(6, load_v(ir, ir.iop(in, 5), 6)); v_mov(7, load_vh(ir, ir.iop(in, 5), 7));
                        g_atomic(0, vd, 1, 4, true, true);
                    } else {
                        v_mov(6, load_v(ir, ir.iop(in, 6), 1)); v_mov(7, load_v(ir, ir.iop(in, 5), 2));
                        g_atomic(0, vd, 4, 6, true, false);
                    }
                } else {
                    uint32_t aop = ir.cint(ir.iop(in, 2)); if (aop >= 9u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                    buf_addr64(ir, h, buf_widx(ir, h, ir.iop(in, 3), ir.iop(in, 4)));
                    if (b64) { v_mov(6, load_v(ir, ir.iop(in, 6), 1)); v_mov(7, load_vh(ir, ir.iop(in, 6), 2)); g_atomic(aop, vd, 4, 6, false, true); }
                    else g_atomic(aop, vd, 4, load_v(ir, ir.iop(in, 6), 7), false, false);
                }
                s_wait_vm(); break;
            }
            case dxil::OP_BARRIER: {
                uint32_t mode = in.n >= 2 ? ir.cint(ir.iop(in, 1)) : 0u;
                if (!mode || (mode & ~0xFu)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                s_wait_vs(); s_wait_vm();
                if (mode & 1u) s_barrier();
                if (mode & 6u) s_gl0_inv();
                reset_alu(); break;
            }
            case dxil::OP_FABS:  { uint32_t a = load_v(ir, ir.iop(in, 1), 1); v_mov_imm(2, 0x7FFFFFFFu); vop2(0x1B, vd, a, 2); break; }
            case dxil::OP_SAT:   { uint32_t a = load_v(ir, ir.iop(in, 1), 1); vop2_s0(0x10, vd, 0x80u, a); vop2_s0(0x0F, vd, 0xF2u, vd); break; }
            case dxil::OP_SIN: case dxil::OP_COS: { uint32_t a = load_v(ir, ir.iop(in, 1), 1); v_mov_imm(2, 0x3E22F983u); vop2(0x08, 1, a, 2); vop1(0x20, 1, 1); vop1_tr(op == dxil::OP_SIN ? 0x35u : 0x36u, vd, 1); break; }
            case dxil::OP_TAN:   { uint32_t a = load_v(ir, ir.iop(in, 1), 1); v_mov_imm(2, 0x3E22F983u); vop2(0x08, 1, a, 2); vop1(0x20, 1, 1); vop1_tr(0x35, 6, 1); vop1_tr(0x36, 7, 1); vop1_tr(0x2A, 7, 7); vop2(0x08, vd, 6, 7); break; }
            case dxil::OP_ATAN:  emit_atan(vd, load_v(ir, ir.iop(in, 1), 1)); break;
            case dxil::OP_ASIN: case dxil::OP_ACOS: {
                uint32_t a = load_v(ir, ir.iop(in, 1), 1);
                vop2(0x08, 6, a, a); vop2_s0(0x04, 6, 0xF2u, 6); v_mov_imm(2, 0x2B8CBCCCu); vop2(0x10, 6, 6, 2); vop1_tr(0x2E, 6, 6); vop2(0x08, 1, a, 6);
                if (op == dxil::OP_ASIN) emit_atan(vd, 1); else { emit_atan(1, 1); v_mov_imm(2, 0x3FC90FDBu); vop2(0x04, vd, 2, 1); }
                break;
            }
            case dxil::OP_CNTB: vop3(0x31E, vd, 0x100u + load_v(ir, ir.iop(in, 1), 1), 0x80u); break;
            case dxil::OP_FMIN: case dxil::OP_FMAX: case dxil::OP_IMIN: case dxil::OP_IMAX: case dxil::OP_UMIN: case dxil::OP_UMAX: {
                static constexpr uint8_t M[6] = {0x10, 0x0F, 0x12, 0x11, 0x14, 0x13};
                uint32_t a = load_v(ir, ir.iop(in, 1), 1), b = load_v(ir, ir.iop(in, 2), 2); vop2(M[op - dxil::OP_FMAX], vd, a, b); break;
            }
            case dxil::OP_FMAD: case dxil::OP_FMA: { uint32_t a = load_v(ir, ir.iop(in, 1), 1), b = load_v(ir, ir.iop(in, 2), 2), c = load_v(ir, ir.iop(in, 3), 6); v_fma_f32(vd, a, b, c); break; }
            case dxil::OP_IMAD: case dxil::OP_UMAD: { uint32_t a = load_v(ir, ir.iop(in, 1), 1), b = load_v(ir, ir.iop(in, 2), 2); v_mul_lo_u32(1, a, b); uint32_t c = load_v(ir, ir.iop(in, 3), 2); vop2(0x25, vd, 1, c); break; }
            case dxil::OP_DOT2: case dxil::OP_DOT3: case dxil::OP_DOT4: {
                uint32_t n = op - dxil::OP_DOT2 + 2u, a = load_v(ir, ir.iop(in, 1), 1), b = load_v(ir, ir.iop(in, 1 + n), 2); vop2(0x08, vd, a, b);
                for (uint32_t i = 1; i < n; ++i) { a = load_v(ir, ir.iop(in, 1 + i), 1); b = load_v(ir, ir.iop(in, 1 + n + i), 2); v_fma_f32(vd, a, b, vd); }
                break;
            }
            case dxil::OP_ISNAN: { uint32_t a = load_v(ir, ir.iop(in, 1), 1); vcmp(0x18, a, a); vop3(0x101, vd, 0x80u, 0x81u, 0x6Au); break; }
            case dxil::OP_ISINF: case dxil::OP_ISFIN: {
                uint32_t a = load_v(ir, ir.iop(in, 1), 1); v_mov_imm(2, 0x7FFFFFFFu); vop2(0x1B, 6, a, 2);
                v_mov_imm(2, 0x7F800000u); vcmp(op == dxil::OP_ISINF ? 0x4Au : 0x49u, 6, 2); vop3(0x101, vd, 0x80u, 0x81u, 0x6Au); break;
            }
            case dxil::OP_BFI: {
                uint32_t wr = load_v(ir, ir.iop(in, 1), 1), or_ = load_v(ir, ir.iop(in, 2), 2);
                v_mov_imm(7, 1u); vop2(0x18, 6, wr, 7); vop2_s0(0x25, 6, 0xC1u, 6); vop2(0x18, 6, or_, 6);
                uint32_t v3 = load_v(ir, ir.iop(in, 3), 7); vop2(0x18, 7, or_, v3);
                uint32_t v4 = load_v(ir, ir.iop(in, 4), 1); vop3(0x212, vd, 0x106u, 0x107u, 0x100u + v4); break;
            }
            case dxil::OP_IBFE: case dxil::OP_UBFE: {
                uint32_t a = load_v(ir, ir.iop(in, 3), 6), b = load_v(ir, ir.iop(in, 2), 2), c = load_v(ir, ir.iop(in, 1), 1);
                vop3(op == dxil::OP_IBFE ? 0x211u : 0x210u, vd, 0x100u + a, 0x100u + b, 0x100u + c); break;
            }
            case dxil::OP_F32_TO_F16: { vop1(0x0A, vd, load_v(ir, ir.iop(in, 1), 1)); v_mov_imm(1, 0xFFFFu); vop2(0x1B, vd, vd, 1); break; }
            case dxil::OP_F16_TO_F32: vop1(0x0B, vd, load_v(ir, ir.iop(in, 1), 1)); break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; break;
        }
    }

    HD_STAGE void emit_phi_copies(const IrState& ir, uint32_t src_bb, uint32_t dst_bb, uint32_t cond_mode,
                                  uint32_t sc_phi = 0xFFFFu, uint32_t sc_inc = 0xFFFFu, uint32_t sc_hdr = 0xFFFFu) {
        uint8_t dr[MAX_PHI], is_hi[MAX_PHI]; uint32_t svid[MAX_PHI]; bool needs_tmp = false;
        uint32_t np = ir.gather_phis(src_bb, dst_bb, dr, svid, is_hi, needs_tmp);
        auto get_val = [&](uint32_t i, uint32_t tmp) -> uint32_t {
            if (sc_phi != 0xFFFFu && (svid[i] == sc_phi || svid[i] == sc_inc)) { v_mov_s(tmp, 92); return tmp; }
            if (ir.is_const(svid[i])) { v_mov_imm(tmp, is_hi[i] ? ir.cbits_hi(svid[i]) : ir.cbits(svid[i])); return tmp; }
            return is_hi[i] ? ir.val[svid[i]].reg_hi : ir.val[svid[i]].reg;
        };
        if (!needs_tmp) {
            for (uint32_t i = 0; i < np; ++i) {
                if (sc_phi != 0xFFFFu && svid[i] == sc_inc && dst_bb == sc_hdr) continue;
                if (!cond_mode) {
                    if (sc_phi != 0xFFFFu && (svid[i] == sc_phi || svid[i] == sc_inc)) v_mov_s(dr[i], 92);
                    else if (ir.is_const(svid[i])) v_mov_imm(dr[i], is_hi[i] ? ir.cbits_hi(svid[i]) : ir.cbits(svid[i]));
                    else v_mov(dr[i], is_hi[i] ? ir.val[svid[i]].reg_hi : ir.val[svid[i]].reg);
                } else if (sc_phi != 0xFFFFu && (svid[i] == sc_phi || svid[i] == sc_inc)) {
                    vop3(0x101, dr[i], cond_mode == 1 ? (0x100u + dr[i]) : 92u, cond_mode == 1 ? 92u : (0x100u + dr[i]), 0x6Au);
                } else {
                    uint32_t sr = get_val(i, 1);
                    v_cndmask(dr[i], cond_mode == 1 ? dr[i] : sr, cond_mode == 1 ? sr : dr[i]);
                }
            }
            return;
        }
        for (uint32_t i = 0; i < np; ++i) {
            if (sc_phi != 0xFFFFu && svid[i] == sc_inc && dst_bb == sc_hdr) continue;
            v_mov(ir.phi_base + i, get_val(i, ir.phi_base + i));
        }
        for (uint32_t i = 0; i < np; ++i) {
            if (sc_phi != 0xFFFFu && svid[i] == sc_inc && dst_bb == sc_hdr) continue;
            if (!cond_mode) v_mov(dr[i], ir.phi_base + i);
            else v_cndmask(dr[i], cond_mode == 1 ? dr[i] : (ir.phi_base + i), cond_mode == 1 ? (ir.phi_base + i) : dr[i]);
        }
    }

    HD_STAGE void emit_inst(IrState& ir, uint32_t ii, uint32_t next_ii) {
        if (ir.is_skipped(ii)) return;
        const Inst& in = ir.inst[ii];
        uint32_t vd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0, prev_vcc = vcc_vid;
        vcc_vid = 0xFFFFu;

        switch (in.kind) {
            case I_BINOP: {
                if (ir.is_i64(in.ty)) {
                    uint32_t vh = ir.val[in.vid].reg_hi;
                    uint32_t al = load_v(ir, ir.iop(in, 0), 4), ah = load_vh(ir, ir.iop(in, 0), 5);
                    uint32_t bl = load_v(ir, ir.iop(in, 1), 6), bh = load_vh(ir, ir.iop(in, 1), 7);
                    if (in.op == 0)      add64_v(vd, vh, al, ah, bl, bh);
                    else if (in.op == 1) sub64_v(vd, vh, al, ah, bl, bh);
                    else if (in.op == 2) {
                        v_mul_lo_u32(1, al, bl); v_mul_hi_u32(2, al, bl);
                        v_mul_lo_u32(6, al, bh); vop2(0x25, 2, 2, 6);
                        v_mul_lo_u32(6, ah, bl); vop2(0x25, vh, 2, 6); v_mov(vd, 1);
                    } else if (in.op >= 3 && in.op <= 6) {
                        emit_div64(vd, vh, al, ah, bl, bh, in.op == 4 || in.op == 6, in.op >= 5);
                    } else if (in.op >= 10 && in.op <= 12) {
                        static constexpr uint8_t B[3] = {0x1B, 0x1C, 0x1D};
                        vop2(B[in.op - 10], vd, al, bl); vop2(B[in.op - 10], vh, ah, bh);
                    } else if (in.op >= 7 && in.op <= 9) {
                        if (!ir.is_const(ir.iop(in, 1))) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; break; }
                        uint32_t sh = ir.cint(ir.iop(in, 1)) & 63u;
                        if (in.op == 7) {
                            if (sh >= 32) { vop2_s0(0x18, vh, 0x80u + (sh - 32), al); v_mov_imm(vd, 0); }
                            else if (sh == 0) { v_mov(vd, al); v_mov(vh, ah); }
                            else { vop2_s0(0x19, 1, 0x80u + (32 - sh), al); vop2_s0(0x18, 2, 0x80u + sh, ah); vop2(0x1C, vh, 1, 2); vop2_s0(0x18, vd, 0x80u + sh, al); }
                        } else {
                            uint32_t srop = (in.op == 9) ? 0x1Au : 0x19u;
                            if (sh >= 32) { vop2_s0(srop, vd, 0x80u + (sh - 32), ah); if (in.op == 9) vop2_s0(0x1A, vh, 0x9Fu, ah); else v_mov_imm(vh, 0); }
                            else if (sh == 0) { v_mov(vd, al); v_mov(vh, ah); }
                            else { vop2_s0(0x18, 1, 0x80u + (32 - sh), ah); vop2_s0(0x19, 2, 0x80u + sh, al); vop2(0x1C, vd, 1, 2); vop2_s0(srop, vh, 0x80u + sh, ah); }
                        }
                    } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                    break;
                }
                if (ir.is_f(in.ty) && (in.op == 0 || in.op == 1) && (in.fmf & 1u)) {
                    for (int side = 0; side < 2; ++side) {
                        uint32_t mv = ir.iop(in, side);
                        if (mv < ir.nval && ir.val[mv].kind == V_INST && ir.is_skipped(ir.val[mv].lo)) {
                            const Inst& fm = ir.inst[ir.val[mv].lo];
                            uint32_t ma = load_v(ir, ir.iop(fm, 0), 1), mb = load_v(ir, ir.iop(fm, 1), 2), mc = load_v(ir, ir.iop(in, 1 - side), 6);
                            v_fma_f32(vd, ma, mb, mc, in.op == 1 ? (side == 0 ? 0x80000000u : 0x20000000u) : 0u); return;
                        }
                    }
                }
                if (ir.is_f(in.ty)) {
                    if (in.op == 0 || in.op == 2) {
                        uint32_t op2 = (in.op == 0) ? 0x03u : 0x08u;
                        int32_t s0 = ir.is_const(ir.iop(in, 0)) ? inline_src(ir.cbits(ir.iop(in, 0))) : -1;
                        int32_t s1 = ir.is_const(ir.iop(in, 1)) ? inline_src(ir.cbits(ir.iop(in, 1))) : -1;
                        if (s0 >= 0 && !ir.is_const(ir.iop(in, 1)))      vop2_s0(op2, vd, uint32_t(s0), ir.val[ir.iop(in, 1)].reg);
                        else if (s1 >= 0 && !ir.is_const(ir.iop(in, 0))) vop2_s0(op2, vd, uint32_t(s1), ir.val[ir.iop(in, 0)].reg);
                        else { uint32_t a = load_v(ir, ir.iop(in, 0), 1), b = load_v(ir, ir.iop(in, 1), 2); vop2(op2, vd, a, b); }
                    } else if (in.op == 1) {
                        uint32_t a = load_v(ir, ir.iop(in, 0), 1), b = load_v(ir, ir.iop(in, 1), 2); vop2(0x04, vd, a, b);
                    } else if (in.op == 3 || in.op == 4) {
                        uint32_t a = load_v(ir, ir.iop(in, 0), 1), b = load_v(ir, ir.iop(in, 1), 2);
                        v_mov(4, a); v_mov(5, b); vop1_tr(0x2A, 6, 5);
                        v_mov_imm(1, 0x80000000u); vop2(0x1D, 7, 5, 1); v_mov_imm(2, 0x40000000u);
                        v_fma_f32(7, 7, 6, 2); vop2(0x08, 6, 6, 7); vop2(0x08, 6, 4, 6); vop3(0x227, vd, 0x106u, 0x105u, 0x104u);
                    } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                } else {
                    static constexpr uint8_t IOP[13] = {0x25, 0x26, 0, 0, 0, 0, 0, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D};
                    if (in.op == 0 || (in.op >= 7 && in.op <= 12)) {
                        int32_t s1 = ir.is_const(ir.iop(in, 1)) ? inline_src(ir.cbits(ir.iop(in, 1))) : -1;
                        if (s1 >= 0 && !ir.is_const(ir.iop(in, 0))) { vop2_s0(IOP[in.op], vd, uint32_t(s1), ir.val[ir.iop(in, 0)].reg); break; }
                    }
                    uint32_t a = load_v(ir, ir.iop(in, 0), 1), b = load_v(ir, ir.iop(in, 1), 2);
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
                uint32_t sv = ir.iop(in, 0), s = load_v(ir, sv, 1);
                uint16_t sty = ir.val[sv].ty;
                bool sb = ir.is_b(sty), db = ir.is_b(in.ty), s64 = ir.is_64(sty), d64 = ir.is_64(in.ty);
                if (in.op == 0) {
                    if (db) vop2_s0(0x1B, vd, 0x81u, s); else v_mov(vd, s);
                } else if (in.op == 1) {
                    if (sb) vop2_s0(0x1B, vd, 0x81u, s); else v_mov(vd, s);
                    if (d64) v_mov_imm(ir.val[in.vid].reg_hi, 0);
                } else if (in.op == 2) {
                    if (sb) vop2_s0(0x26, vd, 0x80u, s); else v_mov(vd, s);
                    if (d64) vop2_s0(0x1A, ir.val[in.vid].reg_hi, 0x9Fu, vd);
                } else if (in.op >= 3 && in.op <= 6 && !s64 && !d64) {
                    static constexpr uint8_t CV[4] = {0x07, 0x08, 0x06, 0x05};
                    vop1(CV[in.op - 3], vd, s);
                } else if (in.op == 11 && s64 == d64) {
                    v_mov(vd, s); if (d64) v_mov(ir.val[in.vid].reg_hi, load_vh(ir, sv, 2));
                } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                break;
            }
            case I_CMP: {
                uint32_t cop = 0;
                if (ir.is_64(ir.val[ir.iop(in, 0)].ty)) {
                    if (in.op < 32u || in.op > 41u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; break; }
                    uint32_t al = load_v(ir, ir.iop(in, 0), 4), ah = load_vh(ir, ir.iop(in, 0), 5);
                    uint32_t bl = load_v(ir, ir.iop(in, 1), 6), bh = load_vh(ir, ir.iop(in, 1), 7);
                    if (in.op == 32) { vcmp(0x4A, ah, bh); s_mov_s(90, 0x6Au); vcmp(0x4A, al, bl); sop2(0x16, 0x6Au, 0x6Au, 90); }
                    else if (in.op == 33) { vcmp(0x4D, ah, bh); s_mov_s(90, 0x6Au); vcmp(0x4D, al, bl); sop2(0x18, 0x6Au, 0x6Au, 90); }
                    else {
                        static constexpr uint8_t HI_C[8] = {0x4C,0x4C,0x49,0x49,0x44,0x44,0x41,0x41};
                        static constexpr uint8_t LO_C[8] = {0x4C,0x4E,0x49,0x4B,0x4C,0x4E,0x49,0x4B};
                        vcmp(0x4A, ah, bh); s_mov_s(90, 0x6Au);
                        vcmp(HI_C[in.op - 34u], ah, bh); s_mov_s(91, 0x6Au);
                        vcmp(LO_C[in.op - 34u], al, bl); sop2(0x16, 0x6Au, 0x6Au, 90); sop2(0x18, 0x6Au, 0x6Au, 91);
                    }
                    vop3(0x101, vd, 0x80u, 0x81u, 0x6Au); break;
                }
                if (in.op < 16u) { static constexpr uint8_t FC[16] = {0x10,0x12,0x14,0x16,0x11,0x13,0x15,0x17,0x18,0x1A,0x1C,0x1E,0x19,0x1B,0x1D,0x1F}; cop = FC[in.op]; }
                else if (in.op >= 32u && in.op <= 41u) { static constexpr uint8_t IC[10] = {0x4A,0x4D,0x4C,0x4E,0x49,0x4B,0x44,0x46,0x41,0x43}; cop = IC[in.op - 32u]; }
                else { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                if (ir.is_const(ir.iop(in, 0)) && !ir.is_const(ir.iop(in, 1))) {
                    uint32_t bits = ir.cbits(ir.iop(in, 0)); int32_t il = inline_src(bits);
                    vcmp_s0(cop, il >= 0 ? uint32_t(il) : 0xFFu, ir.val[ir.iop(in, 1)].reg); if (il < 0) w(bits);
                } else if (ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) {
                    uint32_t bits = ir.cbits(ir.iop(in, 1)); int32_t il = inline_src(bits);
                    vcmp_s0((cop & ~5u) | ((cop & 1u) << 2) | ((cop & 4u) >> 2), il >= 0 ? uint32_t(il) : 0xFFu, ir.val[ir.iop(in, 0)].reg); if (il < 0) w(bits);
                } else { uint32_t a = load_v(ir, ir.iop(in, 0), 1), b = load_v(ir, ir.iop(in, 1), 2); vcmp(cop, a, b); }
                bool fused = (in.vid < MAX_VALS && ir.use_cnt[in.vid] == 1u && next_ii < ir.ninst && ir.inst[next_ii].bb == in.bb) &&
                             ((ir.inst[next_ii].kind == I_BRC && ir.iop(ir.inst[next_ii], 2) == in.vid) || (ir.inst[next_ii].kind == I_SEL && ir.iop(ir.inst[next_ii], 0) == in.vid));
                if (fused) vcc_vid = in.vid; else vop3(0x101, vd, 0x80u, 0x81u, 0x6Au);
                break;
            }
            case I_SEL: {
                if (ir.iop(in, 0) != prev_vcc) vcmp_s0(0x4D, 0x80u, load_v(ir, ir.iop(in, 0), 6));
                uint32_t fv = load_v(ir, ir.iop(in, 2), 2), tv = load_v(ir, ir.iop(in, 1), 1);
                v_cndmask(vd, fv, tv);
                if (ir.is_64(in.ty)) {
                    uint32_t fvh = load_vh(ir, ir.iop(in, 2), 2), tvh = load_vh(ir, ir.iop(in, 1), 1);
                    v_cndmask(ir.val[in.vid].reg_hi, fvh, tvh);
                }
                break;
            }
            case I_ALLOCA: break;
            case I_GEP: {
                if (in.fn == 0) break;
                uint32_t bv = ir.iop(in, 0), foff = ir.iop(in, 3);
                uint32_t dummy_as, dummy_cg, dummy_co;
                ptr_addr(ir, bv, dummy_as, dummy_cg, dummy_co);
                if (in.n >= 2) {
                    uint32_t iv = load_v(ir, ir.iop(in, 1), 1), str = ir.iop(in, 2);
                    if (str == 4u) vop2_s0(0x18, 1, 0x82u, iv);
                    else if (str == 8u) vop2_s0(0x18, 1, 0x83u, iv);
                    else { v_mov_imm(2, str); v_mul_lo_u32(1, iv, 2); }
                    vop2(0x25, 6, 6, 1);
                }
                if (foff) { v_mov_imm(1, foff); vop2(0x25, vd, 6, 1); } else v_mov(vd, 6);
                break;
            }
            case I_LOAD: {
                uint32_t as, cg, coff;
                if (!ptr_addr(ir, ir.iop(in, 0), as, cg, coff)) {
                    if (ir.is_64(in.ty) || cg >= ir.nval || ir.val[cg].kind != V_GLOB) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                    uint32_t init_v = ir.val[cg].lo;
                    if (coff != 0xFFFFFFFFu) {
                        uint32_t idx = coff >> 2, val32 = 0;
                        if (init_v < ir.nval && ir.val[init_v].kind == V_CDATA && idx < ir.val[init_v].hi) val32 = ir.cpool[ir.val[init_v].lo + idx];
                        else if (init_v < ir.nval && ir.val[init_v].kind == V_CAGG && idx < ir.val[init_v].hi) val32 = ir.cbits(ir.cpool[ir.val[init_v].lo + idx]);
                        v_mov_imm(vd, val32);
                    } else {
                        if (cglob_fix_n >= 64u) { st = GPUSC_ERR_OUT_OF_SCRATCH; break; }
                        s_getpc(10);
                        cglob_fix_pos[cglob_fix_n] = len; cglob_fix_off[cglob_fix_n++] = cg;
                        v_mov_imm(1, 0x12345678u);
                        vop2(0x25, 6, 6, 1);
                        vop3(0x300, 4, 10, 0x106u, 0, 0x6Au); vop3(0x120, 5, 11, 0x80u, 0x6Au, 0x7Cu);
                        g_load(vd, 4, 0, false); s_wait_vm();
                    }
                    break;
                }
                ds_load(vd, 6, ir.is_64(in.ty)); break;
            }
            case I_STORE: {
                uint32_t as, cg, coff;
                if (!ptr_addr(ir, ir.iop(in, 0), as, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                bool b64 = ir.is_64(in.ty);
                if (b64) { v_mov(4, load_v(ir, ir.iop(in, 1), 1)); v_mov(5, load_vh(ir, ir.iop(in, 1), 2)); ds_store(6, 4, true); }
                else ds_store(6, load_v(ir, ir.iop(in, 1), 1), false);
                break;
            }
            case I_RMW: {
                uint32_t as, cg, coff;
                if (in.op == 4u || in.op >= 11u || !ptr_addr(ir, ir.iop(in, 0), as, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                bool b64 = ir.is_64(in.ty);
                if (b64) { v_mov(4, load_v(ir, ir.iop(in, 1), 1)); v_mov(5, load_vh(ir, ir.iop(in, 1), 2)); ds_rmw(in.op, vd, 6, 4, true); }
                else ds_rmw(in.op, vd, 6, load_v(ir, ir.iop(in, 1), 1), false);
                break;
            }
            case I_CMPXCHG: {
                uint32_t as, cg, coff;
                if (!ptr_addr(ir, ir.iop(in, 0), as, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                int32_t ai = ir.find_agg(in.vid);
                bool b64 = ir.is_64(in.ty);
                uint32_t old_r = (ai >= 0 && ir.agg[ai].c[0]) ? ir.agg[ai].c[0] : 1u;
                if (b64) {
                    v_mov(4, load_v(ir, ir.iop(in, 1), 1)); v_mov(5, load_vh(ir, ir.iop(in, 1), 2));
                    v_mov(1, load_v(ir, ir.iop(in, 2), 1)); v_mov(2, load_vh(ir, ir.iop(in, 2), 2));
                    ds_cmpxchg(old_r, 6, 4, 1, true);
                    if (ai >= 0 && ir.agg[ai].c[1]) {
                        vcmp(0x4A, old_r, 4); s_mov_s(90, 0x6Au);
                        vcmp(0x4A, old_r + 1u, 5); sop2(0x16, 0x6Au, 0x6Au, 90);
                        vop3(0x101, ir.agg[ai].c[1], 0x80u, 0x81u, 0x6Au);
                    }
                } else {
                    uint32_t cv = load_v(ir, ir.iop(in, 1), 4), nv = load_v(ir, ir.iop(in, 2), 5);
                    ds_cmpxchg(old_r, 6, cv, nv, false);
                    if (ai >= 0 && ir.agg[ai].c[1]) { vcmp(0x4A, old_r, cv); vop3(0x101, ir.agg[ai].c[1], 0x80u, 0x81u, 0x6Au); }
                }
                break;
            }
            case I_CALL: emit_call(ir, in); break;
            case I_EXTVAL: case I_PHI: break;
            case I_BR: emit_phi_copies(ir, in.bb, ir.iop(in, 0), 0); if (ir.nbb > 1) go(ir.iop(in, 0), 0x7Eu); break;
            case I_BRC:
                if (ir.iop(in, 2) != prev_vcc) vcmp_s0(0x4D, 0x80u, load_v(ir, ir.iop(in, 2), 6));
                emit_phi_copies(ir, in.bb, ir.iop(in, 0), 1); emit_phi_copies(ir, in.bb, ir.iop(in, 1), 2);
                go(ir.iop(in, 0), 0x6Au); sop2(0x22, 90, 0x7Eu, 0x6Au); go(ir.iop(in, 1), 90); break;
            case I_SW: {
                v_mov(4, load_v(ir, ir.iop(in, 0), 6)); s_mov_s(90, 0x7Eu);
                for (uint32_t c = 0; c < in.n; ++c) {
                    v_mov_imm(7, ir.cint(ir.sw_val(in, c))); vcmp(0x4A, 4, 7); sop2(0x22, 90, 90, 0x6Au);
                    emit_phi_copies(ir, in.bb, ir.sw_bb(in, c), 1); go(ir.sw_bb(in, c), 0x6Au);
                }
                s_mov_s(0x6Au, 90); emit_phi_copies(ir, in.bb, ir.iop(in, 1), 1); go(ir.iop(in, 1), 0x6Au); break;
            }
            case I_RET: case I_UNREACH:
                if (ir.nbb > 1) { if (big_cfg) v_mov_imm(8, 0xFFFFu); else sop2(0x22, 88, 88, 0x7Eu); }
                break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; break;
        }
    }

    HD_STAGE GpuscStatus emit(IrState& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint32_t*>(out_bytes);
        cap = out_cap_bytes >> 2; len = 0; ov = false; st = GPUSC_OK; arch = target_arch;
        vcc_vid = 0xFFFFu; ir.nhdl = 0; cglob_fix_n = 0;
        big_cfg = (ir.nbb > 64u);
        is_3d = (ir.nt[1] > 1u || ir.nt[2] > 1u);
        if (!ir.alloc_regs(big_cfg ? 9u : 8u, 240, 252, false, 0x80000u, 0, 1)) return GPUSC_ERR_OUT_OF_SCRATCH;
        valu_seq = 1; valu_ready = 0; vcc_age = 0; vcc_src = 0;
        for (uint32_t i = 0; i < ir.max_reg; ++i) v_age[i] = 0;

        // 4-arg ABI: 0x00=cb0, 0x08=srv0, 0x10=uav0, 0x18=res_table, 0x2c=wg_size_x; gid.x/y/z = s13/s14/s15 (RDNA2/3)
        s_load(0, 2, 0, 0x2c); s_load(2, 4, 0, 0x00); s_load(1, 8, 0, 0x10); s_wait_lgkm();
        s_and_imm(2, 2, 0xFFFFu);
        if (!is_3d) {
            v_mov_imm(1, 0x3FFu); vop2(0x1B, 0, 0, 1);
            v_mov_s(1, is_r4() ? 0x75u : 13u); v_mov_s(2, 2); v_mul_lo_u32(3, 1, 2); vop2(0x25, 3, 3, 0);
        }

        uint8_t pend[4]; uint32_t npend = 0;
        auto flush_cb = [&]() { if (!npend) return; s_wait_lgkm(); for (uint32_t k = 0; k < npend; ++k) v_mov_s(pend[k], 10 + k); npend = 0; };
        for (uint32_t i = 0; i < ir.ncb; ++i) { s_load(0, 10 + npend, 4, ir.cb_off[i] * 4u); pend[npend++] = ir.cb_reg[i]; if (npend == 4u) flush_cb(); }
        flush_cb();

        if (ir.nbb == 1) {
            for (uint32_t p = ir.tmp.ra.bs[0], e = ir.tmp.ra.be[0]; p <= e && st == GPUSC_OK; ++p)
                emit_inst(ir, ir.tmp.ra.order[p], p < e ? ir.tmp.ra.order[p + 1] : 0xFFFFFFFFu);
            s_endpgm();
        } else if (big_cfg) {
            // >64 BBs: v8 holds per-lane next BB ID (v1..v7 remain free scratch)
            v_mov_imm(8, 0);
            uint32_t loop_top = len;
            for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUSC_OK; ++ri) {
                uint32_t b = ir.rpo[ri]; reset_alu();
                v_mov_imm(1, b); vcmp(0x4A, 8, 1);
                s_and_saveexec(89, 0x6Au);
                uint32_t br_skip = s_br(1);
                for (uint32_t p = ir.tmp.ra.bs[ri], e = ir.tmp.ra.be[ri]; p <= e && st == GPUSC_OK; ++p)
                    emit_inst(ir, ir.tmp.ra.order[p], p < e ? ir.tmp.ra.order[p + 1] : 0xFFFFFFFFu);
                patch_br(br_skip, len); s_mov_s(0x7Eu, 89); reset_alu();
            }
            if (ir.has_backedge) { v_mov_imm(1, 0xFFFFu); vcmp(0x4D, 8, 1); w(0xBF07806Au); patch_br(s_br(0), loop_top); }
            s_endpgm();
        } else {
            uint16_t rpos[MAX_BBS]; uint32_t bb_pos[MAX_BBS], back_ri = ir.rpo_n;
            for (uint32_t i = 0; i < ir.nbb; ++i) { rpos[i] = 0xFFFFu; bb_pos[i] = 0; }
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) rpos[ir.rpo[ri]] = uint16_t(ri);
            for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) {
                uint64_t sm[4] = {ir.succ[ir.rpo[ri]][0], ir.succ[ir.rpo[ri]][1], ir.succ[ir.rpo[ri]][2], ir.succ[ir.rpo[ri]][3]};
                for (uint32_t v = IrState::bs_pop_first(sm); v != 0xFFFFFFFFu; v = IrState::bs_pop_first(sm))
                    if (rpos[v] <= ri && rpos[v] < back_ri) back_ri = rpos[v];
            }
            uint32_t sl_pre = 0xFFFFFFFFu, sl_h = 0xFFFFFFFFu, sl_l = 0xFFFFFFFFu, sl_m = 0xFFFFFFFFu;
            bool has_sl = ir.find_simple_loop(sl_pre, sl_h, sl_l, sl_m);
            s_mov_s(88, 0x7Eu); s_mov_s(20, 0x7Eu);
            for (uint32_t ri = 1; ri < ir.rpo_n; ++ri) s_mov_s(20u + ir.rpo[ri], 0x80u);
            uint32_t loop_top = len;
            for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUSC_OK; ++ri) {
                if (ri == back_ri) loop_top = len;
                uint32_t b = ir.rpo[ri];
                if (has_sl && b == sl_h) {
                    // Uniform scalarized loop counter using s92 (counter) and s93 (exact CBV bound)
                    uint32_t sc_phi = 0xFFFFu, sc_inc = 0xFFFFu, sc_cb_off = 0xFFFFu;
                    if (sl_l != sl_h) {
                        uint32_t act[4], na = 0;
                        for (uint32_t i = ir.bb[sl_l].first, e = i + ir.bb[sl_l].n; i < e; ++i) {
                            const Inst& ci = ir.inst[i];
                            if (ci.kind == I_EXTVAL || ir.is_hoistable_cb(ci, 0x80000u)) continue;
                            if (na < 4u) act[na++] = i; else { na = 99u; break; }
                        }
                        if (na == 3u) {
                            uint32_t l0 = act[0];
                            const Inst &i0 = ir.inst[act[0]], &i1 = ir.inst[act[1]], &i2 = ir.inst[act[2]];
                            if (i0.kind == I_BINOP && i0.op == 0 && !ir.is_f(i0.ty) && !ir.is_64(i0.ty) &&
                                i1.kind == I_CMP && i1.op == 36 && i2.kind == I_BRC && ir.iop(i2, 0) == sl_h && ir.iop(i2, 1) == sl_m && ir.iop(i2, 2) == i1.vid &&
                                ir.iop(i1, 0) == i0.vid && ir.is_const(ir.iop(i0, 1)) && ir.cint(ir.iop(i0, 1)) == 1u) {
                                uint32_t pv = ir.iop(i0, 0), bv = ir.iop(i1, 1);
                                if (pv < ir.nval && ir.val[pv].kind == V_INST && ir.inst[ir.val[pv].lo].kind == I_PHI && ir.inst[ir.val[pv].lo].bb == sl_h) {
                                    uint32_t phi_ii = ir.val[pv].lo;
                                    const Inst& pi = ir.inst[phi_ii];
                                    bool init0 = true;
                                    for (uint32_t k = 0; k < pi.n; ++k) {
                                        uint32_t pb = ir.phi_bb(pi, k), fv = ir.phi_v(pi, k);
                                        if (pb == sl_l) { if (fv != i0.vid) init0 = false; }
                                        else if (!ir.is_const(fv) || ir.cint(fv) != 0u) init0 = false;
                                    }
                                    // Match bound strictly by IR value (extractvalue of hoistable CBV0 load)
                                    uint32_t b_cb = 0xFFFFu;
                                    if (bv < ir.nval && ir.val[bv].kind == V_INST && ir.inst[ir.val[bv].lo].kind == I_EXTVAL) {
                                        const Inst& ev = ir.inst[ir.val[bv].lo];
                                        uint32_t cbv = ir.iop(ev, 0), comp = ir.iop(ev, 1);
                                        if (cbv < ir.nval && ir.val[cbv].kind == V_INST && comp < 4u && ir.is_hoistable_cb(ir.inst[ir.val[cbv].lo], 0x80000u))
                                            b_cb = ir.cint(ir.iop(ir.inst[ir.val[cbv].lo], 2)) * 4u + comp;
                                    }
                                    bool only_cnt = init0 && (b_cb != 0xFFFFu);
                                    for (uint32_t ii = 0; ii < ir.ninst && only_cnt; ++ii) {
                                        if (ii == l0 || ii == phi_ii) continue;
                                        const Inst& ci = ir.inst[ii];
                                        if (ci.kind == I_PHI) {
                                            for (uint32_t k = 0; k < ci.n; ++k)
                                                if (ir.phi_v(ci, k) == pv && (ci.bb != sl_m || ir.phi_bb(ci, k) == sl_l)) only_cnt = false;
                                        } else {
                                            ir.for_each_op(ci, [&](uint32_t ov) { if (ov == pv) only_cnt = false; });
                                        }
                                    }
                                    if (only_cnt) { sc_phi = pv; sc_inc = i0.vid; sc_cb_off = b_cb; }
                                }
                            }
                        }
                    }
                    s_mov_s(0x7Eu, 20u + sl_h); s_mov_s(20u + sl_h, 0x80u);
                    uint32_t br_skip = s_br(1);
                    s_mov_s(89, 0x7Eu);
                    if (sc_phi != 0xFFFFu) { s_mov_s(92, 0x80u); s_load(0, 93, 4, sc_cb_off * 4u); s_wait_lgkm(); }
                    while (len & 15u) w(0xBF800000u); // 64B I-cache align loop header (s_nop 0)
                    uint32_t hdr_pos = len; bb_pos[sl_h] = len; reset_alu();
                    uint32_t ri_end = rpos[sl_l];
                    uint32_t br_exit[4]; uint32_t n_exit = 0;
                    for (uint32_t li = ri; li <= ri_end && st == GPUSC_OK; ++li) {
                        uint32_t lb = ir.rpo[li];
                        if (sc_phi != 0xFFFFu && lb == sl_l) {
                            uint8_t dr[MAX_PHI], ih[MAX_PHI]; uint32_t sv[MAX_PHI]; bool nt = false;
                            uint32_t np = ir.gather_phis(lb, sl_h, dr, sv, ih, nt), nh = 0;
                            for (uint32_t k = 0; k < np; ++k) if (sv[k] != sc_inc) nh++;
                            w(0x805C815Cu); // s_add_u32 s92, s92, 1
                            w(0xBF0A5D5Cu); // s_cmp_lt_u32 s92, s93
                            if (!nh) {
                                patch_br(s_br(0), hdr_pos);
                            } else {
                                uint32_t br_done = s_br(3);
                                emit_phi_copies(ir, lb, sl_h, 0, sc_phi, sc_inc, sl_h);
                                patch_br(s_br(2), hdr_pos);
                                patch_br(br_done, len); reset_alu();
                            }
                            emit_phi_copies(ir, lb, sl_m, 0, sc_phi, sc_inc, sl_h);
                            continue;
                        }
                        uint32_t ps = ir.tmp.ra.bs[li], pe = ir.tmp.ra.be[li];
                        for (uint32_t p = ps; p < pe && st == GPUSC_OK; ++p)
                            emit_inst(ir, ir.tmp.ra.order[p], ir.tmp.ra.order[p + 1]);
                        const Inst& t = ir.inst[ir.tmp.ra.order[pe]];
                        if (t.kind == I_BR) {
                            emit_phi_copies(ir, lb, ir.iop(t, 0), 0, sc_phi, sc_inc, sl_h);
                            if (ir.iop(t, 0) == sl_h) patch_br(s_br(2), hdr_pos);
                        } else if (t.kind == I_BRC) {
                            if (ir.iop(t, 2) != vcc_vid) vcmp_s0(0x4D, 0x80u, load_v(ir, ir.iop(t, 2), 6));
                            vcc_vid = 0xFFFFu;
                            uint32_t tb = ir.iop(t, 0), fb = ir.iop(t, 1);
                            if (tb == sl_m) {
                                emit_phi_copies(ir, lb, sl_m, 1, sc_phi, sc_inc, sl_h);
                                emit_phi_copies(ir, lb, fb, 2, sc_phi, sc_inc, sl_h);
                                sop2(0x22, 0x7Eu, 0x7Eu, 0x6Au);
                                if (fb == sl_h) patch_br(s_br(2), hdr_pos);
                                else if (n_exit < 4u) br_exit[n_exit++] = s_br(1);
                            } else {
                                emit_phi_copies(ir, lb, tb, 1, sc_phi, sc_inc, sl_h);
                                emit_phi_copies(ir, lb, sl_m, 2, sc_phi, sc_inc, sl_h);
                                sop2(0x16, 0x7Eu, 0x7Eu, 0x6Au);
                                if (tb == sl_h) patch_br(s_br(2), hdr_pos);
                                else if (n_exit < 4u) br_exit[n_exit++] = s_br(1);
                            }
                        }
                    }
                    for (uint32_t k = 0; k < n_exit; ++k) patch_br(br_exit[k], len);
                    go(sl_m, 89);
                    patch_br(br_skip, len); reset_alu();
                    ri = ri_end; continue;
                }
                if (ri == back_ri) { while (len & 15u) w(0xBF800000u); loop_top = len; }
                bb_pos[b] = len; reset_alu();
                uint32_t br_defer = 0xFFFFFFFFu;
                if (ir.has_backedge && IrState::bs_get(ir.bb_barrier, b)) { w(0xBF070000u | (88u << 8) | (20u + b)); br_defer = s_br(0); }
                s_mov_s(0x7Eu, 20u + b); s_mov_s(20u + b, 0x80u);
                uint32_t br_skip = s_br(1);
                for (uint32_t p = ir.tmp.ra.bs[ri], e = ir.tmp.ra.be[ri]; p <= e && st == GPUSC_OK; ++p)
                    emit_inst(ir, ir.tmp.ra.order[p], p < e ? ir.tmp.ra.order[p + 1] : 0xFFFFFFFFu);
                patch_br(br_skip, len); reset_alu();
                if (br_defer != 0xFFFFFFFFu) { patch_br(br_defer, len); reset_alu(); }
                if (!ir.has_barrier) {
                    uint32_t ih = 0xFFFFFFFFu;
                    uint64_t sm[4] = {ir.succ[b][0], ir.succ[b][1], ir.succ[b][2], ir.succ[b][3]};
                    for (uint32_t v = IrState::bs_pop_first(sm); v != 0xFFFFFFFFu; v = IrState::bs_pop_first(sm))
                        if (rpos[v] <= ri && (ih == 0xFFFFFFFFu || rpos[v] > rpos[ih])) ih = v;
                    if (ih != 0xFFFFFFFFu) { w(0xBF078000u | (20u + ih)); patch_br(s_br(0), bb_pos[ih]); }
                }
            }
            if (ir.has_backedge && !has_sl) { w(0xBF078058u); patch_br(s_br(0), loop_top); }
            s_endpgm();
        }
        if (cglob_fix_n && st == GPUSC_OK) {
            for (uint32_t f = 0; f < cglob_fix_n; ++f) {
                uint32_t cg = cglob_fix_off[f], tbl_pos = len;
                uint32_t init_v = (cg < ir.nval) ? ir.val[cg].lo : 0;
                if (init_v < ir.nval && ir.val[init_v].kind == V_CDATA)
                    for (uint32_t k = 0; k < ir.val[init_v].hi; ++k) w(ir.cpool[ir.val[init_v].lo + k]);
                else if (init_v < ir.nval && ir.val[init_v].kind == V_CAGG)
                    for (uint32_t k = 0; k < ir.val[init_v].hi; ++k) w(ir.cbits(ir.cpool[ir.val[init_v].lo + k]));
                else w(0);
                uint32_t p = cglob_fix_pos[f];
                if (!ov && p + 1 < cap) buf[p + 1] = (tbl_pos - p) * 4u;
            }
        }
        if (st != GPUSC_OK) return st;
        if (ov) return GPUSC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 4u; return GPUSC_OK;
    }
};

} // namespace gpusc
