#pragma once
#include "dxil_ir.hpp"

namespace gpusc {

struct SassEmitter {
    uint64_t* buf;
    uint32_t  cap, len, pred_vid, n_patch, arch, patch_pos[512];
    uint16_t  r_ready[256], p_ready, cyc, patch_bb[512];
    uint8_t   wbar[256], rbar[256], next_bar, wbar_live, rbar_live;
    bool      ov;
    GpuscStatus st;

    HD_FAST bool is_sm75() const { return arch == GPUSC_TARGET_SM75; }

    HD_FAST void reset_sched() {
        if (len && !ov && (len * 2u - 1u) < cap) {
            uint64_t& ph = buf[len * 2u - 1u];
            if (((ph >> 41) & 0xFu) < 6u) ph = (ph & ~(0x1Full << 41)) | (6ull << 41) | (1ull << 45);
        }
        cyc = 0; p_ready = 0;
        for (uint32_t i = 0; i < 256u; ++i) r_ready[i] = 0;
    }

    HD_FAST uint32_t ins(uint64_t lo, uint64_t hi,
                         const uint32_t* srcs, uint32_t nsrc, bool rd_p,
                         uint32_t dst, uint32_t dst_n, uint32_t lat,
                         bool wr_p, bool var_lat, bool rd_bar, bool sync_all, bool is_br) {
        uint32_t wm = 0, need = 1;
        for (uint32_t i = 0; i < nsrc; ++i) {
            uint32_t r = srcs[i]; if (r >= 255u) continue;
            wm |= wbar[r];
            if (r_ready[r] > cyc) { uint32_t d = uint32_t(r_ready[r] - cyc); if (d > need) need = d; }
        }
        for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) wm |= uint32_t(wbar[dst + k] | rbar[dst + k]);
        if (rd_p && p_ready > cyc) { uint32_t d = uint32_t(p_ready - cyc) + (is_br ? 8u : 0u); if (d > need) need = d; }
        if (sync_all) { wm |= uint32_t(wbar_live | rbar_live); if (!is_br && need < 10u) need = 10u; }
        if (wm) {
            uint8_t wc = uint8_t(wm & 0x1Fu), rc = uint8_t(wm & 0x20u);
            if (wc) { for (uint32_t i = 0; i < 256u; ++i) wbar[i] &= uint8_t(~wc); wbar_live &= uint8_t(~wc); }
            if (rc) { for (uint32_t i = 0; i < 256u; ++i) rbar[i] &= uint8_t(~rc); rbar_live &= uint8_t(~rc); }
        }
        if (need > 15u) need = 15u;
        if (len && !ov && (len * 2u - 1u) < cap) {
            uint64_t& ph = buf[len * 2u - 1u];
            if (need > uint32_t((ph >> 41) & 0xFu)) ph = (ph & ~(0x1Full << 41)) | (uint64_t(need) << 41) | ((need <= 11u ? 1ull : 0ull) << 45);
        }
        cyc = uint16_t(cyc + need);

        uint32_t wb = 7u, rb = 7u;
        if (var_lat && dst_n) {
            wb = next_bar; next_bar = uint8_t((next_bar + 1u) % 5u);
            uint8_t bm = uint8_t(1u << wb);
            if (wbar_live & bm) { wm |= bm; for (uint32_t i = 0; i < 256u; ++i) wbar[i] &= uint8_t(~bm); }
            wbar_live |= bm;
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { wbar[dst + k] |= bm; r_ready[dst + k] = uint16_t(cyc + 2u); }
        } else if (dst_n) {
            uint32_t l = lat < 6u ? 6u : lat;
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) r_ready[dst + k] = uint16_t(cyc + l);
        }
        bool has_rsrc = false;
        if (rd_bar) for (uint32_t i = 0; i < nsrc; ++i) if (srcs[i] < 255u) { has_rsrc = true; rbar[srcs[i]] |= 0x20u; }
        if (has_rsrc) { rb = 5u; rbar_live |= 0x20u; }
        if (wr_p) p_ready = uint16_t(cyc + (is_sm75() ? 6u : 5u));

        uint32_t ist = (wb < 7u || rb < 7u) ? 2u : (is_br ? 5u : 1u);
        uint64_t ctrl = (uint64_t(ist) << 41) | (1ull << 45) | (uint64_t(wb) << 46) | (uint64_t(rb) << 49) | (uint64_t(wm & 0x3Fu) << 52);
        uint32_t idx = len;
        if (len * 2u + 1u < cap) { buf[len * 2u] = lo; buf[len * 2u + 1u] = hi | ctrl; len++; } else ov = true;
        return idx;
    }

    HD_FAST void alu(uint64_t op, uint64_t hi, uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool imm_b = false, uint32_t lat = 6, bool rd_p = false, bool wr_p = false, uint32_t dn = 1) {
        uint32_t ss[3] = {a, imm_b ? 255u : b, c};
        uint64_t lo = (uint64_t(b) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | op;
        ins(lo, hi, ss, 3, rd_p, d, dn, lat, wr_p, false, false, false, false);
    }
    HD_FAST void vop(uint64_t lo, uint64_t hi, uint32_t d, uint32_t dn, uint32_t s0, uint32_t s1 = 255, uint32_t s2 = 255) {
        uint32_t ss[3] = {s0, s1, s2};
        ins(lo, hi, ss, 3, false, d, dn, 2, false, true, true, false, false);
    }

    HD_FAST void s_mov(uint32_t d, uint32_t s)       { if (d != s) alu(0x7202, 0x0F00, d, 0, s); }
    HD_FAST void s_mov_imm(uint32_t d, uint32_t imm) { alu(0x7802, 0x0F00, d, 0, imm, 255, true); }
    HD_FAST void s_mov_cb(uint32_t d, uint32_t off)  { alu(0x7A02, 0x0F00, d, 0, (off >> 2) << 8, 255, true); }
    HD_FAST void s_s2r(uint32_t d, uint32_t sr)      { vop((uint64_t(d) << 16) | 0x7919ull, uint64_t(sr) << 8, d, 1, 255); }
    HD_FAST void s_exit(uint32_t p = 7u)             { ins((uint64_t(p) << 12) | 0x94Dull, 0x03800000ull, nullptr, 0, p != 7u, 255, 0, 1, false, false, false, true, true); }
    HD_FAST void s_membar()                          { ins(0x7992ull, 0x2000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, false); }
    HD_FAST void s_bar()                             { ins(0x7B1Dull, is_sm75() ? 0ull : 0x10000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, true); reset_sched(); }

    HD_FAST uint32_t s_bra(uint32_t p = 7u) {
        uint32_t pos = ins((uint64_t(p) << 12) | 0x947ull, 0x03800000ull, nullptr, 0, p != 7u, 255, 0, 1, false, false, false, true, true);
        reset_sched(); return pos;
    }
    HD_FAST void patch_bra(uint32_t pos, uint32_t target) {
        if (ov || pos * 2u + 1u >= cap) return;
        int32_t d = (int32_t(target) - int32_t(pos) - 1) * 16;
        buf[pos * 2u] = (buf[pos * 2u] & 0xFFFFFFFFull) | (uint64_t(uint32_t(d)) << 32);
        buf[pos * 2u + 1u] = (buf[pos * 2u + 1u] & ~0x3FFFFull) | (d < 0 ? 0x3FFFFull : 0ull);
    }
    HD_FAST void add_patch(uint32_t pos, uint32_t bb) { if (n_patch < 512u) { patch_pos[n_patch] = pos; patch_bb[n_patch++] = uint16_t(bb); } else st = GPUSC_ERR_OUT_OF_SCRATCH; }

    HD_FAST void s_iadd3(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool nb = false) { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x07FFE000ull | c, d, a, b, c); }
    HD_FAST void s_iadd3_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t c = 255)            { alu(0x7810, 0x07FFE000ull | c, d, a, imm, c, true); }
    HD_FAST void s_imad(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255)                   { alu(0x7224, 0x078E0000ull | c, d, a, b, c); }
    HD_FAST void s_imad_hi(uint32_t d, uint32_t a, uint32_t b, bool sgn)                        { alu(0x7227, sgn ? 0x078E02FFull : 0x078E00FFull, d, a, b); }
    HD_FAST void s_imad_wide_cb(uint32_t d, uint32_t a, uint32_t c, uint32_t off)               { alu(0x7625, 0x078E0000ull | c, d, a, (off >> 2) << 8, c, true, 8, false, false, 2); }
    HD_FAST void s_lop3(uint32_t d, uint32_t a, uint32_t b, uint32_t c, uint32_t lut)           { alu(0x7212, 0x078E0000ull | (uint64_t(lut) << 8) | c, d, a, b, c); }
    HD_FAST void s_lop3_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t lut)                 { alu(0x7812, 0x078E00FFull | (uint64_t(lut) << 8), d, a, imm, 255, true); }
    HD_FAST void s_shl(uint32_t d, uint32_t a, uint32_t sh)                                     { alu(0x7219, 0x000006FFull, d, a, sh); }
    HD_FAST void s_shl_imm(uint32_t d, uint32_t a, uint32_t sh)                                 { alu(0x7819, 0x000006FFull, d, a, sh & 31u, 255, true); }
    HD_FAST void s_shr(uint32_t d, uint32_t a, uint32_t sh, bool sgn)                           { alu(0x7219, (sgn ? 0x00011400ull : 0x00011600ull) | a, d, 255, sh, a); }
    HD_FAST void s_shr_imm(uint32_t d, uint32_t a, uint32_t sh, bool sgn)                       { alu(0x7819, (sgn ? 0x00011400ull : 0x00011600ull) | a, d, 255, sh & 31u, a, true); }
    HD_FAST void s_imnmx(uint32_t d, uint32_t a, uint32_t b, bool mx, bool sgn)                 { alu(0x7217, (mx ? 0x07800000ull : 0x03800000ull) | (sgn ? 0x200ull : 0ull), d, a, b); }
    HD_FAST void s_fmnmx(uint32_t d, uint32_t a, uint32_t b, bool mx)                           { alu(0x7209, mx ? 0x07800000ull : 0x03800000ull, d, a, b); }
    HD_FAST void s_fadd(uint32_t d, uint32_t a, uint32_t b, bool nb = false, bool aa = false)   { alu(0x7221ull | (nb ? (1ull << 63) : 0ull), aa ? 0x200ull : 0ull, d, a, b); }
    HD_FAST void s_fmul(uint32_t d, uint32_t a, uint32_t b)                                     { alu(0x7220, 0x00400000ull, d, a, b); }
    HD_FAST void s_fmul_imm(uint32_t d, uint32_t a, uint32_t imm)                               { alu(0x7820, 0x00400000ull, d, a, imm, 255, true); }
    HD_FAST void s_ffma(uint32_t d, uint32_t a, uint32_t b, uint32_t c, bool na = false, bool nc = false) { alu(0x7223, (na ? 0x100ull : 0ull) | (nc ? 0x800ull : 0ull) | c, d, a, b, c); }
    HD_FAST void s_mufu(uint32_t d, uint32_t s, uint32_t sub)                                   { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7308ull, uint64_t(sub) << 10, d, 1, s); }
    HD_FAST void s_frnd(uint32_t d, uint32_t s, uint32_t rm)                                    { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7307ull, 0x00201000ull | (uint64_t(rm) << 14), d, 1, s); }
    HD_FAST void s_f2i(uint32_t d, uint32_t s, bool sgn)                                        { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7305ull, sgn ? 0x0020F100ull : 0x0020F000ull, d, 1, s); }
    HD_FAST void s_i2f(uint32_t d, uint32_t s, bool sgn) {
        if (arch <= GPUSC_TARGET_SM80) vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7306ull, sgn ? 0x00201400ull : 0x00201000ull, d, 1, s);
        else                           alu(0x7245, sgn ? 0x00201400ull : 0x00201000ull, d, 0, s);
    }
    HD_FAST void s_flo(uint32_t d, uint32_t s, bool sgn, bool sh) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7300ull, 0x000E0000ull | (sgn ? 0x200ull : 0ull) | (sh ? 0x400ull : 0ull), d, 1, s); }
    HD_FAST void s_brev(uint32_t d, uint32_t s) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7301ull, 0ull, d, 1, s); }
    HD_FAST void s_popc(uint32_t d, uint32_t s) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7309ull, 0ull, d, 1, s); }
    HD_FAST void s_isetp(uint32_t cc, bool sgn, uint32_t a, uint32_t b, uint32_t pd = 0)     { alu(0x720C, 0x03F00070ull | (uint64_t(pd) << 17) | (uint64_t(cc) << 12) | (sgn ? 0x200ull : 0ull), 0, a, b, 255, false, 6, false, true, 0); }
    HD_FAST void s_isetp_imm(uint32_t cc, bool sgn, uint32_t a, uint32_t imm, uint32_t pd=0) { alu(0x780C, 0x03F00070ull | (uint64_t(pd) << 17) | (uint64_t(cc) << 12) | (sgn ? 0x200ull : 0ull), 0, a, imm, 255, true, 6, false, true, 0); }
    HD_FAST void s_fsetp(uint32_t cc, uint32_t a, uint32_t b, uint32_t pd = 0)               { alu(0x720B, 0x03F00000ull | (uint64_t(pd) << 17) | (uint64_t(cc) << 12), 0, a, b, 255, false, 6, false, true, 0); }
    HD_FAST void s_fsetp_imm(uint32_t cc, uint32_t a, uint32_t imm, uint32_t pd = 0)         { alu(0x780B, 0x03F00000ull | (uint64_t(pd) << 17) | (uint64_t(cc) << 12), 0, a, imm, 255, true, 6, false, true, 0); }
    HD_FAST void s_sel(uint32_t d, uint32_t a, uint32_t b, uint32_t p = 0, bool inv = false) { alu(0x7207, (uint64_t(p) << 23) | (inv ? 0x04000000ull : 0ull), d, a, b, 255, false, 6, true); }
    HD_FAST void s_sel_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t p = 0, bool inv=0) { alu(0x7807, (uint64_t(p) << 23) | (inv ? 0x04000000ull : 0ull), d, a, imm, 255, true, 6, true); }

    HD_FAST void s_ldg(uint32_t d, uint32_t a, uint32_t off = 0, bool b128 = false) {
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | (is_sm75() ? 0x7381ull : (0x3Full << 32) | 0x7981ull);
        uint64_t hi = is_sm75() ? (b128 ? 0x001EED00ull : 0x001EE900ull) : (b128 ? 0x0C1E1D00ull : 0x0C1E1900ull);
        vop(lo, hi, d, b128 ? 4u : 1u, a, a + 1u);
    }
    HD_FAST void s_stg(uint32_t a, uint32_t v, uint32_t off = 0, bool b128 = false) {
        uint32_t ss[6] = {a, a + 1u, v, b128 ? v + 1u : 255u, b128 ? v + 2u : 255u, b128 ? v + 3u : 255u};
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | (is_sm75() ? 0x7386ull : 0x7986ull);
        uint64_t hi = is_sm75() ? (b128 ? 0x0010ED00ull : 0x0010E900ull) : (b128 ? 0x0C101D3Full : 0x0C10193Full);
        ins(lo, hi, ss, b128 ? 6u : 3u, false, 255, 0, 2, false, false, true, false, false);
    }
    HD_FAST void s_atomg(uint32_t aop, uint32_t d, uint32_t a, uint32_t v) {
        // DXIL order: 0=Add, 1=And, 2=Or, 3=Xor, 4=IMin, 5=IMax, 6=UMin, 7=UMax, 8=Exch
        static constexpr uint64_t HI[9] = {
            0x001F41FFull, 0x029F41FFull, 0x031F41FFull, 0x039F41FFull,
            0x009F43FFull, 0x011F43FFull, 0x009F41FFull, 0x011F41FFull, 0x041F41FFull
        };
        vop((uint64_t(v) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A8ull, HI[aop], d, 1, a, a + 1u, v);
    }
    HD_FAST void s_atomg_cas(uint32_t d, uint32_t a, uint32_t cmp, uint32_t val) {
        uint32_t ss[4] = {a, a + 1u, cmp, val};
        ins((uint64_t(cmp) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A9ull, 0x001F4100ull | val, ss, 4, false, d, 1, 2, false, true, true, false, false);
    }

    HD_FAST uint32_t load_v(const IrState& ir, uint32_t vid, uint32_t tmp) {
        if (ir.is_const(vid)) { uint32_t b = ir.cbits(vid); if (!b) return 255u; s_mov_imm(tmp, b); return tmp; }
        return ir.val[vid].reg;
    }
    HD_FAST bool is_aligned16(const IrState& ir, const Res& r, uint32_t ov_v) const {
        return r.kind == dxil::RK_STRUCT && (r.stride & 15u) == 0u && ir.is_const(ov_v) && (ir.cint(ov_v) & 15u) == 0u;
    }

    HD uint32_t buf_widx(const IrState& ir, const Res& r, uint32_t iv, uint32_t ov_v) {
        uint32_t idx = load_v(ir, iv, 6);
        if (r.kind == dxil::RK_RAW) { s_shr_imm(6, idx, 2, false); return 6; }
        uint32_t sw = (r.stride >> 2) ? (r.stride >> 2) : 1u;
        if (sw != 1u) {
            if ((sw & (sw - 1u)) == 0u) { uint32_t sh = 0; while ((1u << sh) < sw) sh++; s_shl_imm(6, idx, sh); }
            else { s_mov_imm(3, sw); s_imad(6, idx, 3, 255); }
        } else s_mov(6, idx);
        if (!ir.is_const(ov_v) || ir.cint(ov_v) != 0u) { s_shr_imm(7, load_v(ir, ov_v, 7), 2, false); s_iadd3(6, 6, 7); }
        return 6;
    }

    HD void emit_atan(uint32_t d, uint32_t s) {
        s_mov(4, s); s_lop3_imm(6, 4, 0x7FFFFFFFu, 0xC0);
        s_fsetp_imm(4, 6, 0x3F800000u, 1); s_mufu(7, 6, 4); s_sel(6, 7, 6, 1); s_fmul(7, 6, 6);
        static constexpr uint32_t C[6] = {0xBC40075Au, 0x3D57AA85u, 0xBDEE6F12u, 0x3E46308Bu, 0xBEAA4EB9u, 0x3F7FFE82u};
        s_mov_imm(9, C[0]); for (int i = 1; i < 6; ++i) { s_mov_imm(3, C[i]); s_ffma(9, 9, 7, 3); }
        s_fmul(9, 9, 6); s_mov_imm(3, 0x3FC90FDBu); s_fadd(3, 3, 9, true); s_sel(9, 3, 9, 1);
        s_lop3_imm(3, 4, 0x80000000u, 0xC0); s_lop3(d, 9, 3, 255, 0xFC);
    }

    HD void emit_udiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        s_mov(4, a); s_mov(5, b);
        s_i2f(6, 5, false); s_mufu(6, 6, 4); s_fmul_imm(6, 6, 0x4F7FFFFEu); s_f2i(6, 6, false);
        s_imad(7, 5, 6); s_iadd3(7, 255, 7, 255, true); s_imad_hi(3, 6, 7, false); s_iadd3(6, 6, 3);
        s_imad_hi(6, 4, 6, false); s_imad(7, 6, 5); s_iadd3(7, 4, 7, 255, true);
        for (int c = 0; c < 2; ++c) {
            s_isetp(6, false, 7, 5, 1);
            s_iadd3_imm(3, 6, 1u); s_sel(6, 3, 6, 1);
            s_iadd3(3, 7, 5, 255, true); s_sel(7, 3, 7, 1);
        }
        s_mov(d, rem ? 7u : 6u);
    }

    HD void emit_sdiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        s_mov(4, a); s_mov(5, b);
        if (!rem) { s_lop3(3, 4, 5, 255, 0x3C); s_isetp(1, true, 3, 255, 2); } else s_isetp(1, true, 4, 255, 2);
        s_shr_imm(9, 4, 31, true); s_lop3(4, 4, 9, 255, 0x3C); s_iadd3(4, 4, 9, 255, true);
        s_shr_imm(9, 5, 31, true); s_lop3(5, 5, 9, 255, 0x3C); s_iadd3(5, 5, 9, 255, true);
        emit_udiv_rem(d, 4, 5, rem);
        s_iadd3(3, 255, d, 255, true); s_sel(d, 3, d, 2);
    }

    HD_STAGE void emit_call(IrState& ir, const Inst& in) {
        if (!in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = 0xF000u | in.fn; return; }
        uint32_t op = ir.cint(in.ops[0]), d = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 255u;

        switch (op) {
            case dxil::OP_CREATE_HANDLE: st = ir.bind_handle(in); break;
            case dxil::OP_TID:  if (ir.cint(in.ops[1])) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; } else s_mov(d, 2); break;
            case dxil::OP_GID:  if (ir.cint(in.ops[1])) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; } else s_mov(d, 1); break;
            case dxil::OP_GTID: if (ir.cint(in.ops[1])) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; } else s_mov(d, 0); break;
            case dxil::OP_FTID: s_mov(d, 0); break;
            case dxil::OP_CBUF_LEGACY: case dxil::OP_BUF_LOAD: case dxil::OP_RAW_LOAD: {
                bool is_cb = (op == dxil::OP_CBUF_LEGACY);
                int32_t ri = (in.n >= (is_cb ? 3u : 4u)) ? ir.find_hdl(in.ops[1]) : -1, ai = ir.find_agg(in.vid);
                if (ri < 0 || ai < 0 || (!is_cb && ir.res[ri].kind != dxil::RK_STRUCT && ir.res[ri].kind != dxil::RK_RAW)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (ir.is_hoistable_cb(in, 0x10000u)) break;
                const uint8_t* c = ir.agg[ai].c;
                uint32_t cboff = is_cb ? 0x160u : ((ir.res[ri].cls == dxil::RES_UAV) ? 0x170u : 0x168u);
                uint32_t bw = is_cb ? (s_shl_imm(6, load_v(ir, in.ops[2], 6), 2), 6u) : buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]);
                s_imad_wide_cb(4, bw, 8, cboff);
                bool a16 = is_cb || is_aligned16(ir, ir.res[ri], in.ops[3]);
                if (a16 && c[0] && (c[0] & 3u) == 0u && c[1] == c[0] + 1u && c[2] == c[0] + 2u && c[3] == c[0] + 3u) s_ldg(c[0], 4, 0, true);
                else for (uint32_t k = 0; k < 4u; ++k) if (c[k]) s_ldg(c[k], 4, k * 4u, false);
                break;
            }
            case dxil::OP_BUF_STORE: case dxil::OP_RAW_STORE: {
                int32_t ri = (in.n >= 9) ? ir.find_hdl(in.ops[1]) : -1;
                if (ri < 0 || (ir.res[ri].kind != dxil::RK_STRUCT && ir.res[ri].kind != dxil::RK_RAW)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t bw = buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]), m = ir.cint(in.ops[8]);
                s_imad_wide_cb(4, bw, 8, 0x170u);
                if (m == 0xFu && is_aligned16(ir, ir.res[ri], in.ops[3]) && !ir.is_const(in.ops[4]) && !ir.is_const(in.ops[5]) && !ir.is_const(in.ops[6]) && !ir.is_const(in.ops[7])) {
                    uint32_t r0 = ir.val[in.ops[4]].reg;
                    if ((r0 & 3u) == 0u && ir.val[in.ops[5]].reg == r0 + 1u && ir.val[in.ops[6]].reg == r0 + 2u && ir.val[in.ops[7]].reg == r0 + 3u) { s_stg(4, r0, 0, true); break; }
                }
                for (uint32_t k = 0; k < 4u; ++k) if (m & (1u << k)) s_stg(4, load_v(ir, in.ops[4 + k], 7), k * 4u, false);
                break;
            }
            case dxil::OP_ATOMIC: case dxil::OP_CMPXCHG: {
                int32_t ri = (in.n >= 7) ? ir.find_hdl(in.ops[1]) : -1;
                if (ri < 0 || (ir.res[ri].kind != dxil::RK_STRUCT && ir.res[ri].kind != dxil::RK_RAW)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (op == dxil::OP_CMPXCHG) {
                    s_imad_wide_cb(4, buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]), 8, 0x170u);
                    uint32_t vc = load_v(ir, in.ops[5], 6), vv = load_v(ir, in.ops[6], 7);
                    s_atomg_cas(d, 4, vc, vv);
                } else {
                    uint32_t aop = ir.cint(in.ops[2]); if (aop >= 9u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                    s_imad_wide_cb(4, buf_widx(ir, ir.res[ri], in.ops[3], in.ops[4]), 8, 0x170u);
                    s_atomg(aop, d, 4, load_v(ir, in.ops[6], 7));
                }
                break;
            }
            case dxil::OP_BARRIER: {
                uint32_t mode = in.n >= 2 ? ir.cint(in.ops[1]) : 0u;
                if (!mode || (mode & ~0xFu)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (mode & 6u) s_membar();
                if (mode & 1u) s_bar();
                break;
            }
            case dxil::OP_FABS:  s_fadd(d, load_v(ir, in.ops[1], 3), 255, true, true); break;
            case dxil::OP_SAT:   { uint32_t a = load_v(ir, in.ops[1], 3); s_fmnmx(d, a, 255, true); s_mov_imm(3, 0x3F800000u); s_fmnmx(d, d, 3, false); break; }
            case dxil::OP_EXP: case dxil::OP_LOG: case dxil::OP_SQRT: case dxil::OP_RSQRT: {
                static constexpr uint8_t MU[5] = {2, 0, 3, 8, 5};
                s_mufu(d, load_v(ir, in.ops[1], 3), MU[op - dxil::OP_EXP]); break;
            }
            case dxil::OP_FRC:   { uint32_t a = load_v(ir, in.ops[1], 3); s_frnd(6, a, 1); s_fadd(d, a, 6, true); break; }
            case dxil::OP_RNE: case dxil::OP_RNI: case dxil::OP_RPI: case dxil::OP_RZ:
                s_frnd(d, load_v(ir, in.ops[1], 3), op - dxil::OP_RNE); break;
            case dxil::OP_SIN: case dxil::OP_COS: { uint32_t a = load_v(ir, in.ops[1], 3); s_fmul_imm(6, a, 0x3E22F983u); s_mufu(d, 6, op == dxil::OP_SIN ? 1u : 0u); break; }
            case dxil::OP_TAN:   { uint32_t a = load_v(ir, in.ops[1], 3); s_fmul_imm(6, a, 0x3E22F983u); s_mufu(7, 6, 1); s_mufu(6, 6, 0); s_mufu(6, 6, 4); s_fmul(d, 7, 6); break; }
            case dxil::OP_ATAN:  emit_atan(d, load_v(ir, in.ops[1], 3)); break;
            case dxil::OP_ASIN: case dxil::OP_ACOS: {
                uint32_t a = load_v(ir, in.ops[1], 3);
                s_fmul(6, a, a); s_mov_imm(7, 0x3F800000u); s_fadd(6, 7, 6, true); s_mov_imm(7, 0x2B8CBCCCu); s_fmnmx(6, 6, 7, true);
                s_mufu(6, 6, 5); s_fmul(6, a, 6);
                if (op == dxil::OP_ASIN) emit_atan(d, 6); else { emit_atan(6, 6); s_mov_imm(7, 0x3FC90FDBu); s_fadd(d, 7, 6, true); }
                break;
            }
            case dxil::OP_BFREV: s_brev(d, load_v(ir, in.ops[1], 3)); break;
            case dxil::OP_CNTB:  s_popc(d, load_v(ir, in.ops[1], 3)); break;
            case dxil::OP_FBHI:  s_flo(d, load_v(ir, in.ops[1], 3), false, true); break;
            case dxil::OP_FBSHI: s_flo(d, load_v(ir, in.ops[1], 3), true, true); break;
            case dxil::OP_FBLO:  { s_brev(6, load_v(ir, in.ops[1], 3)); s_flo(d, 6, false, true); break; }
            case dxil::OP_FMAX: case dxil::OP_FMIN: { uint32_t a = load_v(ir, in.ops[1], 3), b = load_v(ir, in.ops[2], 6); s_fmnmx(d, a, b, op == dxil::OP_FMAX); break; }
            case dxil::OP_IMAX: case dxil::OP_IMIN: case dxil::OP_UMAX: case dxil::OP_UMIN: {
                uint32_t a = load_v(ir, in.ops[1], 3), b = load_v(ir, in.ops[2], 6);
                s_imnmx(d, a, b, op == dxil::OP_IMAX || op == dxil::OP_UMAX, op == dxil::OP_IMAX || op == dxil::OP_IMIN); break;
            }
            case dxil::OP_FMAD: case dxil::OP_FMA: { uint32_t a = load_v(ir, in.ops[1], 3), b = load_v(ir, in.ops[2], 6), c = load_v(ir, in.ops[3], 7); s_ffma(d, a, b, c); break; }
            case dxil::OP_IMAD: case dxil::OP_UMAD: { uint32_t a = load_v(ir, in.ops[1], 3), b = load_v(ir, in.ops[2], 6), c = load_v(ir, in.ops[3], 7); s_imad(d, a, b, c); break; }
            case dxil::OP_DOT2: case dxil::OP_DOT3: case dxil::OP_DOT4: {
                uint32_t n = op - dxil::OP_DOT2 + 2u, a = load_v(ir, in.ops[1], 3), b = load_v(ir, in.ops[1 + n], 6); s_fmul(d, a, b);
                for (uint32_t i = 1; i < n; ++i) { a = load_v(ir, in.ops[1 + i], 3); b = load_v(ir, in.ops[1 + n + i], 6); s_ffma(d, a, b, d); }
                break;
            }
            case dxil::OP_ISNAN: { uint32_t a = load_v(ir, in.ops[1], 3); s_fsetp(8, a, a, 1); s_sel_imm(d, 255, 1u, 1, true); break; }
            case dxil::OP_ISINF: case dxil::OP_ISFIN: {
                uint32_t a = load_v(ir, in.ops[1], 3); s_lop3_imm(6, a, 0x7FFFFFFFu, 0xC0);
                s_isetp_imm(op == dxil::OP_ISINF ? 2u : 1u, false, 6, 0x7F800000u, 1); s_sel_imm(d, 255, 1u, 1, true); break;
            }
            case dxil::OP_BFI: {
                s_lop3_imm(3, load_v(ir, in.ops[1], 3), 31u, 0xC0); s_lop3_imm(6, load_v(ir, in.ops[2], 6), 31u, 0xC0);
                s_mov_imm(7, 1u); s_shl(7, 7, 3); s_iadd3_imm(7, 7, 0xFFFFFFFFu); s_shl(7, 7, 6);
                s_shl(9, load_v(ir, in.ops[3], 9), 6); s_lop3(d, 7, 9, load_v(ir, in.ops[4], 3), 0xCA); break;
            }
            case dxil::OP_IBFE: case dxil::OP_UBFE: {
                s_lop3_imm(3, load_v(ir, in.ops[1], 3), 31u, 0xC0); s_lop3_imm(6, load_v(ir, in.ops[2], 6), 31u, 0xC0);
                uint32_t v = load_v(ir, in.ops[3], 7);
                s_mov_imm(9, 32u); s_iadd3(9, 9, 3, 255, true); s_iadd3(3, 9, 6, 255, true);
                s_shl(7, v, 3); s_shr(d, 7, 9, op == dxil::OP_IBFE); break;
            }
            default: st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; break;
        }
    }

    HD bool has_phis(const IrState& ir, uint32_t b) const { return ir.bb[b].n && ir.inst[ir.bb[b].first].kind == I_PHI; }
    HD void emit_phi_copies(const IrState& ir, uint32_t src_bb, uint32_t dst_bb) {
        uint8_t dr[MAX_PHI]; uint32_t svid[MAX_PHI]; bool needs_tmp = false;
        uint32_t np = ir.gather_phis(src_bb, dst_bb, dr, svid, needs_tmp);
        if (!needs_tmp) {
            for (uint32_t i = 0; i < np; ++i) { if (ir.is_const(svid[i])) s_mov_imm(dr[i], ir.cbits(svid[i])); else s_mov(dr[i], ir.val[svid[i]].reg); }
            return;
        }
        for (uint32_t i = 0; i < np; ++i) { if (ir.is_const(svid[i])) s_mov_imm(ir.phi_base + i, ir.cbits(svid[i])); else s_mov(ir.phi_base + i, ir.val[svid[i]].reg); }
        for (uint32_t i = 0; i < np; ++i) s_mov(dr[i], ir.phi_base + i);
    }

    HD_STAGE void emit_inst(IrState& ir, uint32_t ii, uint32_t next_bb) {
        if (ir.is_skipped(ii)) return;
        const Inst& in = ir.inst[ii];
        uint32_t d = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 255u, prev_p = pred_vid;
        pred_vid = 0xFFFFu;

        switch (in.kind) {
            case I_BINOP: {
                if (ir.is_f(in.ty) && (in.op == 0 || in.op == 1) && (in.fmf & 1u)) {
                    for (int side = 0; side < 2; ++side) {
                        uint32_t mv = in.ops[side];
                        if (mv < ir.nval && ir.val[mv].kind == V_INST && ir.is_skipped(ir.val[mv].lo)) {
                            const Inst& fm = ir.inst[ir.val[mv].lo];
                            uint32_t ma = load_v(ir, fm.ops[0], 3), mb = load_v(ir, fm.ops[1], 6), mc = load_v(ir, in.ops[1 - side], 7);
                            s_ffma(d, ma, mb, mc, in.op == 1 && side == 1, in.op == 1 && side == 0); return;
                        }
                    }
                }
                if (ir.is_f(in.ty)) {
                    if (in.op == 2 && ir.is_const(in.ops[1]) && !ir.is_const(in.ops[0])) { s_fmul_imm(d, ir.val[in.ops[0]].reg, ir.cbits(in.ops[1])); break; }
                    if (in.op == 2 && ir.is_const(in.ops[0]) && !ir.is_const(in.ops[1])) { s_fmul_imm(d, ir.val[in.ops[1]].reg, ir.cbits(in.ops[0])); break; }
                    uint32_t a = load_v(ir, in.ops[0], 3), b = load_v(ir, in.ops[1], 6);
                    if (in.op == 0 || in.op == 1) s_fadd(d, a, b, in.op == 1);
                    else if (in.op == 2) s_fmul(d, a, b);
                    else if (in.op == 3 || in.op == 4) {
                        s_mov(4, a); s_mov(5, b); s_mufu(6, 5, 4);
                        s_mov_imm(9, 0x40000000u); s_ffma(7, 5, 6, 9, true, false); s_fmul(7, 6, 7);
                        s_fsetp(7, 7, 7, 1); s_sel(6, 7, 6, 1); s_fmul(d, 4, 6);
                    } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                } else {
                    static constexpr uint8_t L[3] = {0xC0, 0xFC, 0x3C};
                    if (in.op == 0 && ir.is_const(in.ops[1]) && !ir.is_const(in.ops[0])) { s_iadd3_imm(d, ir.val[in.ops[0]].reg, ir.cbits(in.ops[1])); break; }
                    if (in.op >= 7 && in.op <= 9 && ir.is_const(in.ops[1]) && !ir.is_const(in.ops[0])) {
                        if (in.op == 7) s_shl_imm(d, ir.val[in.ops[0]].reg, ir.cbits(in.ops[1]));
                        else s_shr_imm(d, ir.val[in.ops[0]].reg, ir.cbits(in.ops[1]), in.op == 9);
                        break;
                    }
                    if (in.op >= 10 && in.op <= 12 && ir.is_const(in.ops[1]) && !ir.is_const(in.ops[0])) { s_lop3_imm(d, ir.val[in.ops[0]].reg, ir.cbits(in.ops[1]), L[in.op - 10]); break; }
                    uint32_t a = load_v(ir, in.ops[0], 3), b = load_v(ir, in.ops[1], 6);
                    if (in.op == 0 || in.op == 1) s_iadd3(d, a, b, 255, in.op == 1);
                    else if (in.op == 2) s_imad(d, a, b);
                    else if (in.op == 3 || in.op == 5) emit_udiv_rem(d, a, b, in.op == 5);
                    else if (in.op == 4 || in.op == 6) emit_sdiv_rem(d, a, b, in.op == 6);
                    else if (in.op == 7) s_shl(d, a, b);
                    else if (in.op == 8 || in.op == 9) s_shr(d, a, b, in.op == 9);
                    else if (in.op >= 10 && in.op <= 12) s_lop3(d, a, b, 255, L[in.op - 10]);
                    else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                }
                break;
            }
            case I_CAST: {
                uint32_t s = load_v(ir, in.ops[0], 3);
                bool sb = ir.is_b(ir.val[in.ops[0]].ty), db = ir.is_b(in.ty);
                if (in.op == 3 || in.op == 4) s_f2i(d, s, in.op == 4);
                else if (in.op == 5 || in.op == 6) s_i2f(d, s, in.op == 6);
                else if ((in.op == 0 && db) || (in.op == 1 && sb)) s_lop3_imm(d, s, 1u, 0xC0);
                else if (in.op == 2 && sb) s_iadd3(d, 255, s, 255, true);
                else if (in.op == 11) s_mov(d, s);
                else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                break;
            }
            case I_CMP: {
                if (in.op < 16u) {
                    static constexpr uint8_t FC[16] = {0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15};
                    if (ir.is_const(in.ops[1]) && !ir.is_const(in.ops[0])) s_fsetp_imm(FC[in.op], ir.val[in.ops[0]].reg, ir.cbits(in.ops[1]), 0);
                    else { uint32_t a = load_v(ir, in.ops[0], 3), b = load_v(ir, in.ops[1], 6); s_fsetp(FC[in.op], a, b, 0); }
                } else if (in.op >= 32u && in.op <= 41u) {
                    static constexpr uint8_t IC[10] = {2,5,4,6,1,3,4,6,1,3};
                    bool sgn = (in.op >= 38u);
                    if (ir.is_const(in.ops[1]) && !ir.is_const(in.ops[0])) s_isetp_imm(IC[in.op - 32u], sgn, ir.val[in.ops[0]].reg, ir.cbits(in.ops[1]), 0);
                    else { uint32_t a = load_v(ir, in.ops[0], 3), b = load_v(ir, in.ops[1], 6); s_isetp(IC[in.op - 32u], sgn, a, b, 0); }
                } else { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                bool fused = (in.vid < MAX_VALS && ir.use_cnt[in.vid] == 1u && ii + 1 < ir.ninst && ir.inst[ii + 1].bb == in.bb) &&
                             ((ir.inst[ii + 1].kind == I_BRC && ir.inst[ii + 1].ops[2] == in.vid) || (ir.inst[ii + 1].kind == I_SEL && ir.inst[ii + 1].ops[0] == in.vid));
                if (fused) pred_vid = in.vid; else s_sel_imm(d, 255, 1u, 0, true);
                break;
            }
            case I_SEL: {
                if (in.ops[0] != prev_p) s_isetp(5, false, load_v(ir, in.ops[0], 3), 255, 0);
                uint32_t tv = load_v(ir, in.ops[1], 3), fv = load_v(ir, in.ops[2], 6);
                s_sel(d, tv, fv, 0, false); break;
            }
            case I_CALL: emit_call(ir, in); break;
            case I_EXTVAL: case I_PHI: break;
            case I_BR: emit_phi_copies(ir, in.bb, in.ops[0]); if (in.ops[0] != next_bb) add_patch(s_bra(7u), in.ops[0]); break;
            case I_BRC: {
                if (in.ops[2] != prev_p) s_isetp(5, false, load_v(ir, in.ops[2], 3), 255, 0);
                uint32_t tb = in.ops[0], fb = in.ops[1];
                bool tp = has_phis(ir, tb), fp = has_phis(ir, fb);
                if (!tp && !fp) {
                    if (fb == next_bb) add_patch(s_bra(0u), tb);
                    else if (tb == next_bb) add_patch(s_bra(8u), fb);
                    else { add_patch(s_bra(0u), tb); add_patch(s_bra(7u), fb); }
                } else if (!fp) { add_patch(s_bra(8u), fb); emit_phi_copies(ir, in.bb, tb); if (tb != next_bb) add_patch(s_bra(7u), tb); }
                else if (!tp)   { add_patch(s_bra(0u), tb); emit_phi_copies(ir, in.bb, fb); if (fb != next_bb) add_patch(s_bra(7u), fb); }
                else {
                    uint32_t j_el = s_bra(8u); emit_phi_copies(ir, in.bb, tb); add_patch(s_bra(7u), tb);
                    patch_bra(j_el, len); emit_phi_copies(ir, in.bb, fb); if (fb != next_bb) add_patch(s_bra(7u), fb);
                }
                break;
            }
            case I_SW: {
                s_mov(4, load_v(ir, in.ops[0], 3));
                for (uint32_t c = 0; c + 2 < in.n; ++c) {
                    s_isetp_imm(2, false, 4, ir.cint(in.ops[2 + c]), 0);
                    uint32_t dst = in.pbbs[c];
                    if (!has_phis(ir, dst)) add_patch(s_bra(0u), dst);
                    else { uint32_t jn = s_bra(8u); emit_phi_copies(ir, in.bb, dst); add_patch(s_bra(7u), dst); patch_bra(jn, len); }
                }
                emit_phi_copies(ir, in.bb, in.ops[1]); if (in.ops[1] != next_bb) add_patch(s_bra(7u), in.ops[1]); break;
            }
            case I_RET: case I_UNREACH: s_exit(); break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; break;
        }
    }

    HD_STAGE GpuscStatus emit(IrState& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint64_t*>(out_bytes);
        cap = out_cap_bytes >> 3; len = 0; ov = false; st = GPUSC_OK; arch = target_arch;
        pred_vid = 0xFFFFu; n_patch = 0; ir.nhdl = 0;
        if (!ir.alloc_regs(12, 240, 252, true, 0x10000u, 2, 8)) return GPUSC_ERR_OUT_OF_SCRATCH;

        cyc = 0; p_ready = 0; next_bar = 0; wbar_live = rbar_live = 0;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; wbar[i] = rbar[i] = 0; }

        // Prologue: R0=tid.x, R1=ctaid.x, R2=dtid.x, R8=4; 4th param p_cnt bounds dispatch
        s_s2r(0, 0x21); s_s2r(1, 0x25); s_mov_cb(3, 0x00); s_mov_imm(8, 4u); s_imad(2, 1, 3, 0);
        s_mov_cb(3, 0x178); s_isetp(6, false, 2, 3, 0); s_exit(0u);

        if (ir.ncb) {
            s_mov_cb(10, 0x160); s_mov_cb(11, 0x164);
            for (uint32_t i = 0; i < ir.ncb; ++i) s_ldg(ir.cb_reg[i], 10, ir.cb_off[i] * 4u, false);
        }

        uint32_t bb_pos[MAX_BBS];
        for (uint32_t i = 0; i < MAX_BBS; ++i) bb_pos[i] = 0;
        for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUSC_OK; ++ri) {
            uint32_t b = ir.rpo[ri], nb = (ri + 1u < ir.rpo_n) ? ir.rpo[ri + 1u] : 0xFFFFFFFFu;
            reset_sched(); bb_pos[b] = len;
            for (uint32_t i = ir.bb[b].first, e = i + ir.bb[b].n; i < e && st == GPUSC_OK; ++i) emit_inst(ir, i, nb);
        }
        for (uint32_t i = 0; i < n_patch; ++i) patch_bra(patch_pos[i], bb_pos[patch_bb[i]]);
        if (st != GPUSC_OK) return st;
        if (ov) return GPUSC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 16u; return GPUSC_OK;
    }
};

} // namespace gpusc
