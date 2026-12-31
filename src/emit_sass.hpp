#pragma once
#include "dxil_ir.hpp"

namespace gpusc {

struct SassEmitter {
    uint64_t* buf;
    uint32_t  cap, len, pred_vid, n_patch, arch, patch_pos[1024], n_tramp, tramp_pos[64], tramp_src[64], tramp_dst[64];
    uint16_t  r_ready[256], p_ready, cyc, patch_bb[1024];
    uint8_t   wbar[256], rbar[256], r_fp[256], next_bar, wbar_live, rbar_live;
    uint32_t  cglob_lds_off[32], cglob_vid[32], ncglob;
    bool      ov, is_3d;
    GpuscStatus st;

    HD_FAST bool is_sm75() const { return arch == GPUSC_TARGET_SM75; }

    HD_FAST void reset_sched() {
        if (len && !ov && (len * 2u - 1u) < cap) {
            uint64_t& ph = buf[len * 2u - 1u];
            if (((ph >> 41) & 0xFu) < 6u) ph = (ph & ~(0x1Full << 41)) | (6ull << 41) | (1ull << 45);
        }
        cyc = 0; p_ready = 0;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; r_fp[i] = 0; }
    }

    HD_FAST uint32_t ins(uint64_t lo, uint64_t hi,
                         const uint32_t* srcs, uint32_t nsrc, bool rd_p,
                         uint32_t dst, uint32_t dst_n, uint32_t lat,
                         bool wr_p, bool var_lat, bool rd_bar, bool sync_all, bool is_br, bool is_fp = false) {
        uint32_t wm = 0, need = 1;
        for (uint32_t i = 0; i < nsrc; ++i) {
            uint32_t r = srcs[i]; if (r >= 255u) continue;
            wm |= wbar[r];
            uint32_t rd = r_ready[r] + ((!is_fp && r_fp[r]) ? 2u : 0u);
            if (rd > cyc) { uint32_t d = rd - cyc; if (d > need) need = d; }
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
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { wbar[dst + k] |= bm; r_ready[dst + k] = uint16_t(cyc + 2u); r_fp[dst + k] = 0; }
        } else if (dst_n) {
            uint32_t l = is_fp ? 4u : (lat < 6u ? 6u : lat);
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { r_ready[dst + k] = uint16_t(cyc + l); r_fp[dst + k] = is_fp ? 1u : 0u; }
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

    HD_FAST void alu(uint64_t op, uint64_t hi, uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool imm_b = false, uint32_t lat = 6, bool rd_p = false, bool wr_p = false, uint32_t dn = 1, bool is_fp = false) {
        uint32_t ss[3] = {a, imm_b ? 255u : b, c};
        uint64_t lo = (uint64_t(b) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | op;
        ins(lo, hi, ss, 3, rd_p, d, dn, lat, wr_p, false, false, false, false, is_fp);
    }
    HD_FAST void vop(uint64_t lo, uint64_t hi, uint32_t d, uint32_t dn, uint32_t s0, uint32_t s1 = 255, uint32_t s2 = 255, uint32_t s3 = 255) {
        uint32_t ss[4] = {s0, s1, s2, s3};
        ins(lo, hi, ss, 4, false, d, dn, 2, false, true, true, false, false);
    }

    HD_FAST void s_mov(uint32_t d, uint32_t s)       { if (d != s) alu(0x7202, 0x0F00, d, 0, s); }
    HD_FAST void s_mov_imm(uint32_t d, uint32_t imm) { alu(0x7802, 0x0F00, d, 0, imm, 255, true); }
    HD_FAST void s_mov_cb(uint32_t d, uint32_t off)  { alu(0x7A02, 0x0F00, d, 0, (off >> 2) << 8, 255, true, 6); }
    HD_FAST void s_s2r(uint32_t d, uint32_t sr)      { vop((uint64_t(d) << 16) | 0x7919ull, uint64_t(sr) << 8, d, 1, 255); }
    HD_FAST void s_exit(uint32_t p = 7u)             { ins((uint64_t(p) << 12) | 0x94Dull, 0x03800000ull, nullptr, 0, p != 7u, 255, 0, 1, false, false, false, true, true); }
    HD_FAST void s_membar()                          { ins(0x7992ull, 0x2000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, false); }
    HD_FAST void s_bar()                             { ins(0x7B1Dull, is_sm75() ? 0ull : 0x10000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, true); reset_sched(); }
    HD_FAST uint32_t s_bssy()                        { return ins(0x7945ull, 0x03800000ull, nullptr, 0, false, 255, 0, 2, false, false, false, false, false); }
    HD_FAST void s_bsync()                           { ins(0x7941ull, 0x03800000ull, nullptr, 0, false, 255, 0, 1, false, false, false, true, true); reset_sched(); }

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
    HD_FAST void add_patch(uint32_t pos, uint32_t bb) { if (n_patch < 1024u) { patch_pos[n_patch] = pos; patch_bb[n_patch++] = uint16_t(bb); } else st = GPUSC_ERR_OUT_OF_SCRATCH; }

    HD_FAST void s_iadd3(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool nb = false) { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x07FFE000ull | c, d, a, b, c); }
    HD_FAST void s_iadd3_p0(uint32_t d, uint32_t a, uint32_t b, bool nb = false)                { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x07F1E0FFull, d, a, b, 255, false, 6, false, true); }
    HD_FAST void s_iadd3_x(uint32_t d, uint32_t a, uint32_t b, bool nb = false)                 { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x007FE4FFull, d, a, b, 255, false, 6, true, false); }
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
    HD_FAST void s_fadd(uint32_t d, uint32_t a, uint32_t b, bool nb = false, bool aa = false)   { alu(0x7221ull | (nb ? (1ull << 63) : 0ull), aa ? 0x200ull : 0ull, d, a, b, 255, false, 4, false, false, 1, true); }
    HD_FAST void s_fmul(uint32_t d, uint32_t a, uint32_t b)                                     { alu(0x7220, 0x00400000ull, d, a, b, 255, false, 4, false, false, 1, true); }
    HD_FAST void s_fmul_imm(uint32_t d, uint32_t a, uint32_t imm)                               { alu(0x7820, 0x00400000ull, d, a, imm, 255, true, 4, false, false, 1, true); }
    HD_FAST void s_ffma(uint32_t d, uint32_t a, uint32_t b, uint32_t c, bool na = false, bool nc = false) { alu(0x7223, (na ? 0x100ull : 0ull) | (nc ? 0x800ull : 0ull) | c, d, a, b, c, false, 4, false, false, 1, true); }
    HD_FAST void s_f2f_f16(uint32_t d, uint32_t s)                                              { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7304ull, 0x00200800ull, d, 1, s); }
    HD_FAST void s_f16_to_f32(uint32_t d, uint32_t s)                                           { alu(0xA00000FF00007230ull, 0x4800ull, d, s, 0, 255, true); }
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

    HD_FAST void s_lds(uint32_t d, uint32_t a, uint32_t off = 0, bool b64 = false) {
        uint64_t hi = (is_sm75() ? 0x1800ull : 0x0800ull) | (b64 ? 0x200ull : 0ull);
        vop((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x7984ull, hi, d, b64 ? 2u : 1u, a);
    }
    HD_FAST void s_sts(uint32_t a, uint32_t v, uint32_t off = 0, bool b64 = false) {
        uint32_t ss[3] = {a, v, b64 ? v + 1u : 255u};
        ins((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | 0x7388ull, b64 ? 0x0A00ull : 0x0800ull, ss, 3, false, 255, 0, 2, false, false, true, false, false);
    }
    HD_FAST void s_atoms(uint32_t rmw, uint32_t d, uint32_t a, uint32_t v, bool b64 = false) {
        static constexpr uint64_t HI[11] = {
            0x040000FFull, 0x000000FFull, 0x000000FFull, 0x028000FFull, 0ull,
            0x030000FFull, 0x038000FFull, 0x010002FFull, 0x008002FFull, 0x010000FFull, 0x008000FFull
        };
        uint64_t hi = HI[rmw] | (b64 ? 0x400ull : 0ull);
        vop((uint64_t(v) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x738Cull, hi, d, b64 ? 2u : 1u, a, v, b64 ? v + 1u : 255u);
    }
    HD_FAST void s_atoms_cas(uint32_t d, uint32_t a, uint32_t cmp, uint32_t val, bool b64 = false) {
        uint32_t ss[5] = {a, cmp, b64 ? cmp + 1u : 255u, val, b64 ? val + 1u : 255u};
        ins((uint64_t(cmp) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x738Dull, (b64 ? 0x400ull : 0ull) | val, ss, 5, false, d, b64 ? 2u : 1u, 2, false, true, true, false, false);
    }

    HD_FAST void s_ldg(uint32_t d, uint32_t a, uint32_t off = 0, uint32_t sz_k = 0) {
        static constexpr uint64_t H75[3] = {0x001EE900ull, 0x001EEB00ull, 0x001EED00ull};
        static constexpr uint64_t H8X[3] = {0x0C1E1900ull, 0x0C1E1B00ull, 0x0C1E1D00ull};
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | (is_sm75() ? 0x7381ull : (0x3Full << 32) | 0x7981ull);
        vop(lo, is_sm75() ? H75[sz_k] : H8X[sz_k], d, 1u << sz_k, a, a + 1u);
    }
    HD_FAST void s_stg(uint32_t a, uint32_t v, uint32_t off = 0, uint32_t sz_k = 0) {
        uint32_t dn = 1u << sz_k;
        uint32_t ss[6] = {a, a + 1u, v, dn >= 2 ? v + 1u : 255u, dn >= 4 ? v + 2u : 255u, dn >= 4 ? v + 3u : 255u};
        static constexpr uint64_t H75[3] = {0x0010E900ull, 0x0010EB00ull, 0x0010ED00ull};
        static constexpr uint64_t H8X[3] = {0x0C10193Full, 0x0C101B3Full, 0x0C101D3Full};
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | (is_sm75() ? 0x7386ull : 0x7986ull);
        ins(lo, is_sm75() ? H75[sz_k] : H8X[sz_k], ss, 2u + dn, false, 255, 0, 2, false, false, true, false, false);
    }
    HD_FAST void s_atomg(uint32_t aop, uint32_t d, uint32_t a, uint32_t v, bool b64 = false) {
        static constexpr uint64_t HI[9] = {
            0x001F41FFull, 0x029F41FFull, 0x031F41FFull, 0x039F41FFull,
            0x009F43FFull, 0x011F43FFull, 0x009F41FFull, 0x011F41FFull, 0x041F41FFull
        };
        uint64_t hi = HI[aop] | (b64 ? 0x400ull : 0ull);
        vop((uint64_t(v) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A8ull, hi, d, b64 ? 2u : 1u, a, a + 1u, v, b64 ? v + 1u : 255u);
    }
    HD_FAST void s_atomg_cas(uint32_t d, uint32_t a, uint32_t cmp, uint32_t val, bool b64 = false) {
        uint32_t ss[6] = {a, a + 1u, cmp, b64 ? cmp + 1u : 255u, val, b64 ? val + 1u : 255u};
        ins((uint64_t(cmp) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A9ull, (b64 ? 0x001F4500ull : 0x001F4100ull) | val, ss, 6, false, d, b64 ? 2u : 1u, 2, false, true, true, false, false);
    }

    HD_FAST uint32_t load_v(const IrState& ir, uint32_t vid, uint32_t tmp) {
        if (ir.is_const(vid)) { uint32_t b = ir.cbits(vid); if (!b) return 255u; s_mov_imm(tmp, b); return tmp; }
        return ir.val[vid].reg;
    }
    HD_FAST uint32_t load_vh(const IrState& ir, uint32_t vid, uint32_t tmp) {
        if (ir.is_const(vid)) { uint32_t b = ir.cbits_hi(vid); if (!b) return 255u; s_mov_imm(tmp, b); return tmp; }
        return ir.val[vid].reg_hi;
    }
    HD_FAST bool is_aligned16(const IrState& ir, const Hdl& h, uint32_t ov_v) const {
        return h.kind == dxil::RK_STRUCT && (h.stride & 15u) == 0u && ov_v < ir.nval && ir.is_const(ov_v) && (ir.cint(ov_v) & 15u) == 0u;
    }

    HD void emit_ftid(uint32_t d) {
        if (!is_3d) { s_mov(d, 0); return; }
        s_s2r(6, 0x23); s_mov_cb(3, 0x04); s_imad(6, 6, 3, 255);
        s_s2r(7, 0x22); s_iadd3(6, 6, 7);
        s_mov_cb(3, 0x00); s_imad(d, 6, 3, 0);
    }

    HD_STAGE void buf_addr64(const IrState& ir, const Hdl& h, uint32_t wreg) {
        bool fast0 = !h.is_heap && h.ridx >= 0 && ir.res[h.ridx].slot == 0u && ir.is_const(h.idx_vid) && ir.cint(h.idx_vid) == ir.res[h.ridx].reg;
        if (fast0) {
            uint32_t cboff = (h.cls == dxil::RES_CBV) ? 0x160u : ((h.cls == dxil::RES_UAV) ? 0x170u : 0x168u);
            s_imad_wide_cb(4, wreg, 8, cboff); return;
        }
        uint32_t base_slot = (h.ridx >= 0) ? ir.res[h.ridx].slot : 0u;
        uint32_t base_reg  = (h.ridx >= 0) ? ir.res[h.ridx].reg  : 0u;
        s_mov(3, load_v(ir, h.idx_vid, 3));
        if (base_reg) { s_mov_imm(9, base_reg); s_iadd3(3, 3, 9, 255, true); }
        if (base_slot) s_iadd3_imm(3, 3, base_slot);
        s_mov_imm(9, 8u);
        s_imad_wide_cb(4, 3, 9, 0x180u);
        s_ldg(4, 4, 0, 1);
        s_shl_imm(3, wreg, 2);
        s_iadd3_p0(4, 4, 3); s_iadd3_x(5, 5, 255);
    }

    HD_STAGE uint32_t buf_widx(const IrState& ir, const Hdl& h, uint32_t iv, uint32_t ov_v) {
        uint32_t idx = load_v(ir, iv, 6);
        if (h.kind == dxil::RK_RAW) { s_shr_imm(6, idx, 2, false); return 6; }
        if (h.kind == dxil::RK_TYPED) { s_shl_imm(6, idx, 2); return 6; }
        uint32_t sw = (h.stride >> 2) ? (h.stride >> 2) : 1u;
        if (sw != 1u) {
            if ((sw & (sw - 1u)) == 0u) { uint32_t sh = 0; while ((1u << sh) < sw) sh++; s_shl_imm(6, idx, sh); }
            else { s_mov_imm(3, sw); s_imad(6, idx, 3, 255); }
        } else s_mov(6, idx);
        if (ov_v < ir.nval && (!ir.is_const(ov_v) || ir.cint(ov_v) != 0u)) { s_shr_imm(7, load_v(ir, ov_v, 7), 2, false); s_iadd3(6, 6, 7); }
        return 6;
    }

    HD uint32_t find_cglob_lds(uint32_t cg) const {
        for (uint32_t i = 0; i < ncglob; ++i) if (cglob_vid[i] == cg) return cglob_lds_off[i];
        return 0;
    }

    HD_STAGE bool ptr_addr(const IrState& ir, uint32_t pvid, uint32_t& out_as, uint32_t& out_cg, uint32_t& out_coff) {
        out_as = 3; out_cg = 0xFFFFu; out_coff = 0;
        if (pvid >= ir.nval) return false;
        const Val& pv = ir.val[pvid];
        if (pv.kind == V_GLOB) {
            out_as = pv.extra;
            if (out_as == 0) { out_cg = pvid; return false; }
            s_mov_imm(6, pv.lo); return true;
        }
        if (pv.kind == V_CADDR) {
            out_as = pv.extra; out_coff = pv.lo;
            if (out_as == 0) { out_cg = pv.hi; return false; }
            s_mov_imm(6, pv.lo); return true;
        }
        if (pv.kind == V_INST) {
            const Inst& pi = ir.inst[pv.lo];
            if (pi.kind == I_ALLOCA) {
                out_as = 5; emit_ftid(6); s_mov_imm(3, ir.alloca_bytes); s_imad(6, 6, 3, 255);
                s_iadd3_imm(6, 6, ((ir.lds_bytes + 7u) & ~7u) + pi.fn); return true;
            }
            if (pi.kind == I_GEP) {
                out_as = pi.fn;
                if (out_as == 0) {
                    uint32_t bv = ir.iop(pi, 0);
                    out_cg = (bv < ir.nval && ir.val[bv].kind == V_CADDR) ? ir.val[bv].hi : bv;
                    out_coff = ir.iop(pi, 3);
                    if (pi.n >= 2 && ir.is_const(ir.iop(pi, 1))) out_coff += ir.cint(ir.iop(pi, 1)) * ir.iop(pi, 2);
                    else if (pi.n >= 2) {
                        uint32_t iv = load_v(ir, ir.iop(pi, 1), 6), str = ir.iop(pi, 2);
                        if (str == 4u) s_shl_imm(6, iv, 2);
                        else { s_mov_imm(3, str); s_imad(6, iv, 3, 255); }
                        s_iadd3_imm(6, 6, find_cglob_lds(out_cg) + out_coff);
                        out_coff = 0xFFFFFFFFu;
                    }
                    return false;
                }
                s_mov(6, pv.reg); return true;
            }
        }
        s_mov(6, pv.reg); return true;
    }

    HD_STAGE void emit_atan(uint32_t d, uint32_t s) {
        s_mov(4, s); s_lop3_imm(6, 4, 0x7FFFFFFFu, 0xC0);
        s_fsetp_imm(4, 6, 0x3F800000u, 1); s_mufu(7, 6, 4); s_sel(6, 7, 6, 1); s_fmul(7, 6, 6);
        static constexpr uint32_t C[6] = {0xBC40075Au, 0x3D57AA85u, 0xBDEE6F12u, 0x3E46308Bu, 0xBEAA4EB9u, 0x3F7FFE82u};
        s_mov_imm(9, C[0]); for (int i = 1; i < 6; ++i) { s_mov_imm(3, C[i]); s_ffma(9, 9, 7, 3); }
        s_fmul(9, 9, 6); s_mov_imm(3, 0x3FC90FDBu); s_fadd(3, 3, 9, true); s_sel(9, 3, 9, 1);
        s_lop3_imm(3, 4, 0x80000000u, 0xC0); s_lop3(d, 9, 3, 255, 0xFC);
    }

    HD_STAGE void emit_udiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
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

    HD_STAGE void emit_sdiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        s_mov(4, a); s_mov(5, b);
        if (!rem) { s_lop3(3, 4, 5, 255, 0x3C); s_isetp(1, true, 3, 255, 2); } else s_isetp(1, true, 4, 255, 2);
        s_shr_imm(9, 4, 31, true); s_lop3(4, 4, 9, 255, 0x3C); s_iadd3(4, 4, 9, 255, true);
        s_shr_imm(9, 5, 31, true); s_lop3(5, 5, 9, 255, 0x3C); s_iadd3(5, 5, 9, 255, true);
        emit_udiv_rem(d, 4, 5, rem);
        s_iadd3(3, 255, d, 255, true); s_sel(d, 3, d, 2);
    }

    HD_STAGE void emit_div64(uint32_t dlo, uint32_t dhi, uint32_t al, uint32_t ah, uint32_t bl, uint32_t bh, bool sgn, bool rem) {
        s_mov(4, al); s_mov(5, ah); s_mov(10, bl); s_mov(11, bh);
        if (sgn) {
            if (!rem) { s_lop3(9, 5, 11, 255, 0x3C); s_isetp(1, true, 9, 255, 2); } else s_isetp(1, true, 5, 255, 2);
            s_isetp(1, true, 5, 255, 1);
            s_iadd3_p0(6, 255, 4, true); s_iadd3_x(7, 255, 5, true); s_sel(4, 6, 4, 1); s_sel(5, 7, 5, 1);
            s_isetp(1, true, 11, 255, 1);
            s_iadd3_p0(6, 255, 10, true); s_iadd3_x(7, 255, 11, true); s_sel(10, 6, 10, 1); s_sel(11, 7, 11, 1);
        }
        s_mov_imm(6, 0); s_mov_imm(7, 0); s_mov_imm(3, 64u);
        uint32_t lp = len; reset_sched();
        s_shr_imm(9, 6, 31, false); s_shl_imm(7, 7, 1); s_lop3(7, 7, 9, 255, 0xFC);
        s_shr_imm(9, 5, 31, false); s_shl_imm(6, 6, 1); s_lop3(6, 6, 9, 255, 0xFC);
        s_shr_imm(9, 4, 31, false); s_shl_imm(5, 5, 1); s_lop3(5, 5, 9, 255, 0xFC);
        s_shl_imm(4, 4, 1);
        s_isetp(2, false, 7, 11, 1);
        s_isetp(6, false, 6, 10, 0); s_sel_imm(9, 255, 1u, 0, true);
        s_isetp(4, false, 7, 11, 0); s_sel_imm(dlo, 255, 1u, 0, true);
        s_sel(9, 9, dlo, 1); s_isetp(5, false, 9, 255, 1);
        s_iadd3_p0(dlo, 6, 10, true); s_iadd3_x(dhi, 7, 11, true);
        s_sel(6, dlo, 6, 1); s_sel(7, dhi, 7, 1);
        s_lop3_imm(9, 4, 1u, 0xFC); s_sel(4, 9, 4, 1);
        s_iadd3_imm(3, 3, 0xFFFFFFFFu); s_isetp(5, false, 3, 255, 0);
        patch_bra(s_bra(0u), lp);
        if (rem) { s_mov(dlo, 6); s_mov(dhi, 7); } else { s_mov(dlo, 4); s_mov(dhi, 5); }
        if (sgn) {
            s_iadd3_p0(6, 255, dlo, true); s_iadd3_x(7, 255, dhi, true);
            s_sel(dlo, 6, dlo, 2); s_sel(dhi, 7, dhi, 2);
        }
    }

    HD_STAGE void emit_call(IrState& ir, const Inst& in) {
        if (!in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = 0xF000u | in.fn; return; }
        uint32_t op = ir.cint(ir.iop(in, 0)), d = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 255u;

        bool allow64 = (op == dxil::OP_ATOMIC || op == dxil::OP_CMPXCHG || op == dxil::OP_BUF_LOAD || op == dxil::OP_RAW_LOAD ||
                        op == dxil::OP_BUF_STORE || op == dxil::OP_RAW_STORE || op == dxil::OP_CBUF_LEGACY ||
                        op == dxil::OP_CREATE_HANDLE || op == dxil::OP_CREATE_HDL_BIND || op == dxil::OP_ANNOTATE_HDL);
        if (!allow64 && (ir.is_64(in.ty) || (in.n >= 2 && ir.is_64(ir.val[ir.iop(in, 1)].ty)))) {
            st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return;
        }

        switch (op) {
            case dxil::OP_CREATE_HANDLE: case dxil::OP_CREATE_HDL_BIND:
            case dxil::OP_CREATE_HDL_HEAP: case dxil::OP_ANNOTATE_HDL:
                st = ir.bind_handle(in); break;
            case dxil::OP_TID: {
                uint32_t c = ir.cint(ir.iop(in, 1));
                if (c == 0) { s_mov(d, 2); break; }
                s_s2r(6, 0x21u + c); s_s2r(7, 0x25u + c); s_mov_cb(3, c * 4u); s_imad(d, 7, 3, 6); break;
            }
            case dxil::OP_GID:  { uint32_t c = ir.cint(ir.iop(in, 1)); if (c == 0) s_mov(d, 1); else s_s2r(d, 0x25u + c); break; }
            case dxil::OP_GTID: { uint32_t c = ir.cint(ir.iop(in, 1)); if (c == 0) s_mov(d, 0); else s_s2r(d, 0x21u + c); break; }
            case dxil::OP_FTID: emit_ftid(d); break;
            case dxil::OP_CBUF_LEGACY: case dxil::OP_BUF_LOAD: case dxil::OP_RAW_LOAD: {
                bool is_cb = (op == dxil::OP_CBUF_LEGACY);
                int32_t hi = (in.n >= (is_cb ? 3u : 4u)) ? ir.find_hdl(ir.iop(in, 1)) : -1, ai = ir.find_agg(in.vid);
                if (hi < 0 || ai < 0) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                const Hdl& h = ir.hdl[hi];
                if (!is_cb && h.kind != dxil::RK_RAW && h.kind != dxil::RK_STRUCT && h.kind != dxil::RK_TYPED) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (ir.is_hoistable_cb(in, 0x10000u)) break;
                const Agg& ag = ir.agg[ai];
                if (ag.c[4]) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t bw = is_cb ? (s_shl_imm(6, load_v(ir, ir.iop(in, 2), 6), 2), 6u) : buf_widx(ir, h, ir.iop(in, 2), ir.iop(in, 3));
                buf_addr64(ir, h, bw);
                bool b64 = (ag.ch[0] || ag.ch[1] || ag.ch[2] || ag.ch[3]);
                bool a16 = !b64 && (is_cb || is_aligned16(ir, h, ir.iop(in, 3)));
                if (a16 && ag.c[0] && (ag.c[0] & 3u) == 0u && ag.c[1] == ag.c[0] + 1u && ag.c[2] == ag.c[0] + 2u && ag.c[3] == ag.c[0] + 3u) s_ldg(ag.c[0], 4, 0, 2);
                else for (uint32_t k = 0; k < 4u; ++k) if (ag.c[k]) s_ldg(ag.c[k], 4, ag.ch[k] ? k * 8u : k * 4u, ag.ch[k] ? 1u : 0u);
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
                if (!b64 && m == 0xFu && is_aligned16(ir, h, ir.iop(in, 3)) && !ir.is_const(ir.iop(in, 4)) && !ir.is_const(ir.iop(in, 5)) && !ir.is_const(ir.iop(in, 6)) && !ir.is_const(ir.iop(in, 7))) {
                    uint32_t r0 = ir.val[ir.iop(in, 4)].reg;
                    if ((r0 & 3u) == 0u && ir.val[ir.iop(in, 5)].reg == r0 + 1u && ir.val[ir.iop(in, 6)].reg == r0 + 2u && ir.val[ir.iop(in, 7)].reg == r0 + 3u) { s_stg(4, r0, 0, 2); break; }
                }
                for (uint32_t k = 0; k < 4u; ++k) if (m & (1u << k)) {
                    if (b64) { s_mov(6, load_v(ir, ir.iop(in, 4 + k), 6)); s_mov(7, load_vh(ir, ir.iop(in, 4 + k), 7)); s_stg(4, 6, k * 8u, 1); }
                    else s_stg(4, load_v(ir, ir.iop(in, 4 + k), 7), k * 4u, 0);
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
                        s_mov(6, load_v(ir, ir.iop(in, 5), 6)); s_mov(7, load_vh(ir, ir.iop(in, 5), 7));
                        s_mov(10, load_v(ir, ir.iop(in, 6), 10)); s_mov(11, load_vh(ir, ir.iop(in, 6), 11));
                        s_atomg_cas(d, 4, 6, 10, true);
                    } else {
                        uint32_t vc = load_v(ir, ir.iop(in, 5), 6), vv = load_v(ir, ir.iop(in, 6), 7);
                        s_atomg_cas(d, 4, vc, vv, false);
                    }
                } else {
                    uint32_t aop = ir.cint(ir.iop(in, 2)); if (aop >= 9u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                    buf_addr64(ir, h, buf_widx(ir, h, ir.iop(in, 3), ir.iop(in, 4)));
                    if (b64) { s_mov(6, load_v(ir, ir.iop(in, 6), 6)); s_mov(7, load_vh(ir, ir.iop(in, 6), 7)); s_atomg(aop, d, 4, 6, true); }
                    else s_atomg(aop, d, 4, load_v(ir, ir.iop(in, 6), 7), false);
                }
                break;
            }
            case dxil::OP_BARRIER: {
                uint32_t mode = in.n >= 2 ? ir.cint(ir.iop(in, 1)) : 0u;
                if (!mode || (mode & ~0xFu)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (mode & 6u) s_membar();
                if (mode & 1u) s_bar();
                break;
            }
            case dxil::OP_FABS:  s_fadd(d, load_v(ir, ir.iop(in, 1), 3), 255, true, true); break;
            case dxil::OP_SAT:   { uint32_t a = load_v(ir, ir.iop(in, 1), 3); s_fmnmx(d, a, 255, true); s_mov_imm(3, 0x3F800000u); s_fmnmx(d, d, 3, false); break; }
            case dxil::OP_EXP: case dxil::OP_LOG: case dxil::OP_SQRT: case dxil::OP_RSQRT: {
                static constexpr uint8_t MU[5] = {2, 0, 3, 8, 5};
                s_mufu(d, load_v(ir, ir.iop(in, 1), 3), MU[op - dxil::OP_EXP]); break;
            }
            case dxil::OP_FRC:   { uint32_t a = load_v(ir, ir.iop(in, 1), 3); s_frnd(6, a, 1); s_fadd(d, a, 6, true); break; }
            case dxil::OP_RNE: case dxil::OP_RNI: case dxil::OP_RPI: case dxil::OP_RZ:
                s_frnd(d, load_v(ir, ir.iop(in, 1), 3), op - dxil::OP_RNE); break;
            case dxil::OP_SIN: case dxil::OP_COS: { uint32_t a = load_v(ir, ir.iop(in, 1), 3); s_fmul_imm(6, a, 0x3E22F983u); s_mufu(d, 6, op == dxil::OP_SIN ? 1u : 0u); break; }
            case dxil::OP_TAN:   { uint32_t a = load_v(ir, ir.iop(in, 1), 3); s_fmul_imm(6, a, 0x3E22F983u); s_mufu(7, 6, 1); s_mufu(6, 6, 0); s_mufu(6, 6, 4); s_fmul(d, 7, 6); break; }
            case dxil::OP_ATAN:  emit_atan(d, load_v(ir, ir.iop(in, 1), 3)); break;
            case dxil::OP_ASIN: case dxil::OP_ACOS: {
                uint32_t a = load_v(ir, ir.iop(in, 1), 3);
                s_fmul(6, a, a); s_mov_imm(7, 0x3F800000u); s_fadd(6, 7, 6, true); s_mov_imm(7, 0x2B8CBCCCu); s_fmnmx(6, 6, 7, true);
                s_mufu(6, 6, 5); s_fmul(6, a, 6);
                if (op == dxil::OP_ASIN) emit_atan(d, 6); else { emit_atan(6, 6); s_mov_imm(7, 0x3FC90FDBu); s_fadd(d, 7, 6, true); }
                break;
            }
            case dxil::OP_BFREV: s_brev(d, load_v(ir, ir.iop(in, 1), 3)); break;
            case dxil::OP_CNTB:  s_popc(d, load_v(ir, ir.iop(in, 1), 3)); break;
            case dxil::OP_FBHI:  s_flo(d, load_v(ir, ir.iop(in, 1), 3), false, true); break;
            case dxil::OP_FBSHI: s_flo(d, load_v(ir, ir.iop(in, 1), 3), true, true); break;
            case dxil::OP_FBLO:  { s_brev(6, load_v(ir, ir.iop(in, 1), 3)); s_flo(d, 6, false, true); break; }
            case dxil::OP_FMAX: case dxil::OP_FMIN: { uint32_t a = load_v(ir, ir.iop(in, 1), 3), b = load_v(ir, ir.iop(in, 2), 6); s_fmnmx(d, a, b, op == dxil::OP_FMAX); break; }
            case dxil::OP_IMAX: case dxil::OP_IMIN: case dxil::OP_UMAX: case dxil::OP_UMIN: {
                uint32_t a = load_v(ir, ir.iop(in, 1), 3), b = load_v(ir, ir.iop(in, 2), 6);
                s_imnmx(d, a, b, op == dxil::OP_IMAX || op == dxil::OP_UMAX, op == dxil::OP_IMAX || op == dxil::OP_IMIN); break;
            }
            case dxil::OP_FMAD: case dxil::OP_FMA: { uint32_t a = load_v(ir, ir.iop(in, 1), 3), b = load_v(ir, ir.iop(in, 2), 6), c = load_v(ir, ir.iop(in, 3), 7); s_ffma(d, a, b, c); break; }
            case dxil::OP_IMAD: case dxil::OP_UMAD: { uint32_t a = load_v(ir, ir.iop(in, 1), 3), b = load_v(ir, ir.iop(in, 2), 6), c = load_v(ir, ir.iop(in, 3), 7); s_imad(d, a, b, c); break; }
            case dxil::OP_DOT2: case dxil::OP_DOT3: case dxil::OP_DOT4: {
                uint32_t n = op - dxil::OP_DOT2 + 2u, a = load_v(ir, ir.iop(in, 1), 3), b = load_v(ir, ir.iop(in, 1 + n), 6); s_fmul(d, a, b);
                for (uint32_t i = 1; i < n; ++i) { a = load_v(ir, ir.iop(in, 1 + i), 3); b = load_v(ir, ir.iop(in, 1 + n + i), 6); s_ffma(d, a, b, d); }
                break;
            }
            case dxil::OP_ISNAN: { uint32_t a = load_v(ir, ir.iop(in, 1), 3); s_fsetp(8, a, a, 1); s_sel_imm(d, 255, 1u, 1, true); break; }
            case dxil::OP_ISINF: case dxil::OP_ISFIN: {
                uint32_t a = load_v(ir, ir.iop(in, 1), 3); s_lop3_imm(6, a, 0x7FFFFFFFu, 0xC0);
                s_isetp_imm(op == dxil::OP_ISINF ? 2u : 1u, false, 6, 0x7F800000u, 1); s_sel_imm(d, 255, 1u, 1, true); break;
            }
            case dxil::OP_BFI: {
                s_lop3_imm(3, load_v(ir, ir.iop(in, 1), 3), 31u, 0xC0); s_lop3_imm(6, load_v(ir, ir.iop(in, 2), 6), 31u, 0xC0);
                s_mov_imm(7, 1u); s_shl(7, 7, 3); s_iadd3_imm(7, 7, 0xFFFFFFFFu); s_shl(7, 7, 6);
                s_shl(9, load_v(ir, ir.iop(in, 3), 9), 6); s_lop3(d, 7, 9, load_v(ir, ir.iop(in, 4), 3), 0xCA); break;
            }
            case dxil::OP_IBFE: case dxil::OP_UBFE: {
                s_lop3_imm(3, load_v(ir, ir.iop(in, 1), 3), 31u, 0xC0); s_lop3_imm(6, load_v(ir, ir.iop(in, 2), 6), 31u, 0xC0);
                uint32_t v = load_v(ir, ir.iop(in, 3), 7);
                s_mov_imm(9, 32u); s_iadd3(9, 9, 3, 255, true); s_iadd3(3, 9, 6, 255, true);
                s_shl(7, v, 3); s_shr(d, 7, 9, op == dxil::OP_IBFE); break;
            }
            case dxil::OP_F32_TO_F16: { s_f2f_f16(d, load_v(ir, ir.iop(in, 1), 3)); s_lop3_imm(d, d, 0xFFFFu, 0xC0); break; }
            case dxil::OP_F16_TO_F32: s_f16_to_f32(d, load_v(ir, ir.iop(in, 1), 3)); break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; break;
        }
    }

    HD bool has_phis(const IrState& ir, uint32_t src_bb, uint32_t dst_bb) const {
        uint8_t dr[MAX_PHI], ih[MAX_PHI]; uint32_t sv[MAX_PHI]; bool nt = false;
        return ir.gather_phis(src_bb, dst_bb, dr, sv, ih, nt) != 0;
    }
    HD_STAGE void emit_phi_copies(const IrState& ir, uint32_t src_bb, uint32_t dst_bb) {
        uint8_t dr[MAX_PHI], is_hi[MAX_PHI]; uint32_t svid[MAX_PHI]; bool needs_tmp = false;
        uint32_t np = ir.gather_phis(src_bb, dst_bb, dr, svid, is_hi, needs_tmp);
        if (!needs_tmp) {
            for (uint32_t i = 0; i < np; ++i) {
                if (ir.is_const(svid[i])) s_mov_imm(dr[i], is_hi[i] ? ir.cbits_hi(svid[i]) : ir.cbits(svid[i]));
                else s_mov(dr[i], is_hi[i] ? ir.val[svid[i]].reg_hi : ir.val[svid[i]].reg);
            }
            return;
        }
        for (uint32_t i = 0; i < np; ++i) {
            if (ir.is_const(svid[i])) s_mov_imm(ir.phi_base + i, is_hi[i] ? ir.cbits_hi(svid[i]) : ir.cbits(svid[i]));
            else s_mov(ir.phi_base + i, is_hi[i] ? ir.val[svid[i]].reg_hi : ir.val[svid[i]].reg);
        }
        for (uint32_t i = 0; i < np; ++i) s_mov(dr[i], ir.phi_base + i);
    }

    HD_STAGE void emit_inst(IrState& ir, uint32_t ii, uint32_t next_bb, uint32_t next_ii) {
        if (ir.is_skipped(ii)) return;
        const Inst& in = ir.inst[ii];
        uint32_t d = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 255u, prev_p = pred_vid;
        pred_vid = 0xFFFFu;

        switch (in.kind) {
            case I_BINOP: {
                if (ir.is_i64(in.ty)) {
                    uint32_t dh = ir.val[in.vid].reg_hi;
                    uint32_t al = load_v(ir, ir.iop(in, 0), 4), ah = load_vh(ir, ir.iop(in, 0), 5);
                    uint32_t bl = load_v(ir, ir.iop(in, 1), 6), bh = load_vh(ir, ir.iop(in, 1), 7);
                    if (in.op == 0 || in.op == 1) { s_iadd3_p0(d, al, bl, in.op == 1); s_iadd3_x(dh, ah, bh, in.op == 1); }
                    else if (in.op == 2) {
                        s_imad(3, al, bl); s_imad_hi(9, al, bl, false);
                        s_imad(9, al, bh, 9); s_imad(dh, ah, bl, 9); s_mov(d, 3);
                    } else if (in.op >= 3 && in.op <= 6) {
                        emit_div64(d, dh, al, ah, bl, bh, in.op == 4 || in.op == 6, in.op >= 5);
                    } else if (in.op >= 10 && in.op <= 12) {
                        static constexpr uint8_t L[3] = {0xC0, 0xFC, 0x3C};
                        s_lop3(d, al, bl, 255, L[in.op - 10]); s_lop3(dh, ah, bh, 255, L[in.op - 10]);
                    } else if (in.op >= 7 && in.op <= 9) {
                        if (!ir.is_const(ir.iop(in, 1))) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; break; }
                        uint32_t sh = ir.cint(ir.iop(in, 1)) & 63u;
                        if (in.op == 7) {
                            if (sh >= 32) { s_shl_imm(dh, al, sh - 32); s_mov_imm(d, 0); }
                            else if (sh == 0) { s_mov(d, al); s_mov(dh, ah); }
                            else { s_shr_imm(3, al, 32 - sh, false); s_shl_imm(9, ah, sh); s_lop3(dh, 3, 9, 255, 0xFC); s_shl_imm(d, al, sh); }
                        } else {
                            bool sgn = (in.op == 9);
                            if (sh >= 32) { s_shr_imm(d, ah, sh - 32, sgn); if (sgn) s_shr_imm(dh, ah, 31, true); else s_mov_imm(dh, 0); }
                            else if (sh == 0) { s_mov(d, al); s_mov(dh, ah); }
                            else { s_shl_imm(3, ah, 32 - sh); s_shr_imm(9, al, sh, false); s_lop3(d, 3, 9, 255, 0xFC); s_shr_imm(dh, ah, sh, sgn); }
                        }
                    } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                    break;
                }
                if (ir.is_f(in.ty) && (in.op == 0 || in.op == 1) && (in.fmf & 1u)) {
                    for (int side = 0; side < 2; ++side) {
                        uint32_t mv = ir.iop(in, side);
                        if (mv < ir.nval && ir.val[mv].kind == V_INST && ir.is_skipped(ir.val[mv].lo)) {
                            const Inst& fm = ir.inst[ir.val[mv].lo];
                            uint32_t ma = load_v(ir, ir.iop(fm, 0), 3), mb = load_v(ir, ir.iop(fm, 1), 6), mc = load_v(ir, ir.iop(in, 1 - side), 7);
                            s_ffma(d, ma, mb, mc, in.op == 1 && side == 1, in.op == 1 && side == 0); return;
                        }
                    }
                }
                if (ir.is_f(in.ty)) {
                    if (in.op == 2 && ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) { s_fmul_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1))); break; }
                    if (in.op == 2 && ir.is_const(ir.iop(in, 0)) && !ir.is_const(ir.iop(in, 1))) { s_fmul_imm(d, ir.val[ir.iop(in, 1)].reg, ir.cbits(ir.iop(in, 0))); break; }
                    uint32_t a = load_v(ir, ir.iop(in, 0), 3), b = load_v(ir, ir.iop(in, 1), 6);
                    if (in.op == 0 || in.op == 1) s_fadd(d, a, b, in.op == 1);
                    else if (in.op == 2) s_fmul(d, a, b);
                    else if (in.op == 3 || in.op == 4) {
                        s_mov(4, a); s_mov(5, b); s_mufu(6, 5, 4);
                        s_mov_imm(9, 0x40000000u); s_ffma(7, 5, 6, 9, true, false); s_fmul(7, 6, 7);
                        s_fsetp(7, 7, 7, 1); s_sel(6, 7, 6, 1); s_fmul(d, 4, 6);
                    } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                } else {
                    static constexpr uint8_t L[3] = {0xC0, 0xFC, 0x3C};
                    if (in.op == 0 && ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) { s_iadd3_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1))); break; }
                    if (in.op >= 7 && in.op <= 9 && ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) {
                        if (in.op == 7) s_shl_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)));
                        else s_shr_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)), in.op == 9);
                        break;
                    }
                    if (in.op >= 10 && in.op <= 12 && ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) { s_lop3_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)), L[in.op - 10]); break; }
                    uint32_t a = load_v(ir, ir.iop(in, 0), 3), b = load_v(ir, ir.iop(in, 1), 6);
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
                uint32_t sv = ir.iop(in, 0), s = load_v(ir, sv, 3);
                uint16_t sty = ir.val[sv].ty;
                bool sb = ir.is_b(sty), db = ir.is_b(in.ty), s64 = ir.is_64(sty), d64 = ir.is_64(in.ty);
                if (in.op == 0) {
                    if (db) s_lop3_imm(d, s, 1u, 0xC0); else s_mov(d, s);
                } else if (in.op == 1) {
                    if (sb) s_lop3_imm(d, s, 1u, 0xC0); else s_mov(d, s);
                    if (d64) s_mov_imm(ir.val[in.vid].reg_hi, 0);
                } else if (in.op == 2) {
                    if (sb) s_iadd3(d, 255, s, 255, true); else s_mov(d, s);
                    if (d64) s_shr_imm(ir.val[in.vid].reg_hi, d, 31, true);
                } else if ((in.op == 3 || in.op == 4) && !s64 && !d64) s_f2i(d, s, in.op == 4);
                else if ((in.op == 5 || in.op == 6) && !s64 && !d64)   s_i2f(d, s, in.op == 6);
                else if (in.op == 11 && s64 == d64) {
                    s_mov(d, s); if (d64) s_mov(ir.val[in.vid].reg_hi, load_vh(ir, sv, 6));
                } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                break;
            }
            case I_CMP: {
                if (ir.is_64(ir.val[ir.iop(in, 0)].ty)) {
                    if (in.op < 32u || in.op > 41u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; break; }
                    uint32_t al = load_v(ir, ir.iop(in, 0), 4), ah = load_vh(ir, ir.iop(in, 0), 5);
                    uint32_t bl = load_v(ir, ir.iop(in, 1), 6), bh = load_vh(ir, ir.iop(in, 1), 7);
                    static constexpr uint8_t IC[10] = {2,5,4,6,1,3,4,6,1,3};
                    uint32_t cc = IC[in.op - 32u];
                    bool sgn = (in.op >= 38u);
                    s_isetp(2, false, ah, bh, 1);
                    s_isetp(cc, false, al, bl, 2); s_sel_imm(3, 255, 1u, 2, true);
                    uint32_t hcc = (cc == 6) ? 4u : (cc == 3 ? 1u : cc);
                    s_isetp(hcc, sgn, ah, bh, 0); s_sel_imm(9, 255, 1u, 0, true);
                    s_sel(d, 3, 9, 1); break;
                }
                if (in.op < 16u) {
                    static constexpr uint8_t FC[16] = {0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15};
                    if (ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) s_fsetp_imm(FC[in.op], ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)), 0);
                    else { uint32_t a = load_v(ir, ir.iop(in, 0), 3), b = load_v(ir, ir.iop(in, 1), 6); s_fsetp(FC[in.op], a, b, 0); }
                } else if (in.op >= 32u && in.op <= 41u) {
                    static constexpr uint8_t IC[10] = {2,5,4,6,1,3,4,6,1,3};
                    bool sgn = (in.op >= 38u);
                    if (ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) s_isetp_imm(IC[in.op - 32u], sgn, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)), 0);
                    else { uint32_t a = load_v(ir, ir.iop(in, 0), 3), b = load_v(ir, ir.iop(in, 1), 6); s_isetp(IC[in.op - 32u], sgn, a, b, 0); }
                } else { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                bool fused = (in.vid < MAX_VALS && ir.use_cnt[in.vid] == 1u && next_ii < ir.ninst && ir.inst[next_ii].bb == in.bb) &&
                             ((ir.inst[next_ii].kind == I_BRC && ir.iop(ir.inst[next_ii], 2) == in.vid) || (ir.inst[next_ii].kind == I_SEL && ir.iop(ir.inst[next_ii], 0) == in.vid));
                if (fused) pred_vid = in.vid; else s_sel_imm(d, 255, 1u, 0, true);
                break;
            }
            case I_SEL: {
                if (ir.iop(in, 0) != prev_p) s_isetp(5, false, load_v(ir, ir.iop(in, 0), 3), 255, 0);
                uint32_t tv = load_v(ir, ir.iop(in, 1), 3), fv = load_v(ir, ir.iop(in, 2), 6);
                s_sel(d, tv, fv, 0, false);
                if (ir.is_64(in.ty)) {
                    uint32_t tvh = load_vh(ir, ir.iop(in, 1), 3), fvh = load_vh(ir, ir.iop(in, 2), 6);
                    s_sel(ir.val[in.vid].reg_hi, tvh, fvh, 0, false);
                }
                break;
            }
            case I_ALLOCA: break;
            case I_GEP: {
                if (in.fn == 0) break;
                uint32_t bv = ir.iop(in, 0), foff = ir.iop(in, 3);
                uint32_t das, dcg, dco; ptr_addr(ir, bv, das, dcg, dco);
                if (in.n >= 2) {
                    uint32_t iv = load_v(ir, ir.iop(in, 1), 3), str = ir.iop(in, 2);
                    if (str == 4u) s_shl_imm(3, iv, 2);
                    else if (str == 8u) s_shl_imm(3, iv, 3);
                    else { s_mov_imm(9, str); s_imad(3, iv, 9, 255); }
                    s_iadd3(6, 6, 3);
                }
                if (foff) s_iadd3_imm(d, 6, foff); else s_mov(d, 6);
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
                        s_mov_imm(d, val32);
                    } else s_lds(d, 6, 0, false);
                    break;
                }
                s_lds(d, 6, 0, ir.is_64(in.ty)); break;
            }
            case I_STORE: {
                uint32_t as, cg, coff;
                if (!ptr_addr(ir, ir.iop(in, 0), as, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                bool b64 = ir.is_64(in.ty);
                if (b64) { s_mov(4, load_v(ir, ir.iop(in, 1), 4)); s_mov(5, load_vh(ir, ir.iop(in, 1), 5)); s_sts(6, 4, 0, true); }
                else s_sts(6, load_v(ir, ir.iop(in, 1), 3), 0, false);
                break;
            }
            case I_RMW: {
                uint32_t as, cg, coff;
                bool b64 = ir.is_64(in.ty);
                if (in.op == 4u || in.op >= 11u || (b64 && in.op == 2u) || !ptr_addr(ir, ir.iop(in, 0), as, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                if (b64) { s_mov(4, load_v(ir, ir.iop(in, 1), 4)); s_mov(5, load_vh(ir, ir.iop(in, 1), 5)); s_atoms(in.op, d, 6, 4, true); }
                else {
                    uint32_t vv = load_v(ir, ir.iop(in, 1), 3);
                    if (in.op == 2u) { s_iadd3(3, 255, vv, 255, true); vv = 3; }
                    s_atoms(in.op, d, 6, vv, false);
                }
                break;
            }
            case I_CMPXCHG: {
                uint32_t as, cg, coff;
                if (!ptr_addr(ir, ir.iop(in, 0), as, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                int32_t ai = ir.find_agg(in.vid);
                bool b64 = ir.is_64(in.ty);
                uint32_t old_r = (ai >= 0 && ir.agg[ai].c[0]) ? ir.agg[ai].c[0] : 3u;
                if (b64) {
                    s_mov(4, load_v(ir, ir.iop(in, 1), 4)); s_mov(5, load_vh(ir, ir.iop(in, 1), 5));
                    s_mov(10, load_v(ir, ir.iop(in, 2), 10)); s_mov(11, load_vh(ir, ir.iop(in, 2), 11));
                    s_atoms_cas(old_r, 6, 4, 10, true);
                    if (ai >= 0 && ir.agg[ai].c[1]) {
                        s_isetp(2, false, old_r, 4, 1); s_sel_imm(3, 255, 1u, 1, true);
                        s_isetp(2, false, old_r + 1u, 5, 1); s_sel_imm(9, 255, 1u, 1, true);
                        s_lop3(ir.agg[ai].c[1], 3, 9, 255, 0xC0);
                    }
                } else {
                    uint32_t cv = load_v(ir, ir.iop(in, 1), 4), nv = load_v(ir, ir.iop(in, 2), 5);
                    s_atoms_cas(old_r, 6, cv, nv, false);
                    if (ai >= 0 && ir.agg[ai].c[1]) { s_isetp(2, false, old_r, cv, 1); s_sel_imm(ir.agg[ai].c[1], 255, 1u, 1, true); }
                }
                break;
            }
            case I_CALL: emit_call(ir, in); break;
            case I_EXTVAL: case I_PHI: break;
            case I_BR: emit_phi_copies(ir, in.bb, ir.iop(in, 0)); if (ir.iop(in, 0) != next_bb) add_patch(s_bra(7u), ir.iop(in, 0)); break;
            case I_BRC: {
                if (ir.iop(in, 2) != prev_p) s_isetp(5, false, load_v(ir, ir.iop(in, 2), 3), 255, 0);
                uint32_t tb = ir.iop(in, 0), fb = ir.iop(in, 1);
                bool tp = has_phis(ir, in.bb, tb), fp = has_phis(ir, in.bb, fb);
                if (!tp && !fp) {
                    if (fb == next_bb) add_patch(s_bra(0u), tb);
                    else if (tb == next_bb) add_patch(s_bra(8u), fb);
                    else { add_patch(s_bra(0u), tb); add_patch(s_bra(7u), fb); }
                } else if (!fp) {
                    if (fb == next_bb && n_tramp < 64u) {
                        tramp_pos[n_tramp] = s_bra(0u); tramp_src[n_tramp] = in.bb; tramp_dst[n_tramp++] = tb;
                    } else { add_patch(s_bra(8u), fb); emit_phi_copies(ir, in.bb, tb); if (tb != next_bb) add_patch(s_bra(7u), tb); }
                } else if (!tp) {
                    if (tb == next_bb && n_tramp < 64u) {
                        tramp_pos[n_tramp] = s_bra(8u); tramp_src[n_tramp] = in.bb; tramp_dst[n_tramp++] = fb;
                    } else { add_patch(s_bra(0u), tb); emit_phi_copies(ir, in.bb, fb); if (fb != next_bb) add_patch(s_bra(7u), fb); }
                } else {
                    uint32_t j_el = s_bra(8u); emit_phi_copies(ir, in.bb, tb); add_patch(s_bra(7u), tb);
                    patch_bra(j_el, len); emit_phi_copies(ir, in.bb, fb); if (fb != next_bb) add_patch(s_bra(7u), fb);
                }
                break;
            }
            case I_SW: {
                s_mov(4, load_v(ir, ir.iop(in, 0), 3));
                for (uint32_t c = 0; c < in.n; ++c) {
                    s_isetp_imm(2, false, 4, ir.cint(ir.sw_val(in, c)), 0);
                    uint32_t dst = ir.sw_bb(in, c);
                    if (!has_phis(ir, in.bb, dst)) add_patch(s_bra(0u), dst);
                    else { uint32_t jn = s_bra(8u); emit_phi_copies(ir, in.bb, dst); add_patch(s_bra(7u), dst); patch_bra(jn, len); }
                }
                emit_phi_copies(ir, in.bb, ir.iop(in, 1)); if (ir.iop(in, 1) != next_bb) add_patch(s_bra(7u), ir.iop(in, 1)); break;
            }
            case I_RET: case I_UNREACH: s_exit(); break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; break;
        }
    }

    HD_STAGE GpuscStatus emit(IrState& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint64_t*>(out_bytes);
        cap = out_cap_bytes >> 3; len = 0; ov = false; st = GPUSC_OK; arch = target_arch;
        pred_vid = 0xFFFFu; n_patch = 0; n_tramp = 0; ir.nhdl = 0; ncglob = 0;
        is_3d = (ir.nt[1] > 1u || ir.nt[2] > 1u);
        if (!ir.alloc_regs(12, 240, 252, true, 0x10000u, 2, 8)) return GPUSC_ERR_OUT_OF_SCRATCH;

        cyc = 0; p_ready = 0; next_bar = 0; wbar_live = rbar_live = 0;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; wbar[i] = rbar[i] = r_fp[i] = 0; }

        s_s2r(0, 0x21); s_s2r(1, 0x25); s_mov_cb(3, 0x00); s_mov_imm(8, 4u); s_imad(2, 1, 3, 0);
        if (!is_3d) { s_mov_cb(3, 0x178); s_isetp(6, false, 2, 3, 0); s_exit(0u); }

        // Initialize constant global arrays into shared memory (only when shader uses dynamic cglob loads)
        if (ir.has_cglob) {
            uint32_t base_off = ir.lds_bytes;
            if (ir.alloca_bytes) base_off = ((base_off + 7u) & ~7u) + ir.alloca_bytes * ir.nt[0] * ir.nt[1] * ir.nt[2];
            uint32_t cg_start = (base_off + 7u) & ~7u, cg_off = cg_start;
            for (uint32_t v = 0; v < ir.nval; ++v) {
                if (ir.val[v].kind == V_GLOB && ir.val[v].extra == 0u && ir.val[v].lo < ir.nval) {
                    uint32_t iv = ir.val[v].lo;
                    if (ir.val[iv].kind == V_CDATA || ir.val[iv].kind == V_CAGG) {
                        if (ncglob >= 32u) return GPUSC_ERR_OUT_OF_SCRATCH;
                        cglob_vid[ncglob] = v; cglob_lds_off[ncglob++] = cg_off;
                        cg_off += ir.val[iv].hi * 4u;
                    }
                }
            }
            ir.cglob_bytes = cg_off - cg_start;
            if (ncglob) {
                emit_ftid(6); s_isetp(5, false, 6, 255, 0);
                uint32_t j_skip = s_bra(0u);
                for (uint32_t g = 0; g < ncglob; ++g) {
                    uint32_t iv = ir.val[cglob_vid[g]].lo, cnt = ir.val[iv].hi, base = cglob_lds_off[g];
                    for (uint32_t k = 0; k < cnt; ++k) {
                        uint32_t w32 = (ir.val[iv].kind == V_CDATA) ? ir.cpool[ir.val[iv].lo + k] : ir.cbits(ir.cpool[ir.val[iv].lo + k]);
                        s_mov_imm(3, w32); s_sts(255, 3, base + k * 4u, false);
                    }
                }
                patch_bra(j_skip, len); s_bar();
            }
        }

        if (ir.ncb) {
            s_mov_cb(10, 0x160); s_mov_cb(11, 0x164);
            for (uint32_t i = 0; i < ir.ncb; ++i) s_ldg(ir.cb_reg[i], 10, ir.cb_off[i] * 4u, 0);
        }

        uint32_t sl_pre = 0xFFFFFFFFu, sl_h = 0xFFFFFFFFu, sl_l = 0xFFFFFFFFu, sl_m = 0xFFFFFFFFu;
        bool has_sl = ir.find_simple_loop(sl_pre, sl_h, sl_l, sl_m);
        uint32_t bssy_pos = 0xFFFFFFFFu;
        uint32_t bb_pos[MAX_BBS];
        for (uint32_t i = 0; i < ir.nbb; ++i) bb_pos[i] = 0;
        for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUSC_OK; ++ri) {
            uint32_t b = ir.rpo[ri], nb = (ri + 1u < ir.rpo_n) ? ir.rpo[ri + 1u] : 0xFFFFFFFFu;
            reset_sched();
            if (has_sl && b == sl_m && bssy_pos != 0xFFFFFFFFu) {
                bb_pos[b] = len; patch_bra(bssy_pos, len); s_bsync();
            } else bb_pos[b] = len;
            for (uint32_t p = ir.tmp.ra.bs[ri], e = ir.tmp.ra.be[ri]; p <= e && st == GPUSC_OK; ++p) {
                uint32_t ii = ir.tmp.ra.order[p];
                if (has_sl && b == sl_pre && p == e) bssy_pos = s_bssy();
                emit_inst(ir, ii, nb, p < e ? ir.tmp.ra.order[p + 1] : 0xFFFFFFFFu);
            }
        }
        for (uint32_t t = 0; t < n_tramp && st == GPUSC_OK; ++t) {
            reset_sched(); patch_bra(tramp_pos[t], len);
            emit_phi_copies(ir, tramp_src[t], tramp_dst[t]);
            add_patch(s_bra(7u), tramp_dst[t]);
        }
        for (uint32_t i = 0; i < n_patch; ++i) patch_bra(patch_pos[i], bb_pos[patch_bb[i]]);
        if (st != GPUSC_OK) return st;
        if (ov) return GPUSC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len * 16u; return GPUSC_OK;
    }
};

} // namespace gpusc
