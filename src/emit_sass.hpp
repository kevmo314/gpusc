#pragma once
#include "dxil_ir.hpp"

namespace gpusc {

struct SassEmitter {
    // Fitted to timings on sm_75 and sm_89: one instruction, two or three operands read from one register bank, one stall cycle
    static constexpr uint32_t COST_ISSUE = 64, COST_BANK2 = 12, COST_BANK3 = 40, COST_STALL = 1;
    static constexpr uint64_t SLOT_OPS = 0x1B02071A80ull; // SEL FMNMX FSETP ISETP IADD3 LEA LOP3 SHF FMUL FADD FFMA IMAD: a, b, c in the usual fields
    uint64_t* buf;
    uint32_t  cap, len, n_patch, arch, patch_pos[1024], n_tramp, tramp_pos[64], tramp_src[64], tramp_dst[64];
    uint16_t  r_ready[256], p_ready[8], cyc, hz_end, patch_bb[1024];
    uint8_t   wbar[256], rbar[256], r_cls[256], next_bar, wbar_live, rbar_live;
    uint32_t  ac_h, ac_iv, ac_ov, ac_off, n_tab, tab_slot[8]; // address currently held in R4:R5; static table entries held in registers
    uint8_t   ac_al, tab_r[8], p_slow[8]; bool ac_ok;
    uint32_t  cglob_lds_off[32], cglob_vid[32], ncglob;
    uint64_t  cv_dom[MAX_BBS][4], cv_pdom[MAX_BBS][4], cv_pred[MAX_BBS][4], cv_succ[MAX_BBS][4]; // reconvergence analysis, by RPO position
    uint16_t  cv_m[MAX_BBS], cv_d[MAX_BBS];        // region start -> merge, merge -> region start (0xFFFF = none)
    uint8_t   cv_k[MAX_BBS];                       // convergence register of the region starting here
    uint32_t  cv_pos[MAX_BBS];
    uint32_t  n_kp, kp_val[8]; uint8_t kp_r[8];     // 64-bit addends {value, 0} held in register pairs
    bool      ov, is_3d;
    uint32_t  n_lit, lit_v[16], lit_w, n_want, want_v[32], want_w[32], free_r; uint8_t lit_r[16]; // literals held in registers; weight of the block emitted now (0 = not in a loop); literals its code asked for
    // Two pipes accept one instruction every two cycles each: integer / logic / moves (0) and multiply (1), which up to sm_80 also takes
    // float arithmetic; later chips run that at full rate elsewhere
    uint16_t  bal[MAX_BBS][3];                      // per block, as first emitted: pipe 0, pipe 1, pipe 0 instructions with a pipe 1 equivalent
    int32_t   pn[3], quota[3], moved; uint32_t last_pipe; bool balance; // the same for the block being emitted, and how many were moved to pipe 1
    uint64_t  cost;
    bool      reuse; uint32_t ru_idx, ru_s[3];       // previous ALU instruction and its operand registers, by slot (255 = none)
    GpuscStatus st;

    HD_FAST bool is_sm75() const { return arch == GPUSC_TARGET_SM75; }

    // Execution classes; results forward fastest within one class
    enum : uint32_t { K_INT = 0, K_FP = 1, K_IMAD = 2, K_MEM = 3, K_WIDE = 4, K_CVT = 5, K_NONE = 255 };
    // Cycles from issuing a fixed-latency producer until a consumer may issue (the minima nvcc schedules with)
    HD_FAST uint32_t lat_of(uint32_t p, uint32_t c) const {
        if (c == K_MEM) return is_sm75() ? 8u : (p == K_CVT ? 6u : 5u);
        return p == K_CVT ? 6u : ((p == c || (p == K_WIDE && c == K_IMAD)) ? 4u : 5u);
    }

    // Block boundary: every fixed-latency result is ready for whatever runs next
    HD_STAGE void reset_sched() {
        if (len && !ov && (len * 2u - 1u) < cap) {
            uint64_t& ph = buf[len * 2u - 1u]; uint32_t need = hz_end > cyc ? uint32_t(hz_end - cyc) : 0u; if (need < 5u) need = 5u; if (need > 15u) need = 15u;
            if (((ph >> 41) & 0xFu) < need) ph = (ph & ~(0x1Full << 41)) | (uint64_t(need) << 41) | ((need <= 11u ? 1ull : 0ull) << 45);
        }
        cyc = hz_end = 0; ac_ok = false; ru_idx = 0;
        for (uint32_t i = 0; i < 8u; ++i) p_ready[i] = p_slow[i] = 0;
        for (uint32_t i = 0; i < 256u; ++i) r_cls[i] = K_NONE;
    }

    // MOV SEL FSEL FMNMX FSETP ISETP IADD3 LEA LOP3 IMNMX SHF : FMUL FADD FFMA IMAD IMAD.WIDE IMAD.HI (the last two count twice)
    static constexpr uint64_t PIPE0 = 0x2871B84ull, PIPE1 = 0xB000000000ull, PIPE_F = 0xB00000000ull;
    HD_FAST uint32_t pipe_of(uint64_t lo) const { uint32_t o = uint32_t(lo) & 0x1FFu; uint64_t p1 = arch <= GPUSC_TARGET_SM80 ? PIPE1 | PIPE_F : PIPE1; return o > 0x3Fu ? 2u : ((PIPE0 >> o) & 1ull ? 0u : ((p1 >> o) & 1ull ? 1u : 2u)); }
    // Send the next convertible instruction to pipe 1?
    HD_FAST bool to_pipe1() {
        pn[2]++; if (!balance) return false;
        int32_t left = quota[2]-- , want = (quota[0] - quota[1] + 1) / 2 - moved;
        if (want <= 0 || (last_pipe != 0u && want < left)) return false;
        ++moved; return true;
    }
    HD_STAGE uint32_t ins(uint64_t lo, uint64_t hi,
                         const uint32_t* srcs, uint32_t nsrc, uint32_t rd_p, // rd_p / wr_p: predicate masks
                         uint32_t dst, uint32_t dst_n,
                         uint32_t wr_p, bool var_lat, bool rd_bar, bool sync_all, bool is_br, uint32_t cls = K_INT) {
        if (var_lat || rd_bar) cls = K_MEM;
        last_pipe = pipe_of(lo); if (last_pipe < 2u) pn[last_pipe] += last_pipe && ((lo & 0x1FFu) == 0x25u || (lo & 0x1FFu) == 0x27u) ? 2 : 1;
        uint32_t ccls = cls == K_WIDE ? uint32_t(K_IMAD) : cls;
        uint32_t wm = 0, need = 1;
        for (uint32_t i = 0; i < nsrc; ++i) {
            uint32_t r = srcs[i]; if (r >= 255u) continue;
            wm |= wbar[r];
            if (r_cls[r] == K_NONE) continue;
            uint32_t rd = r_ready[r] + lat_of(r_cls[r], ccls);
            if (rd > cyc) { uint32_t d = rd - cyc; if (d > need) need = d; }
        }
        for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) wm |= uint32_t(wbar[dst + k] | rbar[dst + k]);
        for (uint32_t k = 0; k < 7u; ++k) if ((rd_p >> k) & 1u) { uint32_t rdy = p_ready[k] + (is_br ? 8u - p_slow[k] : 0u); if (p_ready[k] && rdy > cyc && rdy - cyc > need) need = rdy - cyc; }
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
        if (dst_n && dst <= 5u && dst + dst_n > 4u) ac_ok = false;

        uint32_t wb = 7u, rb = 7u;
        if (var_lat && dst_n) {
            wb = next_bar; next_bar = uint8_t((next_bar + 1u) % 5u);
            uint8_t bm = uint8_t(1u << wb);
            if (wbar_live & bm) { wm |= bm; for (uint32_t i = 0; i < 256u; ++i) wbar[i] &= uint8_t(~bm); }
            wbar_live |= bm;
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { wbar[dst + k] |= bm; r_cls[dst + k] = K_NONE; }
            if (hz_end < cyc + 2u) hz_end = uint16_t(cyc + 2u);
        } else if (dst_n) {
            for (uint32_t k = 0; k < dst_n; ++k) if (dst + k < 255u) { r_ready[dst + k] = cyc; r_cls[dst + k] = uint8_t(cls); }
            uint32_t e = cyc + lat_of(cls, K_MEM); if (e > hz_end) hz_end = uint16_t(e);
        }
        bool has_rsrc = false;
        if (rd_bar) for (uint32_t i = 0; i < nsrc; ++i) if (srcs[i] < 255u) { has_rsrc = true; rbar[srcs[i]] |= 0x20u; }
        if (has_rsrc) { rb = 5u; rbar_live |= 0x20u; }
        for (uint32_t k = 0; k < 7u; ++k) if ((wr_p >> k) & 1u) { p_ready[k] = uint16_t(cyc + 5u); p_slow[k] = 0; }

        uint32_t ist = (wb < 7u || rb < 7u) ? 2u : (is_br ? 5u : 1u);
        uint64_t ctrl = (uint64_t(ist) << 41) | (1ull << 45) | (uint64_t(wb) << 46) | (uint64_t(rb) << 49) | (uint64_t(wm & 0x3Fu) << 52);
        uint32_t idx = len;
        if (len * 2u + 1u < cap) { buf[len * 2u] = lo; buf[len * 2u + 1u] = hi | ctrl; len++; } else ov = true;
        return idx;
    }

    HD_STAGE void alu(uint64_t op, uint64_t hi, uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool imm_b = false, uint32_t cls = K_INT, uint32_t rd_p = 0, uint32_t wr_p = 0, uint32_t dn = 1) {
        if (!rd_p && !wr_p && dn == 1u) {
            uint32_t o = uint32_t(op) & 0xFFFu;
            if (o == 0x210u && (hi >> 13) == 0x3FFFu) { // x + y, x - y, -x as x * 1 +- y
                uint32_t r[3] = {a, b, c}, n = 0, x = 255, y = 255; bool sg[3] = {(hi & 0x100u) != 0, (op >> 63) != 0, (hi & 0x800u) != 0}, ny = false;
                for (uint32_t k = 0; k < 3u; ++k) if (r[k] < 255u) { ++n; if (y == 255u || sg[k]) { if (y != 255u) { if (ny) n = 9; x = y; } y = r[k]; ny = sg[k]; } else x = r[k]; }
                if (n && n < 3u && to_pipe1()) { op = n == 2u ? 0x7824u : 0x7224u; a = x; b = n == 2u ? 1u : 255u; c = y; hi = 0x078E0000ull | (n == 2u || ny ? 0x200u : 0u) | (ny ? 0x800u : 0u) | y; imm_b = n == 2u; cls = K_IMAD; }
            } else if (o == 0x819u && hi == 0x6FFu) { if (to_pipe1()) { op = 0x7824u; b = 1u << (b & 31u); hi = 0x078E00FFu; cls = K_IMAD; } }
            else if (o == 0x211u && (hi >> 16) == 0x078Eu && (hi & 0xFFu) == 0xFFu) { if (to_pipe1()) { op = 0x7824u; c = b; b = 1u << ((hi >> 11) & 31u); hi = 0x078E0000u | c; imm_b = true; cls = K_IMAD; } }
        }
        uint32_t ss[3] = {a, imm_b ? 255u : b, c};
        uint64_t lo = (uint64_t(b) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | op;
        uint32_t idx = ins(lo, hi, ss, 3, rd_p, d, dn, wr_p, false, false, false, false, cls);
        if (!reuse || ov) return;
        // Operand latches are numbered like the encoding slots, except that an adder's second operand uses the third one.
        // Only operations whose mapping is known take part
        uint32_t form = uint32_t(op >> 9) & 7u, o = uint32_t(op) & 0x1FFu; if (form != 1u) ss[1] = 255u; if (form != 1u && form != 4u) ss[2] = 255u;
        if (o == 0x21u) { if (form == 1u) ss[2] = ss[1]; ss[1] = 255u; }
        else if (o > 0x24u || !((SLOT_OPS >> o) & 1ull)) return;
        // An operand register read again in the same slot by the next instruction stays latched, but only across a delay of at most
        // two cycles: in a longer gap another warp may issue and overwrite the latch
        if (idx && ru_idx == idx && ((buf[idx * 2u - 1u] >> 41) & 15u) <= 2u && !((buf[idx * 2u + 1u] >> 52) & 0x3Fu)) for (uint32_t k = 0; k < 3u; ++k) if (ss[k] < 255u && ss[k] == ru_s[k]) buf[idx * 2u - 1u] |= 1ull << (58u + k);
        ru_idx = idx + 1u; for (uint32_t k = 0; k < 3u; ++k) ru_s[k] = (ss[k] >= d && ss[k] < d + dn) ? 255u : ss[k];
    }
    HD_STAGE void vop(uint64_t lo, uint64_t hi, uint32_t d, uint32_t dn, uint32_t s0, uint32_t s1 = 255, uint32_t s2 = 255, uint32_t s3 = 255) {
        uint32_t ss[4] = {s0, s1, s2, s3};
        ins(lo, hi, ss, 4, 0, d, dn, 0, true, true, false, false);
    }

    HD_FAST void mv(uint64_t op, uint32_t b, uint32_t d, uint32_t src) {
        if (op != 0x7A02u && to_pipe1()) { // 0 * 0 + b
            bool r = op == 0x7202u; ins((uint64_t(r ? 255u : b) << 32) | (255ull << 24) | (uint64_t(d) << 16) | (r ? 0x7224ull : 0x7424ull), 0x078E0000ull | (r ? b : 255u), &src, 1, 0, d, 1, 0, false, false, false, false, K_IMAD); return;
        }
        ins((uint64_t(b) << 32) | (uint64_t(d) << 16) | op, 0x0F00, &src, 1, 0, d, 1, 0, false, false, false, false); }
    HD_FAST void s_mov(uint32_t d, uint32_t s)       { if (d != s) mv(0x7202, s, d, s); }
    HD_FAST void s_mov_imm(uint32_t d, uint32_t imm) { mv(0x7802, imm, d, 255); }
    HD_FAST void s_mov_cb(uint32_t d, uint32_t off)  { mv(0x7A02, (off >> 2) << 8, d, 255); }
    HD_FAST void s_s2r(uint32_t d, uint32_t sr)      { vop((uint64_t(d) << 16) | 0x7919ull, uint64_t(sr) << 8, d, 1, 255); }
    HD_FAST void s_exit(uint32_t p = 7u)             { ins((uint64_t(p) << 12) | 0x94Dull, 0x03800000ull, nullptr, 0, (p & 7u) != 7u ? 1u << (p & 7u) : 0u, 255, 0, 0, false, false, true, true); }
    HD_FAST void s_membar()                          { ins(0x7992ull, 0x2000ull, nullptr, 0, 0, 255, 0, 0, false, false, true, false); }
    HD_FAST void s_bar()                             { ins(0x7B1Dull, is_sm75() ? 0ull : 0x10000ull, nullptr, 0, 0, 255, 0, 0, false, false, true, true); reset_sched(); }
    HD_FAST uint32_t s_bssy(uint32_t k = 0)          { return ins(0x7945ull | (uint64_t(k) << 16), 0x03800000ull, nullptr, 0, 0, 255, 0, 0, false, false, false, false); }
    HD_FAST void s_bsync(uint32_t k = 0)             { ins(0x7941ull | (uint64_t(k) << 16), 0x03800000ull, nullptr, 0, 0, 255, 0, 0, false, false, true, true); reset_sched(); }

    HD_FAST uint32_t s_bra(uint32_t p = 7u) {
        uint32_t pos = ins((uint64_t(p) << 12) | 0x947ull, 0x03800000ull, nullptr, 0, (p & 7u) != 7u ? 1u << (p & 7u) : 0u, 255, 0, 0, false, false, true, true);
        reset_sched(); return pos;
    }
    HD_STAGE void patch_bra(uint32_t pos, uint32_t target) {
        if (ov || pos * 2u + 1u >= cap) return;
        int32_t d = (int32_t(target) - int32_t(pos) - 1) * 16;
        buf[pos * 2u] = (buf[pos * 2u] & 0xFFFFFFFFull) | (uint64_t(uint32_t(d)) << 32);
        buf[pos * 2u + 1u] = (buf[pos * 2u + 1u] & ~0x3FFFFull) | (d < 0 ? 0x3FFFFull : 0ull);
    }
    HD_FAST void add_patch(uint32_t pos, uint32_t bb) { if (n_patch < 1024u) { patch_pos[n_patch] = pos; patch_bb[n_patch++] = uint16_t(bb); } else st = GPUSC_ERR_OUT_OF_SCRATCH; }

    HD_FAST void s_iadd3(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool nb = false) { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x07FFE000ull | c, d, a, b, c); }
    HD_FAST void s_iadd3_p0(uint32_t d, uint32_t a, uint32_t b, bool nb = false)                { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x07F1E0FFull, d, a, b, 255, false, K_INT, 0, 1); }
    HD_FAST void s_iadd3_x(uint32_t d, uint32_t a, uint32_t b, bool nb = false)                 { alu(0x7210ull | (nb ? (1ull << 63) : 0ull), 0x007FE4FFull, d, a, b, 255, false, K_INT, 1); }
    HD_FAST void s_iadd3_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t c = 255)            { alu(0x7810, 0x07FFE000ull | c, d, a, imm, c, true); }
    HD_FAST void s_imad(uint32_t d, uint32_t a, uint32_t b, uint32_t c = 255, bool nc = false)  { alu(0x7224, 0x078E0000ull | (nc ? 0x800ull : 0ull) | c, d, a, b, c, false, K_IMAD); }
    HD_FAST void s_imad_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t c = 255, bool nc = false) { alu(0x7824, 0x078E0000ull | (nc ? 0x800ull : 0ull) | c, d, a, imm, c, true, K_IMAD); }
    HD_FAST void s_imad_immc(uint32_t d, uint32_t a, uint32_t b, uint32_t imm)                  { alu(0x7424, 0x078E0000ull | b, d, a, imm, b, true, K_IMAD); }
    HD_FAST void s_imad_hi(uint32_t d, uint32_t a, uint32_t b, bool sgn)                        { alu(0x7227, sgn ? 0x078E02FFull : 0x078E00FFull, d, a, b, 255, false, K_WIDE); }
    HD_FAST void s_imad_hi_imm(uint32_t d, uint32_t a, uint32_t imm, bool sgn, uint32_t c = 255) { // (a * imm + Rc:Rc+1) >> 32
        uint32_t ss[3] = {a, c, c < 255u ? c + 1u : 255u};
        ins((uint64_t(imm) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x7827ull, (sgn ? 0x078E0200ull : 0x078E0000ull) | c, ss, 3, 0, d, 1, 0, false, false, false, false, K_WIDE);
    }
    HD_FAST void s_imad_wide_cb(uint32_t d, uint32_t a, uint32_t c, uint32_t off)               { alu(0x7625, 0x078E0000ull | c, d, a, (off >> 2) << 8, c, true, K_WIDE, 0, 0, 2); }
    HD_FAST void s_imad_wide(uint32_t d, uint32_t a, uint32_t b, uint32_t c) { uint32_t ss[4] = {a, b, c, c + 1u}; ins((uint64_t(b) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x7225ull, 0x078E0000ull | c, ss, 4, 0, d, 2, 0, false, false, false, false, K_WIDE); }
    HD_FAST void s_lop3(uint32_t d, uint32_t a, uint32_t b, uint32_t c, uint32_t lut)           { alu(0x7212, 0x078E0000ull | (uint64_t(lut) << 8) | c, d, a, b, c); }
    HD_FAST void s_lop3_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t lut, uint32_t c = 255) { alu(0x7812, 0x078E0000ull | (uint64_t(lut) << 8) | c, d, a, imm, c, true); }
    HD_FAST void s_lea(uint32_t d, uint32_t a, uint32_t b, uint32_t sh, bool imm)               { alu(imm ? 0x7811 : 0x7211, 0x078E00FFull | (uint64_t(sh & 31u) << 11), d, a, b, 255, imm); }
    // b + (a >> (32 - sh)), the shift arithmetic if sgn
    HD_FAST void s_lea_hi(uint32_t d, uint32_t a, uint32_t b, uint32_t sh, bool sgn)            { alu(0x7211, (sgn ? 0x078F02FFull : 0x078F00FFull) | (uint64_t(sh & 31u) << 11), d, a, b); }
    // General three-operand add: b is a register (optionally negated) or an immediate
    HD_FAST void s_add3(uint32_t d, uint32_t a, bool na, uint32_t b, bool nb, bool imm, uint32_t c, bool nc) {
        alu((imm ? 0x7810ull : 0x7210ull) | (nb ? (1ull << 63) : 0ull), 0x07FFE000ull | (na ? 0x100ull : 0ull) | (nc ? 0x800ull : 0ull) | c, d, a, b, c, imm);
    }
    HD_FAST void s_rotl_imm(uint32_t d, uint32_t a, uint32_t sh)                                { alu(0x7819, 0x00010E00ull | a, d, a, sh & 31u, a, true); }
    HD_FAST void s_shl(uint32_t d, uint32_t a, uint32_t sh)                                     { alu(0x7219, 0x000006FFull, d, a, sh); }
    HD_FAST void s_shl_imm(uint32_t d, uint32_t a, uint32_t sh)                                 { alu(0x7819, 0x000006FFull, d, a, sh & 31u, 255, true); }
    HD_FAST void s_shr(uint32_t d, uint32_t a, uint32_t sh, bool sgn)                           { alu(0x7219, (sgn ? 0x00011400ull : 0x00011600ull) | a, d, 255, sh, a); }
    HD_FAST void s_shr_imm(uint32_t d, uint32_t a, uint32_t sh, bool sgn)                       { alu(0x7819, (sgn ? 0x00011400ull : 0x00011600ull) | a, d, 255, sh & 31u, a, true); }
    HD_FAST void s_imnmx(uint32_t d, uint32_t a, uint32_t b, bool mx, bool sgn)                 { alu(0x7217, (mx ? 0x07800000ull : 0x03800000ull) | (sgn ? 0x200ull : 0ull), d, a, b); }
    HD_FAST void s_imnmx_imm(uint32_t d, uint32_t a, uint32_t b, bool mx, bool sgn)             { alu(0x7817, (mx ? 0x07800000ull : 0x03800000ull) | (sgn ? 0x200ull : 0ull), d, a, b, 255, true); }
    HD_FAST void s_fmnmx_imm(uint32_t d, uint32_t a, uint32_t b, bool mx)                       { alu(0x7809, mx ? 0x07800000ull : 0x03800000ull, d, a, b, 255, true); }
    HD_FAST void s_fmnmx(uint32_t d, uint32_t a, uint32_t b, bool mx)                           { alu(0x7209, mx ? 0x07800000ull : 0x03800000ull, d, a, b); }
    HD_FAST void s_fadd(uint32_t d, uint32_t a, uint32_t b, bool nb = false, bool aa = false, bool na = false, bool ab = false) { alu(0x7221ull | (nb ? (1ull << 63) : 0ull) | (ab ? (1ull << 62) : 0ull), (aa ? 0x200ull : 0ull) | (na ? 0x100ull : 0ull), d, a, b, 255, false, K_FP); }
    HD_FAST void s_fmul(uint32_t d, uint32_t a, uint32_t b, bool aa = false, bool ab = false)   { alu(0x7220ull | (ab ? (1ull << 62) : 0ull), 0x00400000ull | (aa ? 0x200ull : 0ull), d, a, b, 255, false, K_FP); }
    HD_FAST void s_fmul_imm(uint32_t d, uint32_t a, uint32_t imm, bool aa = false)              { alu(0x7820, 0x00400000ull | (aa ? 0x200ull : 0ull), d, a, imm, 255, true, K_FP); }
    HD_FAST void s_ffma(uint32_t d, uint32_t a, uint32_t b, uint32_t c, bool na = false, bool nc = false) { alu(0x7223, (na ? 0x100ull : 0ull) | (nc ? 0x800ull : 0ull) | c, d, a, b, c, false, K_FP); }
    HD_FAST void s_ffma_immb(uint32_t d, uint32_t a, uint32_t imm, uint32_t c, bool na, bool nc) { alu(0x7823, (na ? 0x100ull : 0ull) | (nc ? 0x800ull : 0ull) | c, d, a, imm, c, true, K_FP); }
    HD_FAST void s_ffma_immc(uint32_t d, uint32_t a, uint32_t b, uint32_t imm, bool na)          { alu(0x7423, (na ? 0x100ull : 0ull) | b, d, a, imm, b, true, K_FP); }
    HD_FAST void s_fadd_imm(uint32_t d, uint32_t a, uint32_t imm, bool na = false, bool aa = false) { alu(0x7421, (na ? 0x100ull : 0ull) | (aa ? 0x200ull : 0ull), d, a, imm, 255, true, K_FP); }
    HD_FAST void s_fsat(uint32_t d, uint32_t a)                                                 { alu(0x7221, 0x2000ull, d, a, 255, 255, false, K_FP); }
    HD_FAST void s_f2f_f16(uint32_t d, uint32_t s)                                              { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7304ull, 0x00200800ull, d, 1, s); }
    HD_FAST void s_f16_to_f32(uint32_t d, uint32_t s)                                           { alu(0xA00000FF00007230ull, 0x4800ull, d, s, 0, 255, true, K_CVT); }
    HD_FAST void s_mufu(uint32_t d, uint32_t s, uint32_t sub)                                   { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7308ull, uint64_t(sub) << 10, d, 1, s); }
    HD_FAST void s_frnd(uint32_t d, uint32_t s, uint32_t rm)                                    { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7307ull, 0x00201000ull | (uint64_t(rm) << 14), d, 1, s); }
    HD_FAST void s_f2i(uint32_t d, uint32_t s, bool sgn)                                        { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7305ull, sgn ? 0x0020F100ull : 0x0020F000ull, d, 1, s); }
    HD_FAST void s_i2f(uint32_t d, uint32_t s, bool sgn) {
        if (arch <= GPUSC_TARGET_SM80) vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7306ull, sgn ? 0x00201400ull : 0x00201000ull, d, 1, s);
        else                           alu(0x7245, sgn ? 0x00201400ull : 0x00201000ull, d, 0, s, 255, false, K_CVT);
    }
    HD_FAST void s_flo(uint32_t d, uint32_t s, bool sgn, bool sh) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7300ull, 0x000E0000ull | (sgn ? 0x200ull : 0ull) | (sh ? 0x400ull : 0ull), d, 1, s); }
    HD_FAST void s_brev(uint32_t d, uint32_t s) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7301ull, 0ull, d, 1, s); }
    HD_FAST void s_popc(uint32_t d, uint32_t s) { vop((uint64_t(s) << 32) | (uint64_t(d) << 16) | 0x7309ull, 0ull, d, 1, s); }
    // Comparisons write Pd = (a cc b) bop Pc; bop: 0 and, 1 or, 2 xor. Predicate operands: index, +8 for the complement, 7 = true
    HD_FAST void setp(uint32_t op, uint64_t hi, uint32_t cc, uint32_t a, uint32_t b, bool imm, uint32_t pd, uint32_t bop, uint32_t pc) {
        alu(op, hi | 0x00700000ull | (uint64_t(pc) << 23) | (uint64_t(pd) << 17) | (uint64_t(cc) << 12) | (uint64_t(bop) << 10), 0, a, b, 255, imm, K_INT, (pc & 7u) != 7u ? 1u << (pc & 7u) : 0u, 1u << pd, 0);
    }
    HD_FAST void s_isetp(uint32_t cc, bool sgn, uint32_t a, uint32_t b, uint32_t pd = 0, uint32_t bop = 0, uint32_t pc = 7)       { setp(0x720C, 0x70ull | (sgn ? 0x200ull : 0ull), cc, a, b, false, pd, bop, pc); }
    HD_FAST void s_isetp_imm(uint32_t cc, bool sgn, uint32_t a, uint32_t imm, uint32_t pd = 0, uint32_t bop = 0, uint32_t pc = 7) { setp(0x780C, 0x70ull | (sgn ? 0x200ull : 0ull), cc, a, imm, true, pd, bop, pc); }
    HD_FAST void s_fsetp(uint32_t cc, uint32_t a, uint32_t b, uint32_t pd = 0, uint32_t bop = 0, uint32_t pc = 7)                 { setp(0x720B, 0, cc, a, b, false, pd, bop, pc); }
    HD_FAST void s_fsetp_imm(uint32_t cc, uint32_t a, uint32_t imm, uint32_t pd = 0, uint32_t bop = 0, uint32_t pc = 7)           { setp(0x780B, 0, cc, a, imm, true, pd, bop, pc); }
    HD_FAST void s_plop3(uint32_t pd, uint32_t pa, uint32_t pb, uint32_t lut) {
        uint32_t m = ((pa & 7u) != 7u ? 1u << (pa & 7u) : 0u) | ((pb & 7u) != 7u ? 1u << (pb & 7u) : 0u);
        ins(0x781Cull, (lut & 7u) | (uint64_t(lut >> 3) << 8) | 0x70ull | (uint64_t(pb) << 13) | (uint64_t(pd) << 17) | 0x700000ull | (uint64_t(pa) << 23), nullptr, 0, m, 255, 0, 1u << pd, false, false, false, false);
        p_ready[pd] = uint16_t(cyc + 10u); p_slow[pd] = 5; // other predicate consumers see PLOP3 later than branches do
    }
    HD_FAST void s_sel(uint32_t d, uint32_t a, uint32_t b, uint32_t p = 0, bool inv = false) { alu(0x7207, (uint64_t(p & 7u) << 23) | ((inv != (p > 7u)) ? 0x04000000ull : 0ull), d, a, b, 255, false, K_INT, (p & 7u) != 7u ? 1u << (p & 7u) : 0u); }
    HD_FAST void s_sel_imm(uint32_t d, uint32_t a, uint32_t imm, uint32_t p = 0, bool inv=0) { alu(0x7807, (uint64_t(p & 7u) << 23) | ((inv != (p > 7u)) ? 0x04000000ull : 0ull), d, a, imm, 255, true, K_INT, (p & 7u) != 7u ? 1u << (p & 7u) : 0u); }

    // Predicate holding boolean value v (scratch predicate t if it has to be derived)
    HD_FAST uint32_t cond(const IrState& ir, uint32_t v, uint32_t t) {
        if (ir.is_const(v)) return (ir.cbits(v) & 1u) ? 7u : 15u;
        if (ir.val[v].sreg) return ir.val[v].sreg & 7u;
        s_isetp(5, false, ir.val[v].reg, 255, t); return t;
    }
    // Comparison `in` into predicate pd, combined with predicate pc
    HD_STAGE void emit_setp(const IrState& ir, const Inst& in, uint32_t pd, uint32_t bop, uint32_t pc) {
        uint32_t x = ir.iop(in, 0), y = ir.iop(in, 1); bool imm = ir.is_const(y) && !ir.is_const(x);
        if (in.op < 16u) {
            static constexpr uint8_t FC[16] = {0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15};
            if (imm && ir.cbits(y)) s_fsetp_imm(FC[in.op], ir.val[x].reg, ir.cbits(y), pd, bop, pc);
            else { uint32_t a = load_v(ir, x, 3), b = load_v(ir, y, 6); s_fsetp(FC[in.op], a, b, pd, bop, pc); }
        } else if (in.op >= 32u && in.op <= 41u) {
            static constexpr uint8_t IC[10] = {2,5,4,6,1,3,4,6,1,3};
            if (imm && ir.cbits(y)) s_isetp_imm(IC[in.op - 32u], in.op >= 38u, ir.val[x].reg, ir.cbits(y), pd, bop, pc);
            else { uint32_t a = load_v(ir, x, 3), b = load_v(ir, y, 6); s_isetp(IC[in.op - 32u], in.op >= 38u, a, b, pd, bop, pc); }
        } else { st = GPUSC_ERR_UNSUPPORTED_OP; }
    }

    HD_FAST void s_lds(uint32_t d, uint32_t a, uint32_t off = 0, bool b64 = false) {
        uint64_t hi = (is_sm75() ? 0x1800ull : 0x0800ull) | (b64 ? 0x200ull : 0ull);
        vop((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x7984ull, hi, d, b64 ? 2u : 1u, a);
    }
    HD_FAST void s_sts(uint32_t a, uint32_t v, uint32_t off = 0, bool b64 = false) {
        uint32_t ss[3] = {a, v, b64 ? v + 1u : 255u};
        ins((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | 0x7388ull, b64 ? 0x0A00ull : 0x0800ull, ss, 3, 0, 255, 0, 0, false, true, false, false);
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
        ins((uint64_t(cmp) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x738Dull, (b64 ? 0x400ull : 0ull) | val, ss, 5, 0, d, b64 ? 2u : 1u, 0, true, true, false, false);
    }

    HD_STAGE void s_ldg(uint32_t d, uint32_t a, uint32_t off = 0, uint32_t sz_k = 0) {
        static constexpr uint64_t H75[3] = {0x001EE900ull, 0x001EEB00ull, 0x001EED00ull};
        static constexpr uint64_t H8X[3] = {0x0C1E1900ull, 0x0C1E1B00ull, 0x0C1E1D00ull};
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | (is_sm75() ? 0x7381ull : (0x3Full << 32) | 0x7981ull);
        vop(lo, is_sm75() ? H75[sz_k] : H8X[sz_k], d, 1u << sz_k, a, a + 1u);
    }
    HD_STAGE void s_stg(uint32_t a, uint32_t v, uint32_t off = 0, uint32_t sz_k = 0) {
        uint32_t dn = 1u << sz_k;
        uint32_t ss[6] = {a, a + 1u, v, dn >= 2 ? v + 1u : 255u, dn >= 4 ? v + 2u : 255u, dn >= 4 ? v + 3u : 255u};
        static constexpr uint64_t H75[3] = {0x0010E900ull, 0x0010EB00ull, 0x0010ED00ull};
        static constexpr uint64_t H8X[3] = {0x0C10193Full, 0x0C101B3Full, 0x0C101D3Full};
        uint64_t lo = (uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | (is_sm75() ? 0x7386ull : 0x7986ull);
        ins(lo, is_sm75() ? H75[sz_k] : H8X[sz_k], ss, 2u + dn, 0, 255, 0, 0, false, true, false, false);
    }
    HD_FAST void s_atomg(uint32_t aop, uint32_t d, uint32_t a, uint32_t v, bool b64 = false, uint32_t off = 0) {
        static constexpr uint64_t HI[9] = {
            0x001F41FFull, 0x029F41FFull, 0x031F41FFull, 0x039F41FFull,
            0x009F43FFull, 0x011F43FFull, 0x009F41FFull, 0x011F41FFull, 0x041F41FFull
        };
        uint64_t hi = HI[aop] | (b64 ? 0x400ull : 0ull);
        vop((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(v) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A8ull, hi, d, b64 ? 2u : 1u, a, a + 1u, v, b64 ? v + 1u : 255u);
    }
    HD_FAST void s_atomg_cas(uint32_t d, uint32_t a, uint32_t cmp, uint32_t val, bool b64 = false, uint32_t off = 0) {
        uint32_t ss[6] = {a, a + 1u, cmp, b64 ? cmp + 1u : 255u, val, b64 ? val + 1u : 255u};
        ins((uint64_t(off & 0xFFFFFFu) << 40) | (uint64_t(cmp) << 32) | (uint64_t(a) << 24) | (uint64_t(d) << 16) | 0x73A9ull, (b64 ? 0x001F4500ull : 0x001F4100ull) | val, ss, 6, 0, d, b64 ? 2u : 1u, 0, true, true, false, false);
    }

    HD_STAGE uint32_t load_v(const IrState& ir, uint32_t vid, uint32_t tmp) {
        if (ir.is_const(vid)) {
            uint32_t b = ir.cbits(vid), k = 0; if (!b) return 255u;
            for (; k < n_lit; ++k) if (lit_v[k] == b) { quota[0]--; quota[2]--; return lit_r[k]; } // one move less than planned
            if (lit_w) { for (k = 0; k < n_want && want_v[k] != b; ++k) {} if (k < 32u) { if (k == n_want) { want_v[n_want] = b; want_w[n_want++] = 0; } want_w[k] += lit_w; } }
            s_mov_imm(tmp, b); return tmp;
        }
        return ir.val[vid].reg;
    }
    HD_STAGE uint32_t load_vh(const IrState& ir, uint32_t vid, uint32_t tmp) {
        if (ir.is_const(vid)) { uint32_t b = ir.cbits_hi(vid); if (!b) return 255u; s_mov_imm(tmp, b); return tmp; }
        return ir.val[vid].reg_hi;
    }
    // Compare-and-swap takes {compare, new} as one aligned register group (as nvcc always emits it): R8..R11 for 64 bits.
    // R8 normally holds the constant 4, so callers reload it afterwards.
    HD_STAGE void cas_args64(const IrState& ir, uint32_t cmp, uint32_t val) {
        s_mov(8, load_v(ir, cmp, 8)); s_mov(9, load_vh(ir, cmp, 9)); s_mov(10, load_v(ir, val, 10)); s_mov(11, load_vh(ir, val, 11));
    }
    HD_STAGE void emit_ftid(uint32_t d) {
        if (!is_3d) { s_mov(d, 0); return; }
        s_s2r(6, 0x23); s_mov_cb(3, 0x04); s_imad(6, 6, 3, 255);
        s_s2r(7, 0x22); s_iadd3(6, 6, 7);
        s_mov_cb(3, 0x00); s_imad(d, 6, 3, 0);
    }

    // Leave the 64-bit address of element `iv` (+ dynamic byte offset `ov_v`) of a buffer in R4:R5 and return the remaining
    // constant byte offset. ac_al: known alignment of the addressed bytes. Consecutive accesses to one element share R4:R5.
    HD_STAGE uint32_t buf_addr(const IrState& ir, uint32_t hi, uint32_t iv, uint32_t ov_v) {
        const Hdl& h = ir.hdl[hi]; bool cb = h.cls == dxil::RES_CBV, raw = !cb && h.kind == dxil::RK_RAW, str = !cb && h.kind == dxil::RK_STRUCT;
        uint32_t stride = str ? ((h.stride >> 2) ? h.stride & ~3u : 4u) : (raw ? 1u : 16u), off = 0, dyn = 0xFFFFFFFFu, al;
        if (str && ov_v < ir.nval) { if (ir.is_const(ov_v)) off = ir.cint(ov_v) & ~3u; else dyn = ov_v; }
        bool ic = ir.is_const(iv);
        if (ic) off += raw ? ir.cint(iv) & ~3u : ir.cint(iv) * stride;
        al = (raw && !ic) || dyn != 0xFFFFFFFFu ? 4u : ((off | (ic ? 16u : stride)) & (0u - (off | (ic ? 16u : stride)))); if (al > 16u) al = 16u;
        uint32_t big = off > 0x7FFF00u ? off : 0u, ret = off - big, key = ic ? 0xFFFFFFFEu : iv;
        if (ac_ok && ac_h == hi && ac_iv == key && ac_ov == dyn && ac_off == big) { ac_al = uint8_t(al); return ret; }
        // Base: kernel parameter, preloaded table entry or dynamic table lookup
        uint32_t cboff = h.pad == 1u ? (cb ? 0x160u : (h.cls == dxil::RES_UAV ? 0x170u : 0x168u)) : 0u, br = h.pad >= 2u ? tab_r[h.pad - 2u] : 4u;
        if (!h.pad) {
            uint32_t slot = h.ridx >= 0 ? ir.res[h.ridx].slot : 0u, reg = h.ridx >= 0 ? ir.res[h.ridx].reg : 0u;
            s_mov(3, load_v(ir, h.idx_vid, 3)); if (slot != reg) s_iadd3_imm(3, 3, slot - reg);
            s_mov_imm(9, 8u); s_imad_wide_cb(4, 3, 9, 0x180u); s_ldg(4, 4, 0, 1);
        }
        uint32_t ix = 255u, mul = 1u;
        if (!ic) {
            ix = load_v(ir, iv, 6); mul = stride;
            if (raw && !ir.is_mul4(iv)) { s_lop3_imm(6, ix, 0xFFFFFFFCu, 0xC0); ix = 6; }
        }
        if (dyn != 0xFFFFFFFFu) {
            uint32_t o = ir.val[dyn].reg; if (!ir.is_mul4(dyn)) { s_lop3_imm(7, o, 0xFFFFFFFCu, 0xC0); o = 7; }
            if (ic) ix = o; else { s_imad_imm(6, ix, mul, o); ix = 6; }
            mul = 1u;
        }
        if (big) { if (ix == 255u) s_mov_imm(6, big); else { s_imad_imm(6, ix, mul); s_iadd3_imm(6, 6, big); } ix = 6; mul = 1u; }
        if (ix == 255u) { if (cboff) { s_mov_cb(4, cboff); s_mov_cb(5, cboff + 4u); } else { s_mov(4, br); s_mov(5, br + 1u); } }
        else {
            uint32_t m = 8; if (mul != 4u) { m = 3; s_mov_imm(3, mul); }
            if (cboff) s_imad_wide_cb(4, ix, m, cboff); else s_imad_wide(4, ix, m, br);
        }
        ac_ok = true; ac_h = hi; ac_iv = key; ac_ov = dyn; ac_off = big; ac_al = uint8_t(al); return ret;
    }

    // Resolve every handle up front; table entries with a static index are kept in register pairs above the allocated ones
    HD_STAGE GpuscStatus bind_all(IrState& ir) {
        ir.nhdl = 0; n_tab = 0; uint32_t r = (ir.phi_top + 1u) & ~1u;
        for (uint32_t i = 0; i < ir.rpo_n; ++i) {
            const BB& b = ir.bb[ir.rpo[i]];
            for (uint32_t k = b.first; k < b.first + b.n; ++k) {
                const Inst& in = ir.inst[k]; if (in.kind != I_CALL || !in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) continue;
                uint32_t op = ir.cint(ir.iop(in, 0));
                if (op != dxil::OP_CREATE_HANDLE && op != dxil::OP_CREATE_HDL_BIND && op != dxil::OP_ANNOTATE_HDL) continue;
                GpuscStatus e = ir.bind_handle(in); if (e != GPUSC_OK) return e;
                Hdl& h = ir.hdl[ir.nhdl - 1u]; if (op == dxil::OP_ANNOTATE_HDL) continue;
                h.pad = 0; if (h.ridx < 0 || h.is_heap || !ir.is_const(h.idx_vid)) continue;
                const Res& rs = ir.res[h.ridx]; uint32_t ix = ir.cint(h.idx_vid), slot = rs.slot + ix - rs.reg, t = 0;
                if (rs.slot == 0u && ix == rs.reg) { h.pad = 1; continue; }
                while (t < n_tab && tab_slot[t] != slot) ++t;
                if (t == n_tab) { if (n_tab == 8u || slot > 0x7FFFFu || r + 2u > 252u) continue; tab_slot[t] = slot; tab_r[n_tab++] = uint8_t(r); r += 2u; }
                h.pad = uint8_t(2u + t);
            }
        }
        plan_addends(ir, r); free_r = r;
        if (n_tab && r + 2u > ir.max_reg) { ir.max_reg = (r + 2u + 7u) & ~7u; if (ir.max_reg > 255u) ir.max_reg = 255u; }
        return GPUSC_OK;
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

    // d = (na ? -a : a) * b + (nc ? -c : c) with constants folded into the instruction
    HD_STAGE void ffma3(const IrState& ir, uint32_t d, uint32_t a, uint32_t b, uint32_t c, bool na, bool nc) {
        if (ir.is_const(a)) { uint32_t t = a; a = b; b = t; }
        bool kb = ir.is_const(b) && !ir.is_const(a), kc = ir.is_const(c) && ir.cbits(c);
        if (kb) { uint32_t cr = load_v(ir, c, 7); s_ffma_immb(d, ir.val[a].reg, ir.cbits(b), cr, na, nc); return; }
        uint32_t ra = load_v(ir, a, 3), rb = load_v(ir, b, 6);
        if (kc) s_ffma_immc(d, ra, rb, ir.cbits(c) ^ (nc ? 0x80000000u : 0u), na); else s_ffma(d, ra, rb, load_v(ir, c, 7), na, nc);
    }
    HD_FAST void imad3(const IrState& ir, uint32_t d, uint32_t a, uint32_t b, uint32_t c) {
        if (ir.is_const(a)) { uint32_t t = a; a = b; b = t; }
        if (ir.is_const(b)) { uint32_t ra = load_v(ir, a, 3), rc = load_v(ir, c, 7); s_imad_imm(d, ra, ir.cbits(b), rc); return; }
        if (ir.is_const(c) && ir.cbits(c)) s_imad_immc(d, ir.val[a].reg, ir.val[b].reg, ir.cbits(c)); else s_imad(d, ir.val[a].reg, ir.val[b].reg, load_v(ir, c, 7));
    }
    // (x fm y) in z folded by the allocator into one IADD3 / LEA / IMAD / LOP3
    HD_STAGE void emit_fused(const IrState& ir, uint32_t d, const Inst& in, const Inst& fm, uint32_t z) {
        uint32_t x = ir.iop(fm, 0), y = ir.iop(fm, 1); bool nf = false, nz = false; // in a subtraction: which part is negative
        if (in.op == 1u) { nz = ir.iop(in, 1) == z; nf = !nz; }
        if (in.op == 1u && fm.op >= 2u) { // as a multiply-add
            uint32_t a = load_v(ir, x, 3), c = load_v(ir, z, 7); bool k = ir.is_const(y); uint32_t m = k ? (fm.op == 7u ? 1u << (ir.cbits(y) & 31u) : ir.cbits(y)) : 0u;
            if (k) s_imad_imm(d, a, nf ? 0u - m : m, c, nz); else s_imad(d, a, load_v(ir, y, 6), c, nz);
            return;
        }
        if (in.op == 0u && fm.op == 2u) { imad3(ir, d, x, y, z); return; }
        if (in.op == 0u && fm.op == 7u) { uint32_t a = load_v(ir, x, 3); bool k = ir.is_const(z) && ir.cbits(z); s_lea(d, a, k ? ir.cbits(z) : load_v(ir, z, 7), ir.cint(y), k); return; }
        if (in.op == 0u && fm.op == 8u) { uint32_t a = load_v(ir, x, 3); s_lea_hi(d, a, load_v(ir, z, 7), 32u - (ir.cint(y) & 31u), false); return; }
        uint32_t v[3] = {x, y, z}; bool ng[3] = {nf, in.op < 2u && (fm.op == 1u) != nf, nz}; uint32_t k = 3;
        for (uint32_t i = 0; i < 3u; ++i) if (ir.is_const(v[i]) && ir.cbits(v[i])) k = i;
        if (k < 3u && k != 1u) { uint32_t t = v[k]; v[k] = v[1]; v[1] = t; bool b = ng[k]; ng[k] = ng[1]; ng[1] = b; }
        static constexpr uint8_t T[3] = {3, 6, 7}, M[3] = {0xF0, 0xCC, 0xAA};
        uint32_t r[3]; for (uint32_t i = 0; i < 3u; ++i) r[i] = (i == 1u && k < 3u) ? ir.cbits(v[1]) : load_v(ir, v[i], T[i]);
        if (in.op < 2u) { if (k < 3u && ng[1]) { r[1] = 0u - r[1]; ng[1] = false; } s_add3(d, r[0], ng[0], r[1], ng[1], k < 3u, r[2], ng[2]); return; }
        uint32_t m[3] = {M[0], M[1], M[2]}; if (k < 3u && k != 1u) { m[k] = M[1]; m[1] = M[k]; }
        auto f = [](uint32_t o, uint32_t p, uint32_t q) -> uint32_t { return o == 10u ? p & q : (o == 11u ? p | q : p ^ q); };
        uint32_t lut = f(in.op, f(fm.op, m[0], m[1]), m[2]) & 0xFFu;
        if (k < 3u) s_lop3_imm(d, r[0], r[1], lut, r[2]); else s_lop3(d, r[0], r[1], r[2], lut);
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
        s_i2f(6, b, false); s_iadd3(9, 255, b, 255, true); s_mufu(6, 6, 4); s_fmul_imm(6, 6, 0x4F7FFFFEu); s_f2i(6, 6, false);
        s_imad(7, 9, 6); s_imad_hi(7, 6, 7, false); s_iadd3(6, 6, 7);
        s_imad_hi(6, a, 6, false); s_imad(7, 6, 9, a); // quotient estimate (up to two too small) and its remainder
        for (uint32_t c = 0; c < 2u; ++c) {
            s_isetp(6, false, 7, b, 1);
            if (!rem) { s_iadd3_imm(4, 6, 1u); s_sel(c ? d : 6u, 4, 6, 1); }
            if (rem || !c) { s_iadd3(5, 7, 9); s_sel(c ? d : 7u, 5, 7, 1); }
        }
    }

    // Reciprocal for n / d, n <= nmax, d not a power of two: n / d = (n * M + C) >> (32 + s). Returns whether C is needed.
    HD_STAGE static bool udiv_plan(uint32_t d, uint32_t nmax, uint32_t& M, uint32_t& s, uint32_t& C) {
        uint32_t l = 31; while (!(d >> l)) --l;
        // Rounded up, the excess e of the reciprocal must satisfy e * nmax < 2^(32 + s)
        for (s = 0; s <= l; ++s) { uint64_t P = 1ull << (32u + s), m = P / d + 1u; if (m <= 0xFFFFFFFFull && (m * d - P) * nmax < P) { M = uint32_t(m); C = 0; return false; } }
        // Rounded down, any addend from (nmax / d) * deficit up to M corrects it; 2^31 suits most divisors, so they can share it
        uint64_t P = 1ull << (32u + l); s = l; M = uint32_t(P / d); C = (P - uint64_t(M) * d) * (nmax / d) <= 0x80000000ull ? 0x80000000u : M;
        return true;
    }
    HD_FAST bool unsigned_div(const IrState& ir, const Inst& in, uint32_t& d, uint32_t& nmax) const { // constant division of a value known to be non-negative
        d = ir.cint(ir.iop(in, 1)); nmax = ir.umax(ir.iop(in, 0)); if (in.op == 3 || in.op == 5) return true;
        if (nmax > 0x7FFFFFFFu) return false;
        if (d >> 31) d = 0u - d;
        return true;
    }
    HD_STAGE void plan_addends(IrState& ir, uint32_t& r) {
        n_kp = 0;
        for (uint32_t i = 0; i < ir.ninst; ++i) {
            const Inst& in = ir.inst[i]; if (in.kind != I_BINOP || in.op < 3u || in.op > 6u || ir.is_f(in.ty) || ir.is_64(in.ty) || !ir.is_const(ir.iop(in, 1))) continue;
            uint32_t d, nmax, M, s, C; if (!unsigned_div(ir, in, d, nmax) || !(d & (d - 1u)) || nmax < d || !udiv_plan(d, nmax, M, s, C)) continue;
            uint32_t k = 0; while (k < n_kp && kp_val[k] != C) ++k;
            if (k == n_kp && n_kp < 8u && r + 2u <= 252u) { kp_val[k] = C; kp_r[n_kp++] = uint8_t(r); r += 2u; }
        }
        if (n_kp && r + 2u > ir.max_reg) { ir.max_reg = (r + 2u + 7u) & ~7u; // the top two registers of the allocation are reserved
            if (ir.max_reg > 255u) ir.max_reg = 255u; }
    }
    // d = a / c or a % c for a constant c != 0; clobbers R4..R7. d is not a.
    HD_STAGE void emit_div_const(const IrState& ir, const Inst& in, uint32_t d, uint32_t a) {
        uint32_t c = ir.cint(ir.iop(in, 1)), u, nmax; bool rem = in.op >= 5u;
        if (unsigned_div(ir, in, u, nmax)) {
            bool neg = in.op == 4u && (c >> 31);
            if (rem && nmax < u) { s_mov(d, a); return; }
            if (rem && !(u & (u - 1u))) { s_lop3_imm(d, a, u - 1u, 0xC0); return; }
            if (nmax < u) { s_mov_imm(d, 0); return; }
            if (!(u & (u - 1u))) { uint32_t k = 0; while ((1u << k) < u) ++k; if (k) s_shr_imm(d, a, k, false); else s_mov(d, a); }
            else {
                uint32_t M, s, C, k = 0, pr = 255;
                if (udiv_plan(u, nmax, M, s, C)) { while (k < n_kp && kp_val[k] != C) ++k; if (k < n_kp) pr = kp_r[k]; else { s_mov_imm(4, C); s_mov_imm(5, 0); ac_ok = false; pr = 4; } }
                s_imad_hi_imm(d, a, M, false, pr); if (s) s_shr_imm(d, d, s, false);
            }
            if (rem) s_imad_imm(d, d, 0u - u, a); else if (neg) s_iadd3(d, 255, d, 255, true);
            return;
        }
        // Signed: work with the remainder's divisor |c|, and with the sign folded into the reciprocal for a quotient
        u = (c >> 31) ? 0u - c : c; bool neg = !rem && (c >> 31);
        if (!(u & (u - 1u))) {
            uint32_t k = 0; while ((1u << k) < u) ++k;
            if (!k) { if (rem) s_mov_imm(d, 0); else if (neg) s_iadd3(d, 255, a, 255, true); else s_mov(d, a); return; }
            if (k > 1u) { s_shr_imm(6, a, 31, true); s_lea_hi(6, 6, a, k, false); } else s_lea_hi(6, a, a, 1, false);
            s_shr_imm(d, 6, k, true); if (rem) s_imad_imm(d, d, 0u - u, a); else if (neg) s_iadd3(d, 255, d, 255, true);
            return;
        }
        uint32_t s = 0; uint64_t M = 0;
        for (;; ++s) { uint64_t P = 1ull << (32u + s); M = P / u + 1u; if (M * u - P < (2ull << s) + (neg ? 0u : 1u)) break; } // negated, INT_MIN gives the largest positive quotient: no slack
        s_imad_hi_imm(6, a, neg ? 0u - uint32_t(M) : uint32_t(M), true);
        if (M >> 31) s_add3(6, 6, false, a, neg, false, 255, false); // the reciprocal wrapped to M - 2^32
        s_shr_imm(7, 6, 31, false); if (s) s_lea_hi(d, 6, 7, 32u - s, true); else s_iadd3(d, 6, 7);
        if (rem) s_imad_imm(d, d, 0u - u, a);
    }

    HD_STAGE void emit_sdiv_rem(uint32_t d, uint32_t a, uint32_t b, bool rem) {
        if (!rem) { s_lop3(10, a, b, 255, 0x3C); s_isetp(1, true, 10, 255, 2); } else s_isetp(1, true, a, 255, 2);
        s_isetp(1, true, a, 255, 1); s_iadd3(10, 255, a, 255, true); s_sel(10, 10, a, 1);
        s_isetp(1, true, b, 255, 1); s_iadd3(11, 255, b, 255, true); s_sel(11, 11, b, 1);
        emit_udiv_rem(d, 10, 11, rem);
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
            case dxil::OP_CREATE_HANDLE: case dxil::OP_CREATE_HDL_BIND: case dxil::OP_ANNOTATE_HDL: break; // resolved in bind_all()
            case dxil::OP_CREATE_HDL_HEAP: st = ir.bind_handle(in); break;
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
                uint32_t off = buf_addr(ir, uint32_t(hi), ir.iop(in, 2), is_cb ? 0xFFFFFFFFu : ir.iop(in, 3)), al = ac_al;
                for (uint32_t k = 0; k < 4u;) {
                    uint32_t r = ag.c[k]; if (!r) { ++k; continue; }
                    if (ag.ch[k]) { s_ldg(r, 4, off + k * 8u, 1); ++k; continue; }
                    uint32_t n = 1; while (k + n < 4u && ag.c[k + n] == r + n && !ag.ch[k + n]) ++n;
                    if (n == 4u && al >= 16u && !(r & 3u)) { s_ldg(r, 4, off, 2); break; }
                    if (n >= 2u && al >= 8u && !(k & 1u) && !(r & 1u)) { s_ldg(r, 4, off + k * 4u, 1); k += 2u; }
                    else { s_ldg(r, 4, off + k * 4u, 0); ++k; }
                }
                break;
            }
            case dxil::OP_BUF_STORE: case dxil::OP_RAW_STORE: {
                int32_t hi = (in.n >= 9) ? ir.find_hdl(ir.iop(in, 1)) : -1;
                if (hi < 0) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                const Hdl& h = ir.hdl[hi];
                if (h.kind != dxil::RK_RAW && h.kind != dxil::RK_STRUCT && h.kind != dxil::RK_TYPED) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t m = ir.cint(ir.iop(in, 8)), off = buf_addr(ir, uint32_t(hi), ir.iop(in, 2), ir.iop(in, 3)), al = ac_al;
                bool b64 = ir.is_64(ir.val[ir.iop(in, 4)].ty);
                if (b64) {
                    for (uint32_t k = 0; k < 4u; ++k) if (m & (1u << k)) { s_mov(6, load_v(ir, ir.iop(in, 4 + k), 6)); s_mov(7, load_vh(ir, ir.iop(in, 4 + k), 7)); s_stg(4, 6, off + k * 8u, 1); }
                    break;
                }
                if (in.fmf) for (uint32_t k = 0; k < 4u; ++k) if (m & (1u << k)) { // operands not computed in place
                    uint32_t v = ir.iop(in, 4 + k), t = in.fmf + k; if (ir.is_const(v)) s_mov_imm(t, ir.cbits(v)); else s_mov(t, ir.val[v].reg);
                }
                auto reg = [&](uint32_t k) -> uint32_t { uint32_t v = ir.iop(in, 4 + k); return !(m & (1u << k)) ? 0xFFFFu : (in.fmf ? in.fmf + k : (ir.is_const(v) ? 0xFFFFu : uint32_t(ir.val[v].reg))); };
                for (uint32_t k = 0; k < 4u;) {
                    if (!(m & (1u << k))) { ++k; continue; }
                    uint32_t r = reg(k), n = 1; while (r != 0xFFFFu && k + n < 4u && reg(k + n) == r + n) ++n;
                    if (n == 4u && al >= 16u && !(r & 3u)) { s_stg(4, r, off, 2); break; }
                    if (n >= 2u && al >= 8u && !(k & 1u) && !(r & 1u)) { s_stg(4, r, off + k * 4u, 1); k += 2u; }
                    else { s_stg(4, r == 0xFFFFu ? load_v(ir, ir.iop(in, 4 + k), 7) : r, off + k * 4u, 0); ++k; }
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
                    uint32_t off = buf_addr(ir, uint32_t(hi), ir.iop(in, 2), ir.iop(in, 3));
                    if (b64) {
                        cas_args64(ir, ir.iop(in, 5), ir.iop(in, 6));
                        s_atomg_cas(d, 4, 8, 10, true, off); s_mov_imm(8, 4u);
                    } else {
                        s_mov(6, load_v(ir, ir.iop(in, 5), 6)); s_mov(7, load_v(ir, ir.iop(in, 6), 7));
                        s_atomg_cas(d, 4, 6, 7, false, off);
                    }
                } else {
                    uint32_t aop = ir.cint(ir.iop(in, 2)); if (aop >= 9u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                    uint32_t off = buf_addr(ir, uint32_t(hi), ir.iop(in, 3), ir.iop(in, 4));
                    if (b64) { s_mov(6, load_v(ir, ir.iop(in, 6), 6)); s_mov(7, load_vh(ir, ir.iop(in, 6), 7)); s_atomg(aop, d, 4, 6, true, off); }
                    else s_atomg(aop, d, 4, load_v(ir, ir.iop(in, 6), 7), false, off);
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
            case dxil::OP_SAT:   s_fsat(d, load_v(ir, ir.iop(in, 1), 3)); break;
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
            case dxil::OP_FMAX: case dxil::OP_FMIN: {
                for (uint32_t k = 1; k <= 2u; ++k) if (ir.is_const(ir.iop(in, k)) && !ir.is_const(ir.iop(in, 3 - k)) && ir.cbits(ir.iop(in, k))) { s_fmnmx_imm(d, ir.val[ir.iop(in, 3 - k)].reg, ir.cbits(ir.iop(in, k)), op == dxil::OP_FMAX); return; }
                uint32_t a = load_v(ir, ir.iop(in, 1), 3), b = load_v(ir, ir.iop(in, 2), 6); s_fmnmx(d, a, b, op == dxil::OP_FMAX); break; }
            case dxil::OP_IMAX: case dxil::OP_IMIN: case dxil::OP_UMAX: case dxil::OP_UMIN: {
                for (uint32_t k = 1; k <= 2u; ++k) if (ir.is_const(ir.iop(in, k)) && !ir.is_const(ir.iop(in, 3 - k)) && ir.cbits(ir.iop(in, k))) { s_imnmx_imm(d, ir.val[ir.iop(in, 3 - k)].reg, ir.cbits(ir.iop(in, k)), op == dxil::OP_IMAX || op == dxil::OP_UMAX, op == dxil::OP_IMAX || op == dxil::OP_IMIN); return; }
                uint32_t a = load_v(ir, ir.iop(in, 1), 3), b = load_v(ir, ir.iop(in, 2), 6);
                s_imnmx(d, a, b, op == dxil::OP_IMAX || op == dxil::OP_UMAX, op == dxil::OP_IMAX || op == dxil::OP_IMIN); break;
            }
            case dxil::OP_FMAD: case dxil::OP_FMA: ffma3(ir, d, ir.iop(in, 1), ir.iop(in, 2), ir.iop(in, 3), false, false); break;
            case dxil::OP_IMAD: case dxil::OP_UMAD: imad3(ir, d, ir.iop(in, 1), ir.iop(in, 2), ir.iop(in, 3)); break;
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

    HD_STAGE void emit_inst(IrState& ir, uint32_t ii, uint32_t next_bb) {
        if (ir.is_skipped(ii)) return;
        const Inst& in = ir.inst[ii];
        uint32_t d = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 255u;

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
                            const Inst& fm = ir.inst[ir.val[mv].lo]; if (fm.kind != I_BINOP) continue; // |x|
                            ffma3(ir, d, ir.iop(fm, 0), ir.iop(fm, 1), ir.iop(in, 1 - side), in.op == 1 && side == 1, in.op == 1 && side == 0); return;
                        }
                    }
                }
                if (ir.is_f(in.ty)) {
                    uint32_t o[2] = {ir.iop(in, 0), ir.iop(in, 1)}; bool ab[2] = {};
                    for (uint32_t k = 0; k < 2u; ++k) if (o[k] < ir.nval && ir.val[o[k]].kind == V_INST && ir.is_skipped(ir.val[o[k]].lo) && ir.is_dxop(ir.inst[ir.val[o[k]].lo], dxil::OP_FABS)) { ab[k] = true; o[k] = ir.iop(ir.inst[ir.val[o[k]].lo], 1); }
                    if (in.op <= 2u) for (uint32_t k = 0; k < 2u; ++k) {
                        uint32_t c = o[k], v = o[1 - k]; if (!ir.is_const(c) || ir.is_const(v) || (in.op != 2u && !ir.cbits(c))) continue;
                        if (in.op == 2u) s_fmul_imm(d, ir.val[v].reg, ir.cbits(c), ab[1 - k]); else s_fadd_imm(d, ir.val[v].reg, ir.cbits(c) ^ (in.op == 1 && k == 1u ? 0x80000000u : 0u), in.op == 1 && k == 0u, ab[1 - k]);
                        return;
                    }
                    if (in.op == 3 && (in.fmf & 1u)) { // D3D permits a / b = a * (1 / b)
                        uint32_t n = ir.iop(in, 0); bool one = ir.is_const(n) && ir.cbits(n) == 0x3F800000u; s_mufu(one ? d : 6u, load_v(ir, ir.iop(in, 1), 3), 4);
                        if (!one) { if (ir.is_const(n)) s_fmul_imm(d, 6, ir.cbits(n)); else s_fmul(d, ir.val[n].reg, 6); }
                        return;
                    }
                    uint32_t a = load_v(ir, o[0], 3), b = load_v(ir, o[1], 6);
                    if (in.op == 0 || in.op == 1) s_fadd(d, a, b, in.op == 1, ab[0], false, ab[1]);
                    else if (in.op == 2) s_fmul(d, a, b, ab[0], ab[1]);
                    else if (in.op == 3 || in.op == 4) {
                        s_mov(4, a); s_mov(5, b); s_mufu(6, 5, 4);
                        s_mov_imm(9, 0x40000000u); s_ffma(7, 5, 6, 9, true, false); s_fmul(7, 6, 7);
                        s_fsetp(7, 7, 7, 1); s_sel(6, 7, 6, 1); s_fmul(d, 4, 6);
                    } else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                } else {
                    static constexpr uint8_t L[3] = {0xC0, 0xFC, 0x3C};
                    for (uint32_t side = 0; side < 2u; ++side) { uint32_t mv = ir.iop(in, side); if (mv < ir.nval && ir.val[mv].kind == V_INST && ir.is_skipped(ir.val[mv].lo) && ir.inst[ir.val[mv].lo].kind == I_BINOP) { emit_fused(ir, d, in, ir.inst[ir.val[mv].lo], ir.iop(in, 1 - side)); return; } }
                    if (ir.is_b(in.ty) && in.op >= 10 && in.op <= 12) { // booleans live in predicates
                        uint32_t sr = ir.val[in.vid].sreg, pd = sr ? sr & 7u : 0u, bop = in.op - 10u; bool done = false;
                        for (uint32_t side = 0; side < 2u && !done; ++side) {
                            uint32_t mv = ir.iop(in, side); if (mv >= ir.nval || ir.val[mv].kind != V_INST || !ir.is_skipped(ir.val[mv].lo)) continue;
                            uint32_t pc = cond(ir, ir.iop(in, 1 - side), 0); emit_setp(ir, ir.inst[ir.val[mv].lo], pd, bop, pc); done = true;
                        }
                        if (!done) { uint32_t pa = cond(ir, ir.iop(in, 0), 0), pb = cond(ir, ir.iop(in, 1), 1); s_plop3(pd, pa, pb, L[bop]); }
                        if (!sr) s_sel_imm(d, 255, 1u, 0, true);
                        break;
                    }
                    if (in.op == 2 && (ir.is_const(ir.iop(in, 0)) != ir.is_const(ir.iop(in, 1)))) { uint32_t k = ir.is_const(ir.iop(in, 0)) ? 0u : 1u; s_imad_imm(d, ir.val[ir.iop(in, 1 - k)].reg, ir.cbits(ir.iop(in, k))); break; }
                    if (in.op == 0 && ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) { s_iadd3_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1))); break; }
                    if (in.op >= 7 && in.op <= 9 && ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) {
                        if (in.op == 7) s_shl_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)));
                        else s_shr_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)), in.op == 9);
                        break;
                    }
                    if (in.op >= 10 && in.op <= 12 && ir.is_const(ir.iop(in, 1)) && !ir.is_const(ir.iop(in, 0))) { s_lop3_imm(d, ir.val[ir.iop(in, 0)].reg, ir.cbits(ir.iop(in, 1)), L[in.op - 10]); break; }
                    if (in.op == 14) { s_rotl_imm(d, load_v(ir, ir.iop(in, 0), 3), ir.cint(ir.iop(in, 1))); break; }
                    if (in.op == 13) { const Inst& qi = ir.inst[ir.val[ir.iop(in, 1)].lo]; s_imad_imm(d, ir.val[ir.iop(in, 1)].reg, 0u - ir.cint(ir.iop(qi, 1)), load_v(ir, ir.iop(in, 0), 3)); break; }
                    if (in.op >= 3 && in.op <= 6 && ir.is_const(ir.iop(in, 1)) && ir.cint(ir.iop(in, 1))) { emit_div_const(ir, in, d, load_v(ir, ir.iop(in, 0), 10)); break; }
                    if (in.op == 3 || in.op == 5) { uint32_t n = load_v(ir, ir.iop(in, 0), 10), q = load_v(ir, ir.iop(in, 1), 11); emit_udiv_rem(d, n, q, in.op == 5); break; }
                    uint32_t a = load_v(ir, ir.iop(in, 0), 3), b = load_v(ir, ir.iop(in, 1), 6);
                    if (in.op == 0 || in.op == 1) s_iadd3(d, a, b, 255, in.op == 1);
                    else if (in.op == 2) s_imad(d, a, b);
                    else if (in.op == 4 || in.op == 6) emit_sdiv_rem(d, a, b, in.op == 6);
                    else if (in.op == 7) s_shl(d, a, b);
                    else if (in.op == 8 || in.op == 9) s_shr(d, a, b, in.op == 9);
                    else if (in.op >= 10 && in.op <= 12) s_lop3(d, a, b, 255, L[in.op - 10]);
                    else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                }
                break;
            }
            case I_CAST: {
                uint32_t sv = ir.iop(in, 0);
                if (!ir.is_const(sv) && ir.val[sv].sreg) { // predicate to integer / float
                    s_sel_imm(d, 255, in.op == 1 ? 1u : (in.op == 2 ? 0xFFFFFFFFu : 0x3F800000u), ir.val[sv].sreg & 7u, true); break;
                }
                uint32_t s = load_v(ir, sv, 3);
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
                    if (ir.val[in.vid].sreg) { s_sel(3, 3, 9, 1); s_isetp(5, false, 3, 255, ir.val[in.vid].sreg & 7u); } else s_sel(d, 3, 9, 1);
                    break;
                }
                uint32_t sr = ir.val[in.vid].sreg; emit_setp(ir, in, sr ? sr & 7u : 0u, 0, 7);
                if (!sr) s_sel_imm(d, 255, 1u, 0, true);
                break;
            }
            case I_SEL: {
                uint32_t pc = cond(ir, ir.iop(in, 0), 0), tk = ir.iop(in, 1), fk = ir.iop(in, 2);
                if (!ir.is_64(in.ty)) { // SEL takes one immediate: put it second
                    if (ir.is_const(fk) && ir.cbits(fk)) { uint32_t tv = load_v(ir, tk, 3); s_sel_imm(d, tv, ir.cbits(fk), pc); break; }
                    if (ir.is_const(tk) && ir.cbits(tk)) { uint32_t fv = load_v(ir, fk, 6); s_sel_imm(d, fv, ir.cbits(tk), pc, true); break; }
                }
                uint32_t tv = load_v(ir, tk, 3), fv = load_v(ir, fk, 6);
                s_sel(d, tv, fv, pc);
                if (ir.is_64(in.ty)) {
                    uint32_t tvh = load_vh(ir, ir.iop(in, 1), 3), fvh = load_vh(ir, ir.iop(in, 2), 6);
                    s_sel(ir.val[in.vid].reg_hi, tvh, fvh, pc);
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
                    cas_args64(ir, ir.iop(in, 1), ir.iop(in, 2));
                    s_atoms_cas(old_r, 6, 8, 10, true);
                    if (ai >= 0 && ir.agg[ai].c[1]) {
                        s_isetp(2, false, old_r, 8, 1); s_sel_imm(3, 255, 1u, 1, true);
                        s_isetp(2, false, old_r + 1u, 9, 1); s_sel_imm(9, 255, 1u, 1, true);
                        s_lop3(ir.agg[ai].c[1], 3, 9, 255, 0xC0);
                    }
                    s_mov_imm(8, 4u);
                } else {
                    s_mov(4, load_v(ir, ir.iop(in, 1), 4)); s_mov(5, load_v(ir, ir.iop(in, 2), 5));
                    s_atoms_cas(old_r, 6, 4, 5, false);
                    if (ai >= 0 && ir.agg[ai].c[1]) { s_isetp(2, false, old_r, 4, 1); s_sel_imm(ir.agg[ai].c[1], 255, 1u, 1, true); }
                }
                break;
            }
            case I_CALL: emit_call(ir, in); break;
            case I_EXTVAL: case I_PHI: break;
            case I_BR: emit_phi_copies(ir, in.bb, ir.iop(in, 0)); if (ir.iop(in, 0) != next_bb) add_patch(s_bra(7u), ir.iop(in, 0)); break;
            case I_BRC: {
                uint32_t pc = cond(ir, ir.iop(in, 2), 0), np = pc ^ 8u;
                uint32_t tb = ir.iop(in, 0), fb = ir.iop(in, 1);
                bool tp = has_phis(ir, in.bb, tb), fp = has_phis(ir, in.bb, fb);
                if (!tp && !fp) {
                    if (fb == next_bb) add_patch(s_bra(pc), tb);
                    else if (tb == next_bb) add_patch(s_bra(np), fb);
                    else { add_patch(s_bra(pc), tb); add_patch(s_bra(7u), fb); }
                } else if (!fp) {
                    if (fb == next_bb && n_tramp < 64u) {
                        tramp_pos[n_tramp] = s_bra(pc); tramp_src[n_tramp] = in.bb; tramp_dst[n_tramp++] = tb;
                    } else { add_patch(s_bra(np), fb); emit_phi_copies(ir, in.bb, tb); if (tb != next_bb) add_patch(s_bra(7u), tb); }
                } else if (!tp) {
                    if (tb == next_bb && n_tramp < 64u) {
                        tramp_pos[n_tramp] = s_bra(np); tramp_src[n_tramp] = in.bb; tramp_dst[n_tramp++] = fb;
                    } else { add_patch(s_bra(pc), tb); emit_phi_copies(ir, in.bb, fb); if (fb != next_bb) add_patch(s_bra(7u), fb); }
                } else {
                    uint32_t j_el = s_bra(np); emit_phi_copies(ir, in.bb, tb); add_patch(s_bra(7u), tb);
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

    // Plan warp reconvergence (BSSY/BSYNC). Threads that take different branches stay split until they synchronise explicitly, and a
    // barrier or the code after the merge then runs once per split. Every divergent branch gets a region (d, m): m is its immediate
    // post-dominator; d is the branch itself or, when the branch repeats in a loop that m ends, the closest dominator outside that loop.
    // d dominates m and m post-dominates d, so exactly the threads registered at d arrive at m. Nested regions use B0, B1, ...
    HD_STAGE void plan_conv(const IrState& ir) {
        const uint32_t n = ir.rpo_n, W = (n + 63u) >> 6;
        uint64_t triv[4] = {};
        for (uint32_t i = 0; i < n; ++i) {
            cv_d[i] = cv_m[i] = 0xFFFFu; cv_k[i] = 0;
            for (uint32_t w = 0; w < 4u; ++w) cv_pred[i][w] = cv_succ[i][w] = 0;
        }
        if (n < 3u) return;
        uint16_t pos[MAX_BBS]; for (uint32_t i = 0; i < n; ++i) pos[ir.rpo[i]] = uint16_t(i);
        for (uint32_t i = 0; i < n; ++i) { // blocks that only return: threads going there leave every region, so they need no merge
            const BB& b = ir.bb[ir.rpo[i]]; uint32_t k = ir.inst[b.first + b.n - 1u].kind;
            if (b.n == 1u && (k == I_RET || k == I_UNREACH)) IrState::bs_set(triv, i);
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint64_t sm[4] = {ir.succ[ir.rpo[i]][0], ir.succ[ir.rpo[i]][1], ir.succ[ir.rpo[i]][2], ir.succ[ir.rpo[i]][3]};
            for (uint32_t x = IrState::bs_pop_first(sm); x != 0xFFFFFFFFu; x = IrState::bs_pop_first(sm)) { uint32_t j = pos[x]; IrState::bs_set(cv_pred[j], i); if (!IrState::bs_get(triv, j)) IrState::bs_set(cv_succ[i], j); }
        }
        // Dominator / post-dominator sets over RPO positions
        for (uint32_t i = 0; i < n; ++i) for (uint32_t w = 0; w < W; ++w) cv_dom[i][w] = cv_pdom[i][w] = ~0ull;
        for (uint32_t dir = 0; dir < 2u; ++dir) for (bool ch = true, fwd = dir == 0u; ch;) {
            ch = false;
            for (uint32_t q = 0; q < n; ++q) {
                uint32_t i = fwd ? q : n - 1u - q; uint64_t (*set)[4] = fwd ? cv_dom : cv_pdom;
                const uint64_t* e = fwd ? cv_pred[i] : cv_succ[i];
                uint64_t acc[4] = {~0ull, ~0ull, ~0ull, ~0ull}, em[4] = {e[0], e[1], e[2], e[3]}; bool any = false;
                if (i || !fwd) for (uint32_t x = IrState::bs_pop_first(em); x != 0xFFFFFFFFu; x = IrState::bs_pop_first(em)) { any = true; for (uint32_t w = 0; w < W; ++w) acc[w] &= set[x][w]; }
                if (!any) for (uint32_t w = 0; w < W; ++w) acc[w] = 0;
                IrState::bs_set(acc, i);
                for (uint32_t w = 0; w < W; ++w) if (set[i][w] != acc[w]) { set[i][w] = acc[w]; ch = true; }
            }
            if (!ir.has_backedge) break;
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t ns = 0; for (uint32_t w = 0; w < W; ++w) ns += popc64(cv_succ[i][w]);
            if (ns < 2u) continue;
            uint32_t m = nearest(cv_pdom, i, n, W), d = i;
            if (m == 0xFFFFFFFFu) continue;
            while (d != 0xFFFFFFFFu && repeats(d, m, W)) d = nearest(cv_dom, d, n, W);
            if (d == 0xFFFFFFFFu || d == m || cv_m[d] != 0xFFFFu || cv_d[m] != 0xFFFFu || !IrState::bs_get(cv_pdom[d], m) || !IrState::bs_get(cv_dom[m], d)) continue;
            cv_m[d] = uint16_t(m); cv_d[m] = uint16_t(d);
        }
        for (uint32_t d = 0; d < n; ++d) {
            if (cv_m[d] == 0xFFFFu) continue;
            uint32_t k = 0;
            for (uint32_t o = 0; o < d; ++o) if (cv_m[o] != 0xFFFFu && IrState::bs_get(cv_dom[d], o) && !IrState::bs_get(cv_dom[d], cv_m[o])) ++k;
            if (k > 15u) { cv_d[cv_m[d]] = 0xFFFFu; cv_m[d] = 0xFFFFu; } else cv_k[d] = uint8_t(k);
        }
    }
    HD_FAST static uint32_t popc64(uint64_t x) { uint32_t c = 0; for (; x; x &= x - 1u) ++c; return c; }
    // Closest strict (post-)dominator of i: the member of its set with the largest set of its own
    HD_STAGE static uint32_t nearest(const uint64_t (*set)[4], uint32_t i, uint32_t n, uint32_t W) {
        uint32_t c = 0; for (uint32_t w = 0; w < W; ++w) c += popc64(set[i][w]);
        for (uint32_t x = 0; x < n; ++x) {
            if (x == i || !IrState::bs_get(set[i], x)) continue;
            uint32_t k = 0; for (uint32_t w = 0; w < W; ++w) k += popc64(set[x][w]);
            if (k + 1u == c) return x;
        }
        return 0xFFFFFFFFu;
    }
    // Can d run again before m is reached?
    HD_STAGE bool repeats(uint32_t d, uint32_t m, uint32_t W) const {
        uint64_t seen[4] = {}, todo[4] = {};
        for (uint32_t w = 0; w < W; ++w) todo[w] = cv_succ[d][w];
        for (uint32_t x = IrState::bs_pop_first(todo); x != 0xFFFFFFFFu; x = IrState::bs_pop_first(todo)) {
            if (x == d) return true;
            if (x == m || IrState::bs_get(seen, x)) continue;
            IrState::bs_set(seen, x); for (uint32_t w = 0; w < W; ++w) todo[w] |= cv_succ[x][w] & ~seen[w];
        }
        return false;
    }

    // Estimated run time: walk the code once, each block weighted by 8^loop depth
    HD_STAGE uint64_t estimate(const IrState& ir, const uint32_t* bb_pos) const {
        uint64_t tot = 0; uint32_t i = 0;
        for (uint32_t ri = 0; ri <= ir.rpo_n; ++ri) { // part 0 is the code before the first block
            uint32_t end = ri < ir.rpo_n ? bb_pos[ir.rpo[ri]] : len, sh = ri ? ir.cost_weight(ri - 1u) : 0u, n = end - i, t = 0, bk = 0, pu[3] = {0, 0, 0}, latched = 0, bd[6] = {};
            for (; i < end; ++i) {
                uint64_t h = buf[i * 2u + 1u]; uint32_t op = uint32_t(buf[i * 2u]) & 0x1FFu, wb = uint32_t(h >> 46) & 7u, wm = uint32_t(h >> 52) & 0x3Fu;
                for (uint32_t b = 0; b < 6u; ++b) if ((wm >> b & 1u) && bd[b] > t) t = bd[b];
                if (wb < 6u) bd[wb] = t + ((op & 0x1F0u) == 0x180u ? 100u : 20u); // memory : everything else of variable latency
                t += uint32_t(h >> 41) & 15u; pu[pipe_of(buf[i * 2u])] += (op == 0x25u || op == 0x27u) ? 2u : 1u;
                if (op <= 0x27u && ((SLOT_OPS | 0xA000000000ull) >> op & 1ull)) { // registers of bank 0 and 1 (odd, even) that are not still latched
                    uint64_t lo = buf[i * 2u]; uint32_t r[3] = {uint32_t(lo >> 24) & 255u, ((lo >> 9) & 7u) == 1u ? uint32_t(lo >> 32) & 255u : 255u, uint32_t(h) & 255u}, c[2] = {0, 0};
                    for (uint32_t k = 0; k < 3u; ++k) if (r[k] < 255u && !(latched >> ((op == 0x21u && k == 1u) ? 2u : k) & 1u) && !(k && r[k] == r[0]) && !(k == 2u && r[2] == r[1])) c[r[k] & 1u]++;
                    uint32_t m = c[0] > c[1] ? c[0] : c[1]; bk += m == 3u ? COST_BANK3 : (m == 2u ? COST_BANK2 : 0u);
                }
                latched = uint32_t(h >> 58) & 7u;
            }
            uint32_t pm = 2u * (pu[0] > pu[1] ? pu[0] : pu[1]); if (pm > n) n = pm;
            if (sh != 63u) tot += uint64_t(n * COST_ISSUE + bk + (t > n ? t - n : 0u) * COST_STALL) << sh;
        }
        return tot;
    }

    HD_STAGE GpuscStatus emit(IrState& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint64_t*>(out_bytes);
        cap = out_cap_bytes >> 3; len = 0; ov = false; st = GPUSC_OK; arch = target_arch;
        reuse = (ir.tn.nv & 2u) != 0u; ru_idx = 0;
        ir.nhdl = 0; n_lit = n_want = 0;
        is_3d = (ir.nt[1] > 1u || ir.nt[2] > 1u);
        if (!ir.alloc_regs(RaCfg{12, 240, 252, 0x10000u, 2, 8, false, 2, 0, 0, 8, 3, 4, false})) return GPUSC_ERR_OUT_OF_SCRATCH;
        GpuscStatus be = bind_all(ir); if (be != GPUSC_OK) return be;
        balance = false; be = emit_code(ir, out_len_bytes); if (be != GPUSC_OK) return be;
        if (ir.tn.nv & 4u) for (uint32_t ri = 0; ri < ir.rpo_n; ++ri) if (bal[ri][0] > bal[ri][1] + 1u && bal[ri][2]) balance = true;
        if (!balance && (!n_want || !ir.tn.lits)) return be;
        // Emit again with the literals used most inside loops in registers
        for (; n_want && n_lit < ir.tn.lits && free_r + 3u <= 252u; ++n_lit, ++free_r) {
            uint32_t b = 0; for (uint32_t k = 1; k < n_want; ++k) if (want_w[k] > want_w[b]) b = k;
            if (!want_w[b]) break;
            lit_v[n_lit] = want_v[b]; lit_r[n_lit] = uint8_t(free_r); want_w[b] = 0;
        }
        if (free_r + 2u > ir.max_reg) { ir.max_reg = (free_r + 2u + 7u) & ~7u; if (ir.max_reg > 255u) ir.max_reg = 255u; }
        return emit_code(ir, out_len_bytes);
    }

    HD_STAGE GpuscStatus emit_code(IrState& ir, uint32_t& out_len_bytes) {
        len = 0; n_patch = n_tramp = ncglob = ru_idx = lit_w = 0; last_pipe = 2; moved = 0; for (uint32_t k = 0; k < 3u; ++k) pn[k] = quota[k] = 0;
        cyc = hz_end = 0; ac_ok = false; for (uint32_t i = 0; i < 8u; ++i) p_ready[i] = p_slow[i] = 0;
        next_bar = 0; wbar_live = rbar_live = 0;
        for (uint32_t i = 0; i < 256u; ++i) { r_ready[i] = 0; wbar[i] = rbar[i] = 0; r_cls[i] = K_NONE; }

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
                uint32_t j_sync = s_bssy(), j_skip = s_bra(0u);
                for (uint32_t g = 0; g < ncglob; ++g) {
                    uint32_t iv = ir.val[cglob_vid[g]].lo, cnt = ir.val[iv].hi, base = cglob_lds_off[g];
                    for (uint32_t k = 0; k < cnt; ++k) {
                        uint32_t w32 = (ir.val[iv].kind == V_CDATA) ? ir.cpool[ir.val[iv].lo + k] : ir.cbits(ir.cpool[ir.val[iv].lo + k]);
                        s_mov_imm(3, w32); s_sts(255, 3, base + k * 4u, false);
                    }
                }
                patch_bra(j_skip, len); patch_bra(j_sync, len); s_bsync(); s_bar();
            }
        }

        if (ir.ncb) {
            s_mov_cb(10, 0x160); s_mov_cb(11, 0x164);
            for (uint32_t i = 0; i < ir.ncb;) { // sorted by offset, neighbours placed side by side by the allocator
                uint32_t o = ir.cb_off[i], r = ir.cb_reg[i], n = 1; while (i + n < ir.ncb && ir.cb_off[i + n] == o + n && ir.cb_reg[i + n] == r + n) ++n;
                if (n >= 4u && !(o & 3u) && !(r & 3u)) { s_ldg(r, 10, o * 4u, 2); i += 4u; }
                else if (n >= 2u && !(o & 1u) && !(r & 1u)) { s_ldg(r, 10, o * 4u, 1); i += 2u; }
                else { s_ldg(r, 10, o * 4u, 0); ++i; }
            }
        }
        if (n_tab) { s_mov_cb(10, 0x180); s_mov_cb(11, 0x184); for (uint32_t t = 0; t < n_tab; ++t) s_ldg(tab_r[t], 10, tab_slot[t] * 8u, 1); }

        for (uint32_t k = 0; k < n_kp; ++k) { s_mov_imm(kp_r[k], kp_val[k]); s_mov_imm(kp_r[k] + 1u, 0); }
        for (uint32_t k = 0; k < n_lit; ++k) s_mov_imm(lit_r[k], lit_v[k]);

        plan_conv(ir);
        uint32_t bb_pos[MAX_BBS];
        for (uint32_t i = 0; i < ir.nbb; ++i) bb_pos[i] = 0;
        for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUSC_OK; ++ri) {
            uint32_t b = ir.rpo[ri], nb = (ri + 1u < ir.rpo_n) ? ir.rpo[ri + 1u] : 0xFFFFFFFFu;
            reset_sched();
            for (uint32_t k = 0; k < 3u; ++k) { if (ri && !balance) bal[ri - 1u][k] = uint16_t(pn[k]); pn[k] = 0; quota[k] = balance ? bal[ri][k] : 0; }
            moved = 0; bb_pos[b] = len; lit_w = ir.ldep[ri] ? 1u << ir.weight(ri) : 0u;
            if (cv_d[ri] != 0xFFFFu) { patch_bra(cv_pos[cv_d[ri]], len); s_bsync(cv_k[cv_d[ri]]); }
            for (uint32_t p = ir.tmp.ra.bs[ri], e = ir.tmp.ra.be[ri]; p <= e && st == GPUSC_OK; ++p) {
                uint32_t ii = ir.tmp.ra.order[p];
                if (p == e && cv_m[ri] != 0xFFFFu) cv_pos[ri] = s_bssy(cv_k[ri]);
                emit_inst(ir, ii, nb);
            }
        }
        lit_w = 0; for (uint32_t k = 0; k < 3u; ++k) { if (ir.rpo_n && !balance) bal[ir.rpo_n - 1u][k] = uint16_t(pn[k]); quota[k] = 0; }
        for (uint32_t t = 0; t < n_tramp && st == GPUSC_OK; ++t) {
            reset_sched(); patch_bra(tramp_pos[t], len);
            emit_phi_copies(ir, tramp_src[t], tramp_dst[t]);
            add_patch(s_bra(7u), tramp_dst[t]);
        }
        for (uint32_t i = 0; i < n_patch; ++i) patch_bra(patch_pos[i], bb_pos[patch_bb[i]]);
        if (st != GPUSC_OK) return st;
        if (ov) return GPUSC_ERR_OUTPUT_TOO_SMALL;
        cost = estimate(ir, bb_pos); out_len_bytes = len * 16u; return GPUSC_OK;
    }
};

} // namespace gpusc
