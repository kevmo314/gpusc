#pragma once
#include "dxil_ir.hpp"

namespace gpusc {

// SGPR map: s[0:1] kernarg, s[4:5] cb0, s[6:7] srv0, s[8:9] uav0, s[10:11] resource table, s13-15 group id,
//           s20.. block masks | table pointers | CBV scalars ..s87, s88 live lanes, s89-93 temps, s94-105 lane masks / loop counters
// VGPR map: v0 packed thread id, v1-v2 operand legalisation, v3 SV_DispatchThreadID.x, v5 address cache, v4-v7 multi-step temps, v8+ allocated
struct RdnaEmitter {
    static constexpr uint32_t COST_ISSUE = 64, COST_STALL = 15, COST_MUL = 192, COST_TRANS = 192, CTR_EARLY = 6; // fitted to timings on gfx1100
    struct Src { uint32_t e, lit; };               // 9-bit operand encoding; e==0xFF carries `lit`
    struct VInst {                                 // one VALU instruction before hazard handling
        uint32_t w0, w1, lit; uint8_t nw; bool has_lit;
        Src s[3]; uint16_t vd; uint8_t sd;         // vd=0xFFFF: no VGPR result; sd: SGPR lane mask written (0 = none)
        uint8_t dop; bool comm, trans, rd_vd;      // dop: VOPD opcode (0xFF = none)
    };
    struct Snap { uint32_t len, ic, dl_pos, dl_ic, dl_w, stall; uint16_t seq, ready; };

    uint32_t* buf;
    uint32_t  cap, len, ic, arch, cglob_fix_n, cglob_pc[64], cglob_lit[64], cglob_fix_off[64];
    uint32_t  pvm[8], pds[8], ptr_[8];             // VGPRs with an outstanding buffer load / LDS load / transcendental result
    uint16_t  v_age[256], s_age[20], valu_seq, valu_ready, tr_last[3];
    uint32_t  dl_pos, dl_ic, sw_mark;
    Snap      snap; VInst prev; uint32_t prev_end, snap_d;
    uint32_t  ac_vid, ac_key, ac_gen;              // v5 = ac_vid * ac_key
    uint32_t  nk, k_sg, k_val[8]; // literals held in SGPRs
    bool      stepped, spend, ds_out, memx, ov, big_cfg, clampf, is_3d, legacy;
    GpuscStatus st;

    // Control-flow plan, indexed by position in ir.rpo
    enum : uint8_t { CF_CHAIN = 1, CF_ACC = 2, CF_TEST = 4, CF_DEAD = 8, CF_MULTI = 16, CF_LHDR = 32, CF_RET = 64, CF_COVER = 128 };
    uint16_t  rpos[MAX_BBS], minp[MAX_BBS], maxp1[MAX_BBS], fcnt[MAX_BBS], bcnt[MAX_BBS], blast[MAX_BBS], mins[MAX_BBS], maxs[MAX_BBS], idom[MAX_BBS], cov[MAX_BBS], sk_next[MAX_BBS];
    uint8_t   cf[MAX_BBS], mreg[MAX_BBS], preg[MAX_BBS];
    uint32_t  body_pos[MAX_BBS], hdr_pos[MAX_BBS], sk_pos[MAX_BBS], ac_sv[MAX_BBS][3]; uint16_t sk_tgt[MAX_BBS];
    uint32_t  nsk, nmask, n_tab, n_pos; uint8_t tab_sg[16]; uint32_t tab_slot[16];
    bool      cyc;
    uint32_t  lr_hdr, lr_n; uint16_t lr_seq; uint8_t lr_reg[12], lr_k[12]; // registers read in the first slots of the loop starting at block lr_hdr
    uint64_t  cost; uint32_t stall, muls, trs, c_ic, c_st, c_mu, c_tr, c_sh; // estimated run time; start and weight of the block being counted

    HD_FAST bool is_r2() const { return arch == GPUSC_TARGET_RDNA2; }
    HD_FAST bool is_r3() const { return arch == GPUSC_TARGET_RDNA3; }
    HD_FAST bool is_r4() const { return arch == GPUSC_TARGET_RDNA4; }
    HD_FAST void w(uint32_t x) { if (len < cap) buf[len++] = x; else ov = true; }
    HD_FAST void i1(uint32_t a) { w(a); ic++; }
    HD_FAST void i2(uint32_t a, uint32_t b) { w(a); w(b); ic++; }
    HD_FAST static bool bt(const uint32_t m[8], uint32_t r) { return (m[r >> 5] >> (r & 31u)) & 1u; }
    HD_FAST static void clr(uint32_t m[8]) { for (uint32_t i = 0; i < 8; ++i) m[i] = 0; }
    HD_FAST static bool any(const uint32_t m[8]) { uint32_t o = 0; for (uint32_t i = 0; i < 8; ++i) o |= m[i]; return o != 0; }

    HD_FAST static Src R(uint32_t v) { return {0x100u | (v & 0xFFu), 0}; }
    HD_FAST static Src N() { return {0x200u, 0}; }   // absent operand
    HD_FAST static Src SG(uint32_t s) { return {s & 0x7Fu, 0}; }
    HD_STAGE static Src C(uint32_t imm) {
        if (imm <= 64u) return {0x80u + imm, 0};
        int32_t s = int32_t(imm);
        if (s >= -16 && s <= -1) return {0xC0u - uint32_t(s), 0};
        switch (imm) {
            case 0x3F000000u: return {0xF0, 0}; case 0xBF000000u: return {0xF1, 0}; case 0x3F800000u: return {0xF2, 0}; case 0xBF800000u: return {0xF3, 0};
            case 0x40000000u: return {0xF4, 0}; case 0xC0000000u: return {0xF5, 0}; case 0x40800000u: return {0xF6, 0}; case 0xC0800000u: return {0xF7, 0};
            default: return {0xFFu, imm};
        }
    }
    HD_FAST static bool isv(Src s) { return (s.e & 0x100u) != 0; }
    HD_FAST static bool isc(Src s) { return s.e >= 0x80u && s.e <= 0xFFu; }
    HD_FAST static uint32_t cval(Src s) { // 32-bit value of a constant operand
        if (s.e == 0xFFu) return s.lit;
        if (s.e <= 0xC0u) return s.e - 0x80u;
        if (s.e <= 0xD0u) return uint32_t(-int32_t(s.e - 0xC0u));
        uint32_t k = s.e - 0xF0u, b = (k >> 1) == 0 ? 0x3F000000u : ((k >> 1) == 1 ? 0x3F800000u : ((k >> 1) == 2 ? 0x40000000u : 0x40800000u));
        return b | ((k & 1u) << 31);
    }

    // ---- waits and hazards ----
    HD_FAST void wait_sm() { if (spend) { i1(is_r4() ? 0xBFC70000u : (is_r2() ? 0xBF8CC07Fu : 0xBF89FC07u)); spend = false; if (!is_r4()) { clr(pds); ds_out = false; } } }
    HD_FAST void wait_ds() { i1(is_r4() ? 0xBFC60000u : (is_r2() ? 0xBF8CC07Fu : 0xBF89FC07u)); clr(pds); ds_out = false; if (!is_r4()) spend = false; }
    HD_FAST void wait_vm() { i1(is_r4() ? 0xBFC00000u : (is_r2() ? 0xBF8C3F70u : 0xBF8903F7u)); clr(pvm); }
    HD_FAST void wait_vs() { i1(is_r4() ? 0xBFC10000u : (is_r2() ? 0xBBFD0000u : 0xBC7C0000u)); }
    HD_FAST bool touch_v(uint32_t r, bool valu_use) {
        bool h = false;
        if (bt(pvm, r)) { wait_vm(); h = true; }
        if (bt(pds, r)) { wait_ds(); h = true; }
        if (valu_use && bt(ptr_, r)) { i1(0xBF880FFFu); clr(ptr_); h = true; }
        return h;
    }
    HD_FAST bool touch_s(uint32_t r) {
        bool h = false;
        if (spend && ((r >= 4u && r < 12u) || (r >= 20u && r < 88u))) { wait_sm(); h = true; }
        if (r >= 88u && r < 108u && ((sw_mark >> (r - 88u)) & 1u)) { i1(0xBF88FFFEu); sw_mark = 0; h = true; }
        return h;
    }
    HD_FAST bool touch(Src s) { return isv(s) ? touch_v(s.e & 0xFFu, true) : (s.e < 0x80u ? touch_s(s.e) : false); }
    HD_FAST void wr_s(uint32_t sd) { // SALU writes sd
        if (is_r2() && memx && (sd == 0x7Eu || (sd >= 88u && sd < 94u))) { i1(0xBFA3FFE3u); memx = false; }
        if (is_r4() && sd >= 88u && sd < 108u) sw_mark |= 1u << (sd - 88u);
        if (sd >= 88u && sd < 108u) s_age[sd - 88u] = 0;
    }
    // Resolve everything outstanding (end of block: the successor does not know our state)
    HD_FAST void settle() {
        if (any(pvm)) wait_vm();
        if (any(pds)) wait_ds();
        if (spend) wait_sm();
        if (any(ptr_)) { i1(0xBF880FFFu); clr(ptr_); }
    }
    HD_FAST void join() { // control may arrive here from elsewhere
        valu_ready = uint16_t(valu_seq - 1u); prev_end = dl_pos = 0xFFFFFFFFu; tr_last[0] = tr_last[1] = tr_last[2] = 0xFFFFu;
    }

    // ---- scalar ALU ----
    HD_FAST void s_load(uint32_t op, uint32_t sd, uint32_t sbase, uint32_t off) {
        touch_s(sbase);
        i2(0xF4000000u | (op << (is_r4() ? 13u : 18u)) | ((sd & 0x7Fu) << 6) | ((sbase >> 1) & 0x3Fu), (is_r2() ? 0xFA000000u : 0xF8000000u) | (off & 0xFFFFFFu));
    }
    HD_FAST void s_mov(uint32_t sd, uint32_t s0) {
        if (s0 < 0x80u) touch_s(s0);
        wr_s(sd); i1((is_r2() ? 0xBE800300u : 0xBE800000u) | ((sd & 0x7Fu) << 16) | (s0 & 0xFFu));
    }
    HD_FAST void s_mov_c(uint32_t sd, Src c) { s_mov(sd, c.e); if (c.e == 0xFFu) w(c.lit); }
    enum : uint32_t { S_AND = 0x16, S_OR = 0x18, S_XOR = 0x1A, S_ANDN2 = 0x22 };
    HD_FAST void sop2(uint32_t op, uint32_t sd, uint32_t a, uint32_t b) {
        touch_s(a); touch_s(b); wr_s(sd);
        if (is_r2()) op = (op == S_AND) ? 0x0Eu : (op == S_OR ? 0x10u : (op == S_ANDN2 ? 0x14u : (op == S_XOR ? 0x12u : op)));
        i1(0x80000000u | (op << 23) | ((sd & 0x7Fu) << 16) | ((b & 0xFFu) << 8) | (a & 0xFFu));
    }
    HD_FAST uint32_t s_br(uint32_t kind) {
        // kind: 0=scc1, 1=execz, 2=execnz, 3=scc0
        uint32_t p = len; dl_pos = 0xFFFFFFFFu;
        i1((kind == 0) ? (is_r2() ? 0xBF850000u : 0xBFA20000u) : (kind == 1) ? (is_r2() ? 0xBF880000u : 0xBFA50000u)
         : (kind == 2) ? (is_r2() ? 0xBF890000u : 0xBFA60000u) : (is_r2() ? 0xBF840000u : 0xBFA10000u));
        return p;
    }
    HD_FAST void patch_br(uint32_t pos, uint32_t target) {
        int32_t d = int32_t(target) - int32_t(pos) - 1;
        if (d < -32768 || d > 32767) { st = GPUSC_ERR_OUT_OF_SCRATCH; return; }
        if (!ov && pos < cap) buf[pos] = (buf[pos] & 0xFFFF0000u) | uint16_t(int16_t(d));
    }

    // ---- vector ALU core: waits, s_delay_alu, VOPD pairing ----
    HD_FAST uint32_t dep_dist(const VInst& v) const {
        uint32_t d = 99;
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t ag = 0;
            if (i == 3) { if (v.rd_vd) ag = v_age[v.vd]; }
            else if (isv(v.s[i])) ag = v_age[v.s[i].e & 0xFFu];
            else if (v.s[i].e >= 88u && v.s[i].e < 108u) ag = s_age[v.s[i].e - 88u];
            if (ag > valu_ready) { uint32_t a = uint32_t(valu_seq - ag); if (a < d) d = a; }
        }
        return d;
    }
    HD_FAST uint32_t dep_trans(const VInst& v) const {
        if (!is_r4()) return 0;
        for (uint32_t k = 0; k < 3; ++k) for (uint32_t i = 0; i < 3; ++i) if (isv(v.s[i]) && (v.s[i].e & 0xFFu) == tr_last[k]) return 5u + k;
        return 0;
    }
    // First reads of the loop body being emitted, by issue slot
    HD_FAST void note_reads(const VInst& v) {
        uint32_t k = uint32_t(uint16_t(valu_seq - lr_seq)); if (lr_hdr == 0xFFFFFFFFu || k > 1u) return;
        for (uint32_t i = 0; i < 4u; ++i) { uint32_t r = i == 3u ? (v.rd_vd ? 0x100u | v.vd : 0u) : v.s[i].e; if ((r & 0x100u) && lr_n < 12u) { lr_reg[lr_n] = uint8_t(r); lr_k[lr_n++] = uint8_t(k); } }
    }
    // Before the branch back to block h: results the next iteration reads at once. Without a hint it would block the unit while waiting
    HD_FAST void loop_delay(uint32_t h) {
        if (is_r2() || lr_hdr != h) return;
        uint32_t best = 5u, id = 0;
        for (uint32_t i = 0; i < lr_n; ++i) { uint32_t a = v_age[lr_reg[i]], d = uint32_t(uint16_t(valu_seq - a)); if (a && d >= 1u && d + lr_k[i] < best && uint16_t(valu_seq - lr_seq) >= d) { best = d + lr_k[i]; id = d; } }
        if (id) { stall += 5u - best; i1(0xBF870000u | id); }
    }
    HD_FAST void put_delay(uint32_t d, uint32_t tr) {
        if (d >= 1u && d <= 4u) { stall += 5u - d; if (is_r2()) { valu_ready = uint16_t(valu_seq - d); return; } }
        if (is_r2()) return;
        uint32_t id = (d >= 1u && d <= 4u) ? d : 0u;
        if (id) valu_ready = uint16_t(valu_seq - d);
        if (tr) { if (!id || tr == 5u) id = tr; for (uint32_t k = tr - 5u; k < 3u; ++k) tr_last[k] = 0xFFFFu; }
        if (!id) return;
        if (dl_pos != 0xFFFFFFFFu) {
            uint32_t sk = ic - dl_ic;
            if (sk >= 1u && sk <= 5u && dl_pos < cap && !ov) { buf[dl_pos] |= (sk << 4) | (id << 7); dl_pos = 0xFFFFFFFFu; return; }
        }
        dl_pos = len; w(0xBF870000u | id); dl_ic = ic;
    }
    HD_FAST void note_dst(const VInst& v) {
        if (v.vd < 256u) {
            v_age[v.vd] = valu_seq; ptr_[v.vd >> 5] &= ~(1u << (v.vd & 31u));
            for (uint32_t k = 0; k < 3; ++k) if (tr_last[k] == v.vd) tr_last[k] = 0xFFFFu;
            if (v.vd == 5u) { ac_vid = 0xFFFFFFFFu; ac_gen++; }
            if (v.trans) { if (is_r3()) ptr_[v.vd >> 5] |= 1u << (v.vd & 31u); else if (is_r4()) { tr_last[2] = tr_last[1]; tr_last[1] = tr_last[0]; tr_last[0] = v.vd; v_age[v.vd] = 0; } }
            if (v.trans && is_r3()) v_age[v.vd] = 0;
        }
        if (v.sd >= 88u) { s_age[v.sd - 88u] = valu_seq; sw_mark &= ~(1u << (v.sd - 88u)); }
    }
    HD_FAST static bool same_bank(Src a, Src b) { return isv(a) && isv(b) && ((a.e ^ b.e) & 3u) == 0u; }
    HD_FAST bool can_pair(VInst& x, VInst& y) const {
        if (((x.vd ^ y.vd) & 1u) == 0u) return false;
        for (uint32_t i = 0; i < 3; ++i) if (y.s[i].e == (0x100u | x.vd)) return false;
        if (x.has_lit && y.has_lit && x.lit != y.lit) return false;
        // Addends (v_fmac: its destination, v_fmamk: the second register) come from one even and one odd register; anything else hangs the GPU
        auto addend = [](const VInst& v) -> uint32_t { return v.dop == 0u ? v.vd : (v.dop == 2u ? v.s[1].e & 0xFFu : 0x100u); };
        uint32_t ax = addend(x), ay = addend(y); if (ax < 0x100u && ay < 0x100u && ((ax ^ ay) & 1u) == 0u) return false;
        uint32_t sc[6], n = (x.has_lit || y.has_lit) ? 1u : 0u;
        auto add = [&](uint32_t e) { if (e >= 0x80u) return; for (uint32_t i = 0; i < n; ++i) if (sc[i] == e) return; sc[n++] = e; };
        sc[0] = 0xFFFFu; add(x.s[0].e); add(y.s[0].e); if (x.dop == 9u) add(0x6Au); if (y.dop == 9u) add(0x6Au);
        if (n > 2u) return false;
        auto bad = [&]() { return same_bank(x.s[0], y.s[0]) || (x.dop != 8u && y.dop != 8u && same_bank(x.s[1], y.s[1])); };
        if (!bad()) return true;
        if (y.comm && isv(y.s[0])) { swap01(y); if (!bad()) return true; swap01(y); }
        if (x.comm && isv(x.s[0])) { swap01(x); if (!bad()) return true; if (y.comm && isv(y.s[0])) { swap01(y); if (!bad()) return true; swap01(y); } swap01(x); }
        return false;
    }
    HD_FAST static void swap01(VInst& v) { Src t = v.s[0]; v.s[0] = v.s[1]; v.s[1] = t; }
    HD_FAST void count_block(uint32_t sh) { // close the block counted so far; the next one weighs 2^sh
        if (c_sh != 63u) cost += uint64_t((ic - c_ic) * COST_ISSUE + (stall - c_st) * COST_STALL + (muls - c_mu) * COST_MUL + (trs - c_tr) * COST_TRANS) << c_sh;
        c_ic = ic; c_st = stall; c_mu = muls; c_tr = trs; c_sh = sh;
    }
    HD_STAGE void valu(VInst& v) {
        bool h = false;
        for (uint32_t i = 0; i < 3; ++i) h |= touch(v.s[i]);
        if (v.vd < 256u) h |= touch_v(v.vd, v.rd_vd);
        memx = false;
        if (v.dop != 0xFFu && !h && prev_end == len) {
            bool ok = (v.dop <= 11u || prev.dop <= 11u) && can_pair(prev, v);
            if (ok) {
                // Re-emit the previous instruction as one half of a VOPD pair; an operation only encodable in the Y slot goes there
                const VInst &x = prev.dop <= 11u ? prev : v, &y = prev.dop <= 11u ? v : prev;
                len = snap.len; ic = snap.ic; valu_seq = snap.seq; valu_ready = snap.ready; stall = snap.stall; dl_pos = snap.dl_pos; dl_ic = snap.dl_ic;
                if (dl_pos != 0xFFFFFFFFu && dl_pos < cap) buf[dl_pos] = snap.dl_w;
                uint32_t d = snap_d, d2 = dep_dist(v); if (d2 < d) d = d2;
                note_reads(v);
                put_delay(d, 0);
                uint32_t vx = x.dop == 8u ? 0u : (x.s[1].e & 0xFFu), vy = y.dop == 8u ? 0u : (y.s[1].e & 0xFFu);
                w(0xC8000000u | (uint32_t(x.dop) << 22) | (uint32_t(y.dop) << 17) | (vx << 9) | (x.s[0].e & 0x1FFu));
                w((uint32_t(x.vd) << 24) | ((uint32_t(y.vd) >> 1) << 17) | (vy << 9) | (y.s[0].e & 0x1FFu));
                if (x.has_lit || y.has_lit) w(x.has_lit ? x.lit : y.lit);
                ic++; note_dst(prev); note_dst(v); valu_seq++; prev_end = 0xFFFFFFFFu; return;
            }
        }
        snap = {len, ic, dl_pos, dl_ic, (dl_pos != 0xFFFFFFFFu && dl_pos < cap) ? buf[dl_pos] : 0u, stall, valu_seq, valu_ready};
        uint32_t d = dep_dist(v), tr = dep_trans(v); put_delay(d, tr);
        snap_d = d; note_reads(v);
        w(v.w0); if (v.nw == 2) w(v.w1); if (v.has_lit) w(v.lit);
        uint32_t o3 = (v.w0 >> 16) & 0x3FFu; if (v.trans) ++trs; else if ((v.w0 >> 26) == 0x35u && (is_r2() ? o3 == 0x169u || o3 == 0x16Au || o3 == 0x16Cu || o3 == 0x176u : (o3 >= 0x32Cu && o3 <= 0x32Eu) || o3 == 0x2FEu)) ++muls;
        ic++; note_dst(v); valu_seq++;
        if (v.dop != 0xFFu && !tr && !is_r2()) { prev = v; prev_end = len; } else prev_end = 0xFFFFFFFFu;
    }

    // ---- vector instruction builders (canonical RDNA3 opcodes, remapped per generation) ----
    HD_STAGE void v1(uint32_t op, uint32_t vd, Src a, bool trans = false) {
        VInst v = {0x7E000000u | ((vd & 0xFFu) << 17) | (op << 9) | a.e, 0, a.lit, 1, a.e == 0xFFu, {a, C(0), C(0)}, uint16_t(vd), 0, uint8_t(op == 1u ? 8u : 0xFFu), false, trans, false};
        valu(v);
    }
    HD_FAST void mov(uint32_t vd, Src a) { if (a.e != (0x100u | vd)) v1(1, vd, a); }
    HD_FAST void mov_c(uint32_t vd, uint32_t imm) { v1(1, vd, C(imm)); }
    HD_FAST uint32_t vop2_code(uint32_t op) const {
        if (is_r2()) return op == 0x18u ? 0x1Au : (op == 0x19u ? 0x16u : (op == 0x1Au ? 0x18u : op));
        if (is_r4()) return op == 0x0Fu ? 0x15u : (op == 0x10u ? 0x16u : op);
        return op;
    }
    enum : uint32_t { CNDMASK = 1, FADD = 3, FSUB = 4, FSUBREV = 5, FMUL = 8, FMIN = 0xF, FMAX = 0x10, LSHL = 0x18, LSHR = 0x19, ASHR = 0x1A, AND = 0x1B, OR = 0x1C, XOR = 0x1D, IADD = 0x25, ISUB = 0x26, ISUBREV = 0x27 };
    HD_FAST static uint8_t dop_of(uint32_t op) {
        switch (op) { case FMUL: return 3; case FADD: return 4; case FSUB: return 5; case FSUBREV: return 6; case FMAX: return 10; case FMIN: return 11; case IADD: return 16; case LSHL: return 17; case AND: return 18; default: return 0xFF; }
    }
    HD_STAGE void v2(uint32_t op, uint32_t vd, Src a, Src b) { // shifts: a = amount, b = value
        bool comm = op != FSUB && op != FSUBREV && op != ISUB && op != ISUBREV && !(op >= LSHL && op <= ASHR);
        if (!isv(b) && isv(a)) {
            if (comm) { Src t = a; a = b; b = t; }
            else if (op == FSUB || op == ISUB) { Src t = a; a = b; b = t; op++; }
        }
        if (clampf) { v3(0x100u + vop2_code(op), vd, a, b, N(), 0x8000u); return; }
        if (isv(b)) {
            VInst v = {(vop2_code(op) << 25) | ((vd & 0xFFu) << 17) | ((b.e & 0xFFu) << 9) | a.e, 0, a.lit, 1, a.e == 0xFFu, {a, b, C(0)}, uint16_t(vd), 0, dop_of(op), comm, false, false};
            valu(v); return;
        }
        v3(0x100u + vop2_code(op), vd, a, b, N());
    }
    HD_FAST uint32_t vop3_code(uint32_t o) const {
        if (is_r4() && o >= 0x219u && o <= 0x25Fu) switch (o) { case 0x219u: return 0x229u; case 0x21Cu: return 0x22Au; case 0x25Eu: return 0x269u; case 0x25Fu: return 0x268u; default: return o; }
        if (!is_r2()) return o;
        switch (o) {
            case 0x32Cu: return 0x169u; case 0x32Du: return 0x16Au; case 0x213u: return 0x14Bu; case 0x227u: return 0x15Fu;
            case 0x210u: return 0x148u; case 0x211u: return 0x149u; case 0x212u: return 0x14Au; case 0x31Eu: return 0x364u; case 0x300u: return 0x30Fu;
            case 0x301u: return 0x310u; case 0x120u: return 0x128u; case 0x121u: return 0x129u; case 0x246u: return 0x346u; case 0x247u: return 0x347u;
            case 0x219u: case 0x21Au: case 0x21Bu: return o - 0xC8u; case 0x21Cu: case 0x21Du: case 0x21Eu: return o - 0xC8u; case 0x21Fu: case 0x220u: case 0x221u: return o - 0xC8u;
            case 0x216u: return 0x14Eu; case 0x20Au: return 0x142u; case 0x32Eu: return 0x16Cu; case 0x2FEu: return 0x176u;
            case 0x255u: return 0x36Du; case 0x256u: return 0x36Fu; case 0x257u: return 0x371u; case 0x258u: return 0x372u; case 0x240u: return 0x178u; case 0x20Bu: return 0x143u; case 0x31Du: return 0x363u; case 0x245u: return 0x345u;
            default: return o;
        }
    }
    // VOP3: at most one distinct literal and two scalar values (SGPRs + literal); excess operands go through v1/v2
    HD_STAGE void v3(uint32_t op10, uint32_t vd, Src a, Src b, Src c, uint32_t w0x = 0, uint32_t w1x = 0, uint32_t sd = 0) {
        Src s[3] = {a, b, c}; uint32_t sc[3], n = 0, nt = 0; bool lit = false; uint32_t lv = 0;
        for (uint32_t i = 3; i-- > 0;) {
            if (s[i].e >= 0x80u && s[i].e != 0xFFu) continue;
            bool is_l = s[i].e == 0xFFu, dup = false;
            if (is_l) dup = lit && lv == s[i].lit; else for (uint32_t k = 0; k < n; ++k) if (sc[k] == s[i].e) dup = true;
            if (dup) continue;
            if ((is_l && lit) || n + (lit ? 1u : 0u) >= 2u) { uint32_t t = ++nt; mov(t, s[i]); s[i] = R(t); continue; }
            if (is_l) { lit = true; lv = s[i].lit; } else sc[n++] = s[i].e;
        }
        VInst v = {0xD4000000u | (vop3_code(op10) << 16) | w0x | (vd & 0xFFu), w1x | ((s[2].e & 0x1FFu) << 18) | (s[1].e << 9) | s[0].e, lv, 2, lit, {s[0], s[1], s[2]}, uint16_t(vd), uint8_t(sd), 0xFF, false, false, false};
        valu(v);
    }
    // a * b + c; neg: bit0 = negate the product, bit1 = negate the addend
    HD_STAGE void fma(uint32_t vd, Src a, Src b, Src c, uint32_t neg = 0, uint32_t ab = 0) { // ab: absolute value of a (1), b (2), c (4)
        if (c.e == 0xFFu && a.e == 0xFFu && a.lit != c.lit) a = K(a); else if (c.e == 0xFFu && b.e == 0xFFu && b.lit != c.lit) b = K(b);
        if (ab) { v3(0x213, vd, a, b, c, (clampf ? 0x8000u : 0u) | ab << 8, ((neg & 1u) << 29) | ((neg & 2u) << 30)); return; }
        if (isc(a) && !isc(b)) { Src t = a; a = b; b = t; }
        if (neg && isc(c) && (neg & 2u)) { c = C(cval(c) ^ 0x80000000u); neg &= ~2u; }
        if (neg && isc(b) && (neg & 1u)) { b = C(cval(b) ^ 0x80000000u); neg &= ~1u; }
        if (!neg && !clampf) {
            if (!isv(b) && isv(a) && !isc(b)) { Src t = a; a = b; b = t; }
            if (c.e == (0x100u | vd) && (isv(a) || isv(b))) {
                Src x = isv(b) ? a : b, y = isv(b) ? b : a;
                VInst v = {(0x2Bu << 25) | ((vd & 0xFFu) << 17) | ((y.e & 0xFFu) << 9) | x.e, 0, x.lit, 1, x.e == 0xFFu, {x, y, C(0)}, uint16_t(vd), 0, 0, true, false, true};
                valu(v); return;
            }
            if (isc(c) && !isv(b) && isv(a)) { Src t = a; a = b; b = t; }
            if (isc(c) && isv(b) && (a.e != 0xFFu || a.lit == cval(c))) { // fmaak
                VInst v = {(0x2Du << 25) | ((vd & 0xFFu) << 17) | ((b.e & 0xFFu) << 9) | a.e, 0, cval(c), 1, true, {a, b, C(0)}, uint16_t(vd), 0, 1, true, false, false};
                valu(v); return;
            }
            if (isc(a) && !isc(b)) { Src t = a; a = b; b = t; }
            if (isc(b) && isv(c) && !isc(a)) { // fmamk
                VInst v = {(0x2Cu << 25) | ((vd & 0xFFu) << 17) | ((c.e & 0xFFu) << 9) | a.e, 0, cval(b), 1, true, {a, c, C(0)}, uint16_t(vd), 0, 2, false, false, false};
                valu(v); return;
            }
        }
        v3(0x213, vd, a, b, c, clampf ? 0x8000u : 0u, ((neg & 1u) << 29) | ((neg & 2u) << 30));
    }
    HD_FAST uint32_t vopc_code(uint32_t o) const {
        if (!is_r2()) return o;
        if (o >= 0x10u && o <= 0x1Fu) return o - 0x10u;
        if (o >= 0x40u && o <= 0x47u) return 0x80u + (o - 0x40u);
        return 0xC0u + (o - 0x48u);
    }
    HD_STAGE void cmp(uint32_t op, uint32_t sd, Src a, Src b) { // compare into a lane mask
        if (isc(a) && isc(b)) { mov(2, b); b = R(2); }
        if (!isv(b) && isv(a)) { Src t = a; a = b; b = t; op = (op & ~5u) | ((op & 1u) << 2) | ((op & 4u) >> 2); }
        if (sd == 0x6Au && isv(b)) {
            VInst v = {0x7C000000u | (vopc_code(op) << 17) | ((b.e & 0xFFu) << 9) | a.e, 0, a.lit, 1, a.e == 0xFFu, {a, b, C(0)}, 0xFFFFu, 0x6A, 0xFF, false, false, false};
            valu(v); return;
        }
        v3m(vopc_code(op), sd, a, b);
    }
    HD_FAST void v3m(uint32_t op, uint32_t sd, Src a, Src b) { // VOPC in VOP3 form: the mask is the "vdst" field
        uint32_t n = (a.e < 0x80u || a.e == 0xFFu) + (b.e < 0x80u || b.e == 0xFFu); if (n == 2u && a.e == 0xFFu && b.e == 0xFFu) { mov(2, b); b = R(2); }
        VInst v = {0xD4000000u | (op << 16) | sd, (b.e << 9) | a.e, a.e == 0xFFu ? a.lit : b.lit, 2, a.e == 0xFFu || b.e == 0xFFu, {a, b, C(0)}, 0xFFFFu, uint8_t(sd), 0xFF, false, false, false};
        valu(v);
    }
    HD_STAGE void csel(uint32_t vd, Src f, Src t, uint32_t m) { // vd = m ? t : f
        if (m == 0x6Au && isv(t)) {
            VInst v = {(1u << 25) | ((vd & 0xFFu) << 17) | ((t.e & 0xFFu) << 9) | f.e, 0, f.lit, 1, f.e == 0xFFu, {f, t, SG(0x6A)}, uint16_t(vd), 0, 9, false, false, false};
            valu(v); return;
        }
        v3(0x101, vd, f, t, SG(m));
    }
    HD_FAST void add64_v(uint32_t dlo, uint32_t dhi, Src alo, Src ahi, Src blo, Src bhi) { v3(0x300, dlo, alo, blo, N(), 0x6A00u, 0, 0x6A); v3(0x120, dhi, ahi, bhi, SG(0x6A), is_r2() ? 0x7D00u : 0x7C00u); }
    HD_FAST void sub64_v(uint32_t dlo, uint32_t dhi, Src alo, Src ahi, Src blo, Src bhi) { v3(0x301, dlo, alo, blo, N(), 0x6A00u, 0, 0x6A); v3(0x121, dhi, ahi, bhi, SG(0x6A), is_r2() ? 0x7D00u : 0x7C00u); }
    HD_FAST void mul_lo(uint32_t vd, Src a, Src b) { v3(0x32C, vd, a, b, N()); }
    HD_FAST void mul_hi(uint32_t vd, Src a, Src b) { v3(0x32D, vd, a, b, N()); }

    HD_FAST Src src(const IrState& ir, uint32_t vid) const { if (ir.is_const(vid)) return C(ir.cbits(vid)); const Val& v = ir.val[vid]; return v.sreg ? SG(v.sreg) : R(v.reg); }
    HD_FAST Src srch(const IrState& ir, uint32_t vid) const { return ir.is_const(vid) ? C(ir.cbits_hi(vid)) : R(ir.val[vid].reg_hi); }

    // ---- memory ----
    struct Addr { uint32_t va, sa, off; };  // sa=0: 64-bit address in v[va:va+1]
    HD_FAST uint32_t max_off() const { return is_r2() ? 2047u : (is_r4() ? 0x7FFFF0u : 4095u); }
    // op: 0 b32, 1 b64, 2 b96, 3 b128
    HD_STAGE void g_mem(bool store, uint32_t op, uint32_t vr, Addr a, uint32_t off) {
        off += a.off;
        for (uint32_t k = 0; k <= op; ++k) touch_v(vr + k, false);
        touch_v(a.va, false); if (!a.sa) touch_v(a.va + 1, false); else touch_s(a.sa);
        uint32_t sa = a.sa ? a.sa : (is_r2() ? 0x7Du : 0x7Cu);
        if (is_r4()) { uint32_t o = (store ? 0xEE068000u : 0xEE050000u) + (op << 14); w(o | sa); w(store ? (vr << 23) : vr); w(a.va | ((off & 0xFFFFFFu) << 8)); ic++; }
        else {
            uint32_t o2 = op == 2u ? 3u : (op == 3u ? 2u : op); // RDNA2 numbers b128 before b96
            uint32_t o = is_r2() ? ((store ? 0xDC708000u : 0xDC308000u) + (o2 << 18)) | (off & 0xFFFu) : ((store ? 0xDC6A0000u : 0xDC520000u) + (op << 18)) | (off & 0x1FFFu);
            i2(o, (sa << 16) | (store ? (vr << 8) : (vr << 24)) | a.va);
        }
        if (!store) for (uint32_t k = 0; k <= op; ++k) { pvm[(vr + k) >> 5] |= 1u << ((vr + k) & 31u); gone(vr + k); }
        memx = true; clr(ptr_);
    }
    HD_FAST void gone(uint32_t r) { v_age[r] = 0; ptr_[r >> 5] &= ~(1u << (r & 31u)); if (r == 5u) { ac_vid = 0xFFFFFFFFu; ac_gen++; } for (uint32_t k = 0; k < 3; ++k) if (tr_last[k] == r) tr_last[k] = 0xFFFFu; }
    HD_STAGE void g_atomic(uint32_t aop, uint32_t vd, Addr a, uint32_t vv, bool cas, bool b64) {
        for (uint32_t k = 0, n = (b64 ? 2u : 1u) * (cas ? 2u : 1u); k < n; ++k) touch_v(vv + k, false);
        touch_v(a.va, false); if (!a.sa) touch_v(a.va + 1, false); else touch_s(a.sa);
        if (vd) { touch_v(vd, false); if (b64) touch_v(vd + 1, false); }
        static constexpr uint8_t OP[10] = {0x35, 0x3C, 0x3D, 0x3E, 0x38, 0x3A, 0x39, 0x3B, 0x33, 0x34}; // gfx11/12 32-bit opcodes, [9] = cmpswap
        static constexpr uint8_t OP2[10] = {0x32, 0x39, 0x3A, 0x3B, 0x35, 0x37, 0x36, 0x38, 0x30, 0x31};
        uint32_t k = cas ? 9u : aop, sa = a.sa ? a.sa : (is_r2() ? 0x7Du : 0x7Cu);
        if (is_r4()) {
            static constexpr uint32_t A4[20] = {0xEE0D4000u,0xEE0F0000u,0xEE0F4000u,0xEE0F8000u,0xEE0E0000u,0xEE0E8000u,0xEE0E4000u,0xEE0EC000u,0xEE0CC000u,0xEE0D0000u,
                                                0xEE10C000u,0xEE128000u,0xEE12C000u,0xEE130000u,0xEE118000u,0xEE120000u,0xEE11C000u,0xEE124000u,0xEE104000u,0xEE108000u};
            w(A4[k + (b64 ? 10u : 0u)] | sa); w((vd ? 0x00100000u : 0u) | (vv << 23) | vd); w(a.va | (a.off << 8)); ic++;
        } else if (is_r2()) i2(0xDC008000u | ((uint32_t(OP2[k]) + (b64 ? 0x20u : 0u)) << 18) | (vd ? 0x10000u : 0u) | (a.off & 0xFFFu), (vd << 24) | (sa << 16) | (vv << 8) | a.va);
        else i2(0xDC020000u | ((b64 ? uint32_t(OP[k]) + 0x0Eu : uint32_t(OP[k])) << 18) | (vd ? 0x4000u : 0u) | (a.off & 0x1FFFu), (vd << 24) | (sa << 16) | (vv << 8) | a.va);
        if (vd) for (uint32_t q = 0; q < (b64 ? 2u : 1u); ++q) { pvm[(vd + q) >> 5] |= 1u << ((vd + q) & 31u); gone(vd + q); }
        memx = true; clr(ptr_);
    }
    HD_FAST void ds(uint32_t op, uint32_t vd, uint32_t va, uint32_t d0, uint32_t d1, bool b64, bool has_d0, bool has_d1) {
        touch_v(va, false);
        for (uint32_t q = 0; q < (b64 ? 2u : 1u); ++q) { if (has_d0) touch_v(d0 + q, false); if (has_d1) touch_v(d1 + q, false); if (vd) touch_v(vd + q, false); }
        i2((b64 ? 0xD9000000u : 0xD8000000u) | (op << 16), (vd << 24) | (d1 << 16) | (d0 << 8) | va);
        if (vd) for (uint32_t q = 0; q < (b64 ? 2u : 1u); ++q) { pds[(vd + q) >> 5] |= 1u << ((vd + q) & 31u); gone(vd + q); }
        ds_out = true; memx = true; clr(ptr_);
    }

    HD_STAGE void gtid(uint32_t vd, uint32_t c, uint32_t nt) {
        if (!is_3d) { if (c == 0) mov(vd, R(0)); else mov_c(vd, 0); return; }
        if (nt == 1u) mov_c(vd, 0); else v3(0x210, vd, R(0), C(10u * c), C(10));
    }
    HD_STAGE void mul_imm(uint32_t vd, Src a, uint32_t m) { // vd = a * m
        if (isc(a)) { mov_c(vd, cval(a) * m); return; }
        uint32_t lo = 0; while (lo < 31u && !((m >> lo) & 1u)) lo++;
        uint32_t odd = m >> lo;
        if (!m) { mov_c(vd, 0); return; }
        if (odd == 1u) { if (lo) v2(LSHL, vd, C(lo), a); else mov(vd, a); return; }
        if (((odd - 1u) & (odd - 2u)) == 0u) { uint32_t k = 0; while ((1u << k) < odd - 1u) k++; v3(0x246, vd, a, C(k), a); if (lo) v2(LSHL, vd, C(lo), R(vd)); return; }
        mul_lo(vd, a, C(m));
    }
    HD_STAGE void tid(const IrState& ir, uint32_t vd, uint32_t c) { // group_id * numthreads + group_thread_id
        uint32_t nt = ir.nt[c]; Src g = SG(13u + c), t = R(0);
        if (is_3d || c) { if (nt == 1u) { mov(vd, g); return; } gtid(6, c, nt); t = R(6); }
        if ((nt & (nt - 1u)) == 0u) { uint32_t k = 0; while ((1u << k) < nt) k++; v3(0x246, vd, g, C(k), t); }
        else v3(0x20B, vd, g, C(nt), t);
    }
    HD_STAGE void ftid(const IrState& ir, uint32_t vd) {
        if (!is_3d) { mov(vd, R(0)); return; }
        gtid(6, 2, ir.nt[2]); gtid(7, 1, ir.nt[1]); v3(0x20B, 6, R(6), C(ir.nt[1]), R(7));
        gtid(7, 0, ir.nt[0]); v3(0x20B, vd, R(6), C(ir.nt[0]), R(7));
    }

    // Address of element `iv` (+ byte offset `ofs`) in handle h
    HD_STAGE Addr buf_addr(const IrState& ir, const Hdl& h, uint32_t iv, uint32_t ofs, uint32_t mul, uint32_t room) {
        // mul: bytes per element, 0 = byte address rounded down to a dword
        uint32_t c_off = 0; bool dyn_ofs = false;
        if (ofs < ir.nval && ir.val[ofs].kind != V_CUNDEF) { if (ir.is_const(ofs)) c_off = ir.cint(ofs) & ~3u; else dyn_ofs = true; }
        if (c_off + room > max_off()) { dyn_ofs = true; }
        uint32_t va, off = dyn_ofs ? 0u : c_off; Src ix = src(ir, iv);
        if (!mul && !isc(ix) && ir.is_mul4(iv)) mul = 1u;
        bool dyn_base = !h.pad;
        if (dyn_base) { // pointer fetched from the resource table with a non-constant index
            uint32_t slot = h.ridx >= 0 ? ir.res[h.ridx].slot : 0u, reg = h.ridx >= 0 ? ir.res[h.ridx].reg : 0u;
            v3(0x247, 6, src(ir, h.idx_vid), C(slot - reg), C(3));
            g_mem(false, 1, 6, Addr{6, 10, 0}, 0);
        }
        if (mul == 1u && isv(ix) && !dyn_ofs) va = ix.e & 0xFFu;
        else if (ac_vid == iv && ac_key == mul) va = 5;
        else {
            if (isc(ix)) mov_c(5, mul ? cval(ix) * mul : (cval(ix) & ~3u));
            else if (!mul) v2(AND, 5, C(0xFFFFFFFCu), ix);
            else mul_imm(5, ix, mul);
            ac_vid = iv; ac_key = mul; va = 5;
        }
        if (dyn_ofs) {
            uint32_t t = dyn_base ? 1u : 6u; Src o = ir.is_const(ofs) ? C(c_off) : src(ir, ofs);
            if (!ir.is_const(ofs) && !ir.is_mul4(ofs)) { v2(AND, t, C(0xFFFFFFFCu), o); o = R(t); }
            v2(IADD, t, o, R(va)); va = t;
        }
        if (!dyn_base) return {va, h.pad, off};
        add64_v(6, 7, R(6), R(7), R(va), C(0)); return {6, 0, off};
    }
    HD_FAST Addr elem_addr(const IrState& ir, const Hdl& h, uint32_t iv, uint32_t ofs, uint32_t room) {
        if (h.kind == dxil::RK_RAW) return buf_addr(ir, h, iv, 0xFFFFFFFFu, 0, room);
        if (h.kind == dxil::RK_TYPED) return buf_addr(ir, h, iv, 0xFFFFFFFFu, 16, room);
        return buf_addr(ir, h, iv, ofs, (h.stride >> 2) ? (h.stride & ~3u) : 4u, room);
    }

    HD_STAGE void emit_atan(uint32_t vd, uint32_t vs) { // vs must not be v6/v7/v2
        v2(AND, 6, C(0x7FFFFFFFu), R(vs));
        v1(0x2A, 7, R(6), true); cmp(0x11, 0x6A, C(0x3F800000u), R(6)); csel(6, R(6), R(7), 0x6A); v2(FMUL, 7, R(6), R(6));
        mov_c(2, 0xBC40075Au);
        static constexpr uint32_t K[5] = {0x3D57AA85u, 0xBDEE6F12u, 0x3E46308Bu, 0xBEAA4EB9u, 0x3F7FFE82u};
        for (int i = 0; i < 5; ++i) fma(2, R(2), R(7), C(K[i]));
        v2(FMUL, 2, R(2), R(6)); v2(FSUB, 6, C(0x3FC90FDBu), R(2)); csel(2, R(2), R(6), 0x6A);
        v3(0x212, vd, C(0x7FFFFFFFu), R(2), R(vs));
    }

    // v4 / v5 -> vd; clobbers v1, v6, v7
    HD_STAGE void udiv_core(uint32_t vd, bool rem) {
        v1(0x06, 6, R(5)); v1(0x2A, 6, R(6), true); v2(FMUL, 6, C(0x4F7FFFFEu), R(6)); v1(0x07, 6, R(6));
        mul_lo(7, R(5), R(6)); v2(ISUB, 7, C(0), R(7)); mul_hi(1, R(6), R(7)); v2(IADD, 6, R(6), R(1));
        mul_hi(6, R(4), R(6)); mul_lo(7, R(6), R(5)); v2(ISUB, 7, R(4), R(7));
        for (int c = 0; c < 2; ++c) {
            cmp(0x4E, 0x6A, R(7), R(5));
            if (!rem) { v2(IADD, 1, C(1), R(6)); csel(6, R(6), R(1), 0x6A); }
            if (!c || rem) { v2(ISUB, 1, R(7), R(5)); csel(7, R(7), R(1), 0x6A); }
        }
        mov(vd, R(rem ? 7 : 6));
    }
    // Constant for a 64-bit operand: negative and floating-point inline constants would be widened, literals are zero-extended
    HD_FAST static Src wide(Src c) { if (c.e > 0xC0u && c.e < 0xFFu) { c.lit = cval(c); c.e = 0xFFu; } return c; }
    // Literal as an operand, through its SGPR if it was given one at the start of the shader
    HD_FAST Src K(Src c) const { if (c.e == 0xFFu) for (uint32_t i = 0; i < nk; ++i) if (k_val[i] == c.lit) return SG(k_sg + i); return c; }
    // Give the second literal of fused operations an SGPR
    HD_STAGE void plan_literals(const IrState& ir) {
        nk = 0; k_sg = ir.sg_end;
        auto lit = [&](uint32_t v) { return ir.is_const(v) && C(ir.cbits(v)).e == 0xFFu; };
        auto add = [&](uint32_t v) { uint32_t q = 0; while (q < nk && k_val[q] != v) ++q; if (q == nk && nk < 8u && k_sg + nk < 88u) { s_mov_c(k_sg + nk, C(v)); k_val[nk++] = v; } };
        for (uint32_t i = 0; i < ir.ninst; ++i) {
            const Inst& in = ir.inst[i]; if (ir.is_skipped(i)) continue;
            bool f2 = ir.is_dxop(in, dxil::OP_FMAD) || ir.is_dxop(in, dxil::OP_FMA);
            if (f2 || (in.kind == I_BINOP && in.op < 2u && ir.is_f(in.ty))) { // multiplier and addend of a multiply-add
                for (uint32_t k = 0; k < 2u; ++k) {
                    const Inst* f = f2 ? &in : fused(ir, ir.iop(in, k)); if (!f || (!f2 && f->kind != I_BINOP)) continue;
                    uint32_t o = f2 ? ir.iop(in, 3) : ir.iop(in, 1u - k), x = ir.iop(*f, f2 ? 1 : 0), y = ir.iop(*f, f2 ? 2 : 1), m = lit(x) ? x : y;
                    if (lit(o) && lit(m) && ir.cbits(o) != ir.cbits(m)) add(ir.cbits(m));
                    break;
                }
                continue;
            }
            uint32_t b = ir.is_minmax(in) ? 1u : 0u; if (!b && !ir.is_mad64(in)) continue;
            for (uint32_t k = b; k < b + 2u; ++k) if (const Inst* f = fused(ir, ir.iop(in, k))) {
                uint32_t o = ir.iop(in, 2u * b + 1u - k), m = lit(ir.iop(*f, b + 1u)) ? ir.iop(*f, b + 1u) : ir.iop(*f, b);
                if (!lit(o) || !lit(m) || ir.cbits(o) == ir.cbits(m)) break;
                uint32_t v = ir.cbits(m), q = 0; while (q < nk && k_val[q] != v && k_val[q] != ir.cbits(o)) ++q;
                if (q == nk && nk < 8u && k_sg + nk < 88u) { s_mov_c(k_sg + nk, C(v)); k_val[nk++] = v; }
                break;
            }
        }
    }
    // vd = low half of a * b + c; hi: vd + 1 may be overwritten
    HD_STAGE void mad_lo(const IrState& ir, uint32_t vd, bool hi, Src a, Src b, Src c, bool u24) {
        if (isc(a)) { Src t = a; a = b; b = t; }
        if (u24) { v3(0x20B, vd, a, b, c); return; }
        c = wide(c);
        if (b.e == 0xFFu && c.e == 0xFFu && b.lit != c.lit) { Src t = K(b); if (t.e == 0xFFu) c = K(c); else b = t; }
        auto hit = [&](Src x, uint32_t n) { uint32_t r = x.e & 0xFFu; return isv(x) && r < vd + 2u && r + n > vd; };
        uint32_t sc = (!isv(a) ? 1u : 0u) + (!isv(b) && b.e != a.e && !(isc(b) && b.e != 0xFFu) ? 1u : 0u) + (c.e == 0xFFu ? 1u : 0u);
        if (!hi || sc > 2u || (b.e == 0xFFu && c.e == 0xFFu && b.lit != c.lit) || (!isv(c) && !isc(c)) || (isv(c) && (c.e & 0xFFu) + 1u >= ir.max_reg) || hit(a, 1) || hit(b, 1) || hit(c, 2)) {
            mul_lo(4, a, b); v2(IADD, vd, c, R(4)); return;
        }
        mad64(a, b, c, false, vd);
    }
    // 64-bit multiply-add into v[d:d+1]; `hi`: which half is used afterwards
    HD_STAGE void mad64(Src a, Src b, Src c, bool hi, uint32_t d = 6) {
        touch_v(d, false); touch_v(d + 1u, false); gone(d + 1u); if (!isv(c)) { c = wide(c); touch(c); }
        VInst v = {0xD4000000u | (vop3_code(0x2FEu) << 16) | (is_r2() ? 0x7D00u : 0x7C00u) | d, (c.e << 18) | (b.e << 9) | a.e, b.e == 0xFFu ? b.lit : c.lit, 2, b.e == 0xFFu || c.e == 0xFFu, {a, b, c}, uint16_t(d + (hi ? 1u : 0u)), 0, 0xFF, false, false, false};
        valu(v);
    }
    HD_FAST void shr(uint32_t vd, uint32_t vs, uint32_t k) { if (k) v2(LSHR, vd, C(k), R(vs)); else mov(vd, R(vs)); }
    // vd = n / d for a constant d > 0 and n <= nmax; clobbers v4, v6, v7. n is not in those registers.
    HD_STAGE void udiv_const(uint32_t vd, Src n, uint32_t d, uint32_t nmax) {
        uint32_t l = 31; while (!(d >> l)) --l; // floor(log2 d)
        if (nmax < d) { mov_c(vd, 0); return; }
        if (!(d & (d - 1u))) { if (l) v2(LSHR, vd, C(l), n); else mov(vd, n); return; }
        // ceil(2^K / d) works as a reciprocal when its excess e satisfies e * nmax < 2^K
        auto recip = [&](uint32_t K, uint64_t& M) -> bool { uint64_t P = 1ull << K; M = P / d + 1u; return (M * d - P) * nmax < P; };
        uint64_t M;
        if (nmax < (1u << 24)) { // full-rate 24-bit multiplies
            if (recip(32, M) && M < (1u << 24)) { v2(0x0C, vd, C(uint32_t(M)), n); return; }
            for (uint32_t K = l; K < 32u; ++K) if (recip(K, M) && M * nmax <= 0xFFFFFFFFull && M < (1u << 24)) { v2(0x0B, vd, C(uint32_t(M)), n); v2(LSHR, vd, C(K), R(vd)); return; }
            for (uint32_t K = 33; K < 40u; ++K) if (recip(K, M) && M < (1u << 24)) { v2(0x0C, vd, C(uint32_t(M)), n); v2(LSHR, vd, C(K - 32u), R(vd)); return; }
        }
        for (uint32_t s = 0; s <= l; ++s) if (recip(32u + s, M) && M <= 0xFFFFFFFFull) { mul_hi(vd, n, C(uint32_t(M))); if (s) v2(LSHR, vd, C(s), R(vd)); return; }
        // Otherwise round the reciprocal down and bump the dividend: floor((n + 1) * M / 2^(32 + l))
        M = (1ull << (32u + l)) / d; if (!isv(n)) { mov(4, n); n = R(4); } // one literal in a 32-bit and a 64-bit slot counts twice
        mad64(n, C(uint32_t(M)), C(uint32_t(M)), true); shr(vd, 7, l);
    }
    // vd = n / |d|, rounding towards zero; clobbers v4, v6, v7
    HD_STAGE void sdiv_const(uint32_t vd, Src n, uint32_t d, bool neg) { // d = |divisor|; neg: negate the result
        uint32_t l = 31; while (!(d >> l)) --l;
        if (!(d & (d - 1u))) {
            if (!l) { if (neg) v2(ISUB, vd, C(0), n); else mov(vd, n); return; }
            if (l > 1u) { v2(ASHR, vd, C(31), n); v2(LSHR, vd, C(32u - l), R(vd)); } else v2(LSHR, vd, C(31), n);
            v2(IADD, vd, n, R(vd)); v2(ASHR, vd, C(l), R(vd)); if (neg) v2(ISUB, vd, C(0), R(vd)); return;
        }
        uint32_t s = 0; uint64_t M = 0;
        for (;; ++s) { uint64_t P = 1ull << (32u + s); M = P / d + 1u; if (M * d - P <= (2ull << s)) break; }
        v3(0x32E, vd, n, C(uint32_t(M)), N()); if (M >> 31) v2(IADD, vd, n, R(vd));
        if (s) v2(ASHR, vd, C(s), R(vd));
        v2(ASHR, 4, C(31), n); if (neg) v2(ISUB, vd, R(4), R(vd)); else v2(ISUB, vd, R(vd), R(4));
    }
    // vd = n - q * d with |q| <= qmax; clobbers v4, v6, v7. hi: vd + 1 may be overwritten too
    HD_STAGE void rem_const(const IrState& ir, uint32_t vd, bool hi, Src n, Src q, uint32_t d, uint32_t qmax) {
        uint32_t nd = 0u - d, a = (d >> 31) ? nd : d;
        if (qmax < (1u << 23) && a <= (1u << 23)) { v3(0x20A, vd, q, C(nd), n); return; }
        if (a == d && ((d - 1u) & (d - 2u)) == 0u) { uint32_t k = 0; while ((1u << k) < d - 1u) ++k; v3(0x246, 4, q, C(k), q); v2(ISUB, vd, n, R(4)); return; }
        if (!isv(n) || (n.e & 0xFFu) + 1u >= ir.max_reg) { mov(4, n); n = R(4); } // the addend is a register pair of which only the low half matters
        uint32_t nr = n.e & 0xFFu, qr = q.e & 0xFFu;
        if (hi && !(nr + 2u > vd && nr < vd + 2u) && !(qr + 1u > vd && qr < vd + 2u)) { mad64(q, C(nd), n, false, vd); return; }
        mad64(q, C(nd), n, false); mov(vd, R(6));
    }
    HD_STAGE void idiv_const(const IrState& ir, uint32_t vd, bool hi, Src n, uint32_t nv, uint32_t c, bool sgn, bool rem) {
        uint32_t nmax = ir.umax(nv); bool neg = sgn && (c >> 31); uint32_t d = neg ? 0u - c : c;
        if (isc(n)) { mov(5, n); n = R(5); }
        if (sgn && nmax > 0x7FFFFFFFu) {
            if (rem && d == 1u) { mov_c(vd, 0); return; }
            uint32_t q = rem && hi ? 6u : vd; sdiv_const(q, n, d, neg && !rem); if (rem) rem_const(ir, vd, hi, n, R(q), d, 0x80000000u / d); return;
        }
        if (rem && !(d & (d - 1u))) { v2(AND, vd, C(d - 1u), n); return; }
        if (rem && nmax < d) { mov(vd, n); return; }
        uint32_t q = rem && hi ? 6u : vd; udiv_const(q, n, d, nmax);
        if (rem) rem_const(ir, vd, hi, n, R(q), d, nmax / d); else if (neg) v2(ISUB, vd, C(0), R(vd));
    }
    HD_STAGE void emit_idiv(uint32_t vd, Src a, Src b, bool sgn, bool rem) {
        if (!sgn) { mov(4, a); mov(5, b); udiv_core(vd, rem); return; }
        mov(4, a); mov(5, b);
        if (!rem) { v2(XOR, 1, R(4), R(5)); cmp(0x44, 91, C(0), R(1)); } else cmp(0x44, 91, C(0), R(4));
        v2(ASHR, 2, C(31), R(4)); v2(XOR, 4, R(4), R(2)); v2(ISUB, 4, R(4), R(2));
        v2(ASHR, 2, C(31), R(5)); v2(XOR, 5, R(5), R(2)); v2(ISUB, 5, R(5), R(2));
        udiv_core(vd, rem);
        v2(ISUB, 1, C(0), R(vd)); csel(vd, R(vd), R(1), 91);
    }
    HD_STAGE void emit_div64(uint32_t dlo, uint32_t dhi, Src al, Src ah, Src bl, Src bh, bool sgn, bool rem) {
        mov(4, al); mov(5, ah); mov(6, bl); mov(7, bh);
        if (sgn) {
            if (!rem) { v2(XOR, 1, R(5), R(7)); cmp(0x44, 91, C(0), R(1)); } else cmp(0x44, 91, C(0), R(5));
            cmp(0x44, 90, C(0), R(5)); sub64_v(1, 2, C(0), C(0), R(4), R(5)); csel(4, R(4), R(1), 90); csel(5, R(5), R(2), 90);
            cmp(0x44, 90, C(0), R(7)); sub64_v(1, 2, C(0), C(0), R(6), R(7)); csel(6, R(6), R(1), 90); csel(7, R(7), R(2), 90);
        }
        mov_c(1, 0); mov_c(2, 0); s_mov(90, 0xC0u); // 64 iterations
        settle(); touch_s(90); uint32_t lp = len; join();
        v3(0x300, 4, R(4), R(4), N(), 0x6A00u, 0, 0x6A); v3(0x120, 5, R(5), R(5), SG(0x6A), 0x6A00u, 0, 0x6A);
        v3(0x120, 1, R(1), R(1), SG(0x6A), 0x6A00u, 0, 0x6A); v3(0x120, 2, R(2), R(2), SG(0x6A), is_r2() ? 0x7D00u : 0x7C00u);
        v3(0x301, dlo, R(1), R(6), N(), 0x6A00u, 0, 0x6A); v3(0x121, dhi, R(2), R(7), SG(0x6A), 0x6A00u, 0, 0x6A);
        csel(1, R(dlo), R(1), 0x6A); csel(2, R(dhi), R(2), 0x6A);
        v2(OR, dlo, C(1), R(4)); csel(4, R(dlo), R(4), 0x6A);
        touch_s(90); wr_s(90); i1(0x80DA815Au); // s_sub_u32 s90, s90, 1
        touch_s(90); i1(0xBF07805Au); // s_cmp_lg_u32 s90, 0
        settle(); patch_br(s_br(0), lp); join();
        if (rem) { mov(dlo, R(1)); mov(dhi, R(2)); } else { mov(dlo, R(4)); mov(dhi, R(5)); }
        if (sgn) { sub64_v(1, 2, C(0), C(0), R(dlo), R(dhi)); csel(dlo, R(dlo), R(1), 91); csel(dhi, R(dhi), R(2), 91); }
    }

    HD_FAST const Inst* fused(const IrState& ir, uint32_t v) const { return v < ir.nval && ir.val[v].kind == V_INST && ir.is_skipped(ir.val[v].lo) && !ir.val[v].sreg ? &ir.inst[ir.val[v].lo] : nullptr; }

    // ---- DXIL intrinsics ----
    HD_FAST void bool_out(uint32_t vd, uint32_t m) { csel(vd, C(0), C(1), m); }
    HD_STAGE void fail(IrState& ir, uint32_t det) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = det; }
    HD_FAST bool is_buf(const Hdl& h) const { return h.kind == dxil::RK_RAW || h.kind == dxil::RK_STRUCT || h.kind == dxil::RK_TYPED; }

    HD_STAGE void emit_mem(IrState& ir, const Inst& in, uint32_t op, uint32_t vd) {
        int32_t hi = in.n >= 2 ? ir.find_hdl(ir.iop(in, 1)) : -1; bool is_cb = op == dxil::OP_CBUF_LEGACY;
        uint32_t need = is_cb ? 3u : ((op == dxil::OP_BUF_LOAD || op == dxil::OP_RAW_LOAD) ? 4u : ((op == dxil::OP_BUF_STORE || op == dxil::OP_RAW_STORE) ? 9u : 7u));
        if (hi < 0 || in.n < need) { fail(ir, op); return; }
        const Hdl& h = ir.hdl[hi]; if (!is_cb && !is_buf(h)) { fail(ir, op); return; }
        if (is_cb || op == dxil::OP_BUF_LOAD || op == dxil::OP_RAW_LOAD) {
            int32_t ai = ir.find_agg(in.vid); if (ai < 0) { fail(ir, op); return; }
            if (ir.is_hoistable_cb(in, 0x80000u)) return;
            const Agg& ag = ir.agg[ai]; if (ag.c[4]) { fail(ir, op); return; }
            bool any_c = false; for (uint32_t k = 0; k < 4; ++k) any_c |= ag.c[k] != 0; if (!any_c) return;
            Addr a = is_cb ? buf_addr(ir, h, ir.iop(in, 2), 0xFFFFFFFFu, 16, 16) : elem_addr(ir, h, ir.iop(in, 2), ir.iop(in, 3), 32);
            for (uint32_t k = 0; k < 4;) {
                if (!ag.c[k]) { ++k; continue; }
                if (ag.ch[k]) { g_mem(false, 1, ag.c[k], a, k * 8u); ++k; continue; }
                uint32_t n = 1; while (k + n < 4u && ag.c[k + n] == ag.c[k] + n && !ag.ch[k + n]) ++n;
                g_mem(false, n - 1u, ag.c[k], a, k * 4u); k += n;
            }
            return;
        }
        if (op == dxil::OP_BUF_STORE || op == dxil::OP_RAW_STORE) {
            uint32_t m = ir.cint(ir.iop(in, 8)), r0 = in.fmf; bool b64 = ir.is_64(ir.val[ir.iop(in, 4)].ty);
            if (r0) for (uint32_t k = 0; k < 4; ++k) if (m & (1u << k)) mov(r0 + k, src(ir, ir.iop(in, 4 + k)));
            Addr a = elem_addr(ir, h, ir.iop(in, 2), ir.iop(in, 3), 32);
            for (uint32_t k = 0; k < 4;) {
                if (!(m & (1u << k))) { ++k; continue; }
                uint32_t v = ir.iop(in, 4 + k);
                if (b64) {
                    Src lo = src(ir, v), hi_ = srch(ir, v); uint32_t r = lo.e & 0xFFu;
                    if (!isv(lo) || !isv(hi_) || (hi_.e & 0xFFu) != r + 1u) { r = a.va == 6u ? 1u : 6u; mov(r, lo); mov(r + 1u, hi_); }
                    g_mem(true, 1, r, a, k * 8u); ++k; continue;
                }
                uint32_t r, n = 1;
                if (r0) { r = r0 + k; while (k + n < 4u && (m & (1u << (k + n)))) ++n; }
                else {
                    Src s = src(ir, v); if (isv(s)) r = s.e & 0xFFu; else { r = 1; mov(1, s); }
                    while (r > 2u && k + n < 4u && (m & (1u << (k + n))) && src(ir, ir.iop(in, 4 + k + n)).e == (0x100u | (r + n))) ++n;
                }
                g_mem(true, n - 1u, r, a, k * 4u); k += n;
            }
            return;
        }
        bool b64 = ir.is_64(in.ty), cas = op == dxil::OP_CMPXCHG; if (!ir.use_cnt[in.vid]) vd = 0;
        uint32_t aop = cas ? 0u : ir.cint(ir.iop(in, 2)); if (aop >= 9u) { fail(ir, op); return; }
        Addr a = elem_addr(ir, h, ir.iop(in, cas ? 2 : 3), ir.iop(in, cas ? 3 : 4), 8);
        if (cas) {
            uint32_t nv = ir.iop(in, 6), cv = ir.iop(in, 5);
            if (!b64 && a.va != 6u) { mov(6, src(ir, nv)); mov(7, src(ir, cv)); g_atomic(0, vd, a, 6, true, false); return; }
            if (!b64) { mov(4, src(ir, nv)); mov(5, src(ir, cv)); g_atomic(0, vd, a, 4, true, false); return; }
            if (a.va >= 4u && a.va < 8u) { uint32_t o = a.va; mov(1, R(o)); if (!a.sa) mov(2, R(o + 1)); a.va = 1; }
            mov(4, src(ir, nv)); mov(5, srch(ir, nv)); mov(6, src(ir, cv)); mov(7, srch(ir, cv)); g_atomic(0, vd, a, 4, true, true); return;
        }
        Src v = src(ir, ir.iop(in, 6));
        if (b64) { uint32_t t = a.va == 6u ? 1u : 6u; mov(t, v); mov(t + 1u, srch(ir, ir.iop(in, 6))); g_atomic(aop, vd, a, t, false, true); return; }
        uint32_t r = 1; if (isv(v)) r = v.e & 0xFFu; else mov(1, v);
        g_atomic(aop, vd, a, r, false, false);
    }

    HD_STAGE void emit_call(IrState& ir, const Inst& in) {
        if (!in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) { fail(ir, 0xF000u | in.fn); return; }
        uint32_t op = ir.cint(ir.iop(in, 0)), vd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0;
        switch (op) {
            case dxil::OP_CREATE_HANDLE: case dxil::OP_CREATE_HDL_BIND: case dxil::OP_ANNOTATE_HDL: return; // resolved in bind_all()
            case dxil::OP_CREATE_HDL_HEAP: fail(ir, op); return;
            case dxil::OP_CBUF_LEGACY: case dxil::OP_BUF_LOAD: case dxil::OP_RAW_LOAD: case dxil::OP_BUF_STORE: case dxil::OP_RAW_STORE: case dxil::OP_ATOMIC: case dxil::OP_CMPXCHG:
                emit_mem(ir, in, op, vd); return;
            default: break;
        }
        if (ir.is_64(in.ty) || (in.n >= 2 && ir.is_64(ir.val[ir.iop(in, 1)].ty))) { fail(ir, op); return; }
        if (in.vid != 0xFFFFu && !vd) { if (!ir.val[in.vid].sreg) fail(ir, op); return; }
        auto A = [&](uint32_t k) { return src(ir, ir.iop(in, k)); };
        auto V = [&](uint32_t k, uint32_t t) { Src s = A(k); if (isv(s)) return s; mov(t, s); return R(t); };
        if (op >= dxil::OP_EXP && op <= dxil::OP_FBSHI && op != dxil::OP_CNTB) {
            static constexpr uint8_t U1[14] = {0xA5,0x20,0xA7,0xB3,0xAE,0x23,0x24,0x22,0x21,0x38,0,0x3A,0x39,0x3B};
            uint8_t enc = U1[op - dxil::OP_EXP]; v1(enc & 0x7Fu, vd, A(1), (enc & 0x80u) != 0); return;
        }
        switch (op) {
            case dxil::OP_TID:  { if (vd == 3u) break; uint32_t c = ir.cint(ir.iop(in, 1)); tid(ir, vd, c < 3u ? c : 0u); break; }
            case dxil::OP_GTID: { uint32_t c = ir.cint(ir.iop(in, 1)); c = c < 3u ? c : 0u; gtid(vd, c, ir.nt[c]); break; }
            case dxil::OP_FTID: ftid(ir, vd); break;
            case dxil::OP_BARRIER: {
                uint32_t mode = in.n >= 2 ? ir.cint(ir.iop(in, 1)) : 0u;
                if (!mode || (mode & ~0xFu)) { fail(ir, op); return; }
                settle(); if (ds_out) wait_ds(); wait_vs(); wait_vm();
                if (mode & 1u) { if (is_r4()) { i1(0xBE804EC1u); i1(0xBF94FFFFu); } else i1(is_r2() ? 0xBF8A0000u : 0xBFBD0000u); }
                if (mode & 6u) { if (is_r4()) { w(0xEE0AC07Cu); w(0x00080000u); w(0u); ic++; } else i2(is_r2() ? 0xE1C40000u : 0xE0AC0000u, 0u); }
                join(); break;
            }
            case dxil::OP_FABS: v2(AND, vd, C(0x7FFFFFFFu), A(1)); break;
            case dxil::OP_SAT:  if (const Inst* f = fused(ir, ir.iop(in, 1))) { clampf = true; emit_binop(ir, *f, vd); clampf = false; } else v3(0x100u + vop2_code(FMAX), vd, C(0), A(1), N(), 0x8000u); break;
            case dxil::OP_SIN: case dxil::OP_COS: v2(FMUL, 1, C(0x3E22F983u), V(1, 1)); v1(0x20u, 1, R(1)); v1(op == dxil::OP_SIN ? 0x35u : 0x36u, vd, R(1), true); break;
            case dxil::OP_TAN:  v2(FMUL, 1, C(0x3E22F983u), V(1, 1)); v1(0x20u, 1, R(1)); v1(0x36, 7, R(1), true); v1(0x35, 6, R(1), true); v1(0x2A, 7, R(7), true); v2(FMUL, vd, R(6), R(7)); break;
            case dxil::OP_ATAN: emit_atan(vd, V(1, 4).e & 0xFFu); break;
            case dxil::OP_ASIN: case dxil::OP_ACOS: {
                Src a = V(1, 1); v2(FMUL, 6, a, a); v2(FSUB, 6, C(0x3F800000u), R(6)); v2(FMAX, 6, C(0x2B8CBCCCu), R(6)); v1(0x2E, 6, R(6), true); v2(FMUL, 4, a, R(6));
                if (op == dxil::OP_ASIN) emit_atan(vd, 4); else { emit_atan(4, 4); v2(FSUB, vd, C(0x3FC90FDBu), R(4)); }
                break;
            }
            case dxil::OP_CNTB: v3(0x31E, vd, A(1), C(0), N()); break;
            case dxil::OP_FMIN: case dxil::OP_FMAX: case dxil::OP_IMIN: case dxil::OP_IMAX: case dxil::OP_UMIN: case dxil::OP_UMAX: {
                for (uint32_t k = 1; k < 3u; ++k) if (const Inst* f = fused(ir, ir.iop(in, k))) {
                    uint32_t io = ir.cint(ir.iop(*f, 0)), code = IrState::minmax3_op(op, io); Src x = src(ir, ir.iop(*f, 1)), y = src(ir, ir.iop(*f, 2)), z = A(3u - k);
                    if (is_r2() && ((op ^ io) & 1u)) { code = 0x21Fu + ((op - dxil::OP_FMAX) >> 1); if (isc(x)) { Src t = x; x = y; y = t; } } // v_med3
                    if (z.e == 0xFFu) { if (x.e == 0xFFu && x.lit != z.lit) x = K(x); if (y.e == 0xFFu && y.lit != z.lit) y = K(y); }
                    v3(code, vd, x, y, z); return;
                }
                static constexpr uint8_t M[6] = {0x10, 0x0F, 0x12, 0x11, 0x14, 0x13}; v2(M[op - dxil::OP_FMAX], vd, A(1), A(2)); break;
            }
            case dxil::OP_FMAD: case dxil::OP_FMA: fma(vd, A(1), A(2), A(3)); break;
            case dxil::OP_IMAD: case dxil::OP_UMAD: mul_lo(4, A(1), A(2)); v2(IADD, vd, A(3), R(4)); break;
            case dxil::OP_DOT2: case dxil::OP_DOT3: case dxil::OP_DOT4: {
                uint32_t n = op - dxil::OP_DOT2 + 2u; v2(FMUL, vd, A(1), A(1 + n));
                for (uint32_t i = 1; i < n; ++i) fma(vd, A(1 + i), A(1 + n + i), R(vd));
                break;
            }
            case dxil::OP_ISNAN: cmp(0x18, 0x6A, V(1, 1), V(1, 1)); bool_out(vd, 0x6A); break;
            case dxil::OP_ISINF: case dxil::OP_ISFIN: v2(AND, 4, C(0x7FFFFFFFu), A(1)); cmp(op == dxil::OP_ISINF ? 0x4Au : 0x4Cu, 0x6A, C(0x7F800000u), R(4)); bool_out(vd, 0x6A); break;
            case dxil::OP_BFI: { // dst = bfi(((1 << width) - 1) << offset, value << offset, base)
                v3(0x31Du, 4, A(1), A(2), N()); v2(LSHL, 6, A(2), A(3)); v3(0x212, vd, R(4), R(6), A(4)); break;
            }
            case dxil::OP_IBFE: case dxil::OP_UBFE: v3(op == dxil::OP_IBFE ? 0x211u : 0x210u, vd, A(3), A(2), A(1)); break;
            case dxil::OP_F32_TO_F16: v1(0x0A, 4, A(1)); v2(AND, vd, C(0xFFFFu), R(4)); break;
            case dxil::OP_F16_TO_F32: v1(0x0B, vd, A(1)); break;
            default: fail(ir, op); break;
        }
    }

    // ---- LDS / alloca / constant globals ----
    // Byte address of pointer `pvid` into a VGPR; false for constant globals (address space 0)
    HD_STAGE bool ptr_addr(const IrState& ir, uint32_t pvid, uint32_t& va, uint32_t& cg, uint32_t& coff) {
        cg = 0xFFFFu; coff = 0; va = 6; if (pvid >= ir.nval) return false;
        const Val& pv = ir.val[pvid];
        if (pv.kind == V_GLOB) { if (!pv.extra) { cg = pvid; return false; } mov_c(6, pv.lo); return true; }
        if (pv.kind == V_CADDR) { coff = pv.lo; if (!pv.extra) { cg = pv.hi; return false; } mov_c(6, pv.lo); return true; }
        if (pv.kind == V_INST) {
            const Inst& pi = ir.inst[pv.lo];
            if (pi.kind == I_ALLOCA) { ftid(ir, 6); v3(0x20B, 6, R(6), C(ir.alloca_bytes), C(((ir.lds_bytes + 7u) & ~7u) + pi.fn)); return true; }
            if (pi.kind == I_GEP && pi.fn == 0) {
                uint32_t bv = ir.iop(pi, 0); cg = (bv < ir.nval && ir.val[bv].kind == V_CADDR) ? ir.val[bv].hi : bv; coff = ir.iop(pi, 3);
                if (pi.n >= 2 && ir.is_const(ir.iop(pi, 1))) coff += ir.cint(ir.iop(pi, 1)) * ir.iop(pi, 2);
                else if (pi.n >= 2) { mul_imm(6, src(ir, ir.iop(pi, 1)), ir.iop(pi, 2)); if (coff) v2(IADD, 6, C(coff), R(6)); coff = 0xFFFFFFFFu; }
                return false;
            }
        }
        va = pv.reg; return true;
    }

    HD_STAGE void emit_bin64(IrState& ir, const Inst& in, uint32_t vd) {
        uint32_t vh = ir.val[in.vid].reg_hi, b = ir.iop(in, 1); Src al = src(ir, ir.iop(in, 0)), ah = srch(ir, ir.iop(in, 0)), bl = src(ir, b), bh = srch(ir, b);
        if (in.op == 0) add64_v(vd, vh, al, ah, bl, bh);
        else if (in.op == 1) sub64_v(vd, vh, al, ah, bl, bh);
        else if (in.op == 2) {
            mul_lo(4, al, bl); mul_hi(5, al, bl); mul_lo(6, al, bh); mul_lo(7, ah, bl); v3(0x255, vh, R(5), R(6), R(7)); mov(vd, R(4));
        } else if (in.op >= 3 && in.op <= 6) emit_div64(vd, vh, al, ah, bl, bh, in.op == 4 || in.op == 6, in.op >= 5);
        else if (in.op >= 10 && in.op <= 12) { v2(AND + in.op - 10u, vd, al, bl); v2(AND + in.op - 10u, vh, ah, bh); }
        else if (in.op >= 7 && in.op <= 9) {
            if (!ir.is_const(b)) { fail(ir, in.op); return; }
            uint32_t sh = ir.cint(b) & 63u, sr = in.op == 9 ? uint32_t(ASHR) : uint32_t(LSHR);
            if (!sh) { mov(vd, al); mov(vh, ah); }
            else if (in.op == 7) {
                if (sh >= 32) { v2(LSHL, vh, C(sh - 32), al); mov_c(vd, 0); }
                else { v2(LSHR, 4, C(32 - sh), al); v3(0x256, vh, ah, C(sh), R(4)); v2(LSHL, vd, C(sh), al); }
            } else if (sh >= 32) { v2(sr, vd, C(sh - 32), ah); if (in.op == 9) v2(ASHR, vh, C(31), ah); else mov_c(vh, 0); }
            else { v2(LSHR, 4, C(sh), al); v3(0x256, vd, ah, C(32 - sh), R(4)); v2(sr, vh, C(sh), ah); }
        } else fail(ir, in.op);
    }

    HD_FAST uint32_t mask_src(const IrState& ir, uint32_t v, uint32_t t) { // i1 operand as a scalar lane mask
        if (ir.is_const(v)) return ir.cint(v) ? 0x7Eu : 0x80u;
        if (ir.val[v].sreg) return ir.val[v].sreg;
        cmp(0x4D, t, C(0), R(ir.val[v].reg)); return t;
    }

    HD_STAGE void emit_binop(IrState& ir, const Inst& in, uint32_t vd) {
        if (ir.is_i64(in.ty)) { emit_bin64(ir, in, vd); return; }
        if (in.op == 14) { Src x = src(ir, ir.iop(in, 0)); v3(0x216, vd, x, x, C(32u - ir.cint(ir.iop(in, 1)))); return; } // v_alignbit: rotate
        uint32_t ia = ir.iop(in, 0), ib = ir.iop(in, 1);
        auto ab = [&](uint32_t& v) -> uint32_t { const Inst* f = ir.is_f(in.ty) ? fused(ir, v) : nullptr; if (!f || !ir.is_dxop(*f, dxil::OP_FABS)) return 0u; v = ir.iop(*f, 1); return 1u; };
        for (uint32_t side = 0; side < 2; ++side) {
            uint32_t mv = ir.iop(in, side); if (mv >= ir.nval || ir.val[mv].kind != V_INST || !ir.is_skipped(ir.val[mv].lo) || ir.val[mv].sreg) continue;
            const Inst& fm = ir.inst[ir.val[mv].lo]; if (fm.kind != I_BINOP) continue;
            uint32_t va = ir.iop(fm, 0), vb = ir.iop(fm, 1), vc = ir.iop(in, 1 - side), m = ab(va); m |= ab(vb) << 1; m |= ab(vc) << 2;
            Src a = src(ir, va), b = src(ir, vb), c = src(ir, vc);
            if (ir.is_f(in.ty)) fma(vd, a, b, c, in.op == 1 ? (side == 0 ? 2u : 1u) : 0u, m);
            else if (in.op == 0 && fm.op == 2) mad_lo(ir, vd, ir.val[in.vid].reg_hi != 0, a, b, c, ir.is_u24(fm));
            else v3(IrState::fuse_op(in.op, fm.op), vd, a, b, c);
            return;
        }
        if (ir.is_b(in.ty) && in.op >= 10 && in.op <= 12 && (ir.val[in.vid].sreg || ir.val[ia].sreg || ir.val[ib].sreg)) {
            uint32_t d = ir.val[in.vid].sreg, a = mask_src(ir, ia, 90), b = mask_src(ir, ib, 91);
            sop2(in.op == 10 ? S_AND : (in.op == 11 ? S_OR : S_XOR), d ? d : 90u, a, b); if (!d) bool_out(vd, 90); return;
        }
        uint32_t m = ab(ia); m |= ab(ib) << 1; Src a = src(ir, ia), b = src(ir, ib);
        if (m) { v3(0x100u + vop2_code(in.op == 0 ? FADD : (in.op == 1 ? FSUB : FMUL)), vd, a, b, N(), (clampf ? 0x8000u : 0u) | m << 8); return; }
        if (ir.is_f(in.ty)) {
            if (in.op == 0) v2(FADD, vd, a, b);
            else if (in.op == 1) v2(FSUB, vd, a, b);
            else if (in.op == 2) v2(FMUL, vd, a, b);
            else if (in.op == 3 || in.op == 4) {
                if (in.fmf & 1u) { // D3D permits a / b = a * (1 / b)
                    bool one = isc(a) && cval(a) == 0x3F800000u; v1(0x2A, one ? vd : 6u, b, true); if (!one) v2(FMUL, vd, a, R(6)); return;
                }
                mov(4, a); mov(5, b); v1(0x2A, 6, R(5), true);
                fma(7, R(5), R(6), C(0x40000000u), 1); v2(FMUL, 6, R(6), R(7)); v2(FMUL, 6, R(4), R(6)); v3(0x227, vd, R(6), R(5), R(4));
            } else fail(ir, in.op);
            return;
        }
        switch (in.op) {
            case 0: v2(IADD, vd, a, b); break;
            case 1: v2(ISUB, vd, a, b); break;
            case 2: if (isc(b)) mul_imm(vd, a, cval(b)); else mul_lo(vd, a, b); break;
            case 13: { const Inst& qi = ir.inst[ir.val[ib].lo]; uint32_t c = ir.cint(ir.iop(qi, 1)); rem_const(ir, vd, ir.val[in.vid].reg_hi != 0, a, b, c, qi.op == 4 && ir.umax(ia) > 0x7FFFFFFFu ? 0x80000000u / ((c >> 31) ? 0u - c : c) : ir.umax(ia) / ((qi.op == 4 && (c >> 31)) ? 0u - c : c)); break; }
            case 3: case 4: case 5: case 6: if (isc(b) && cval(b)) { idiv_const(ir, vd, ir.val[in.vid].reg_hi != 0, a, ia, cval(b), in.op == 4 || in.op == 6, in.op >= 5); break; } emit_idiv(vd, a, b, in.op == 4 || in.op == 6, in.op >= 5); break;
            case 7: case 8: case 9: v2(LSHL + in.op - 7u, vd, b, a); break;
            case 10: case 11: case 12: v2(AND + in.op - 10u, vd, a, b); break;
            default: fail(ir, in.op); break;
        }
    }

    HD_STAGE void emit_cast(IrState& ir, const Inst& in, uint32_t vd) {
        uint32_t sv = ir.iop(in, 0), m = ir.is_const(sv) ? 0u : ir.val[sv].sreg; uint16_t sty = ir.val[sv].ty; Src s = src(ir, sv);
        bool sb = ir.is_b(sty), db = ir.is_b(in.ty), s64 = ir.is_64(sty), d64 = ir.is_64(in.ty); uint32_t vh = ir.val[in.vid].reg_hi;
        if (sb && m && (in.op == 1 || in.op == 2 || in.op == 5)) { csel(vd, C(0), C(in.op == 1 ? 1u : (in.op == 2 ? 0xFFFFFFFFu : 0x3F800000u)), m); return; }
        if (in.op == 0) { if (db) v2(AND, vd, C(1), s); else mov(vd, s); }
        else if (in.op == 1) { mov(vd, s); if (d64) mov_c(vh, 0); }
        else if (in.op == 2) { if (sb) v2(ISUB, vd, C(0), s); else mov(vd, s); if (d64) v2(ASHR, vh, C(31), R(vd)); }
        else if (in.op >= 3 && in.op <= 6 && !s64 && !d64) { static constexpr uint8_t CV[4] = {0x07, 0x08, 0x06, 0x05}; v1(CV[in.op - 3], vd, s); }
        else if (in.op == 11 && s64 == d64) { mov(vd, s); if (d64) mov(vh, srch(ir, sv)); }
        else fail(ir, in.op);
    }

    HD_STAGE void emit_cmp(IrState& ir, const Inst& in, uint32_t vd) {
        static constexpr uint8_t FC[16] = {0x10,0x12,0x14,0x16,0x11,0x13,0x15,0x17,0x18,0x1A,0x1C,0x1E,0x19,0x1B,0x1D,0x1F}, IC[10] = {0x4A,0x4D,0x4C,0x4E,0x49,0x4B,0x44,0x46,0x41,0x43};
        uint32_t ia = ir.iop(in, 0), ib = ir.iop(in, 1), m = ir.val[in.vid].sreg, d = m ? m : 0x6Au; Src a = src(ir, ia), b = src(ir, ib);
        if (!(in.op < 16u || (in.op >= 32u && in.op <= 41u))) { fail(ir, in.op); return; }
        if (ir.is_64(ir.val[ia].ty)) {
            if (in.op < 32u) { fail(ir, in.op); return; }
            Src ah = srch(ir, ia), bh = srch(ir, ib);
            if (in.op <= 33u) { uint32_t c = in.op == 32u ? 0x4Au : 0x4Du; cmp(c, 90, ah, bh); cmp(c, 91, a, b); sop2(in.op == 32u ? S_AND : S_OR, d, 90, 91); }
            else {
                static constexpr uint8_t HI_C[8] = {0x4C,0x4C,0x49,0x49,0x44,0x44,0x41,0x41}, LO_C[8] = {0x4C,0x4E,0x49,0x4B,0x4C,0x4E,0x49,0x4B};
                cmp(0x4A, 90, ah, bh); cmp(LO_C[in.op - 34u], 91, a, b); sop2(S_AND, 90, 90, 91); cmp(HI_C[in.op - 34u], 91, ah, bh); sop2(S_OR, d, 90, 91);
            }
        } else cmp(in.op < 16u ? FC[in.op] : IC[in.op - 32u], d, a, b);
        if (!m) bool_out(vd, 0x6A);
    }

    HD_STAGE void emit_inst(IrState& ir, uint32_t ii) {
        if (ir.is_skipped(ii)) return;
        const Inst& in = ir.inst[ii]; uint32_t vd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0;
        uint32_t va = 6, cg = 0, coff = 0; bool b64 = ir.is_64(in.ty);
        switch (in.kind) {
            case I_BINOP: emit_binop(ir, in, vd); break;
            case I_CAST:  emit_cast(ir, in, vd); break;
            case I_CMP:   emit_cmp(ir, in, vd); break;
            case I_SEL: {
                uint32_t cv = ir.iop(in, 0), t = ir.iop(in, 1), f = ir.iop(in, 2), m = 0x6Au;
                if (ir.is_const(cv)) { uint32_t v = ir.cint(cv) ? t : f; mov(vd, src(ir, v)); if (b64) mov(ir.val[in.vid].reg_hi, srch(ir, v)); break; }
                if (ir.val[cv].sreg) m = ir.val[cv].sreg; else cmp(0x4D, 0x6A, C(0), R(ir.val[cv].reg));
                csel(vd, src(ir, f), src(ir, t), m); if (b64) csel(ir.val[in.vid].reg_hi, srch(ir, f), srch(ir, t), m);
                break;
            }
            case I_GEP: {
                if (in.fn == 0) break;
                uint32_t foff = ir.iop(in, 3), bv = ir.iop(in, 0); Src base = R(6);
                if (bv < ir.nval && (ir.val[bv].kind == V_GLOB || ir.val[bv].kind == V_CADDR)) { foff += ir.val[bv].lo; base = C(foff); foff = 0; }
                else { ptr_addr(ir, bv, va, cg, coff); base = R(va); }
                if (in.n >= 2) {
                    uint32_t str = ir.iop(in, 2); Src iv = src(ir, ir.iop(in, 1)); Src o = base; if (foff && isc(o)) { o = C(cval(o) + foff); foff = 0; }
                    uint32_t k = 0; while ((1u << k) < str && k < 31u) k++;
                    if ((1u << k) == str && !isc(iv)) v3(0x246, vd, iv, C(k), o); else { mul_imm(4, iv, str); v2(IADD, vd, o, R(4)); }
                    if (foff) v2(IADD, vd, C(foff), R(vd));
                } else if (foff) v2(IADD, vd, C(foff), base); else mov(vd, base);
                break;
            }
            case I_LOAD:
                if (ptr_addr(ir, ir.iop(in, 0), va, cg, coff)) { ds(0xD8, vd, va, 0, 0, b64, false, false); break; }
                if (b64 || cg >= ir.nval || ir.val[cg].kind != V_GLOB) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                if (coff != 0xFFFFFFFFu) {
                    uint32_t init_v = ir.val[cg].lo, idx = coff >> 2, x = 0;
                    if (init_v < ir.nval && ir.val[init_v].kind == V_CDATA && idx < ir.val[init_v].hi) x = ir.cpool[ir.val[init_v].lo + idx];
                    else if (init_v < ir.nval && ir.val[init_v].kind == V_CAGG && idx < ir.val[init_v].hi) x = ir.cbits(ir.cpool[ir.val[init_v].lo + idx]);
                    mov_c(vd, x);
                } else {
                    if (cglob_fix_n >= 64u) { st = GPUSC_ERR_OUT_OF_SCRATCH; break; }
                    wr_s(90); wr_s(91); i1((is_r2() ? 0xBE801F00u : 0xBE804700u) | (90u << 16)); // s_getpc_b64 s[90:91]
                    cglob_pc[cglob_fix_n] = len; cglob_fix_off[cglob_fix_n] = cg;
                    v2(IADD, 6, C(0x12345678u), R(6)); prev_end = 0xFFFFFFFFu; cglob_lit[cglob_fix_n++] = len - 1u;
                    g_mem(false, 0, vd, Addr{6, 90, 0}, 0);
                }
                break;
            case I_STORE: case I_RMW: {
                if ((in.kind == I_RMW && (in.op == 4u || in.op >= 11u)) || !ptr_addr(ir, ir.iop(in, 0), va, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                Src v = src(ir, ir.iop(in, 1)); uint32_t r = v.e & 0xFFu;
                if (b64) { Src vh = srch(ir, ir.iop(in, 1)); if (!isv(v) || !isv(vh) || (vh.e & 0xFFu) != r + 1u) { r = 1; mov(1, v); mov(2, vh); } }
                else if (!isv(v)) { r = 1; mov(1, v); }
                if (in.kind == I_STORE) { ds(0x34, 0, va, r, 0, b64, true, false); break; }
                // LLVM RMW: 0=xchg, 1=add, 2=sub, 3=and, 5=or, 6=xor, 7=max, 8=min, 9=umax, 10=umin
                static constexpr uint8_t OP[11] = {0xB4, 0x80, 0x84, 0xA4, 0, 0xA8, 0xAC, 0x98, 0x94, 0xA0, 0x9C};
                bool rtn = ir.use_cnt[in.vid] || in.op == 0; ds(OP[in.op] - (rtn ? 0u : 0x80u), rtn ? (ir.use_cnt[in.vid] ? vd : 1u) : 0u, va, r, 0, b64, true, false);
                break;
            }
            case I_CMPXCHG: {
                if (!ptr_addr(ir, ir.iop(in, 0), va, cg, coff)) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                int32_t ai = ir.find_agg(in.vid); uint32_t old_r = (ai >= 0 && ir.agg[ai].c[0]) ? ir.agg[ai].c[0] : 1u, ok_r = ai >= 0 ? ir.agg[ai].c[1] : 0u;
                uint32_t c = ir.iop(in, 1), n = ir.iop(in, 2), rc = 4, rn = 7;
                if (b64) { mov(4, src(ir, c)); mov(5, srch(ir, c)); mov(1, src(ir, n)); mov(2, srch(ir, n)); rn = 1; if (old_r == 1u) old_r = 6; }
                else { mov(4, src(ir, c)); mov(7, src(ir, n)); }
                // RDNA2 ds_cmpst_rtn: data0=cmp, data1=new; RDNA3/4 ds_cmpstore_rtn: data0=new, data1=cmp
                ds(0xC0, old_r, va, is_r2() ? rc : rn, is_r2() ? rn : rc, b64, true, true);
                if (ok_r && b64) { cmp(0x4A, 90, R(old_r), R(4)); cmp(0x4A, 91, R(old_r + 1u), R(5)); sop2(S_AND, 90, 90, 91); bool_out(ok_r, 90); }
                else if (ok_r) { cmp(0x4A, 0x6A, R(old_r), R(4)); bool_out(ok_r, 0x6A); }
                break;
            }
            case I_CALL: emit_call(ir, in); break;
            case I_ALLOCA: case I_EXTVAL: case I_PHI: break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; break;
        }
    }

    // ---- control-flow plan ----
    HD_FAST const Inst& term(const IrState& ir, uint32_t i) const { const BB& b = ir.bb[ir.rpo[i]]; return ir.inst[b.first + b.n - 1u]; }
    HD_FAST bool is_dead(const IrState& ir, uint32_t i) const { const BB& b = ir.bb[ir.rpo[i]]; return b.n == 1u && (ir.inst[b.first].kind == I_RET || ir.inst[b.first].kind == I_UNREACH); }
    HD_FAST bool dominates(uint32_t a, uint32_t b) const { while (b > a && b != 0xFFFFu) b = idom[b]; return a == b; }
    // No back edge leaves [a, b) to a or anything before it
    HD_FAST bool no_cross(uint32_t a, uint32_t b) const { for (uint32_t x = a; x < b; ++x) if (mins[x] <= a) return false; return true; }
    // Every path that reaches b in this pass went through a first
    HD_FAST bool owns(uint32_t a, uint32_t b) const { for (uint32_t x = a + 1u; x <= b; ++x) if (!(cf[x] & CF_DEAD) && !dominates(a, x)) return false; return no_cross(a, b); }
    template <typename F> HD_FAST void for_succ(const IrState& ir, uint32_t i, F&& fn) const {
        const uint64_t* s = ir.succ[ir.rpo[i]]; uint64_t m[4] = {s[0], s[1], s[2], s[3]};
        for (uint32_t v = IrState::bs_pop_first(m); v != 0xFFFFFFFFu; v = IrState::bs_pop_first(m)) fn(uint32_t(rpos[v]));
    }

    // Recognise `for (i = const; i + step CMP bound; i += step)` with a lane-uniform trip count; the counter then lives in an SGPR
    HD_STAGE bool find_counter(IrState& ir, uint32_t h, uint32_t sreg) {
        uint32_t l = blast[h]; const Inst& t = term(ir, l); if (t.kind != I_BRC || ir.nctr >= 4u) return false;
        uint32_t p0 = rpos[ir.iop(t, 0)], p1 = rpos[ir.iop(t, 1)]; if ((p0 == h) == (p1 == h)) return false;
        uint32_t mb = ir.rpo[p0 == h ? p1 : p0], hb = ir.rpo[h], lb = ir.rpo[l];
        for (uint32_t i = h; i <= l; ++i) if ((i > h && minp[i] < h) || (bcnt[i] && blast[i] > l)) return false;
        uint32_t cv = ir.iop(t, 2); if (ir.is_const(cv) || ir.val[cv].kind != V_INST) return false;
        const Inst& c = ir.inst[ir.val[cv].lo]; if (c.kind != I_CMP || c.op < 32u || c.op > 41u || c.bb != lb) return false;
        uint32_t iv = ir.iop(c, 0), bv = ir.iop(c, 1); if (ir.is_const(iv) || ir.val[iv].kind != V_INST || ir.is_64(ir.val[iv].ty) || ir.is_b(ir.val[iv].ty)) return false;
        const Inst& inc = ir.inst[ir.val[iv].lo]; if (inc.kind != I_BINOP || inc.op != 0 || inc.bb != lb || !ir.is_const(ir.iop(inc, 1))) return false;
        uint32_t pv = ir.iop(inc, 0); if (ir.is_const(pv) || ir.val[pv].kind != V_INST) return false;
        const Inst& phi = ir.inst[ir.val[pv].lo]; if (phi.kind != I_PHI || phi.bb != hb) return false;
        if (!ir.is_const(bv) && (ir.val[bv].kind != V_INST || ir.cb_ext_off(ir.inst[ir.val[bv].lo], 0x80000u) == 0xFFFFFFFFu)) return false;
        uint32_t init = 0; bool have = false;
        for (uint32_t k = 0; k < phi.n; ++k) {
            uint32_t v = ir.phi_v(phi, k), pb = ir.phi_bb(phi, k); if (rpos[pb] == 0xFFFFu) continue;
            if (pb == lb) { if (v != iv) return false; continue; }
            if (!ir.is_const(v) || (have && ir.cbits(v) != init)) return false;
            init = ir.cbits(v); have = true;
        }
        if (!have) return false;
        bool ok = true;
        for (uint32_t i = 0; i < ir.ninst && ok; ++i) {
            const Inst& u = ir.inst[i]; uint32_t up = rpos[u.bb]; if (up == 0xFFFFu) continue;
            if (u.kind == I_PHI) for (uint32_t k = 0; k < u.n; ++k) {
                uint32_t v = ir.phi_v(u, k), pb = ir.phi_bb(u, k), pp = rpos[pb];
                if (v == pv && (pb == lb || pp < h || pp > l)) ok = false;
                if (v == iv && !(pb == lb && (i == ir.val[pv].lo || u.bb == mb))) ok = false;
                if (v == cv) ok = false;
            } else {
                ir.for_each_op(u, [&](uint32_t v) {
                    if (v == pv && (up < h || up > l)) ok = false;
                    if (v == iv && i != ir.val[cv].lo) ok = false;
                    if (v == cv && u.kind != I_BRC) ok = false;
                });
            }
        }
        if (!ok || inc.n < 2u) return false;
        // A handle indexed by the counter may be consumed elsewhere; leave that rare case alone
        ir.ctr[ir.nctr++] = {pv, iv, cv, bv, init, ir.cbits(ir.iop(inc, 1)), uint8_t(sreg), uint8_t(c.op - 32u), uint8_t(h), uint8_t(l)};
        return true;
    }
    HD_FAST int32_t ctr_at(const IrState& ir, uint32_t pos, bool latch) const { for (uint32_t c = 0; c < ir.nctr; ++c) if ((latch ? ir.ctr[c].latch : ir.ctr[c].hdr) == pos) return int32_t(c); return -1; }

    HD_STAGE void plan_cf(IrState& ir, bool counters) {
        uint32_t n = ir.rpo_n; nmask = sw_sel = 0; nsk = 0; cyc = false; ir.nctr = 0;
        for (uint32_t b = 0; b < ir.nbb; ++b) rpos[b] = 0xFFFFu;
        for (uint32_t i = 0; i < n; ++i) { rpos[ir.rpo[i]] = uint16_t(i); minp[i] = mins[i] = idom[i] = cov[i] = 0xFFFFu; maxp1[i] = fcnt[i] = bcnt[i] = blast[i] = maxs[i] = 0; cf[i] = mreg[i] = preg[i] = 0; body_pos[i] = hdr_pos[i] = 0; ac_sv[i][0] = 0xFFFFFFFFu; }
        idom[0] = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (i && is_dead(ir, i)) cf[i] |= CF_DEAD;
            const Inst& t = term(ir, i); if (t.kind == I_RET || t.kind == I_UNREACH) cf[i] |= CF_RET;
        }
        for (uint32_t i = 0; i < n; ++i) for_succ(ir, i, [&](uint32_t j) {
            if (cf[j] & CF_DEAD) { cf[i] |= CF_RET; return; }
            if (j < mins[i]) mins[i] = uint16_t(j);
            if (j > maxs[i]) maxs[i] = uint16_t(j);
            if (j <= i) { cyc = true; bcnt[j]++; if (i > blast[j]) blast[j] = uint16_t(i); cf[j] |= CF_LHDR; }
            else { fcnt[j]++; maxp1[j] = uint16_t(i); if (i < minp[j]) minp[j] = uint16_t(i); }
        });
        for (bool ch = true; ch;) {
            ch = false;
            for (uint32_t i = 0; i < n; ++i) for_succ(ir, i, [&](uint32_t j) {
                if (!j || (cf[j] & CF_DEAD) || idom[i] == 0xFFFFu) return;
                uint32_t d = idom[j] == 0xFFFFu ? i : idom[j], x = i; if (idom[j] != 0xFFFFu) { while (x != d) { if (x > d) x = idom[x]; else d = idom[d]; } }
                if (idom[j] != d) { idom[j] = uint16_t(d); ch = true; }
            });
        }
        // Headers with several latches (or a latch that also continues an outer loop) gather lanes in a mask, tested after the last latch
        for (uint32_t i = 0; i < n; ++i) {
            if (bcnt[i] > 1u) cf[i] |= CF_MULTI;
            const Inst& t = term(ir, i); uint32_t nb = 0, hi = 0; for_succ(ir, i, [&](uint32_t j) { if (!(cf[j] & CF_DEAD) && j <= i) { nb++; if (j > hi) hi = j; } });
            if (nb) for_succ(ir, i, [&](uint32_t j) { if (!(cf[j] & CF_DEAD) && j <= i && (j != hi || t.kind == I_SW || (t.kind == I_BRC && ir.iop(t, 0) == ir.iop(t, 1)))) cf[j] |= CF_MULTI; });
        }
        uint32_t cs = 104;
        for (uint32_t h = 0; h < n && cyc && counters; ++h) if ((cf[h] & CF_LHDR) && !(cf[h] & CF_MULTI) && find_counter(ir, h, cs)) cs--;
        for (uint32_t j = 1; j < n; ++j) {
            if (cf[j] & CF_DEAD) continue;
            uint32_t p = maxp1[j]; const Inst& t = term(ir, p); bool single = fcnt[j] == 1u, br = t.kind == I_BR || (t.kind == I_BRC && ir.iop(t, 0) != ir.iop(t, 1));
            bool after_multi = false; for (uint32_t h = 0; h < j; ++h) if ((cf[h] & CF_MULTI) && blast[h] + 1u == j) after_multi = true;
            if (single && p == j - 1u && br && !(cf[j] & CF_MULTI) && !after_multi && (mins[p] > p || ctr_at(ir, p, true) >= 0)) { cf[j] |= CF_CHAIN; continue; }
            // Smallest single-entry region [i, j) whose lanes all meet again at j: the mask of j is the mask of i
            uint32_t need = 0xFFFFu, best = 0xFFFFu;
            for (uint32_t i = j; i-- > 0;) {
                if (cf[i] & CF_DEAD) continue;
                bool hard = !(cf[i] & CF_RET) && maxs[i] <= j; if (!hard) break;
                if (mins[i] > i && need >= i) best = i;
                if (blast[i] >= j && bcnt[i]) break;
                if (mins[i] != 0xFFFFu && mins[i] && mins[i] - 1u < need) need = mins[i] - 1u;
                if (!mins[i]) break;
                if (minp[i] < need) need = minp[i];
            }
            if (best != 0xFFFFu) { cov[j] = uint16_t(best); if (minp[j] >= best && !(cf[j] & CF_MULTI)) { cf[j] |= CF_COVER; continue; } }
            cf[j] |= CF_TEST;
            if (!(single && br && !(cf[j] & CF_MULTI) && owns(p, j))) cf[j] |= CF_ACC;
        }
        if (n && (cf[0] & CF_LHDR)) { cf[0] |= CF_ACC | CF_TEST | CF_MULTI; }
        for (uint32_t j = 0; j < n; ++j) {
            if (cf[j] & (CF_DEAD | CF_CHAIN)) continue;
            if (cf[j] & CF_COVER) { uint32_t p = cov[j]; if (!preg[p]) preg[p] = uint8_t(20u + nmask++); mreg[j] = preg[p]; }
            else if (j || (cf[0] & CF_ACC)) mreg[j] = uint8_t(20u + nmask++);
            if (nmask > 66u) { big_cfg = true; return; }
        }
    }

    // First position that can still hold lanes once every lane entering block `a` is gone
    HD_FAST uint32_t skip_to(uint32_t a) const {
        for (uint32_t j = a + 1u, n = n_pos; j < n; ++j) { if (mins[j - 1u] <= a || (!(cf[j] & CF_DEAD) && !dominates(a, j))) return j; }
        return n_pos;
    }
    HD_FAST void skip_if_empty(uint32_t a) { if (nsk < MAX_BBS) { sk_tgt[nsk] = uint16_t(skip_to(a)); sk_pos[nsk++] = s_br(1); } else st = GPUSC_ERR_OUT_OF_SCRATCH; }

    // Parallel copy into the phis of dst; mode 0: all lanes, 1: lanes in mask m, 2: lanes not in m
    uint32_t sw_sel; bool sw_hit; // switch selector register, and whether a case's phi copy overwrote it
    HD_STAGE void phi_copies(const IrState& ir, uint32_t src_bb, uint32_t dst_bb, uint32_t mode, uint32_t m) {
        uint8_t dr[MAX_PHI], is_hi[MAX_PHI]; uint32_t sv[MAX_PHI]; bool nt = false; Src s[MAX_PHI];
        uint32_t np = ir.gather_phis(src_bb, dst_bb, dr, sv, is_hi, nt), left = np;
        for (uint32_t i = 0; i < np; ++i) { s[i] = is_hi[i] ? srch(ir, sv[i]) : src(ir, sv[i]); if (dr[i] && dr[i] == sw_sel) sw_hit = true; }
        while (left) {
            uint32_t pick = MAX_PHI;
            for (uint32_t i = 0; i < np && pick == MAX_PHI; ++i) {
                if (!dr[i]) continue;
                bool blocked = false; for (uint32_t k = 0; k < np; ++k) if (k != i && dr[k] && s[k].e == (0x100u | dr[i])) blocked = true;
                if (!blocked) pick = i;
            }
            if (pick == MAX_PHI) { // cycle: free one destination through v4
                for (uint32_t i = 0; i < np; ++i) if (dr[i]) { mov(4, R(dr[i])); for (uint32_t k = 0; k < np; ++k) if (dr[k] && s[k].e == (0x100u | dr[i])) s[k] = R(4); break; }
                continue;
            }
            if (!mode) mov(dr[pick], s[pick]); else if (mode == 1) csel(dr[pick], R(dr[pick]), s[pick], m); else csel(dr[pick], s[pick], R(dr[pick]), m);
            dr[pick] = 0; left--;
        }
    }

    // Lanes selected by `m` (or its complement) move from block i to block j
    HD_FAST void enter(uint32_t i, uint32_t j, uint32_t m, bool inv) {
        if ((cf[j] & CF_DEAD) || (cf[j] & CF_COVER)) return;
        if (j > i && cov[j] != 0xFFFFu && i >= cov[j]) return;
        uint32_t r = mreg[j]; if (!r) { st = GPUSC_ERR_UNSUPPORTED_OP; return; }
        if (m == 0x7Eu) { if (cf[j] & CF_ACC) sop2(S_OR, r, r, 0x7E); else s_mov(r, 0x7E); return; }
        if (!(cf[j] & CF_ACC)) { if (inv) sop2(S_ANDN2, r, 0x7E, m); else s_mov(r, m); return; }
        if (inv) { sop2(S_ANDN2, 90, 0x7E, m); m = 90; }
        sop2(S_OR, r, r, m);
    }

    // May the back-edge copies of the loop [h, l] also run on its exit? Only if nothing they overwrite is read outside the loop.
    HD_STAGE bool copies_early(const IrState& ir, uint32_t h, uint32_t l) const {
        uint8_t dr[MAX_PHI], ih[MAX_PHI]; uint32_t sv[MAX_PHI]; bool nt = false; uint64_t d[4] = {};
        uint32_t np = ir.gather_phis(ir.rpo[l], ir.rpo[h], dr, sv, ih, nt);
        for (uint32_t k = 0; k < np; ++k) d[dr[k] >> 6] |= 1ull << (dr[k] & 63u);
        auto hit = [&](uint32_t r) { return r && (d[r >> 6] >> (r & 63u) & 1u); };
        auto inside = [&](uint32_t b) { uint32_t p = rpos[b]; return p >= h && p <= l; };
        bool ok = np != 0u;
        for (uint32_t i = 0; i < ir.ninst && ok; ++i) {
            const Inst& u = ir.inst[i]; if (rpos[u.bb] == 0xFFFFu || inside(u.bb)) continue;
            ir.for_each_op(u, [&](uint32_t v) {
                if (v >= ir.nval || ir.val[v].kind != V_INST) return;
                const Inst& x = ir.inst[ir.val[v].lo]; if (!inside(x.bb)) return;
                // Values read through another instruction (addresses, handles, aggregates) are not worth tracing
                if (x.kind == I_GEP || x.kind == I_CMPXCHG || u.kind == I_EXTVAL || ir.is_dxop(x, dxil::OP_CREATE_HANDLE) || hit(ir.val[v].reg) || hit(ir.val[v].reg_hi)) ok = false;
            });
        }
        return ok;
    }
    // Advance a loop counter and compare it with its bound (into SCC)
    HD_STAGE void step_ctr(const IrState& ir, const Ctr& c) {
        touch_s(c.sreg); Src sp = C(c.step); wr_s(c.sreg);
        i1(0x80000000u | (uint32_t(c.sreg) << 16) | (sp.e << 8) | c.sreg); if (sp.e == 0xFFu) w(sp.lit);
        Src bd = src(ir, c.bound); touch_s(c.sreg); if (bd.e < 0x80u) touch_s(bd.e); else if (isv(bd)) { st = GPUSC_ERR_OUT_OF_SCRATCH; return; }
        static constexpr uint8_t SC[10] = {0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x02, 0x03, 0x04, 0x05}; // eq ne ugt uge ult ule sgt sge slt sle
        i1(0xBF000000u | (uint32_t(SC[c.op]) << 16) | (bd.e << 8) | c.sreg); if (bd.e == 0xFFu) w(bd.lit);
    }
    // Where in latch block i to step its counter: a few instructions early, while results are awaited, if what follows leaves the counter and SCC alone
    HD_STAGE uint32_t early_step(const IrState& ir, uint32_t i) const {
        int32_t ci = ctr_at(ir, i, true); uint32_t ps = ir.tmp.ra.bs[i], p = ir.tmp.ra.be[i], n = 0, at = 0xFFFFFFFFu; if (ci < 0 || is_r2()) return at;
        for (uint32_t j = i + 1; j < n_pos; ++j) if (cov[j] == i && !(cf[j] & (CF_COVER | CF_CHAIN | CF_DEAD))) return at; // merging masks overwrites SCC
        const Ctr& c = ir.ctr[ci]; uint8_t sr = c.sreg;
        while (p > ps && n < CTR_EARLY) {
            uint32_t k = ir.tmp.ra.order[--p]; const Inst& in = ir.inst[k]; bool reads = false; if (ir.is_skipped(k) || ir.is_hoistable_cb(in, 0x10000u) || (in.kind == I_EXTVAL && ir.is_entry_cb(in.vid)) || in.vid == c.inc || in.vid == c.cmp || in.vid == ir.iop(term(ir, i), 2)) continue;
            bool ok = ir.is_pure_alu(in) && in.kind != I_CMP && !ir.is_b(in.ty) && !ir.is_64(in.ty) && !(in.kind == I_BINOP && ((in.op >= 3u && in.op <= 6u && !ir.is_f(in.ty)) || in.op == 13u));
            auto chk = [&](uint32_t v) { if (v < ir.nval && ir.val[v].sreg == sr) reads = true; };
            ir.for_each_op(in, [&](uint32_t v) { chk(v); if (const Inst* f = fused(ir, v)) ir.for_each_op(*f, [&](uint32_t u) { chk(u); if (const Inst* g = fused(ir, u)) ir.for_each_op(*g, chk); }); });
            if (!ok || reads) break;
            at = p; ++n;
        }
        return at;
    }
    HD_STAGE void emit_term(IrState& ir, uint32_t i) {
        const Inst& t = term(ir, i); uint32_t b = ir.rpo[i], n = n_pos;
        if (t.kind == I_RET || t.kind == I_UNREACH) return;
        int32_t ci = ctr_at(ir, i, true);
        bool early = ci >= 0 && copies_early(ir, ir.ctr[ci].hdr, i); if (early) phi_copies(ir, b, ir.rpo[ir.ctr[ci].hdr], 0, 0);
        settle();
        if (preg[i]) s_mov(preg[i], 0x7E);
        for (uint32_t j = i + 1; j < n; ++j) if (cov[j] == i && !(cf[j] & (CF_COVER | CF_CHAIN | CF_DEAD))) sop2(S_OR, mreg[j], mreg[j], 0x7E);
        if (ci >= 0) { // lane-uniform loop
            const Ctr& c = ir.ctr[ci]; bool t_back = rpos[ir.iop(t, 0)] == c.hdr; uint32_t h = c.hdr, o = ir.iop(t, t_back ? 1 : 0), oj = rpos[o];
            if (!stepped) step_ctr(ir, c);
            stepped = false; if (st != GPUSC_OK) return;
            uint8_t dr[MAX_PHI], ih[MAX_PHI]; uint32_t sv[MAX_PHI]; bool nt = false;
            if (early || !ir.gather_phis(b, ir.rpo[h], dr, sv, ih, nt)) { loop_delay(h); patch_br(s_br(t_back ? 0 : 3), body_pos[h]); join(); }
            else { uint32_t x = s_br(t_back ? 3 : 0); phi_copies(ir, b, ir.rpo[h], 0, 0); settle(); loop_delay(h); patch_br(s_br(2), body_pos[h]); patch_br(x, len); join(); }
            phi_copies(ir, b, o, 0, 0); settle();
            if (!(cf[oj] & CF_CHAIN) || oj != i + 1u) enter(i, oj, 0x7E, false);
            return;
        }
        auto direct = [&](uint32_t j) { return j <= i && !(cf[j] & CF_MULTI); };
        auto chained = [&](uint32_t j) { return j == i + 1u && j < n && (cf[j] & CF_CHAIN); };
        if (t.kind == I_BR) {
            uint32_t d = ir.iop(t, 0), j = rpos[d]; phi_copies(ir, b, d, 0, 0);
            if (direct(j)) { settle(); loop_delay(j); patch_br(s_br(2), body_pos[j]); } else if (!chained(j)) enter(i, j, 0x7E, false);
        } else if (t.kind == I_BRC) {
            uint32_t cv = ir.iop(t, 2), T = ir.iop(t, 0), F = ir.iop(t, 1), tj = rpos[T], fj = rpos[F], m;
            if (ir.is_const(cv)) { m = 0x6A; s_mov(m, ir.cint(cv) ? 0x7Eu : 0x80u); } else if (ir.val[cv].sreg) m = ir.val[cv].sreg; else { m = 0x6A; cmp(0x4D, m, C(0), R(ir.val[cv].reg)); }
            if (T == F) { phi_copies(ir, b, T, 0, 0); enter(i, tj, 0x7E, false); return; }
            bool nT = direct(tj) || chained(tj), nF = direct(fj) || chained(fj);
            if (nT && nF) { if (chained(tj)) nT = false; else nF = false; }
            if (!nT) phi_copies(ir, b, T, 1, m);
            if (!nF) phi_copies(ir, b, F, 2, m);
            if (!nT) enter(i, tj, m, false);
            if (!nF) enter(i, fj, m, true);
            if (!nT && !nF) return;
            if (nT) s_mov(0x7E, m); else sop2(S_ANDN2, 0x7E, 0x7E, m);
            uint32_t nj = nT ? tj : fj;
            if (direct(nj)) { phi_copies(ir, b, nT ? T : F, 0, 0); settle(); loop_delay(nj); patch_br(s_br(2), body_pos[nj]); }
            else { skip_if_empty(nj); phi_copies(ir, b, nT ? T : F, 0, 0); settle(); }
        } else if (t.kind == I_SW) {
            Src v = src(ir, ir.iop(t, 0)); if (!isv(v)) { mov(6, v); v = R(6); }
            s_mov(89, 0x7E); sw_sel = v.e & 0xFFu; sw_hit = false;
            for (uint32_t c = 0; c < t.n; ++c) {
                cmp(0x4A, 91, C(ir.cint(ir.sw_val(t, c))), v); if (sw_hit) sop2(S_AND, 91, 91, 89);
                sop2(S_ANDN2, 89, 89, 91);
                phi_copies(ir, b, ir.sw_bb(t, c), 1, 91); enter(i, rpos[ir.sw_bb(t, c)], 91, false);
            }
            sw_sel = 0; phi_copies(ir, b, ir.iop(t, 1), 1, 89); enter(i, rpos[ir.iop(t, 1)], 89, false);
        } else st = GPUSC_ERR_UNSUPPORTED_OP;
    }

    HD_FAST void align_loop() { while ((len & 15u) && !ov) i1(0xBF800000u); }

    HD_STAGE void emit_blocks(IrState& ir) {
        uint32_t n = ir.rpo_n; n_pos = n;
        for (uint32_t i = 0; i <= n && st == GPUSC_OK; ++i) {
            bool tgt = false;
            for (uint32_t k = 0; k < nsk;) if (sk_tgt[k] == i) { patch_br(sk_pos[k], len); tgt = true; sk_pos[k] = sk_pos[--nsk]; sk_tgt[k] = sk_tgt[nsk]; } else ++k;
            if (tgt) { join(); ac_vid = 0xFFFFFFFFu; }
            for (uint32_t h = i; h-- > 0;) if ((cf[h] & CF_MULTI) && blast[h] + 1u == i) { touch_s(mreg[h]); i1(0xBF078000u | mreg[h]); patch_br(s_br(0), hdr_pos[h]); join(); }
            if (i == n) break;
            count_block(ir.cost_weight(i));
            if (cf[i] & CF_DEAD) continue;
            uint32_t ps = ir.tmp.ra.bs[i], pe = ir.tmp.ra.be[i]; bool lh = (cf[i] & CF_LHDR) != 0;
            if (cf[i] & CF_MULTI) { align_loop(); hdr_pos[i] = len; join(); memx = is_r2(); }
            if (!(cf[i] & CF_CHAIN) && mreg[i]) {
                uint32_t p = (cf[i] & CF_COVER) ? cov[i] : 0u; bool keep = (cf[i] & CF_COVER) && ac_sv[p][0] != 0xFFFFFFFFu && ac_sv[p][2] == ac_gen;
                ac_vid = keep ? ac_sv[p][0] : 0xFFFFFFFFu; ac_key = ac_sv[p][1];
                join(); s_mov(0x7E, mreg[i]);
                if ((cf[i] & CF_ACC) && cyc) s_mov(mreg[i], 0x80);
                if (cf[i] & CF_TEST) skip_if_empty(i);
            }
            if (lh && !(cf[i] & CF_MULTI)) {
                int32_t c = ctr_at(ir, i, false); if (c >= 0) { s_mov_c(ir.ctr[c].sreg, C(ir.ctr[c].init)); touch_s(ir.ctr[c].sreg); }
                settle(); align_loop(); body_pos[i] = len; lr_hdr = i; lr_n = 0; lr_seq = valu_seq;
            }
            if (lh) { settle(); join(); memx = is_r2(); ac_vid = 0xFFFFFFFFu; }
            uint32_t es = early_step(ir, i); stepped = false;
            for (uint32_t p = ps; p < pe && st == GPUSC_OK; ++p) { if (p == es) { step_ctr(ir, ir.ctr[ctr_at(ir, i, true)]); stepped = true; } emit_inst(ir, ir.tmp.ra.order[p]); }
            if (st == GPUSC_OK) { emit_term(ir, i); ac_sv[i][0] = ac_vid; ac_sv[i][1] = ac_key; ac_sv[i][2] = ac_gen; }
        }
        i1(is_r2() ? 0xBF810000u : 0xBFB00000u);
    }

    // ---- fully masked fallback: barriers inside loops, or more blocks than mask registers ----
    HD_FAST void go(uint32_t b, uint32_t m) { if (big_cfg && m == 0x7E) mov_c(8, b); else if (big_cfg) csel(8, R(8), C(b), m); else sop2(S_OR, 20 + b, 20 + b, m); }
    HD_STAGE void legacy_term(IrState& ir, uint32_t i) {
        const Inst& t = term(ir, i); uint32_t b = ir.rpo[i]; settle();
        if (t.kind == I_BR) { phi_copies(ir, b, ir.iop(t, 0), 0, 0); go(ir.iop(t, 0), 0x7E); }
        else if (t.kind == I_BRC) {
            uint32_t cv = ir.iop(t, 2), m = 0x6A;
            if (ir.is_const(cv)) s_mov(m, ir.cint(cv) ? 0x7Eu : 0x80u); else if (ir.val[cv].sreg) m = ir.val[cv].sreg; else cmp(0x4D, m, C(0), R(ir.val[cv].reg));
            phi_copies(ir, b, ir.iop(t, 0), 1, m); phi_copies(ir, b, ir.iop(t, 1), 2, m);
            go(ir.iop(t, 0), m); sop2(S_ANDN2, 90, 0x7E, m); go(ir.iop(t, 1), 90);
        } else if (t.kind == I_SW) {
            Src v = src(ir, ir.iop(t, 0)); if (!isv(v)) { mov(6, v); v = R(6); }
            s_mov(92, 0x7E); sw_sel = v.e & 0xFFu; sw_hit = false;
            for (uint32_t c = 0; c < t.n; ++c) { cmp(0x4A, 91, C(ir.cint(ir.sw_val(t, c))), v); if (sw_hit) sop2(S_AND, 91, 91, 92); sop2(S_ANDN2, 92, 92, 91); phi_copies(ir, b, ir.sw_bb(t, c), 1, 91); go(ir.sw_bb(t, c), 91); }
            sw_sel = 0; phi_copies(ir, b, ir.iop(t, 1), 1, 92); go(ir.iop(t, 1), 92);
        } else if (big_cfg) mov_c(8, 0xFFFFu); else sop2(S_ANDN2, 88, 88, 0x7E);
        settle();
    }
    HD_STAGE void emit_legacy(IrState& ir) {
        uint32_t n = ir.rpo_n, loop_top; settle();
        if (big_cfg) mov_c(8, 0);
        else { s_mov(88, 0x7E); s_mov(20, 0x7E); for (uint32_t i = 1; i < n; ++i) s_mov(20u + ir.rpo[i], 0x80); }
        loop_top = len;
        for (uint32_t i = 0; i < n && st == GPUSC_OK; ++i) {
            count_block(ir.cost_weight(i)); uint32_t b = ir.rpo[i], x0 = 0xFFFFFFFFu, x1; join(); memx = is_r2(); ac_vid = 0xFFFFFFFFu; if (is_r4()) sw_mark = 0xFFFFFu;
            if (big_cfg) { cmp(0x4A, 0x6A, C(b), R(8)); s_mov(89, 0x7E); sop2(S_AND, 0x7E, 0x7E, 0x6A); }
            else {
                // Lanes wait in front of a barrier block until every live lane has arrived
                if (ir.has_backedge && IrState::bs_get(ir.bb_barrier, b)) { touch_s(88); i1(0xBF070000u | (88u << 8) | (20u + b)); x0 = s_br(0); }
                s_mov(0x7E, 20u + b); s_mov(20u + b, 0x80);
            }
            x1 = s_br(1);
            for (uint32_t p = ir.tmp.ra.bs[i], e = ir.tmp.ra.be[i]; p < e && st == GPUSC_OK; ++p) emit_inst(ir, ir.tmp.ra.order[p]);
            if (st == GPUSC_OK) legacy_term(ir, i);
            patch_br(x1, len); join();
            if (big_cfg) s_mov(0x7E, 89);
            if (x0 != 0xFFFFFFFFu) patch_br(x0, len);
        }
        if (ir.has_backedge) {
            join(); if (is_r4()) sw_mark = 0xFFFFFu;
            if (big_cfg) { cmp(0x4D, 0x6A, C(0xFFFFu), R(8)); touch_s(0x6A); i1(0xBF07806Au); } else { touch_s(88); i1(0xBF078058u); }
            patch_br(s_br(0), loop_top);
        }
        i1(is_r2() ? 0xBF810000u : 0xBFB00000u);
    }

    // Bind every reachable handle up front and give statically indexed table entries an SGPR pair
    HD_STAGE GpuscStatus bind_all(IrState& ir, uint32_t& sg) {
        ir.nhdl = 0; n_tab = 0;
        for (uint32_t i = 0; i < ir.rpo_n; ++i) {
            const BB& b = ir.bb[ir.rpo[i]];
            for (uint32_t k = b.first; k < b.first + b.n; ++k) {
                const Inst& in = ir.inst[k]; if (in.kind != I_CALL || !in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) continue;
                uint32_t op = ir.cint(ir.iop(in, 0));
                if (op != dxil::OP_CREATE_HANDLE && op != dxil::OP_CREATE_HDL_BIND && op != dxil::OP_ANNOTATE_HDL) continue;
                GpuscStatus s = ir.bind_handle(in); if (s != GPUSC_OK) return s;
                Hdl& h = ir.hdl[ir.nhdl - 1u]; if (op == dxil::OP_ANNOTATE_HDL) continue;
                h.pad = 0; if (h.ridx < 0 || !ir.is_const(h.idx_vid)) continue;
                const Res& r = ir.res[h.ridx]; uint32_t ix = ir.cint(h.idx_vid);
                if (r.slot == 0u && ix == r.reg) { h.pad = h.cls == dxil::RES_CBV ? 4u : (h.cls == dxil::RES_UAV ? 8u : 6u); continue; }
                uint32_t slot = r.slot + ix - r.reg, t = 0; while (t < n_tab && tab_slot[t] != slot) ++t;
                if (t == n_tab) { if (n_tab == 16u || slot > 0x1FFFFu || sg + 2u > 88u) continue; sg = (sg + 1u) & ~1u; if (sg + 2u > 88u) continue; tab_slot[t] = slot; tab_sg[n_tab++] = uint8_t(sg); sg += 2u; }
                h.pad = tab_sg[t];
            }
        }
        return GPUSC_OK;
    }

    HD_STAGE GpuscStatus emit(IrState& ir, uint32_t target_arch, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<uint32_t*>(out_bytes);
        cap = out_cap_bytes >> 2; clampf = false; len = ic = stall = muls = trs = c_ic = c_st = c_mu = c_tr = c_sh = 0; cost = 0; ov = false; st = GPUSC_OK; arch = target_arch; cglob_fix_n = 0;
        clr(pvm); clr(pds); clr(ptr_); valu_seq = 1; valu_ready = 0; sw_mark = 0; spend = ds_out = false; ac_vid = 0xFFFFFFFFu; ac_gen = ac_key = 0; snap_d = 99; n_pos = 0;
        for (uint32_t i = 0; i < 256u; ++i) v_age[i] = 0;
        for (uint32_t i = 0; i < 20u; ++i) s_age[i] = 0;
        join(); memx = false; lr_hdr = 0xFFFFFFFFu; lr_n = lr_seq = 0;
        is_3d = (ir.nt[1] > 1u || ir.nt[2] > 1u);
        legacy = ir.has_backedge && ir.has_barrier; big_cfg = legacy && ir.nbb > 64u; ir.nctr = 0; nmask = sw_sel = 0; nsk = 0;
        ir.order_blocks();
        for (bool counters = true;; counters = false) {
            if (!legacy) { plan_cf(ir, counters); if (big_cfg) { legacy = true; ir.nctr = 0; } }
            if (legacy) nmask = big_cfg ? 0u : ir.nbb;
            uint32_t sg = 20u + nmask;
            GpuscStatus bs = bind_all(ir, sg); if (bs != GPUSC_OK) return bs;
            sg = (sg + 3u) & ~3u; if (sg > 88u) sg = 88u;
            RaCfg rc = {big_cfg ? 9u : 8u, 240, 252, 0x80000u, 0, 1, true, 3, uint16_t(sg), 88, 0x6A, 94, uint16_t(11u - ir.nctr), !is_r2()};
            if (!ir.alloc_regs(rc)) return GPUSC_ERR_OUT_OF_SCRATCH;
            bool ok = true; // a loop bound that found no SGPR cannot be compared by the scalar unit
            for (uint32_t c = 0; c < ir.nctr; ++c) if (!ir.is_const(ir.ctr[c].bound) && !ir.val[ir.ctr[c].bound].sreg) ok = false;
            if (ok) break;
        }

        // 4-arg ABI: 0x00=cb0, 0x08=srv0, 0x10=uav0, 0x18=res_table; gid.x/y/z = s13/s14/s15 (RDNA2/3), ttmp9/ttmp7 (RDNA4)
        s_load(3, 4, 0, 0x00); spend = true;
        bool need_gid = false, need_tid = false;
        for (uint32_t i = 0; i < ir.ninst; ++i) { const Inst& in = ir.inst[i]; if (ir.is_dxop(in, dxil::OP_GID) || ir.is_dxop(in, dxil::OP_TID)) { need_gid = true; if (ir.val[in.vid].reg == 3u) need_tid = true; } }
        if (is_r4() && need_gid) {
            s_mov(13, 0x75); i2(0x8B00FF00u | (14u << 16) | 0x73u, 0xFFFFu); i1(0x85000000u | (15u << 16) | (0x90u << 8) | 0x73u);
        }
        plan_literals(ir);
        if (need_tid) tid(ir, 3, 0);
        if (ir.ncbg || ir.ncb || n_tab) {
            for (uint32_t g = 0; g < ir.ncbg; ++g) { touch_s(4); uint32_t z = ir.cbg[g].n, o = 0; while ((1u << o) < z) o++; s_load(o, ir.cbg[g].sreg, 4, ir.cbg[g].off * 4u); }
            for (uint32_t t = 0; t < n_tab; ++t) { if (!ir.ncbg) touch_s(10); s_load(1, tab_sg[t], 10, tab_slot[t] * 8u); }
            for (uint32_t i = 0; i < ir.ncb; i += 4u) { // scalars that did not fit in SGPRs
                uint32_t k = 0; if (!ir.ncbg && !n_tab) touch_s(4);
                for (; k < 4u && i + k < ir.ncb; ++k) s_load(0, 90 + k, 4, ir.cb_off[i + k] * 4u);
                spend = true; wait_sm(); for (uint32_t q = 0; q < k; ++q) mov(ir.cb_reg[i + q], SG(90 + q));
            }
            if (ir.ncbg || n_tab) spend = true;
        }
        if (!legacy) {
            for (uint32_t i = 0; i < ir.rpo_n; ++i) if (cf[i] & CF_ACC) s_mov(mreg[i], 0x80);
            if (cf[0] & CF_ACC) s_mov(mreg[0], 0x7E);
            emit_blocks(ir);
        } else emit_legacy(ir);

        for (uint32_t f = 0; f < cglob_fix_n && st == GPUSC_OK; ++f) {
            uint32_t cg = cglob_fix_off[f], tbl = len, init_v = (cg < ir.nval) ? ir.val[cg].lo : 0;
            if (init_v < ir.nval && ir.val[init_v].kind == V_CDATA) for (uint32_t k = 0; k < ir.val[init_v].hi; ++k) w(ir.cpool[ir.val[init_v].lo + k]);
            else if (init_v < ir.nval && ir.val[init_v].kind == V_CAGG) for (uint32_t k = 0; k < ir.val[init_v].hi; ++k) w(ir.cbits(ir.cpool[ir.val[init_v].lo + k]));
            else w(0);
            if (!ov && cglob_lit[f] < cap) buf[cglob_lit[f]] = (tbl - cglob_pc[f]) * 4u;
        }
        if (st != GPUSC_OK) return st;
        if (ov) return GPUSC_ERR_OUTPUT_TOO_SMALL;
        count_block(0); out_len_bytes = len * 4u; return GPUSC_OK;
    }
};

} // namespace gpusc
