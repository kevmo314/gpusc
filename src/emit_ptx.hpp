#pragma once
#include "dxil_ir.hpp"

namespace gpusc {

struct PtxEmitter {
    char*    buf;
    uint32_t cap, len, tmp_id;
    bool     ov;
    GpuscStatus st;

    HD_FAST void pc(char c) { if (len + 1 < cap) buf[len++] = c; else ov = true; }
    HD_FAST void ps(const char* s) { while (*s) pc(*s++); }
    HD_FAST void pu(uint32_t v) { char t[12]; uint32_t n = 0; do { t[n++] = char('0' + (v % 10u)); v /= 10u; } while (v); while (n) pc(t[--n]); }
    HD_FAST void phex(uint32_t v) { ps("0x"); for (int s = 28; s >= 0; s -= 4) { uint32_t d = (v >> s) & 0xFu; pc(char(d < 10 ? ('0' + d) : ('a' + d - 10))); } }
    HD_FAST uint32_t tmp() { if (tmp_id >= 1020u) { st = GPUSC_ERR_OUT_OF_SCRATCH; return 1019u; } return tmp_id++; }

    HD void fmt(const char* f, uint32_t a0 = 0, uint32_t a1 = 0, uint32_t a2 = 0, uint32_t a3 = 0) {
        uint32_t args[4] = {a0, a1, a2, a3}, ai = 0;
        for (const char* p = f; *p; ++p) {
            if (*p == '%' && p[1] && ai < 4) {
                char k = p[1], nx = p[2];
                bool id = (nx >= 'a' && nx <= 'z') || (nx >= 'A' && nx <= 'Z') || (nx >= '0' && nx <= '9') || nx == '_';
                if (!id && k == 'r')      { ps("%r"); pu(args[ai++]); ++p; }
                else if (!id && k == 'f') { ps("%f"); pu(args[ai++]); ++p; }
                else if (!id && k == 'u') { pu(args[ai++]); ++p; }
                else if (!id && k == 'x') { phex(args[ai++]); ++p; }
                else pc(*p);
            } else pc(*p);
        }
    }

    HD uint32_t load_v(const IrState& ir, uint32_t vid, bool want_f) {
        if (ir.is_const(vid)) { uint32_t t = tmp(); fmt(want_f ? "  mov.b32 %f, %x;\n" : "  mov.b32 %r, %x;\n", t, ir.cbits(vid)); return t; }
        uint32_t r = ir.val[vid].reg;
        if (ir.is_f(ir.val[vid].ty) != want_f) { uint32_t t = tmp(); fmt(want_f ? "  mov.b32 %f, %r;\n" : "  mov.b32 %r, %f;\n", t, r); return t; }
        return r;
    }

    HD uint32_t buf_widx(const IrState& ir, const Res& r, uint32_t iv, uint32_t ov_v) {
        uint32_t idx = load_v(ir, iv, false);
        if (r.kind == dxil::RK_RAW) { uint32_t w = tmp(); fmt("  shr.u32 %r, %r, 2;\n", w, idx); return w; }
        uint32_t sw = (r.stride >> 2) ? (r.stride >> 2) : 1u, sc = idx;
        if (sw != 1u) { sc = tmp(); fmt("  mul.lo.u32 %r, %r, %u;\n", sc, idx, sw); }
        if (ir.is_const(ov_v) && ir.cint(ov_v) == 0u) return sc;
        uint32_t off = load_v(ir, ov_v, false), ow = tmp(), w = tmp();
        fmt("  shr.u32 %r, %r, 2;\n  add.u32 %r, %r, ", ow, off, w, sc); fmt("%r;\n", ow);
        return w;
    }

    HD void addr64(const char* base, uint32_t wreg) { fmt("  mul.wide.u32 %rd4, %r, 4;\n  add.u64 %rd4, ", wreg); ps(base); ps(", %rd4;\n"); }

    HD void emit_phi_moves(const IrState& ir, uint32_t src_bb, uint32_t dst_bb) {
        uint32_t s = ir.bb[dst_bb].first, e = s + ir.bb[dst_bb].n, np = 0, dr[MAX_PHI], tr[MAX_PHI];
        bool isf[MAX_PHI];
        for (uint32_t i = s; i < e && ir.inst[i].kind == I_PHI; ++i)
            for (uint32_t k = 0; k < ir.inst[i].n; ++k) if (ir.inst[i].pbbs[k] == src_bb) {
                isf[np] = ir.is_f(ir.inst[i].ty); dr[np] = ir.val[ir.inst[i].vid].reg; tr[np] = tmp();
                uint32_t sv = load_v(ir, ir.inst[i].ops[k], isf[np]);
                fmt(isf[np] ? "  mov.f32 %f, %f;\n" : "  mov.u32 %r, %r;\n", tr[np], sv); np++; break;
            }
        for (uint32_t i = 0; i < np; ++i) fmt(isf[i] ? "  mov.f32 %f, %f;\n" : "  mov.u32 %r, %r;\n", dr[i], tr[i]);
    }

    HD void emit_atan(uint32_t rd, uint32_t a) {
        uint32_t ax = tmp(), inv = tmp(), z = tmp(), z2 = tmp(), p = tmp(), r = tmp(), sgn = tmp(), rb = tmp();
        fmt("  abs.f32 %f, %f;\n  setp.gt.f32 %p0, %f, 0f3f800000;\n", ax, a, ax);
        fmt("  rcp.approx.f32 %f, %f;\n  selp.f32 %f, %f, ", inv, ax, z, inv); fmt("%f, %p0;\n  mul.f32 %f, %f, ", ax, z2, z); fmt("%f;\n", z);
        fmt("  fma.rn.f32 %f, 0fbc40075a, %f, 0f3d57aa85;\n  fma.rn.f32 %f, %f, ", p, z2, p, p); fmt("%f, 0fbdee6f12;\n", z2);
        fmt("  fma.rn.f32 %f, %f, %f, 0f3e46308b;\n  fma.rn.f32 %f, ", p, p, z2, p); fmt("%f, %f, 0fbeaa4eb9;\n", p, z2);
        fmt("  fma.rn.f32 %f, %f, %f, 0f3f7ffe82;\n  mul.f32 %f, ", p, p, z2, p); fmt("%f, %f;\n", p, z);
        fmt("  sub.f32 %f, 0f3fc90fdb, %f;\n  selp.f32 %f, %f, ", r, p, p, r); fmt("%f, %p0;\n", p);
        fmt("  mov.b32 %r, %f;\n  and.b32 %r, %r, 0x80000000;\n", sgn, a, sgn, sgn);
        fmt("  mov.b32 %r, %f;\n  or.b32 %r, %r, ", rb, p, rb, rb); fmt("%r;\n  mov.b32 %f, %r;\n", sgn, rd, rb);
    }

    HD_STAGE void emit_call(IrState& ir, const Inst& in) {
        if (!in.n || in.fn >= ir.nfn || !ir.fn[in.fn].dxop) { st = GPUSC_ERR_UNSUPPORTED_OP; return; }
        uint32_t op = ir.cint(in.ops[0]), rd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0;

        switch (op) {
            case dxil::OP_CREATE_HANDLE: st = ir.bind_handle(in); break;
            case dxil::OP_TID: case dxil::OP_GID: case dxil::OP_GTID: case dxil::OP_FTID: {
                static const char* SV[4] = {"%r0", "%ctaid.x", "%tid.x", "%tid.x"};
                if (op != dxil::OP_FTID && ir.cint(in.ops[1])) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                fmt("  mov.u32 %r, ", rd); ps(SV[op - dxil::OP_TID]); ps(";\n"); break;
            }
            case dxil::OP_CBUF_LEGACY: case dxil::OP_BUF_LOAD: case dxil::OP_RAW_LOAD: {
                bool is_cb = (op == dxil::OP_CBUF_LEGACY);
                int32_t ri = (in.n >= (is_cb ? 3u : 4u)) ? ir.find_hdl(in.ops[1]) : -1;
                if (ri < 0 || (!is_cb && ir.res[ri].kind != dxil::RK_STRUCT && ir.res[ri].kind != dxil::RK_RAW)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                if (ir.nagg >= MAX_AGG) { st = GPUSC_ERR_OUT_OF_SCRATCH; return; }
                uint32_t um = (in.vid < MAX_VALS && (ir.ext_mask[in.vid] & 0xFu)) ? (ir.ext_mask[in.vid] & 0xFu) : 1u, c[4] = {};
                bool rf = !(in.ty < ir.nty && ir.ty[in.ty].kind == T_STRUCT && ir.ty[in.ty].n && !ir.is_f(ir.ty[in.ty].f[0]));
                if (is_cb && ir.is_const(in.ops[2])) {
                    uint32_t bo = ir.cint(in.ops[2]) * 16u;
                    for (uint32_t k = 0; k < 4; ++k) if (um & (1u << k)) { c[k] = tmp(); fmt(rf ? "  ld.global.f32 %f, [%rd0+%u];\n" : "  ld.global.u32 %r, [%rd0+%u];\n", c[k], bo + k * 4u); }
                } else {
                    const char* base = is_cb ? "%rd0" : ((ir.res[ri].cls == dxil::RES_UAV) ? "%rd2" : "%rd1");
                    uint32_t w = is_cb ? (tmp()) : buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]);
                    if (is_cb) { uint32_t ci = load_v(ir, in.ops[2], false); fmt("  shl.b32 %r, %r, 2;\n", w, ci); }
                    addr64(base, w);
                    for (uint32_t k = 0; k < 4; ++k) if (um & (1u << k)) { c[k] = tmp(); fmt(rf ? "  ld.global.f32 %f, [%rd4+%u];\n" : "  ld.global.u32 %r, [%rd4+%u];\n", c[k], k * 4u); }
                }
                ir.agg[ir.nagg++] = {in.vid, {0, 0, 0, 0}, {c[0], c[1], c[2], c[3]}}; break;
            }
            case dxil::OP_BUF_STORE: case dxil::OP_RAW_STORE: {
                int32_t ri = (in.n >= 9) ? ir.find_hdl(in.ops[1]) : -1;
                if (ri < 0 || (ir.res[ri].kind != dxil::RK_STRUCT && ir.res[ri].kind != dxil::RK_RAW)) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t bw = buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]), m = ir.cint(in.ops[8]);
                addr64("%rd2", bw);
                for (uint32_t k = 0; k < 4; ++k) if (m & (1u << k)) { uint32_t v = load_v(ir, in.ops[4 + k], false); fmt("  st.global.u32 [%rd4+%u], %r;\n", k * 4u, v); }
                break;
            }
            case dxil::OP_ATOMIC: case dxil::OP_CMPXCHG: {
                int32_t ri = (in.n >= 7) ? ir.find_hdl(in.ops[1]) : -1;
                if (ri < 0) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                uint32_t dst = rd ? rd : tmp();
                if (op == dxil::OP_CMPXCHG) {
                    uint32_t bw = buf_widx(ir, ir.res[ri], in.ops[2], in.ops[3]), cv = load_v(ir, in.ops[5], false), vv = load_v(ir, in.ops[6], false);
                    addr64("%rd2", bw); fmt("  atom.global.cas.b32 %r, [%rd4], %r, %r;\n", dst, cv, vv);
                } else {
                    static const char* AOPS[9] = {"add.u32","and.b32","or.b32","xor.b32","min.s32","max.s32","min.u32","max.u32","exch.b32"};
                    uint32_t aop = ir.cint(in.ops[2]); if (aop >= 9u) { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; return; }
                    uint32_t bw = buf_widx(ir, ir.res[ri], in.ops[3], in.ops[4]), vv = load_v(ir, in.ops[6], false);
                    addr64("%rd2", bw); ps("  atom.global."); ps(AOPS[aop]); fmt(" %r, [%rd4], %r;\n", dst, vv);
                }
                break;
            }
            case dxil::OP_BARRIER: ps("  membar.gl;\n  bar.sync 0;\n"); break;
            case dxil::OP_FABS: case dxil::OP_SIN: case dxil::OP_COS:
            case dxil::OP_EXP:  case dxil::OP_LOG: case dxil::OP_SQRT: case dxil::OP_RSQRT:
            case dxil::OP_RNE:  case dxil::OP_RNI: case dxil::OP_RPI:  case dxil::OP_RZ: {
                const char* mn = op == dxil::OP_FABS ? "abs.f32" : op == dxil::OP_SIN ? "sin.approx.f32" : op == dxil::OP_COS ? "cos.approx.f32" :
                    (const char*[]){"ex2.approx.f32",0,"lg2.approx.f32","sqrt.approx.f32","rsqrt.approx.f32","cvt.rni.f32.f32","cvt.rmi.f32.f32","cvt.rpi.f32.f32","cvt.rzi.f32.f32"}[op - dxil::OP_EXP];
                uint32_t a = load_v(ir, in.ops[1], true); ps("  "); ps(mn); fmt(" %f, %f;\n", rd, a); break;
            }
            case dxil::OP_SAT:   { uint32_t a = load_v(ir, in.ops[1], true); fmt("  add.sat.f32 %f, %f, 0f00000000;\n", rd, a); break; }
            case dxil::OP_TAN:   { uint32_t a = load_v(ir, in.ops[1], true), s0 = tmp(), c0 = tmp(); fmt("  sin.approx.f32 %f, %f;\n  cos.approx.f32 %f, %f;\n", s0, a, c0, a); fmt("  div.approx.f32 %f, %f, %f;\n", rd, s0, c0); break; }
            case dxil::OP_ATAN:  emit_atan(rd, load_v(ir, in.ops[1], true)); break;
            case dxil::OP_ASIN: case dxil::OP_ACOS: {
                uint32_t a = load_v(ir, in.ops[1], true), t = tmp();
                fmt("  mul.f32 %f, %f, %f;\n  sub.f32 %f, 0f3f800000, ", t, a, a, t); fmt("%f;\n  max.f32 %f, %f, 0f2b8cbccc;\n", t, t, t);
                fmt("  rsqrt.approx.f32 %f, %f;\n  mul.f32 %f, %f, ", t, t, t, a); fmt("%f;\n", t);
                if (op == dxil::OP_ASIN) emit_atan(rd, t); else { uint32_t r = tmp(); emit_atan(r, t); fmt("  sub.f32 %f, 0f3fc90fdb, %f;\n", rd, r); }
                break;
            }
            case dxil::OP_FRC:   { uint32_t a = load_v(ir, in.ops[1], true), fl = tmp(); fmt("  cvt.rmi.f32.f32 %f, %f;\n  sub.f32 %f, %f, ", fl, a, rd, a); fmt("%f;\n", fl); break; }
            case dxil::OP_BFREV: case dxil::OP_CNTB: { uint32_t a = load_v(ir, in.ops[1], false); fmt(op == dxil::OP_BFREV ? "  brev.b32 %r, %r;\n" : "  popc.b32 %r, %r;\n", rd, a); break; }
            case dxil::OP_FBLO:  { uint32_t a = load_v(ir, in.ops[1], false), rv = tmp(), c0 = tmp(); fmt("  brev.b32 %r, %r;\n  clz.b32 %r, %r;\n", rv, a, c0, rv); fmt("  setp.eq.u32 %p0, %r, 0;\n  selp.u32 %r, 0xffffffff, %r, %p0;\n", a, rd, c0); break; }
            case dxil::OP_FBHI:  { uint32_t a = load_v(ir, in.ops[1], false), c0 = tmp(); fmt("  clz.b32 %r, %r;\n  setp.eq.u32 %p0, %r, 0;\n", c0, a, a); fmt("  selp.u32 %r, 0xffffffff, %r, %p0;\n", rd, c0); break; }
            case dxil::OP_FBSHI: { uint32_t a = load_v(ir, in.ops[1], false), s = tmp(), x = tmp(), c0 = tmp(); fmt("  shr.s32 %r, %r, 31;\n  xor.b32 %r, %r, ", s, a, x, a); fmt("%r;\n  clz.b32 %r, %r;\n", s, c0, x); fmt("  setp.eq.u32 %p0, %r, 0;\n  selp.u32 %r, 0xffffffff, %r, %p0;\n", x, rd, c0); break; }
            case dxil::OP_ISNAN: { uint32_t a = load_v(ir, in.ops[1], true); fmt("  setp.nan.f32 %p0, %f, %f;\n  selp.u32 %r, 1, 0, %p0;\n", a, a, rd); break; }
            case dxil::OP_ISINF: case dxil::OP_ISFIN: { uint32_t a = load_v(ir, in.ops[1], false), t = tmp(); fmt("  and.b32 %r, %r, 0x7fffffff;\n", t, a); fmt(op == dxil::OP_ISINF ? "  setp.eq.u32 %p0, %r, 0x7f800000;\n  selp.u32 %r, 1, 0, %p0;\n" : "  setp.lt.u32 %p0, %r, 0x7f800000;\n  selp.u32 %r, 1, 0, %p0;\n", t, rd); break; }
            case dxil::OP_FMAX: case dxil::OP_FMIN: case dxil::OP_IMAX: case dxil::OP_IMIN: case dxil::OP_UMAX: case dxil::OP_UMIN: {
                static const char* M[6] = {"max.f32","min.f32","max.s32","min.s32","max.u32","min.u32"};
                bool fl = (op <= dxil::OP_FMIN); uint32_t a = load_v(ir, in.ops[1], fl), b = load_v(ir, in.ops[2], fl);
                ps("  "); ps(M[op - dxil::OP_FMAX]); fmt(fl ? " %f, %f, %f;\n" : " %r, %r, %r;\n", rd, a, b); break;
            }
            case dxil::OP_FMAD: case dxil::OP_FMA: case dxil::OP_IMAD: case dxil::OP_UMAD: {
                bool fl = (op <= dxil::OP_FMA); uint32_t a = load_v(ir, in.ops[1], fl), b = load_v(ir, in.ops[2], fl), c = load_v(ir, in.ops[3], fl);
                fmt(fl ? "  fma.rn.f32 %f, %f, %f, %f;\n" : "  mad.lo.u32 %r, %r, %r, %r;\n", rd, a, b, c); break;
            }
            case dxil::OP_BFI: { uint32_t w = load_v(ir, in.ops[1], false), o = load_v(ir, in.ops[2], false), v = load_v(ir, in.ops[3], false), r = load_v(ir, in.ops[4], false); fmt("  bfi.b32 %r, %r, %r, %r, ", rd, v, r, o); fmt("%r;\n", w); break; }
            case dxil::OP_IBFE: case dxil::OP_UBFE: { uint32_t w = load_v(ir, in.ops[1], false), o = load_v(ir, in.ops[2], false), v = load_v(ir, in.ops[3], false); fmt(op == dxil::OP_IBFE ? "  bfe.s32 %r, %r, %r, %r;\n" : "  bfe.u32 %r, %r, %r, %r;\n", rd, v, o, w); break; }
            case dxil::OP_DOT2: case dxil::OP_DOT3: case dxil::OP_DOT4: {
                uint32_t n = op - dxil::OP_DOT2 + 2u, a = load_v(ir, in.ops[1], true), b = load_v(ir, in.ops[1 + n], true);
                fmt("  mul.f32 %f, %f, %f;\n", rd, a, b);
                for (uint32_t i = 1; i < n; ++i) { a = load_v(ir, in.ops[1 + i], true); b = load_v(ir, in.ops[1 + n + i], true); fmt("  fma.rn.f32 %f, %f, %f, %f;\n", rd, a, b, rd); }
                break;
            }
            default: st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = op; break;
        }
    }

    HD_STAGE void emit_inst(IrState& ir, const Inst& in) {
        uint32_t rd = (in.vid != 0xFFFFu) ? ir.val[in.vid].reg : 0;
        switch (in.kind) {
            case I_BINOP: {
                static const char* FOP[5] = {"add.f32","sub.f32","mul.f32","div.rn.f32","div.rn.f32"};
                static const char* IOP[13] = {"add.u32","sub.u32","mul.lo.u32","div.u32","div.s32","rem.u32","rem.s32","shl.b32","shr.u32","shr.s32","and.b32","or.b32","xor.b32"};
                bool fl = ir.is_f(in.ty);
                if (in.op >= (fl ? 5u : 13u)) { st = GPUSC_ERR_UNSUPPORTED_OP; return; }
                uint32_t a = load_v(ir, in.ops[0], fl), b = load_v(ir, in.ops[1], fl);
                ps("  "); ps(fl ? FOP[in.op] : IOP[in.op]); fmt(fl ? " %f, %f, %f;\n" : " %r, %r, %r;\n", rd, a, b); break;
            }
            case I_CAST: {
                bool sb = ir.is_b(ir.val[in.ops[0]].ty), db = ir.is_b(in.ty);
                if (in.op >= 3 && in.op <= 6) {
                    static const char* CF[4] = {"  cvt.rzi.u32.f32 %r, %f;\n","  cvt.rzi.s32.f32 %r, %f;\n","  cvt.rn.f32.u32 %f, %r;\n","  cvt.rn.f32.s32 %f, %r;\n"};
                    uint32_t s = load_v(ir, in.ops[0], in.op <= 4); fmt(CF[in.op - 3], rd, s);
                } else if ((in.op == 0 && db) || (in.op == 1 && sb)) { uint32_t s = load_v(ir, in.ops[0], false); fmt("  and.b32 %r, %r, 1;\n", rd, s); }
                else if (in.op == 2 && sb) { uint32_t s = load_v(ir, in.ops[0], false); fmt("  sub.u32 %r, 0, %r;\n", rd, s); }
                else if (in.op == 11) { bool f = ir.is_f(in.ty); uint32_t s = load_v(ir, in.ops[0], f); fmt(f ? "  mov.f32 %f, %f;\n" : "  mov.u32 %r, %r;\n", rd, s); }
                else { st = GPUSC_ERR_UNSUPPORTED_OP; ir.err_det = in.op; }
                break;
            }
            case I_CMP:
                if (in.op == 0u || in.op == 15u) fmt("  mov.u32 %r, %u;\n", rd, in.op ? 1u : 0u);
                else if (in.op < 16u) {
                    static const char* FC[16] = {"eq","eq","gt","ge","lt","le","ne","num","nan","equ","gtu","geu","ltu","leu","neu","eq"};
                    uint32_t a = load_v(ir, in.ops[0], true), b = load_v(ir, in.ops[1], true);
                    ps("  setp."); ps(FC[in.op]); fmt(".f32 %p0, %f, %f;\n  selp.u32 %r, 1, 0, %p0;\n", a, b, rd);
                } else if (in.op >= 32u && in.op <= 41u) {
                    static const char* IC[10] = {"eq.u32","ne.u32","gt.u32","ge.u32","lt.u32","le.u32","gt.s32","ge.s32","lt.s32","le.s32"};
                    uint32_t a = load_v(ir, in.ops[0], false), b = load_v(ir, in.ops[1], false);
                    ps("  setp."); ps(IC[in.op - 32u]); fmt(" %p0, %r, %r;\n  selp.u32 %r, 1, 0, %p0;\n", a, b, rd);
                } else st = GPUSC_ERR_UNSUPPORTED_OP;
                break;
            case I_SEL: {
                bool f = ir.is_f(in.ty); uint32_t c = load_v(ir, in.ops[0], false), tv = load_v(ir, in.ops[1], f), fv = load_v(ir, in.ops[2], f);
                fmt("  setp.ne.u32 %p0, %r, 0;\n", c); fmt(f ? "  selp.f32 %f, %f, %f, %p0;\n" : "  selp.u32 %r, %r, %r, %p0;\n", rd, tv, fv); break;
            }
            case I_CALL: emit_call(ir, in); break;
            case I_EXTVAL: {
                int32_t ai = ir.find_agg(in.ops[0]);
                if (ai < 0 || in.ops[1] >= 4u || !ir.agg[ai].ptx_c[in.ops[1]]) { st = GPUSC_ERR_UNSUPPORTED_OP; break; }
                fmt(ir.is_f(in.ty) ? "  mov.f32 %f, %f;\n" : "  mov.u32 %r, %r;\n", rd, ir.agg[ai].ptx_c[in.ops[1]]); break;
            }
            case I_PHI: break;
            case I_BR: emit_phi_moves(ir, in.bb, in.ops[0]); fmt("  bra BB%u;\n", in.ops[0]); break;
            case I_BRC: {
                uint32_t c = load_v(ir, in.ops[2], false), el = tmp();
                fmt("  setp.ne.u32 %p0, %r, 0;\n  @!%p0 bra E%u;\n", c, el);
                emit_phi_moves(ir, in.bb, in.ops[0]); fmt("  bra BB%u;\nE%u:\n", in.ops[0], el);
                emit_phi_moves(ir, in.bb, in.ops[1]); fmt("  bra BB%u;\n", in.ops[1]); break;
            }
            case I_SW: {
                uint32_t sv = load_v(ir, in.ops[0], false);
                for (uint32_t c = 0; c + 2 < in.n; ++c) {
                    uint32_t nl = tmp(); fmt("  setp.eq.u32 %p0, %r, %u;\n  @!%p0 bra SW%u;\n", sv, ir.cint(in.ops[2 + c]), nl);
                    emit_phi_moves(ir, in.bb, in.pbbs[c]); fmt("  bra BB%u;\nSW%u:\n", in.pbbs[c], nl);
                }
                emit_phi_moves(ir, in.bb, in.ops[1]); fmt("  bra BB%u;\n", in.ops[1]); break;
            }
            case I_RET: case I_UNREACH: ps("  ret;\n"); break;
            default: st = GPUSC_ERR_UNSUPPORTED_OP; break;
        }
    }

    HD_STAGE GpuscStatus emit(IrState& ir, uint8_t* out_bytes, uint32_t out_cap_bytes, uint32_t& out_len_bytes) {
        buf = reinterpret_cast<char*>(out_bytes); cap = out_cap_bytes; len = 0; ov = false; st = GPUSC_OK; ir.nhdl = ir.nagg = 0;
        uint32_t next_r = 3;
        for (uint32_t i = 0; i < ir.ninst; ++i) {
            const Inst& in = ir.inst[i];
            if (in.vid == 0xFFFFu || in.vid >= ir.nval || (in.kind == I_CALL && in.ty < ir.nty && ir.ty[in.ty].kind == T_STRUCT)) continue;
            if (next_r >= 250u) return GPUSC_ERR_OUT_OF_SCRATCH;
            ir.val[in.vid].reg = uint8_t(next_r++);
        }
        tmp_id = next_r + 2u; ir.max_reg = next_r;
        ps(".version 8.0\n.target sm_75\n.address_size 64\n"
           ".visible .entry main_shader(.param .u64 cb0, .param .u64 srv0, .param .u64 uav0) {\n"
           "  .reg .pred %p<4>;\n  .reg .b32 %r<1024>;\n  .reg .f32 %f<1024>;\n  .reg .b64 %rd<8>;\n"
           "  ld.param.u64 %rd0, [cb0];\n  ld.param.u64 %rd1, [srv0];\n  ld.param.u64 %rd2, [uav0];\n"
           "  mov.u32 %r0, %ctaid.x;\n  mov.u32 %r1, %ntid.x;\n  mov.u32 %r2, %tid.x;\n"
           "  mad.lo.u32 %r0, %r0, %r1, %r2;\n");
        for (uint32_t ri = 0; ri < ir.rpo_n && st == GPUSC_OK; ++ri) {
            uint32_t b = ir.rpo[ri]; fmt("BB%u:\n", b);
            for (uint32_t i = ir.bb[b].first, e = i + ir.bb[b].n; i < e && st == GPUSC_OK; ++i) emit_inst(ir, ir.inst[i]);
        }
        ps("}\n"); if (len < cap) buf[len] = '\0';
        if (st != GPUSC_OK) return st;
        if (ov) return GPUSC_ERR_OUTPUT_TOO_SMALL;
        out_len_bytes = len; return GPUSC_OK;
    }
};

} // namespace gpusc
