#pragma once
#include "defs.hpp"

namespace gpusc {

struct Dxbc { const uint8_t* bc; uint32_t bc_size, kind, major, minor; };

HD GpuscStatus parse_dxbc(const uint8_t* d, uint32_t sz, Dxbc& o) {
    mem_zero(&o, sizeof(o));
    if (!d || sz < 32) return GPUSC_ERR_BAD_DXBC;
    if (rd_u32(d) == 0xDEC04342u) { o.bc = d; o.bc_size = sz; o.kind = dxil::SHADER_COMPUTE; return GPUSC_OK; }
    if (rd_u32(d) != dxil::FOURCC_DXBC) return GPUSC_ERR_BAD_DXBC;
    uint32_t np = rd_u32(d + 28);
    if (!np || np > 64 || np > (sz - 32u) / 4u) return GPUSC_ERR_BAD_DXBC;
    for (uint32_t i = 0; i < np; ++i) {
        uint32_t po = rd_u32(d + 32 + i * 4);
        if (po > sz || sz - po < 8) return GPUSC_ERR_BAD_DXBC;
        uint32_t fcc = rd_u32(d + po), psz = rd_u32(d + po + 4);
        if (psz > sz - po - 8) return GPUSC_ERR_BAD_DXBC;
        if (fcc == dxil::FOURCC_DXIL) {
            const uint8_t* p = d + po + 8;
            if (psz < 24) return GPUSC_ERR_BAD_DXBC;
            uint32_t pv = rd_u32(p), bco = rd_u32(p + 16), bcs = rd_u32(p + 20);
            o.kind = (pv >> 16) & 0xFFFFu; o.major = (pv >> 4) & 0xFu; o.minor = pv & 0xFu;
            if (bco > psz - 8 || bcs > psz - 8 - bco) return GPUSC_ERR_BAD_DXBC;
            o.bc = p + 8 + bco; o.bc_size = bcs;
        }
    }
    return o.bc ? GPUSC_OK : GPUSC_ERR_NO_DXIL_PART;
}

static constexpr uint32_t MAX_AOPS = 24, MAX_ABBREVS = 32, MAX_BI = 12, MAX_ROPS = 48;
struct AbbrevOp    { uint8_t kind, val; };
struct AbbrevDef   { uint8_t n; AbbrevOp ops[MAX_AOPS]; };
struct AbbrevTable { uint32_t n; AbbrevDef defs[MAX_ABBREVS]; };
struct BlockInfo   { uint32_t bid; AbbrevTable tab; };
struct Record      { uint32_t code, n; uint64_t ops[MAX_ROPS]; };

struct Bitstream {
    const uint8_t* d;
    uint32_t sz, pos;
    bool err;

    HD_FAST void init(const uint8_t* p, uint32_t n) { d = p; sz = n; pos = 0; err = false; }
    HD_FAST bool eof() const { return err || (pos >> 3) >= sz; }
    HD_FAST void align32() { pos = (pos + 31u) & ~31u; }

    HD_FAST uint32_t bits(uint32_t n) {
        if (!n) return 0;
        if (n > 32 || (pos >> 3) >= sz || uint64_t(pos) + n > uint64_t(sz) * 8ull) { err = true; return 0; }
        uint32_t r = 0, s = 0;
        while (n) {
            uint32_t bi = pos >> 3, bo = pos & 7u, tk = 8u - bo;
            if (tk > n) tk = n;
            r |= uint32_t((d[bi] >> bo) & ((1u << tk) - 1u)) << s;
            pos += tk; s += tk; n -= tk;
        }
        return r;
    }

    HD uint64_t vbr64(uint32_t w) {
        if (w < 2 || w > 32) { err = true; return 0; }
        uint64_t r = 0; uint32_t sh = 0, hi = 1u << (w - 1u), m = hi - 1u;
        for (uint32_t i = 0; i < 16; ++i) {
            uint32_t c = bits(w);
            if (err) return 0;
            if (sh < 64) r |= uint64_t(c & m) << sh;
            if (!(c & hi)) return r;
            sh += w - 1u;
        }
        err = true; return 0;
    }
    HD_FAST uint32_t vbr(uint32_t w) { return uint32_t(vbr64(w)); }

    HD bool enter(uint32_t& bid, uint32_t& aw, uint32_t& end_pos) {
        bid = vbr(8); aw = vbr(4); align32();
        uint32_t words = bits(32);
        if (err || aw < 2 || aw > 32 || uint64_t(pos) + uint64_t(words) * 32ull > uint64_t(sz) * 8ull) { err = true; return false; }
        end_pos = uint32_t(uint64_t(pos) + uint64_t(words) * 32ull);
        return true;
    }

    HD bool def_abbrev(AbbrevDef& o) {
        uint32_t n = vbr(5); o.n = 0;
        auto rd_aop = [&](AbbrevOp& op) -> bool {
            op = {0, 0};
            if (bits(1)) { op.val = uint8_t(vbr(8)); return true; }
            uint32_t e = bits(3);
            if (e < 1 || e > 5) { err = true; return false; }
            op.kind = uint8_t(e);
            if (e == 1 || e == 2) op.val = uint8_t(vbr(5));
            return true;
        };
        for (uint32_t i = 0; i < n && !err; ++i) {
            AbbrevOp op; if (!rd_aop(op)) return false;
            if (o.n < MAX_AOPS) o.ops[o.n++] = op;
            if (op.kind == 3 || op.kind == 5) {
                if (op.kind == 3 && i + 1 < n) { AbbrevOp eo; if (!rd_aop(eo)) return false; if (o.n < MAX_AOPS) o.ops[o.n++] = eo; }
                break;
            }
        }
        return !err;
    }

    HD_FAST uint64_t read_op(const AbbrevOp& op) {
        if (op.kind == 0) return op.val;
        if (op.kind == 1) return bits(op.val);
        if (op.kind == 2) return vbr64(op.val);
        if (op.kind == 4) {
            uint32_t c = bits(6);
            return c <= 25 ? ('a' + c) : c <= 51 ? ('A' + c - 26) : c <= 61 ? ('0' + c - 52) : (c == 62 ? '.' : '_');
        }
        return 0;
    }

    HD bool next(uint32_t aw, AbbrevTable& tab, uint32_t& kind, Record& rec) {
        if (eof()) return false;
        uint32_t id = bits(aw);
        if (err) return false;
        if (id == dxil::AB_END) { align32(); kind = 0; return true; }
        if (id == dxil::AB_SUB) { kind = 1; return true; }
        if (id == dxil::AB_DEF) { AbbrevDef def; if (!def_abbrev(def)) return false; if (tab.n < MAX_ABBREVS) tab.defs[tab.n++] = def; kind = 3; return true; }
        kind = 2; rec.n = 0;
        if (id == dxil::AB_UNAB) {
            rec.code = vbr(6); uint32_t n = vbr(6);
            for (uint32_t i = 0; i < n && !err; ++i) { uint64_t v = vbr64(6); if (rec.n < MAX_ROPS) rec.ops[rec.n++] = v; }
            return !err;
        }
        uint32_t idx = id - dxil::AB_FIRST;
        if (idx >= tab.n || !tab.defs[idx].n) { err = true; return false; }
        const AbbrevDef& d = tab.defs[idx];
        rec.code = uint32_t(read_op(d.ops[0]));
        for (uint32_t i = 1; i < d.n && !err; ++i) {
            const AbbrevOp& op = d.ops[i];
            if (op.kind == 3) {
                if (i + 1 >= d.n) { err = true; return false; }
                const AbbrevOp& eo = d.ops[++i]; uint32_t cnt = vbr(6);
                for (uint32_t k = 0; k < cnt && !err; ++k) { uint64_t v = read_op(eo); if (rec.n < MAX_ROPS) rec.ops[rec.n++] = v; }
            } else if (op.kind == 5) {
                uint32_t len = vbr(6); align32();
                if (err || (pos >> 3) > sz || len > sz - (pos >> 3)) { err = true; return false; }
                pos += len * 8u; align32();
            } else { uint64_t v = read_op(op); if (rec.n < MAX_ROPS) rec.ops[rec.n++] = v; }
        }
        return !err;
    }
};

HD_FAST int64_t sign_rot(uint64_t v) { return !(v & 1ull) ? int64_t(v >> 1) : (v != 1ull ? -int64_t(v >> 1) : int64_t(1ull << 63)); }

} // namespace gpusc
