#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

struct ShaderCase {
    std::string name;
    std::vector<uint32_t> cb, srv, uav_init, expect;
    uint32_t nthreads = 64;
    bool is_float = true;
    float tol = 2e-3f;
    bool is_unordered_set = false; /* for atomic stream compaction: out[0]=count, out[1..count]=set */
};

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline float    satf(float x) { return std::max(0.0f, std::min(1.0f, x)); }
static inline float    fracf(float x) { return x - std::floor(x); }
static inline float    lerpf(float a, float b, float t) { return a + (b - a) * t; }

static inline std::vector<ShaderCase> build_shader_cases() {
    std::vector<ShaderCase> cs;
    const uint32_t N = 64;

    /* 1. cs_sine_affine */
    {
        ShaderCase c{"cs_sine_affine", {f2u(2.5f), f2u(-0.75f), N, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 1e-3f};
        for (uint32_t i = 0; i < N; ++i) {
            float x = -3.0f + float(i) * 0.1f;
            c.srv.push_back(f2u(x));
            c.expect[i] = f2u(std::sin(x) * 2.5f - 0.75f);
        }
        cs.push_back(std::move(c));
    }
    /* 2. cs_raw_buffer */
    {
        ShaderCase c{"cs_raw_buffer", {N, 0, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 1e-5f};
        for (uint32_t i = 0; i < N; ++i) {
            float x = float(i) * 0.5f - 10.0f;
            c.srv.push_back(f2u(x));
            c.expect[i] = f2u(x * 2.5f + 1.25f);
        }
        cs.push_back(std::move(c));
    }
    /* 3. cs_branch_select */
    {
        ShaderCase c{"cs_branch_select", {f2u(-1.0f), f2u(1.5f), N, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 2e-3f};
        for (uint32_t i = 0; i < N; ++i) {
            float x = -3.0f + float(i) * 0.12f;
            c.srv.push_back(f2u(x));
            float r = (x < -1.0f) ? (x * x + 1.0f) : ((x < 1.5f) ? (std::cos(x) * 2.0f) : (std::sqrt(std::fabs(x)) - 0.5f));
            c.expect[i] = f2u((i & 1u) ? r : -r);
        }
        cs.push_back(std::move(c));
    }
    /* 4. cs_switch_material */
    {
        ShaderCase c{"cs_switch_material", {N, 0, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 1e-5f};
        const float tab[4] = {0.12f, 0.38f, 0.72f, 0.95f};
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t id = i * 7u + 3u;
            c.srv.push_back(id);
            c.expect[i] = f2u(tab[id & 3u]);
        }
        cs.push_back(std::move(c));
    }
    /* 5. cs_loop_reduce */
    {
        ShaderCase c{"cs_loop_reduce", {8u, N, f2u(0.85f), 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 5e-3f};
        for (uint32_t i = 0; i < N; ++i) {
            float x = float(i) * 0.15f;
            c.srv.push_back(f2u(x));
            float acc = 0.0f, w = 1.0f;
            for (uint32_t k = 0; k < 8u; ++k) { acc += std::sin(x + float(k) * 0.25f) * w; w *= 0.85f; }
            c.expect[i] = f2u(acc);
        }
        cs.push_back(std::move(c));
    }
    /* 6. cs_mandelbrot */
    {
        ShaderCase c{"cs_mandelbrot", {24u, N, f2u(1.0f), 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, false, 0.0f};
        for (uint32_t i = 0; i < N; ++i) {
            float cx = -1.5f + float(i % 8u) * 0.35f, cy = -1.0f + float(i / 8u) * 0.28f;
            c.srv.push_back(f2u(cx)); c.srv.push_back(f2u(cy));
            float zx = 0, zy = 0; uint32_t it = 0;
            for (uint32_t k = 0; k < 24u; ++k) {
                float nx = zx * zx - zy * zy + cx, ny = 2.0f * zx * zy + cy;
                zx = nx; zy = ny;
                if (zx * zx + zy * zy > 4.0f) break;
                it = k + 1;
            }
            c.expect[i] = it;
        }
        cs.push_back(std::move(c));
    }
    /* 7. cs_bitops_hash */
    {
        ShaderCase c{"cs_bitops_hash", {0x12345678u, N, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, false, 0.0f};
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t key = i * 2654435761u + 17u;
            c.srv.push_back(key);
            uint32_t v = key ^ 0x12345678u;
            v = (v ^ 61u) ^ (v >> 16u);
            v = v * 9u;
            v = v ^ (v >> 4u);
            v = v * 0x27d4eb2du;
            v = v ^ (v >> 15u);
            uint32_t bits = __builtin_popcount(v), rev = 0;
            for (int b = 0; b < 32; ++b) if (v & (1u << b)) rev |= 1u << (31 - b);
            c.expect[i] = (v + bits) ^ (rev & 0xFFFFu);
        }
        cs.push_back(std::move(c));
    }
    /* 8. cs_bitfield_ops */
    {
        ShaderCase c{"cs_bitfield_ops", {3u, N, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, false, 0.0f};
        for (uint32_t i = 0; i < N; ++i) {
            int32_t s = int32_t(i) * 47 - 1500;
            uint32_t u = uint32_t(s);
            c.srv.push_back(u);
            int32_t cl = std::max(std::min(s, 1000), -1000);
            uint32_t u1 = u | 1u;
            uint32_t lo = uint32_t(__builtin_ctz(u1));
            uint32_t hi = uint32_t(31 - __builtin_clz(u1)); /* HLSL firstbithigh returns bit index from LSB! */
            uint32_t cnt = uint32_t(__builtin_popcount(u));
            int32_t ar = cl >> 3;
            c.expect[i] = (uint32_t(ar) ^ (lo << 8) ^ (hi << 16)) + cnt;
        }
        cs.push_back(std::move(c));
    }
    /* 9. cs_bitonic_compare */
    {
        ShaderCase c{"cs_bitonic_compare", {4u, 8u, N, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 1e-5f};
        std::vector<float> in(N);
        for (uint32_t i = 0; i < N; ++i) { in[i] = std::sin(float(i) * 1.7f) * 10.0f; c.srv.push_back(f2u(in[i])); }
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t ixj = i ^ 4u;
            float a = in[i], b = in[ixj < N ? ixj : i];
            bool asc = ((i & 8u) == 0u), tmin = (i < ixj) ? asc : !asc;
            c.expect[i] = f2u(tmin ? std::min(a, b) : std::max(a, b));
        }
        cs.push_back(std::move(c));
    }
    /* 10. cs_atomic_hist */
    {
        ShaderCase c{"cs_atomic_hist", {N, 8u, 0, 0}, {}, std::vector<uint32_t>(8, 0), std::vector<uint32_t>(8, 0), N, false, 0.0f};
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t v = i * 13u + 5u;
            c.srv.push_back(v);
            c.expect[v % 8u]++;
        }
        cs.push_back(std::move(c));
    }
    /* 11. cs_atomic_cas (each slot 0..7 starts at 0; exactly one of threads i with (i&7)==slot wins!) */
    {
        ShaderCase c{"cs_atomic_cas", {N, 0, 0, 0}, {}, std::vector<uint32_t>(8, 0), std::vector<uint32_t>(8, 0), N, false, 0.0f};
        for (uint32_t i = 0; i < N; ++i) c.srv.push_back(100u + (i & 7u)); /* all contenders write same value per slot -> deterministic! */
        for (uint32_t s = 0; s < 8; ++s) c.expect[s] = 100u + s;
        cs.push_back(std::move(c));
    }
    /* 12. cs_matrix_skinning */
    {
        float m[16] = {1,0.2f,-0.1f,2, -0.2f,1.1f,0.3f,-1, 0.1f,-0.3f,0.9f,0.5f, 0,0,0,1};
        ShaderCase c{"cs_matrix_skinning", {}, {}, std::vector<uint32_t>(N * 4, 0), std::vector<uint32_t>(N * 4, 0), N, true, 1e-4f};
        for (float v : m) c.cb.push_back(f2u(v));
        c.cb.push_back(N); c.cb.push_back(0); c.cb.push_back(0); c.cb.push_back(0);
        for (uint32_t i = 0; i < N; ++i) {
            float p[4] = {float(i) * 0.1f, float(i) * -0.05f, 1.5f, 1.0f};
            for (int k = 0; k < 4; ++k) c.srv.push_back(f2u(p[k]));
            for (int r = 0; r < 4; ++r)
                c.expect[i * 4 + r] = f2u(m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3] * p[3]);
        }
        cs.push_back(std::move(c));
    }
    /* 13. cs_frustum_cull (atomic stream compaction: out[0] = visible count, out[1..cnt] = visible tids) */
    {
        float pl[16] = {1,0,0,5, -1,0,0,5, 0,1,0,5, 0,-1,0,5};
        ShaderCase c{"cs_frustum_cull", {}, {}, std::vector<uint32_t>(N + 1, 0), {}, N, false, 0.0f, true};
        for (float v : pl) c.cb.push_back(f2u(v));
        c.cb.push_back(N); c.cb.push_back(0); c.cb.push_back(0); c.cb.push_back(0);
        std::vector<uint32_t> vis_ids;
        for (uint32_t i = 0; i < N; ++i) {
            float x = -8.0f + float(i % 16u) * 1.1f, y = -7.0f + float(i / 16u) * 4.5f, z = 0.0f, r = 1.0f;
            c.srv.push_back(f2u(x)); c.srv.push_back(f2u(y)); c.srv.push_back(f2u(z)); c.srv.push_back(f2u(r));
            if ((x + 5 >= -r) && (-x + 5 >= -r) && (y + 5 >= -r) && (-y + 5 >= -r)) vis_ids.push_back(i);
        }
        c.expect.push_back(uint32_t(vis_ids.size()));
        c.expect.insert(c.expect.end(), vis_ids.begin(), vis_ids.end());
        cs.push_back(std::move(c));
    }
    /* 14. cs_vector_math */
    {
        ShaderCase c{"cs_vector_math", {f2u(0.6f), f2u(0.8f), f2u(0.0f), f2u(0.0f), N, 0, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 2e-3f};
        for (uint32_t i = 0; i < N; ++i) {
            float vx = float(i) * 0.2f - 4.0f, vy = 1.5f + float(i % 5u) * 0.3f, vz = -0.5f, vw = -3.7f + float(i) * 0.19f;
            c.srv.push_back(f2u(vx)); c.srv.push_back(f2u(vy)); c.srv.push_back(f2u(vz)); c.srv.push_back(f2u(vw));
            float dd = std::max(vx * vx + vy * vy + vz * vz, 1e-6f);
            float len = std::sqrt(dd), inv = 1.0f / len;
            float d = satf((vx * inv) * 0.6f + (vy * inv) * 0.8f);
            float aw = std::fabs(vw);
            float f = std::floor(aw) + fracf(aw) * 0.5f;
            c.expect[i] = f2u(lerpf(d, len, 0.25f) + std::max(0.0f, std::min(10.0f, f)));
        }
        cs.push_back(std::move(c));
    }
    /* 15. cs_bloom_threshold */
    {
        ShaderCase c{"cs_bloom_threshold", {f2u(1.0f), f2u(0.5f), f2u(1.2f), N}, {}, std::vector<uint32_t>(N * 4, 0), std::vector<uint32_t>(N * 4, 0), N, true, 2e-3f};
        auto aces = [](float x) { return satf((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f)); };
        for (uint32_t i = 0; i < N; ++i) {
            float r = float(i) * 0.05f, g = float(i % 10u) * 0.2f, b = 0.4f;
            c.srv.push_back(f2u(r)); c.srv.push_back(f2u(g)); c.srv.push_back(f2u(b)); c.srv.push_back(f2u(1.0f));
            r *= 1.2f; g *= 1.2f; b *= 1.2f;
            float br = std::max(r, std::max(g, b));
            float soft = std::max(0.0f, std::min(1.0f, br - 1.0f + 0.5f));
            soft = (soft * soft) / (2.0f + 1e-5f);
            float contrib = std::max(soft, br - 1.0f) / std::max(br, 1e-5f);
            c.expect[i * 4 + 0] = f2u(aces(r + r * contrib * 0.25f));
            c.expect[i * 4 + 1] = f2u(aces(g + g * contrib * 0.25f));
            c.expect[i * 4 + 2] = f2u(aces(b + b * contrib * 0.25f));
            c.expect[i * 4 + 3] = f2u(1.0f);
        }
        cs.push_back(std::move(c));
    }
    /* 16. cs_lighting_pbr */
    {
        ShaderCase c{"cs_lighting_pbr",
            {f2u(0.3f),f2u(0.8f),f2u(0.5f),0, f2u(0.0f),f2u(0.5f),f2u(0.86f),0, f2u(2.0f),f2u(1.8f),f2u(1.5f),0, f2u(0.35f),f2u(0.2f),N,0},
            {}, std::vector<uint32_t>(N * 4, 0), std::vector<uint32_t>(N * 4, 0), N, true, 5e-3f};
        auto norm3 = [](float& x, float& y, float& z) { float l = std::sqrt(x*x+y*y+z*z); x/=l; y/=l; z/=l; };
        float lx=0.3f,ly=0.8f,lz=0.5f, vx=0,vy=0.5f,vz=0.86f; norm3(lx,ly,lz); norm3(vx,vy,vz);
        float hx=lx+vx,hy=ly+vy,hz=lz+vz; norm3(hx,hy,hz);
        for (uint32_t i = 0; i < N; ++i) {
            float nx = -0.5f + float(i % 8u) * 0.15f, ny = 0.7f, nz = 0.2f + float(i / 8u) * 0.1f;
            c.srv.push_back(f2u(nx)); c.srv.push_back(f2u(ny)); c.srv.push_back(f2u(nz)); c.srv.push_back(0);
            norm3(nx, ny, nz);
            float nl = std::max(nx*lx+ny*ly+nz*lz, 0.0f), nv = std::max(nx*vx+ny*vy+nz*vz, 0.001f);
            float nh = std::max(nx*hx+ny*hy+nz*hz, 0.0f), vh = std::max(vx*hx+vy*hy+vz*hz, 0.0f);
            float a = 0.35f * 0.35f, a2 = a * a, dn = nh*nh*(a2 - 1.0f) + 1.0f;
            float D = a2 / (3.14159265f * dn * dn + 1e-6f);
            float k = (1.35f * 1.35f) * 0.125f;
            float G = (nv / (nv*(1.0f-k)+k)) * (nl / (nl*(1.0f-k)+k));
            float f0 = lerpf(0.04f, 0.9f, 0.2f), om = 1.0f - vh, om2 = om * om;
            float F = f0 + (1.0f - f0) * (om2 * om2 * om);
            float sp = (D * G * F) / (4.0f * nv * nl + 0.001f), df = 0.8f / 3.14159265f;
            c.expect[i * 4 + 0] = f2u((df + sp) * 2.0f * nl);
            c.expect[i * 4 + 1] = f2u((df + sp) * 1.8f * nl);
            c.expect[i * 4 + 2] = f2u((df + sp) * 1.5f * nl);
            c.expect[i * 4 + 3] = f2u(1.0f);
        }
        cs.push_back(std::move(c));
    }
    /* 17. cs_particle_sim */
    {
        ShaderCase c{"cs_particle_sim", {f2u(0.1f), f2u(-9.8f), f2u(0.7f), N}, {}, std::vector<uint32_t>(N * 8, 0), std::vector<uint32_t>(N * 8, 0), N, true, 1e-4f};
        for (uint32_t i = 0; i < N; ++i) {
            float px = float(i) * 0.1f, py = (i & 1u) ? 0.02f : 2.0f, pz = -1.0f, life = 1.0f;
            float vx = 1.0f, vy = -1.5f, vz = 0.5f, mass = 2.0f;
            for (float v : {px, py, pz, life, vx, vy, vz, mass}) c.srv.push_back(f2u(v));
            life -= 0.1f; vy += -9.8f * 0.1f; px += vx * 0.1f; py += vy * 0.1f; pz += vz * 0.1f;
            if (py < 0.0f) { py = 0.0f; vy = -vy * 0.7f; vx *= 0.95f; vz *= 0.95f; }
            float out[8] = {px, py, pz, std::max(life, 0.0f), vx, vy, vz, mass};
            for (int k = 0; k < 8; ++k) c.expect[i * 8 + k] = f2u(out[k]);
        }
        cs.push_back(std::move(c));
    }
    /* 18. cs_sdf_raymarch */
    {
        ShaderCase c{"cs_sdf_raymarch", {0,0,f2u(-5.0f),0, 0,0,0,f2u(1.0f), N, 32u, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 1e-2f};
        for (uint32_t i = 0; i < N; ++i) {
            float rx = -0.3f + float(i) * 0.01f, ry = 0.05f, rz = 1.0f;
            c.srv.push_back(f2u(rx)); c.srv.push_back(f2u(ry)); c.srv.push_back(f2u(rz)); c.srv.push_back(0);
            float l = std::sqrt(rx*rx+ry*ry+rz*rz); rx/=l; ry/=l; rz/=l;
            float t = 0.0f;
            for (uint32_t s = 0; s < 32u; ++s) {
                float px = rx * t, py = ry * t, pz = -5.0f + rz * t;
                float sdf = std::sqrt(px*px+py*py+pz*pz) - 1.0f;
                t += std::max(sdf, 0.0f);
                if (sdf < 0.001f || t > 100.0f) break;
            }
            c.expect[i] = f2u(std::min(t, 100.0f));
        }
        cs.push_back(std::move(c));
    }
    /* 19. cs_trig_suite */
    {
        ShaderCase c{"cs_trig_suite", {N, 0, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 5e-3f};
        for (uint32_t i = 0; i < N; ++i) {
            float raw = -1.2f + float(i) * 0.04f;
            c.srv.push_back(f2u(raw));
            float x = std::max(-0.8f, std::min(0.8f, raw));
            float y = std::sin(x) + std::cos(x) + std::tan(x * 0.5f) + std::asin(x) + std::acos(x) + std::atan(x)
                    + std::exp2(x) + std::log2(x + 2.0f) + std::ceil(x) + std::trunc(x);
            c.expect[i] = f2u(y);
        }
        cs.push_back(std::move(c));
    }
    /* 20. cs_noise_fbm (small coords so sin(dot(i, (127.1,311.7)))*43758.5 stays within 1e-2 across HW SFU trig) */
    {
        ShaderCase c{"cs_noise_fbm", {f2u(0.25f), N, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, true, 0.08f, false};
        auto h21 = [](float x, float y) { return fracf(std::sin(x * 127.1f + y * 311.7f) * 43758.5453f); };
        auto vn = [&](float px, float py) {
            float ix = std::floor(px), iy = std::floor(py), fx = px - ix, fy = py - iy;
            float ux = fx * fx * (3.0f - 2.0f * fx), uy = fy * fy * (3.0f - 2.0f * fy);
            return lerpf(lerpf(h21(ix, iy), h21(ix + 1, iy), ux), lerpf(h21(ix, iy + 1), h21(ix + 1, iy + 1), ux), uy);
        };
        for (uint32_t i = 0; i < N; ++i) {
            float x = float(i % 8u) * 0.11f + 0.05f, y = float(i / 8u) * 0.11f + 0.05f;
            c.srv.push_back(f2u(x)); c.srv.push_back(f2u(y));
            float px = x * 0.25f, py = y * 0.25f;
            c.expect[i] = f2u(0.5f * vn(px, py) + 0.25f * vn(px * 2, py * 2) + 0.125f * vn(px * 4, py * 4));
        }
        cs.push_back(std::move(c));
    }
    /* 21. cs_const_divide (constant divisors, multiply-add and min/max chains, at the edges of the 32-bit range) */
    {
        ShaderCase c{"cs_const_divide", {N, 12345u, 0, 0}, {}, std::vector<uint32_t>(N, 0), std::vector<uint32_t>(N, 0), N, false, 0.0f};
        const uint32_t edge[16] = {0u, 1u, 6u, 7u, 8u, 9u, 10u, 999u, 1000u, 0x7FFFFFFFu, 0x80000000u, 0x80000001u, 0xFFFFFFFFu, 0xFFFFFFFEu, 0xFFFFFFF6u, 0xFFFF0000u};
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t x = i < 16u ? edge[i] : (i * 2654435761u) >> (i & 15u);
            int32_t s = int32_t(x);
            c.srv.push_back(x);
            uint32_t h = (x / 7u) ^ ((x % 7u) * 3u);
            h = h * 31u + (x / 10u);
            h = h * 31u + (x % 1000u);
            h = h * 31u + ((x >> 16) / 10u) + ((x >> 16) % 10u);
            h = h * 31u + uint32_t(s / 7) + uint32_t(s % -10);
            h = h * 31u + uint32_t(s / -641);
            h = h * 747796405u + 2891336453u;
            h ^= x * 12345u + 0x40000000u;
            c.expect[i] = h + uint32_t(std::min(std::max(s, -1000), 70000)) + std::max(std::min(x, 5000u), 17u);
        }
        cs.push_back(std::move(c));
    }
    return cs;
}
