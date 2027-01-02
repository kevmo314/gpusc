// Evolves code generator settings on the GPU: every launch compiles all shaders under 256 settings and ranks them by estimated run time.
// Usage: tune_search <target 0..6> <train dir> <held-out dir> [generations] [list size]
#include <gpusc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
static constexpr uint32_t POP = 256, ELITE = 32;

struct Corpus { std::vector<uint8_t> in; std::vector<GpuscShaderJob> jobs; };
struct Cand { GpuscTune t; double score; std::vector<float> rel; }; // estimates relative to the default

static Corpus load(const char* dir) {
    Corpus c; std::vector<fs::path> v;
    for (const auto& e : fs::recursive_directory_iterator(dir)) if (e.path().extension() == ".dxil") v.push_back(e.path());
    std::sort(v.begin(), v.end());
    for (const auto& p : v) {
        std::ifstream f(p, std::ios::binary); std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
        while (c.in.size() & 3u) c.in.push_back(0);
        c.jobs.push_back({uint32_t(c.in.size()), uint32_t(b.size())}); c.in.insert(c.in.end(), b.begin(), b.end());
    }
    return c;
}

static uint64_t compiles = 0; static double ms = 0;
static std::vector<Cand> rank(GpuscContext* g, GpuscTargetKind tgt, const Corpus& c, std::vector<GpuscTune> t) {
    t.insert(t.begin(), gpusc_tune(tgt, 0)); uint32_t n = uint32_t(c.jobs.size()), m = uint32_t(t.size());
    std::vector<uint32_t> cost(size_t(n) * m); std::vector<uint8_t> out(size_t(n) * 24576u); std::vector<GpuscShaderResult> r(n); GpuscBatchStats st{};
    if (gpusc_compile_search(g, tgt, c.in.data(), c.in.size(), c.jobs.data(), n, t.data(), m, out.data(), out.size(), r.data(), nullptr, cost.data(), &st) != GPUSC_OK) { std::fprintf(stderr, "search failed\n"); std::exit(1); }
    compiles += uint64_t(n) * m; ms += st.kernel_ms;
    std::vector<Cand> v;
    for (uint32_t k = 1; k < m; ++k) {
        Cand a{t[k], 0, {}}; uint32_t cnt = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t b = cost[size_t(i) * m], x = cost[size_t(i) * m + k]; float q = (b == 0xFFFFFFFFu || !b) ? 1.f : x == 0xFFFFFFFFu ? 100.f : float(double(x) / b);
            a.rel.push_back(q); a.score += std::log(q); ++cnt;
        }
        a.score = std::exp(a.score / std::max(cnt, 1u)); v.push_back(std::move(a));
    }
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "Usage: tune_search <target 0..6> <train dir> <held-out dir> [generations] [list size]\n"); return 1; }
    GpuscTargetKind tgt = GpuscTargetKind(std::atoi(argv[1])); uint32_t gens = argc > 4 ? uint32_t(std::atoi(argv[4])) : 30u, want = argc > 5 ? uint32_t(std::atoi(argv[5])) : 16u;
    Corpus tr = load(argv[2]), te = load(argv[3]); GpuscContext* g = gpusc_create(GPUSC_BACKEND_AUTO, nullptr);
    if (!g || tr.jobs.empty() || te.jobs.empty()) { std::fprintf(stderr, "No GPU backend or no shaders\n"); return 1; }
    std::mt19937 rng(7); auto R = [&](uint32_t n) { return uint32_t(rng() % n); }; bool nv = tgt >= GPUSC_TARGET_SM75;
    auto mutate = [&](GpuscTune& t) {
        switch (R(nv ? 14u : 13u)) {
            case 0: t.lat = uint8_t(R(9)); break;       case 1: t.w_lat = uint8_t(R(9)); break;   case 2: t.w_height = uint8_t(R(9)); break;
            case 3: t.w_kill = uint8_t(R(9)); break;    case 4: t.w_phi = uint8_t(R(9)); break;   case 5: t.w_fuse = uint8_t(R(9)); break;
            case 6: t.w_upd = uint8_t(R(13)); break;    case 7: t.w_noise = uint8_t(R(2) ? 0 : 1 + R(6)); t.seed = uint16_t(rng()); break;
            case 8: t.window = uint8_t(R(3) ? 32 : 8 + R(25)); break; case 9: t.free_cmp = uint8_t(R(2)); break; case 10: t.ra = uint8_t(R(3)); break;
            case 11: t.licm = uint8_t(R(4) * 8u); break; case 12: t.unroll = uint8_t(1u << R(4)); break; case 13: t.lits = uint8_t(R(9) * 2u); break;
        }
    };
    std::vector<Cand> pool; std::set<std::string> seen; auto wall = std::chrono::steady_clock::now();
    for (uint32_t gen = 0; gen < gens; ++gen) {
        std::vector<GpuscTune> t;
        for (uint32_t tries = 0; t.size() < POP && tries < POP * 50u; ++tries) {
            GpuscTune x = gpusc_tune(tgt, 0);
            if (pool.empty()) for (uint32_t k = 0, n = R(8); k < n; ++k) mutate(x);
            else {
                uint32_t e = uint32_t(std::min<size_t>(ELITE, pool.size())); x = pool[R(e)].t; const GpuscTune& y = pool[R(e)].t;
                if (R(2)) for (size_t b = 0; b < offsetof(GpuscTune, seed); ++b) if (R(2)) reinterpret_cast<uint8_t*>(&x)[b] = reinterpret_cast<const uint8_t*>(&y)[b];
                for (uint32_t k = 0, n = 1 + R(3); k < n; ++k) mutate(x);
            }
            if (!x.w_noise) x.seed = 0;
            if (seen.insert(std::string(reinterpret_cast<char*>(&x), sizeof x)).second) t.push_back(x);
        }
        for (Cand& a : rank(g, tgt, tr, t)) pool.push_back(std::move(a));
        std::stable_sort(pool.begin(), pool.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; });
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall).count();
    std::printf("# %zu settings x %zu shaders = %llu compilations, %.1f s on the GPU, %.1f s in all\n", pool.size(), tr.jobs.size(), (unsigned long long)compiles, ms / 1e3, wall_s);
    auto show = [&](const char* tag, const std::vector<const Cand*>& v) {
        std::vector<GpuscTune> t; for (const Cand* c : v) t.push_back(c->t);
        std::vector<Cand> h = rank(g, tgt, te, t); std::vector<float> a(tr.jobs.size(), 1.f), b(te.jobs.size(), 1.f);
        for (size_t k = 0; k < v.size(); ++k) {
            double sa = 0, sb = 0; for (size_t i = 0; i < a.size(); ++i) { a[i] = std::min(a[i], v[k]->rel[i]); sa += std::log(a[i]); } for (size_t i = 0; i < b.size(); ++i) { b[i] = std::min(b[i], h[k].rel[i]); sb += std::log(b[i]); }
            const GpuscTune& x = t[k];
            std::printf("%s %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u # train %.4f held-out %.4f | best so far %.4f %.4f\n", tag, x.lat, x.w_lat, x.w_height, x.w_kill, x.w_phi, x.w_fuse, x.w_upd, x.w_noise, x.window, x.free_cmp, x.ra, x.seed, x.nv, x.licm, x.lits, x.unroll,
                        v[k]->score, h[k].score, std::exp(sa / double(a.size())), std::exp(sb / double(b.size())));
        }
    };
    // Single best settings, without the random component, and distinct ones that complement each other best shader by shader
    std::vector<const Cand*> top, list; std::vector<float> best(tr.jobs.size(), 1.f);
    for (const Cand& c : pool) if (!c.t.w_noise && top.size() < want && (top.empty() || top.back()->rel != c.rel)) top.push_back(&c); // equal estimates: same code
    for (uint32_t k = 0; k < want; ++k) {
        const Cand* b = nullptr; double bs = 1e9;
        for (const Cand& c : pool) { double s = 0; for (size_t i = 0; i < best.size(); ++i) s += std::log(std::min(best[i], c.rel[i])); if (s < bs - 1e-9) { bs = s; b = &c; } }
        if (!b) break;
        for (size_t i = 0; i < best.size(); ++i) best[i] = std::min(best[i], b->rel[i]);
        list.push_back(b);
    }
    show("single", top); show("list", list); gpusc_destroy(g); return 0;
}
