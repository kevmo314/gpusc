#include <gpusc.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

struct HipApi {
    void* lib = nullptr;
    int (*hipInit)(unsigned) = nullptr;
    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    int (*hipModuleLoadData)(void**, const void*) = nullptr;
    int (*hipModuleLoad)(void**, const char*) = nullptr;
    int (*hipModuleUnload)(void*) = nullptr;
    int (*hipModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*hipModuleLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*hipDeviceSynchronize)(void) = nullptr;

    bool init() {
        lib = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW);
        if (!lib) return false;
        auto s = [&](auto& f, const char* n) { f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, n)); return f != nullptr; };
        return s(hipInit,"hipInit") && s(hipMalloc,"hipMalloc") && s(hipFree,"hipFree") &&
               s(hipMemcpy,"hipMemcpy") && s(hipModuleLoadData,"hipModuleLoadData") && s(hipModuleLoad,"hipModuleLoad") &&
               s(hipModuleUnload,"hipModuleUnload") && s(hipModuleGetFunction,"hipModuleGetFunction") &&
               s(hipModuleLaunchKernel,"hipModuleLaunchKernel") && s(hipDeviceSynchronize,"hipDeviceSynchronize") &&
               hipInit(0) == 0;
    }

    double time_kernel(void* fn, void* d_cb, void* d_srv, void* d_uav, uint32_t N, int iters = 200) {
        void* d_res = nullptr;
        void* args[4] = {&d_cb, &d_srv, &d_uav, &d_res};
        uint32_t gx = (N + 63u) / 64u;
        for (int w = 0; w < 5; ++w)
            hipModuleLaunchKernel(fn, gx, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr);
        hipDeviceSynchronize();
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i)
            hipModuleLaunchKernel(fn, gx, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr);
        hipDeviceSynchronize();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;
    }
};

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main() {
    HipApi hip;
    if (!hip.init()) { std::fprintf(stderr, "HIP init failed\n"); return 1; }
    GpuscContext* ctx = gpusc_create(GPUSC_BACKEND_HIP, nullptr);
    if (!ctx) { std::fprintf(stderr, "gpusc HIP init failed\n"); return 1; }

    struct Case { const char* name; const char* ref_fn; std::vector<uint32_t> cb; };
    const uint32_t N = 4u * 1024u * 1024u;
    Case cases[] = {
        {"cs_sine_affine",     "ref_sine_affine",     {f2u(2.5f), f2u(-0.75f), N, 0}},
        {"cs_matrix_skinning", "ref_matrix_skinning", {f2u(1),f2u(0.2f),f2u(-0.1f),f2u(2), f2u(-0.2f),f2u(1.1f),f2u(0.3f),f2u(-1), f2u(0.1f),f2u(-0.3f),f2u(0.9f),f2u(0.5f), 0,0,0,f2u(1), N,0,0,0}},
        {"cs_bloom_threshold", "ref_bloom_threshold", {f2u(1.0f), f2u(0.5f), f2u(1.2f), N}},
        {"cs_lighting_pbr",    "ref_lighting_pbr",    {f2u(0.3f),f2u(0.8f),f2u(0.5f),0, f2u(0),f2u(0.5f),f2u(0.86f),0, f2u(2),f2u(1.8f),f2u(1.5f),0, f2u(0.35f),f2u(0.2f),N,0}},
        {"cs_mandelbrot",      "ref_mandelbrot",      {24u, N, f2u(1.0f), 0}},
        {"cs_sdf_raymarch",    "ref_sdf_raymarch",    {0,0,f2u(-5.0f),0, 0,0,0,f2u(1.0f), N, 32u, 0, 0}},
    };

    void* ref_mod = nullptr;
    if (hip.hipModuleLoad(&ref_mod, "build/ref_amdclang.hsaco") != 0) {
        std::fprintf(stderr, "Missing build/ref_amdclang.hsaco\n"); return 1;
    }

    void *d_cb = nullptr, *d_srv = nullptr, *d_uav = nullptr;
    hip.hipMalloc(&d_cb, 256);
    hip.hipMalloc(&d_srv, size_t(N) * 16);
    hip.hipMalloc(&d_uav, size_t(N) * 16);
    std::vector<float> h_srv(size_t(N) * 4);
    for (size_t i = 0; i < h_srv.size(); ++i) h_srv[i] = 0.25f + float(i % 97u) * 0.01f;
    hip.hipMemcpy(d_srv, h_srv.data(), h_srv.size() * 4, 1);

    std::printf("\n=== Emitted RDNA3 Shader Runtime Efficiency (4,194,304 threads, 200 iters on RX 7900 XTX) ===\n");
    std::printf("%-20s %8s %6s %10s %10s %9s\n", "Shader", "Code B", "VGPRs", "gpusc ms", "LLVM -O3", "Eff Ratio");
    std::vector<uint8_t> elf(gpusc_hsaco_size());
    for (const auto& c : cases) {
        std::string path = std::string("shaders/compiled/dxil/") + c.name + ".dxil";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        std::vector<uint8_t> dxil(size_t(f.tellg())); f.seekg(0);
        f.read(reinterpret_cast<char*>(dxil.data()), dxil.size());

        std::vector<uint8_t> out(8192);
        GpuscShaderJob job = {0, uint32_t(dxil.size())};
        GpuscShaderResult res{};
        gpusc_compile_batch(ctx, GPUSC_TARGET_RDNA3, dxil.data(), dxil.size(), &job, 1, out.data(), out.size(), &res, nullptr);
        gpusc_wrap_hsaco(GPUSC_TARGET_RDNA3, out.data() + res.output_offset, res.output_bytes, res.num_vgprs, res.lds_bytes, elf.data(), elf.size());

        void *gmod = nullptr, *gfn = nullptr, *rfn = nullptr;
        hip.hipModuleLoadData(&gmod, elf.data());
        hip.hipModuleGetFunction(&gfn, gmod, "main_shader");
        hip.hipModuleGetFunction(&rfn, ref_mod, c.ref_fn);
        hip.hipMemcpy(d_cb, c.cb.data(), c.cb.size() * 4, 1);

        // Alternate the two kernels and take medians so clock ramp-up does not favour either side
        std::vector<double> g, r;
        hip.time_kernel(rfn, d_cb, d_srv, d_uav, N, 400);
        for (int k = 0; k < 9; ++k) {
            if (k & 1) { g.push_back(hip.time_kernel(gfn, d_cb, d_srv, d_uav, N, 100)); r.push_back(hip.time_kernel(rfn, d_cb, d_srv, d_uav, N, 100)); }
            else       { r.push_back(hip.time_kernel(rfn, d_cb, d_srv, d_uav, N, 100)); g.push_back(hip.time_kernel(gfn, d_cb, d_srv, d_uav, N, 100)); }
        }
        std::sort(g.begin(), g.end()); std::sort(r.begin(), r.end());
        double g_ms = g[4], r_ms = r[4];
        std::printf("%-20s %8u %6u %10.3f %10.3f %8.1f%%\n",
                    c.name, res.output_bytes, res.num_vgprs, g_ms, r_ms, (r_ms / g_ms) * 100.0);
        hip.hipModuleUnload(gmod);
    }

    hip.hipModuleUnload(ref_mod);
    hip.hipFree(d_cb); hip.hipFree(d_srv); hip.hipFree(d_uav);
    gpusc_destroy(ctx);
    return 0;
}
