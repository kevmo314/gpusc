#include <gpusc.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

struct CudaApi {
    void* lib = nullptr; void* ctx = nullptr; int dev = 0;
    int (*cuInit)(unsigned) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
    int (*cuDevicePrimaryCtxRelease)(int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuModuleLoadData)(void**, const void*) = nullptr;
    int (*cuModuleLoad)(void**, const char*) = nullptr;
    int (*cuModuleUnload)(void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
    int (*cuLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*cuCtxSynchronize)(void) = nullptr;

    bool init() {
        for (const char* p : {"libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"})
            if ((lib = dlopen(p, RTLD_NOW))) break;
        if (!lib) return false;
        auto s = [&](auto& f, const char* a, const char* b = nullptr) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, a));
            if (!f && b) f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, b));
            return f != nullptr;
        };
        if (!(s(cuInit,"cuInit") && s(cuDeviceGet,"cuDeviceGet") && s(cuDevicePrimaryCtxRetain,"cuDevicePrimaryCtxRetain") &&
              s(cuDevicePrimaryCtxRelease,"cuDevicePrimaryCtxRelease_v2","cuDevicePrimaryCtxRelease") &&
              s(cuCtxSetCurrent,"cuCtxSetCurrent") && s(cuModuleLoadData,"cuModuleLoadData") && s(cuModuleLoad,"cuModuleLoad") &&
              s(cuModuleUnload,"cuModuleUnload") && s(cuModuleGetFunction,"cuModuleGetFunction") &&
              s(cuMemAlloc,"cuMemAlloc_v2","cuMemAlloc") && s(cuMemFree,"cuMemFree_v2","cuMemFree") &&
              s(cuMemcpyHtoD,"cuMemcpyHtoD_v2","cuMemcpyHtoD") && s(cuLaunchKernel,"cuLaunchKernel") &&
              s(cuCtxSynchronize,"cuCtxSynchronize") && cuInit(0) == 0)) return false;
        return cuDeviceGet(&dev, 0) == 0 && cuDevicePrimaryCtxRetain(&ctx, dev) == 0 && cuCtxSetCurrent(ctx) == 0;
    }

    double time_kernel(void* fn, uint64_t d_cb, uint64_t d_srv, uint64_t d_uav, uint32_t N, int iters = 200) {
        uint64_t d_res = 0;
        void* args[5] = {&d_cb, &d_srv, &d_uav, &N, &d_res};
        uint32_t gx = (N + 63u) / 64u;
        for (int w = 0; w < 5; ++w) cuLaunchKernel(fn, gx, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr);
        cuCtxSynchronize();
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) cuLaunchKernel(fn, gx, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr);
        cuCtxSynchronize();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;
    }
};

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main() {
    CudaApi cu;
    if (!cu.init()) { std::fprintf(stderr, "CUDA init failed\n"); return 1; }
    GpuscContext* ctx = gpusc_create(GPUSC_BACKEND_CUDA, nullptr);
    if (!ctx) { std::fprintf(stderr, "gpusc CUDA init failed\n"); return 1; }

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
    if (cu.cuModuleLoad(&ref_mod, "build/ref_nvcc.cubin") != 0) { std::fprintf(stderr, "Missing build/ref_nvcc.cubin\n"); return 1; }
    uint64_t d_cb = 0, d_srv = 0, d_uav = 0;
    cu.cuMemAlloc(&d_cb, 256); cu.cuMemAlloc(&d_srv, size_t(N) * 16); cu.cuMemAlloc(&d_uav, size_t(N) * 16);
    std::vector<float> h_srv(size_t(N) * 4);
    for (size_t i = 0; i < h_srv.size(); ++i) h_srv[i] = 0.25f + float(i % 97u) * 0.01f;
    cu.cuMemcpyHtoD(d_srv, h_srv.data(), h_srv.size() * 4);

    std::printf("\n=== Emitted SASS (sm_89) Performance vs nvcc -O3 (4,194,304 threads, 200 iters) ===\n");
    std::printf("%-20s %8s %6s %10s %10s %9s\n", "Shader", "Code B", "Regs", "gpusc ms", "nvcc -O3", "Perf");
    for (const auto& c : cases) {
        std::string path = std::string("shaders/compiled/dxil/") + c.name + ".dxil";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        std::vector<uint8_t> dxil(size_t(f.tellg())); f.seekg(0);
        f.read(reinterpret_cast<char*>(dxil.data()), dxil.size());

        std::vector<uint8_t> out(16384);
        GpuscShaderJob job = {0, uint32_t(dxil.size())}; GpuscShaderResult res{};
        gpusc_compile_batch(ctx, GPUSC_TARGET_SM89, dxil.data(), dxil.size(), &job, 1, out.data(), out.size(), &res, nullptr);
        std::vector<uint8_t> cubin(gpusc_cubin_size(res.output_bytes));
        gpusc_wrap_cubin(GPUSC_TARGET_SM89, out.data() + res.output_offset, res.output_bytes, res.num_vgprs, res.lds_bytes, cubin.data(), cubin.size());

        void *gmod = nullptr, *gfn = nullptr, *rfn = nullptr;
        cu.cuModuleLoadData(&gmod, cubin.data());
        cu.cuModuleGetFunction(&gfn, gmod, "gpusc_main");
        cu.cuModuleGetFunction(&rfn, ref_mod, c.ref_fn);
        cu.cuMemcpyHtoD(d_cb, c.cb.data(), c.cb.size() * 4);

        // Alternate the two kernels and take medians so clock ramp-up does not favour either side
        std::vector<double> g, r;
        cu.time_kernel(rfn, d_cb, d_srv, d_uav, N, 400);
        for (int k = 0; k < 9; ++k) {
            if (k & 1) { g.push_back(cu.time_kernel(gfn, d_cb, d_srv, d_uav, N, 100)); r.push_back(cu.time_kernel(rfn, d_cb, d_srv, d_uav, N, 100)); }
            else       { r.push_back(cu.time_kernel(rfn, d_cb, d_srv, d_uav, N, 100)); g.push_back(cu.time_kernel(gfn, d_cb, d_srv, d_uav, N, 100)); }
        }
        std::sort(g.begin(), g.end()); std::sort(r.begin(), r.end());
        double g_ms = g[4], r_ms = r[4];
        std::printf("%-20s %8u %6u %10.3f %10.3f %8.1f%%\n",
                    c.name, res.output_bytes, res.num_vgprs, g_ms, r_ms, (r_ms / g_ms) * 100.0);
        cu.cuModuleUnload(gmod);
    }

    cu.cuModuleUnload(ref_mod);
    cu.cuMemFree(d_cb); cu.cuMemFree(d_srv); cu.cuMemFree(d_uav);
    cu.cuDevicePrimaryCtxRelease(cu.dev);
    gpusc_destroy(ctx);
    return 0;
}
