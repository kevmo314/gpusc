#include <gpusc.h>
#include "shader_cases.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static bool read_file(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    out.resize(size_t(f.tellg())); f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), out.size());
    return f.good();
}

struct CudaRunner {
    void* lib = nullptr;
    void* ctx = nullptr;
    int dev = 0;
    int (*cuInit)(unsigned) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuModuleLoadDataEx)(void**, const void*, unsigned, int*, void**) = nullptr;
    int (*cuModuleUnload)(void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH)(void*, uint64_t, size_t) = nullptr;
    int (*cuLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*cuCtxSynchronize)(void) = nullptr;

    bool init() {
        lib = dlopen("libcuda.so.1", RTLD_NOW);
        if (!lib) return false;
        auto sym = [&](auto& fn, const char* s) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, s)); return fn != nullptr; };
        auto sym2 = [&](auto& fn, const char* a, const char* b) { return sym(fn, a) || sym(fn, b); };
        if (!sym(cuInit, "cuInit") || !sym(cuDeviceGet, "cuDeviceGet") ||
            !sym(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") || !sym(cuCtxSetCurrent, "cuCtxSetCurrent") ||
            !sym(cuModuleLoadDataEx, "cuModuleLoadDataEx") || !sym(cuModuleUnload, "cuModuleUnload") ||
            !sym(cuModuleGetFunction, "cuModuleGetFunction") || !sym2(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc") ||
            !sym2(cuMemFree, "cuMemFree_v2", "cuMemFree") || !sym2(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") ||
            !sym2(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") || !sym(cuLaunchKernel, "cuLaunchKernel") ||
            !sym(cuCtxSynchronize, "cuCtxSynchronize")) return false;
        return cuInit(0) == 0 && cuDeviceGet(&dev, 0) == 0 && cuDevicePrimaryCtxRetain(&ctx, dev) == 0 && cuCtxSetCurrent(ctx) == 0;
    }

    bool run(const char* ptx_text, const ShaderCase& sc, std::vector<uint32_t>& got, std::string& err_log) {
        cuCtxSetCurrent(ctx);
        void *mod = nullptr, *fn = nullptr;
        char elog[4096] = {};
        int opts[2] = {5, 6};
        void* ovals[2] = {elog, reinterpret_cast<void*>(size_t(sizeof(elog)))};
        if (cuModuleLoadDataEx(&mod, ptx_text, 2, opts, ovals) != 0) { err_log = elog; return false; }
        if (cuModuleGetFunction(&fn, mod, "main_shader") != 0) { cuModuleUnload(mod); return false; }
        uint64_t d_cb = 0, d_srv = 0, d_uav = 0;
        size_t cb_b = std::max<size_t>(sc.cb.size() * 4, 64);
        size_t sr_b = std::max<size_t>(sc.srv.size() * 4, 64);
        size_t ua_b = std::max<size_t>(sc.uav_init.size() * 4, 64);
        bool ok = cuMemAlloc(&d_cb, cb_b) == 0 && cuMemAlloc(&d_srv, sr_b) == 0 && cuMemAlloc(&d_uav, ua_b) == 0;
        if (ok && !sc.cb.empty())       ok = cuMemcpyHtoD(d_cb, sc.cb.data(), sc.cb.size() * 4) == 0;
        if (ok && !sc.srv.empty())      ok = cuMemcpyHtoD(d_srv, sc.srv.data(), sc.srv.size() * 4) == 0;
        if (ok && !sc.uav_init.empty()) ok = cuMemcpyHtoD(d_uav, sc.uav_init.data(), sc.uav_init.size() * 4) == 0;
        if (ok) {
            void* args[3] = {&d_cb, &d_srv, &d_uav};
            uint32_t gx = (sc.nthreads + 63u) / 64u;
            ok = cuLaunchKernel(fn, gx, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr) == 0 && cuCtxSynchronize() == 0;
        }
        got.resize(sc.uav_init.size());
        if (ok && !got.empty()) ok = cuMemcpyDtoH(got.data(), d_uav, got.size() * 4) == 0;
        if (d_cb) cuMemFree(d_cb);
        if (d_srv) cuMemFree(d_srv);
        if (d_uav) cuMemFree(d_uav);
        if (mod) cuModuleUnload(mod);
        return ok;
    }
};

int main() {
    GpuscContext* cpu  = gpusc_create(GPUSC_BACKEND_CPU, nullptr);
    GpuscContext* cuda = gpusc_create(GPUSC_BACKEND_CUDA, nullptr);
    if (!cpu || !cuda) { std::fprintf(stderr, "CUDA/CPU init failed\n"); return 1; }
    std::printf("CUDA: %s | CPU: %s\n", gpusc_device_name(cuda), gpusc_device_name(cpu));

    auto cases = build_shader_cases();
    constexpr uint32_t PTX_CAP = 24576;
    std::vector<uint8_t> packed;
    std::vector<GpuscShaderJob> jobs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<uint8_t> dxil;
        fs::path p = fs::path("shaders/compiled/dxil") / (cases[i].name + ".dxil");
        if (!read_file(p, dxil)) { std::fprintf(stderr, "Missing %s\n", p.c_str()); return 1; }
        while (packed.size() & 3u) packed.push_back(0);
        jobs[i] = {uint32_t(packed.size()), uint32_t(dxil.size())};
        packed.insert(packed.end(), dxil.begin(), dxil.end());
    }

    std::vector<uint8_t> p_cpu(cases.size() * PTX_CAP), p_gpu(cases.size() * PTX_CAP);
    std::vector<GpuscShaderResult> r_cpu(cases.size()), r_gpu(cases.size());
    if (gpusc_compile_batch(cpu,  GPUSC_TARGET_PTX, packed.data(), packed.size(), jobs.data(), cases.size(), p_cpu.data(), p_cpu.size(), r_cpu.data(), nullptr) != GPUSC_OK ||
        gpusc_compile_batch(cuda, GPUSC_TARGET_PTX, packed.data(), packed.size(), jobs.data(), cases.size(), p_gpu.data(), p_gpu.size(), r_gpu.data(), nullptr) != GPUSC_OK) {
        std::fprintf(stderr, "compile_batch failed\n"); return 1;
    }

    int fails = 0;
    CudaRunner runner;
    if (!runner.init()) { std::fprintf(stderr, "CudaRunner init failed\n"); return 1; }
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& sc = cases[i];
        bool eq = r_cpu[i].status == GPUSC_OK && r_gpu[i].status == GPUSC_OK &&
                  r_cpu[i].output_bytes == r_gpu[i].output_bytes &&
                  std::memcmp(p_cpu.data() + r_cpu[i].output_offset, p_gpu.data() + r_gpu[i].output_offset, r_cpu[i].output_bytes + 1) == 0;
        if (!eq) { std::fprintf(stderr, "[FAIL] %s CUDA!=CPU mismatch\n", sc.name.c_str()); fails++; continue; }

        const char* ptx = reinterpret_cast<const char*>(p_gpu.data() + r_gpu[i].output_offset);
        std::vector<uint32_t> got;
        std::string elog;
        if (!runner.run(ptx, sc, got, elog)) {
            std::fprintf(stderr, "[FAIL] %s PTX->SASS JIT/launch failed: %s\n", sc.name.c_str(), elog.c_str());
            fails++; continue;
        }
        float max_err = 0.0f;
        int bad_idx = -1;
        if (sc.is_unordered_set) {
            uint32_t cnt = got.empty() ? 0 : got[0];
            if (cnt != sc.expect[0]) bad_idx = 0;
            else {
                std::vector<uint32_t> sgot(got.begin() + 1, got.begin() + 1 + cnt);
                std::vector<uint32_t> sexp(sc.expect.begin() + 1, sc.expect.end());
                std::sort(sgot.begin(), sgot.end());
                std::sort(sexp.begin(), sexp.end());
                if (sgot != sexp) bad_idx = 1;
            }
        } else {
            for (size_t k = 0; k < sc.expect.size(); ++k) {
                if (sc.is_float) {
                    float a = u2f(got[k]), b = u2f(sc.expect[k]);
                    float e = std::fabs(a - b);
                    if (e > max_err) max_err = e;
                    if (std::isnan(a) || e > sc.tol) { bad_idx = int(k); break; }
                } else if (got[k] != sc.expect[k]) {
                    bad_idx = int(k); break;
                }
            }
        }
        if (bad_idx >= 0) {
            if (sc.is_float)
                std::fprintf(stderr, "[FAIL] %-20s idx=%d got=%g expect=%g (tol=%g)\n",
                             sc.name.c_str(), bad_idx, u2f(got[bad_idx]), u2f(sc.expect[bad_idx]), sc.tol);
            else
                std::fprintf(stderr, "[FAIL] %-20s idx=%d got=0x%x expect=0x%x\n",
                             sc.name.c_str(), bad_idx, got[bad_idx], sc.expect[bad_idx]);
            fails++;
        } else {
            std::printf("[EXEC PASS] %-20s | %5u B PTX | max_err=%.2e\n", sc.name.c_str(), r_gpu[i].output_bytes, max_err);
        }
    }

    gpusc_destroy(cuda);
    gpusc_destroy(cpu);
    std::printf("\n=== NVIDIA PTX->SASS LIVE EXECUTION SUMMARY: %zu/%zu PASSED ===\n", cases.size() - size_t(fails), cases.size());
    return fails ? 1 : 0;
}
