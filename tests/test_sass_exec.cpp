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

struct CudaApi {
    void* lib = nullptr;
    int (*cuInit)(unsigned) = nullptr;
    int (*cuDeviceGetCount)(int*) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDeviceGetName)(char*, int, int) = nullptr;
    int (*cuDeviceGetAttribute)(int*, int, int) = nullptr;
    int (*cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
    int (*cuDevicePrimaryCtxRelease)(int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuModuleLoadData)(void**, const void*) = nullptr;
    int (*cuModuleUnload)(void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH)(void*, uint64_t, size_t) = nullptr;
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
        return s(cuInit, "cuInit") && s(cuDeviceGetCount, "cuDeviceGetCount") && s(cuDeviceGet, "cuDeviceGet") &&
               s(cuDeviceGetName, "cuDeviceGetName") && s(cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
               s(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
               s(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease") &&
               s(cuCtxSetCurrent, "cuCtxSetCurrent") && s(cuModuleLoadData, "cuModuleLoadData") &&
               s(cuModuleUnload, "cuModuleUnload") && s(cuModuleGetFunction, "cuModuleGetFunction") &&
               s(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc") && s(cuMemFree, "cuMemFree_v2", "cuMemFree") &&
               s(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") && s(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") &&
               s(cuLaunchKernel, "cuLaunchKernel") && s(cuCtxSynchronize, "cuCtxSynchronize") && cuInit(0) == 0;
    }

    bool run(const std::vector<uint8_t>& cubin, const ShaderCase& sc, std::vector<uint32_t>& got) {
        void *mod = nullptr, *fn = nullptr;
        uint64_t d_cb = 0, d_srv = 0, d_uav = 0;
        size_t cb_b = std::max<size_t>(sc.cb.size() * 4, 64), sr_b = std::max<size_t>(sc.srv.size() * 4, 64), ua_b = std::max<size_t>(sc.uav_init.size() * 4, 64);
        if (cuModuleLoadData(&mod, cubin.data()) != 0 || cuModuleGetFunction(&fn, mod, "gpusc_main") != 0) return false;
        bool ok = cuMemAlloc(&d_cb, cb_b) == 0 && cuMemAlloc(&d_srv, sr_b) == 0 && cuMemAlloc(&d_uav, ua_b) == 0;
        if (ok && !sc.cb.empty())       ok = cuMemcpyHtoD(d_cb, sc.cb.data(), sc.cb.size() * 4) == 0;
        if (ok && !sc.srv.empty())      ok = cuMemcpyHtoD(d_srv, sc.srv.data(), sc.srv.size() * 4) == 0;
        if (ok && !sc.uav_init.empty()) ok = cuMemcpyHtoD(d_uav, sc.uav_init.data(), sc.uav_init.size() * 4) == 0;
        if (ok) {
            uint32_t cnt = sc.nthreads; uint64_t d_res = 0;
            void* args[5] = {&d_cb, &d_srv, &d_uav, &cnt, &d_res};
            ok = cuLaunchKernel(fn, (sc.nthreads + 63u) / 64u, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr) == 0 && cuCtxSynchronize() == 0;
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

static bool sm_to_target(int sm, GpuscTargetKind& out) {
    if (sm == 75) { out = GPUSC_TARGET_SM75; return true; }
    if (sm == 80) { out = GPUSC_TARGET_SM80; return true; }
    if (sm == 86) { out = GPUSC_TARGET_SM86; return true; }
    if (sm == 89) { out = GPUSC_TARGET_SM89; return true; }
    return false;
}

int main() {
    GpuscContext* cpu = gpusc_create(GPUSC_BACKEND_CPU, nullptr);
    GpuscContext* cuda = gpusc_create(GPUSC_BACKEND_CUDA, nullptr);
    if (!cpu) { std::fprintf(stderr, "CPU backend failed\n"); return 1; }
    std::printf("CPU: %s | GPU: %s (%s)\n", gpusc_device_name(cpu),
                cuda ? gpusc_backend_name(cuda) : "None", cuda ? gpusc_device_name(cuda) : "None");

    auto cases = build_shader_cases();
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

    int fails = 0;
    const GpuscTargetKind targets[] = {GPUSC_TARGET_SM75, GPUSC_TARGET_SM80, GPUSC_TARGET_SM86, GPUSC_TARGET_SM89};
    for (GpuscTargetKind t : targets) {
        std::vector<uint8_t> oc(cases.size() * 16384), og(cases.size() * 16384);
        std::vector<GpuscShaderResult> rc(cases.size()), rg(cases.size());
        if (gpusc_compile_batch(cpu, t, packed.data(), packed.size(), jobs.data(), cases.size(), oc.data(), oc.size(), rc.data(), nullptr) != GPUSC_OK) return 1;
        if (cuda && gpusc_compile_batch(cuda, t, packed.data(), packed.size(), jobs.data(), cases.size(), og.data(), og.size(), rg.data(), nullptr) != GPUSC_OK) return 1;
        for (size_t i = 0; i < cases.size(); ++i) {
            if (rc[i].status != GPUSC_OK) { std::fprintf(stderr, "[FAIL] target=%d %s st=%u\n", int(t), cases[i].name.c_str(), rc[i].status); fails++; }
            else if (cuda && (rc[i].output_bytes != rg[i].output_bytes || std::memcmp(oc.data() + rc[i].output_offset, og.data() + rg[i].output_offset, rc[i].output_bytes) != 0)) {
                std::fprintf(stderr, "[FAIL] target=%d %s GPU!=CPU\n", int(t), cases[i].name.c_str()); fails++;
            }
        }
    }
    if (fails) return 1;
    std::printf("[PASS] 4/4 SASS targets (sm_75/80/86/89) x 21 shaders compiled bit-exact on %s\n", cuda ? "CUDA GPU == CPU" : "CPU");

    CudaApi cu;
    if (cu.init()) {
        int ndev = 0; cu.cuDeviceGetCount(&ndev);
        for (int di = 0; di < ndev; ++di) {
            int dev = 0, mj = 0, mn = 0; char nm[256] = {};
            cu.cuDeviceGet(&dev, di); cu.cuDeviceGetName(nm, sizeof(nm), dev);
            cu.cuDeviceGetAttribute(&mj, 75, dev); cu.cuDeviceGetAttribute(&mn, 76, dev);
            int sm = mj * 10 + mn; GpuscTargetKind tgt;
            if (!sm_to_target(sm, tgt)) continue;

            std::vector<uint8_t> out(cases.size() * 16384);
            std::vector<GpuscShaderResult> res(cases.size());
            gpusc_compile_batch(cuda ? cuda : cpu, tgt, packed.data(), packed.size(), jobs.data(), cases.size(), out.data(), out.size(), res.data(), nullptr);

            void* ctx = nullptr;
            cu.cuDevicePrimaryCtxRetain(&ctx, dev); cu.cuCtxSetCurrent(ctx);
            std::printf("\n=== Live Direct-SASS Execution on %s (sm_%d, ZERO PTX / ZERO JIT) ===\n", nm, sm);
            int dev_fails = 0;
            for (size_t i = 0; i < cases.size(); ++i) {
                const auto& sc = cases[i];
                std::vector<uint8_t> cubin(gpusc_cubin_size(res[i].output_bytes));
                size_t csz = gpusc_wrap_cubin(tgt, out.data() + res[i].output_offset, res[i].output_bytes, res[i].num_vgprs, res[i].lds_bytes, cubin.data(), cubin.size());
                std::vector<uint32_t> got;
                if (!csz || !cu.run(cubin, sc, got)) { std::fprintf(stderr, "[FAIL] %s launch failed on sm_%d\n", sc.name.c_str(), sm); dev_fails++; continue; }
                float max_err = 0.0f; int bad_idx = -1;
                if (sc.is_unordered_set) {
                    uint32_t cnt = got.empty() ? 0 : got[0];
                    if (cnt != sc.expect[0]) bad_idx = 0;
                    else {
                        std::vector<uint32_t> sgot(got.begin() + 1, got.begin() + 1 + cnt), sexp(sc.expect.begin() + 1, sc.expect.end());
                        std::sort(sgot.begin(), sgot.end()); std::sort(sexp.begin(), sexp.end());
                        if (sgot != sexp) bad_idx = 1;
                    }
                } else {
                    for (size_t k = 0; k < sc.expect.size(); ++k) {
                        if (sc.is_float) {
                            float a = u2f(got[k]), b = u2f(sc.expect[k]), e = std::fabs(a - b);
                            if (e > max_err) max_err = e;
                            if (std::isnan(a) || e > sc.tol) { bad_idx = int(k); break; }
                        } else if (got[k] != sc.expect[k]) { bad_idx = int(k); break; }
                    }
                }
                if (bad_idx >= 0) {
                    if (sc.is_float) std::fprintf(stderr, "[FAIL] %-20s idx=%d got=%g expect=%g\n", sc.name.c_str(), bad_idx, u2f(got[bad_idx]), u2f(sc.expect[bad_idx]));
                    else std::fprintf(stderr, "[FAIL] %-20s idx=%d got=0x%x expect=0x%x\n", sc.name.c_str(), bad_idx, got[bad_idx], sc.expect[bad_idx]);
                    dev_fails++;
                } else {
                    std::printf("[EXEC PASS] %-20s | %4u B SASS | %3u regs | max_err=%.2e\n", sc.name.c_str(), res[i].output_bytes, res[i].num_vgprs, max_err);
                }
            }
            cu.cuDevicePrimaryCtxRelease(dev);
            std::printf("=== sm_%d SUMMARY: %zu/%zu PASSED ===\n", sm, cases.size() - size_t(dev_fails), cases.size());
            fails += dev_fails;
        }
    }

    gpusc_destroy(cuda); gpusc_destroy(cpu);
    return fails ? 1 : 0;
}
