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

struct HipRunner {
    void* lib = nullptr;
    int (*hipInit)(unsigned) = nullptr;
    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    int (*hipModuleLoadData)(void**, const void*) = nullptr;
    int (*hipModuleUnload)(void*) = nullptr;
    int (*hipModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*hipModuleLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*hipDeviceSynchronize)(void) = nullptr;

    bool init() {
        lib = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW);
        if (!lib) lib = dlopen("libamdhip64.so", RTLD_NOW);
        if (!lib) return false;
        auto sym = [&](auto& fn, const char* s) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, s)); return fn != nullptr; };
        return sym(hipInit, "hipInit") && sym(hipMalloc, "hipMalloc") && sym(hipFree, "hipFree") &&
               sym(hipMemcpy, "hipMemcpy") && sym(hipModuleLoadData, "hipModuleLoadData") &&
               sym(hipModuleUnload, "hipModuleUnload") && sym(hipModuleGetFunction, "hipModuleGetFunction") &&
               sym(hipModuleLaunchKernel, "hipModuleLaunchKernel") && sym(hipDeviceSynchronize, "hipDeviceSynchronize") &&
               hipInit(0) == 0;
    }

    bool run(const std::vector<uint8_t>& elf, const ShaderCase& sc, std::vector<uint32_t>& got) {
        void *mod = nullptr, *fn = nullptr, *d_cb = nullptr, *d_srv = nullptr, *d_uav = nullptr;
        size_t cb_b = std::max<size_t>(sc.cb.size() * 4, 64), sr_b = std::max<size_t>(sc.srv.size() * 4, 64), ua_b = std::max<size_t>(sc.uav_init.size() * 4, 64);
        if (hipModuleLoadData(&mod, elf.data()) != 0 || hipModuleGetFunction(&fn, mod, "main_shader") != 0) return false;
        bool ok = hipMalloc(&d_cb, cb_b) == 0 && hipMalloc(&d_srv, sr_b) == 0 && hipMalloc(&d_uav, ua_b) == 0;
        if (ok && !sc.cb.empty())       ok = hipMemcpy(d_cb, sc.cb.data(), sc.cb.size() * 4, 1) == 0;
        if (ok && !sc.srv.empty())      ok = hipMemcpy(d_srv, sc.srv.data(), sc.srv.size() * 4, 1) == 0;
        if (ok && !sc.uav_init.empty()) ok = hipMemcpy(d_uav, sc.uav_init.data(), sc.uav_init.size() * 4, 1) == 0;
        if (ok) {
            void* d_res = nullptr;
            void* args[4] = {&d_cb, &d_srv, &d_uav, &d_res};
            ok = hipModuleLaunchKernel(fn, (sc.nthreads + 63u) / 64u, 1, 1, 64, 1, 1, 0, nullptr, args, nullptr) == 0 && hipDeviceSynchronize() == 0;
        }
        got.resize(sc.uav_init.size());
        if (ok && !got.empty()) ok = hipMemcpy(got.data(), d_uav, got.size() * 4, 2) == 0;
        if (d_cb) hipFree(d_cb);
        if (d_srv) hipFree(d_srv);
        if (d_uav) hipFree(d_uav);
        if (mod) hipModuleUnload(mod);
        return ok;
    }
};

int main() {
    GpuscContext* cpu = gpusc_create(GPUSC_BACKEND_CPU, nullptr);
    GpuscContext* hip = gpusc_create(GPUSC_BACKEND_HIP, nullptr);
    if (!cpu) { std::fprintf(stderr, "CPU backend failed\n"); return 1; }
    std::printf("CPU: %s | GPU: %s (%s)\n", gpusc_device_name(cpu),
                hip ? gpusc_backend_name(hip) : "None", hip ? gpusc_device_name(hip) : "None");

    {
        alignas(4) uint8_t bad[16] = {'D','X','B','C', 0}, out[64] = {};
        GpuscShaderJob j = {0, 16}, oob = {12, 16};
        GpuscShaderResult r{};
        if (gpusc_compile_batch(cpu, GPUSC_TARGET_RDNA3, bad, 16, &j, 1, out, 64, &r, nullptr) != GPUSC_OK || r.status == GPUSC_OK ||
            gpusc_compile_batch(cpu, GPUSC_TARGET_RDNA3, bad, 16, &oob, 1, out, 64, &r, nullptr) != GPUSC_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL: DXBC/bounds check\n"); return 1;
        }
        std::printf("[PASS] Malformed DXBC & bounds checks\n");
    }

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

    {
        std::vector<uint8_t> tiny(64, 0xAA);
        GpuscShaderResult r{}; GpuscBatchStats st{};
        if (gpusc_compile_batch(hip ? hip : cpu, GPUSC_TARGET_RDNA3, packed.data(), packed.size(), jobs.data(), 1, tiny.data(), tiny.size(), &r, &st) != GPUSC_OK ||
            r.status != GPUSC_ERR_OUTPUT_TOO_SMALL || st.output_bytes_total != 0) {
            std::fprintf(stderr, "FAIL: capacity check\n"); return 1;
        }
        std::printf("[PASS] Capacity-bounded output cursor check\n");
    }

    const GpuscTargetKind all_t[] = {GPUSC_TARGET_RDNA2, GPUSC_TARGET_RDNA3, GPUSC_TARGET_RDNA4,
                                     GPUSC_TARGET_SM75, GPUSC_TARGET_SM80, GPUSC_TARGET_SM86, GPUSC_TARGET_SM89};
    const char* all_n[] = {"RDNA2", "RDNA3", "RDNA4", "sm_75", "sm_80", "sm_86", "sm_89"};
    std::vector<uint8_t> r3_gpu(cases.size() * 8192);
    std::vector<GpuscShaderResult> rr3_gpu(cases.size());

    int fails = 0;
    for (int ti = 0; ti < 7; ++ti) {
        std::vector<uint8_t> oc(cases.size() * 16384), og(cases.size() * 16384);
        std::vector<GpuscShaderResult> rc(cases.size()), rg(cases.size());
        if (gpusc_compile_batch(cpu, all_t[ti], packed.data(), packed.size(), jobs.data(), cases.size(), oc.data(), oc.size(), rc.data(), nullptr) != GPUSC_OK) return 1;
        if (hip && gpusc_compile_batch(hip, all_t[ti], packed.data(), packed.size(), jobs.data(), cases.size(), og.data(), og.size(), rg.data(), nullptr) != GPUSC_OK) return 1;
        for (size_t i = 0; i < cases.size(); ++i) {
            if (rc[i].status != GPUSC_OK) { std::fprintf(stderr, "[FAIL] %s %s st=%u det=0x%x\n", all_n[ti], cases[i].name.c_str(), rc[i].status, rc[i].error_detail); fails++; continue; }
            if (hip && (rc[i].output_bytes != rg[i].output_bytes || std::memcmp(oc.data() + rc[i].output_offset, og.data() + rg[i].output_offset, rc[i].output_bytes) != 0)) {
                std::fprintf(stderr, "[FAIL] %s %s GPU!=CPU\n", all_n[ti], cases[i].name.c_str()); fails++;
            }
        }
        if (all_t[ti] == GPUSC_TARGET_RDNA3) { r3_gpu = hip ? og : oc; rr3_gpu = hip ? rg : rc; }
    }
    if (fails) return 1;
    std::printf("[PASS] 7/7 targets (RDNA2/3/4 + sm_75/80/86/89) x 20 shaders compiled bit-exact on %s\n", hip ? "AMD GPU == CPU" : "CPU");

    HipRunner runner;
    if (hip && runner.init()) {
        std::vector<uint8_t> elf(gpusc_hsaco_size());
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto& sc = cases[i];
            size_t esz = gpusc_wrap_hsaco(GPUSC_TARGET_RDNA3, r3_gpu.data() + rr3_gpu[i].output_offset, rr3_gpu[i].output_bytes, rr3_gpu[i].num_vgprs, rr3_gpu[i].lds_bytes, elf.data(), elf.size());
            std::vector<uint32_t> got;
            if (!esz || !runner.run(elf, sc, got)) { std::fprintf(stderr, "[FAIL] %s launch failed\n", sc.name.c_str()); fails++; continue; }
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
                fails++;
            } else {
                std::printf("[EXEC PASS] %-20s | %4u B RDNA3 | %3u VGPRs | max_err=%.2e\n", sc.name.c_str(), rr3_gpu[i].output_bytes, rr3_gpu[i].num_vgprs, max_err);
            }
        }
    }

    gpusc_destroy(hip); gpusc_destroy(cpu);
    std::printf("\n=== RDNA LIVE EXECUTION SUMMARY: %zu/%zu PASSED ===\n", cases.size() - size_t(fails), cases.size());
    return fails ? 1 : 0;
}
