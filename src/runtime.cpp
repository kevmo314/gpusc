#include <gpusc.h>
#include "pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

__asm__(
    ".section .rodata\n.balign 8\n"
    ".global _gpusc_rdna_elf_bin\n_gpusc_rdna_elf_bin:\n.incbin \"src/rdna3_elf.bin\"\n"
    ".balign 8\n.global _gpusc_sass_elf_bin\n_gpusc_sass_elf_bin:\n.incbin \"src/sass_elf.bin\"\n"
    ".previous\n");
extern "C" const uint8_t _gpusc_rdna_elf_bin[];
extern "C" const uint8_t _gpusc_sass_elf_bin[];
static constexpr size_t RDNA_PRE = 2304, RDNA_TEXT = 33408, RDNA_SUF = 2032, RDNA_TOT = RDNA_PRE + RDNA_TEXT + RDNA_SUF;
static constexpr size_t SASS_PRE = 0x780, SASS_SUF = 1064, SASS_PH_OFF = 0x380;
static constexpr size_t SASS_SHARED = 64 + 56; // extra section + program header declaring shared memory
static constexpr uint32_t SASS_SHARED_NAME = 0x77;       // ".nv.shared.gpusc_main" in .shstrtab

struct GpuBuf  { uint64_t ptr = 0; size_t cap = 0; };
struct HostBuf { void*    ptr = nullptr; size_t cap = 0; };

struct GpuscContext {
    GpuscBackendKind kind = GPUSC_BACKEND_CPU;
    std::string bname = "CPU Reference", dname;
    void *lib = nullptr, *mod = nullptr, *fn = nullptr, *cu_ctx = nullptr;
    int cu_dev = 0;
    uint32_t block_sz = 64, max_workers = 8192;
    uint32_t wave = 32, max_waves = 3072; // lanes per wave / warp; how many of them the GPU keeps resident
    GpuBuf  b_sc, b_in, b_job, b_out, b_cur, b_res, b_tun, b_cost, b_ord;
    HostBuf h_in, h_job, h_out, h_res, h_cost;
    std::vector<void*> user_pinned;

    int (*mod_load)(void**, const char*) = nullptr;
    int (*mod_unload)(void*) = nullptr;
    int (*mod_fn)(void**, void*, const char*) = nullptr;
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*sync)(void) = nullptr;

    int (*hipInit)(unsigned) = nullptr;
    int (*hipGetDeviceCount)(int*) = nullptr;
    int (*hipDeviceGetName)(char*, int, int) = nullptr;
    int (*hipMemGetInfo)(size_t*, size_t*) = nullptr;
    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipHostMalloc)(void**, size_t, unsigned) = nullptr;
    int (*hipHostFree)(void*) = nullptr;
    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;

    int (*cuInit)(unsigned) = nullptr;
    int (*cuDeviceGetCount)(int*) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDeviceGetName)(char*, int, int) = nullptr;
    int (*cuDeviceGetAttribute)(int*, int, int) = nullptr;
    int (*cuDeviceTotalMem)(size_t*, int) = nullptr;
    int (*cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
    int (*cuDevicePrimaryCtxRelease)(int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemAllocHost)(void**, size_t) = nullptr;
    int (*cuMemFreeHost)(void*) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH)(void*, uint64_t, size_t) = nullptr;
};

static bool ensure_dev(GpuscContext* c, GpuBuf& b, size_t need) {
    if (need <= b.cap && b.ptr) return true;
    size_t sz = need < 4096 ? 4096 : need;
    if (c->kind == GPUSC_BACKEND_HIP) {
        if (b.ptr) c->hipFree(reinterpret_cast<void*>(b.ptr));
        void* p = nullptr; if (c->hipMalloc(&p, sz) != 0) { b = {}; return false; }
        b = {reinterpret_cast<uint64_t>(p), sz}; return true;
    }
    if (b.ptr) c->cuMemFree(b.ptr);
    uint64_t p = 0; if (c->cuMemAlloc(&p, sz) != 0) { b = {}; return false; }
    b = {p, sz}; return true;
}

static bool ensure_pinned(GpuscContext* c, HostBuf& b, size_t need) {
    if (need <= b.cap && b.ptr) return true;
    size_t sz = need < 4096 ? 4096 : need; void* p = nullptr;
    if (c->kind == GPUSC_BACKEND_HIP && c->hipHostMalloc) { if (b.ptr) c->hipHostFree(b.ptr); if (c->hipHostMalloc(&p, sz, 0) != 0) { b = {}; return false; } }
    else if (c->kind == GPUSC_BACKEND_CUDA && c->cuMemAllocHost) { if (b.ptr) c->cuMemFreeHost(b.ptr); if (c->cuMemAllocHost(&p, sz) != 0) { b = {}; return false; } }
    else return false;
    b = {p, sz}; return true;
}

static bool is_pinned(const GpuscContext* c, const void* p) { for (void* q : c->user_pinned) if (q == p) return true; return false; }
static bool copy_h2d(GpuscContext* c, uint64_t dst, const void* src, size_t n) { return c->kind == GPUSC_BACKEND_HIP ? c->hipMemcpy(reinterpret_cast<void*>(dst), src, n, 1) == 0 : c->cuMemcpyHtoD(dst, src, n) == 0; }
static bool copy_d2h(GpuscContext* c, void* dst, uint64_t src, size_t n) { return c->kind == GPUSC_BACKEND_HIP ? c->hipMemcpy(dst, reinterpret_cast<void*>(src), n, 2) == 0 : c->cuMemcpyDtoH(dst, src, n) == 0; }
static bool stage_h2d(GpuscContext* c, uint64_t dst, HostBuf& hb, const void* src, size_t n) {
    if (!is_pinned(c, src) && ensure_pinned(c, hb, n)) { std::memcpy(hb.ptr, src, n); src = hb.ptr; }
    return copy_h2d(c, dst, src, n);
}
static bool stage_d2h(GpuscContext* c, void* dst, HostBuf& hb, uint64_t src, size_t n) {
    bool pin = !is_pinned(c, dst) && ensure_pinned(c, hb, n);
    if (!copy_d2h(c, pin ? hb.ptr : dst, src, n)) return false;
    if (pin) std::memcpy(dst, hb.ptr, n);
    return true;
}
static void* dlopen_any(const char* const* ps, int n) { for (int i = 0; i < n; ++i) if (void* h = dlopen(ps[i], RTLD_NOW)) return h; return nullptr; }
#define SYM(c, f, s) ((c)->f = reinterpret_cast<decltype((c)->f)>(dlsym((c)->lib, s)))
#define SYM2(c, f, s2, s1) (SYM(c, f, s2) ? (c)->f : SYM(c, f, s1))

static bool load_mod(GpuscContext* c, const char* const* cands, int n) {
    for (int i = 0; i < n; ++i) {
        if (c->mod_load(&c->mod, cands[i]) == 0 && c->mod_fn(&c->fn, c->mod, "gpusc_compile_batch_kernel") == 0) return true;
        if (c->mod) { c->mod_unload(c->mod); c->mod = nullptr; }
    }
    return false;
}

static bool init_hip(GpuscContext* c, const char* kpath) {
    const char* libs[] = {"/opt/rocm/lib/libamdhip64.so", "libamdhip64.so", "libamdhip64.so.7"};
    if (!(c->lib = dlopen_any(libs, 3))) return false;
    if (!SYM(c, hipInit, "hipInit") || !SYM(c, hipGetDeviceCount, "hipGetDeviceCount") || !SYM(c, hipDeviceGetName, "hipDeviceGetName") ||
        !SYM(c, hipMalloc, "hipMalloc") || !SYM(c, hipFree, "hipFree") || !SYM(c, hipMemcpy, "hipMemcpy") ||
        !SYM(c, mod_load, "hipModuleLoad") || !SYM(c, mod_unload, "hipModuleUnload") || !SYM(c, mod_fn, "hipModuleGetFunction") ||
        !SYM(c, launch, "hipModuleLaunchKernel") || !SYM(c, sync, "hipDeviceSynchronize")) return false;
    SYM(c, hipMemGetInfo, "hipMemGetInfo"); SYM(c, hipHostMalloc, "hipHostMalloc"); SYM(c, hipHostFree, "hipHostFree");

    int cnt = 0; if (c->hipInit(0) != 0 || c->hipGetDeviceCount(&cnt) != 0 || cnt <= 0) return false;
    char nm[256] = {}; c->dname = (c->hipDeviceGetName(nm, sizeof(nm), 0) == 0) ? nm : "AMD ROCm GPU";
    c->bname = "AMD ROCm HIP"; c->kind = GPUSC_BACKEND_HIP; c->block_sz = 64; c->max_workers = 8192; // 3072 waves: 96 CUs x 2 SIMDs x 16; more than fit just queue
    size_t fr = 0, tot = 0;
    if (c->hipMemGetInfo && c->hipMemGetInfo(&fr, &tot) == 0 && tot) {
        size_t cap = std::max<size_t>((tot / 8) / sizeof(gpusc::Scratch), 64);
        if (c->max_workers > cap) c->max_workers = uint32_t((cap / 64) * 64);
    }
    const char* cands[3]; int nc = 0; if (kpath && kpath[0]) cands[nc++] = kpath;
    cands[nc++] = "build/gpusc_kernel.hsaco"; cands[nc++] = "./gpusc_kernel.hsaco";
    return load_mod(c, cands, nc);
}

static bool init_cuda(GpuscContext* c, const char* kpath) {
    const char* libs[] = {"libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1"};
    if (!(c->lib = dlopen_any(libs, 4))) return false;
    if (!SYM(c, cuInit, "cuInit") || !SYM(c, cuDeviceGetCount, "cuDeviceGetCount") || !SYM(c, cuDeviceGet, "cuDeviceGet") ||
        !SYM(c, cuDeviceGetName, "cuDeviceGetName") || !SYM(c, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") ||
        !SYM2(c, cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease") ||
        !SYM(c, cuCtxSetCurrent, "cuCtxSetCurrent") || !SYM(c, mod_load, "cuModuleLoad") || !SYM(c, mod_unload, "cuModuleUnload") ||
        !SYM(c, mod_fn, "cuModuleGetFunction") || !SYM2(c, cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc") || !SYM2(c, cuMemFree, "cuMemFree_v2", "cuMemFree") ||
        !SYM2(c, cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") || !SYM2(c, cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") ||
        !SYM(c, launch, "cuLaunchKernel") || !SYM(c, sync, "cuCtxSynchronize")) return false;
    SYM(c, cuDeviceGetAttribute, "cuDeviceGetAttribute"); SYM2(c, cuDeviceTotalMem, "cuDeviceTotalMem_v2", "cuDeviceTotalMem");
    SYM2(c, cuMemAllocHost, "cuMemAllocHost_v2", "cuMemAllocHost"); SYM(c, cuMemFreeHost, "cuMemFreeHost");

    int cnt = 0, best = 0, best_sms = -1;
    if (c->cuInit(0) != 0 || c->cuDeviceGetCount(&cnt) != 0 || cnt <= 0) return false;
    for (int i = 0; i < cnt; ++i) {
        int d = 0, sms = 0;
        if (c->cuDeviceGet(&d, i) == 0) { if (c->cuDeviceGetAttribute) c->cuDeviceGetAttribute(&sms, 16, d); if (sms > best_sms) { best_sms = sms; best = i; } }
    }
    if (c->cuDeviceGet(&c->cu_dev, best) != 0) return false;
    char nm[256] = {}; c->dname = (c->cuDeviceGetName(nm, sizeof(nm), c->cu_dev) == 0) ? nm : "NVIDIA CUDA GPU";
    uint32_t sms = best_sms > 0 ? uint32_t(best_sms) : 48u, warp = 32u;
    if (c->cuDeviceGetAttribute) {
        int w = 0, mj = 0, mn = 0;
        if (c->cuDeviceGetAttribute(&w, 10, c->cu_dev) == 0 && w > 0) warp = uint32_t(w);
        if (c->cuDeviceGetAttribute(&mj, 75, c->cu_dev) == 0 && c->cuDeviceGetAttribute(&mn, 76, c->cu_dev) == 0) {
            char suf[64]; std::snprintf(suf, sizeof(suf), " (sm_%d%d, %u SMs)", mj, mn, sms); c->dname += suf;
        }
    }
    uint32_t mw = std::min<uint32_t>(std::max<uint32_t>(sms * warp * 2u, 512u), 8192u);
    size_t vm = 0;
    if (c->cuDeviceTotalMem && c->cuDeviceTotalMem(&vm, c->cu_dev) == 0 && vm) mw = std::min<uint32_t>(mw, uint32_t(std::max<size_t>((vm / 8) / sizeof(gpusc::Scratch), warp)));
    c->block_sz = c->wave = warp; c->max_waves = sms * 8u; // the kernel needs so many registers that about 8 warps fit in an SM
    c->max_workers = std::max<uint32_t>((mw / warp) * warp, warp);
    c->bname = "NVIDIA CUDA"; c->kind = GPUSC_BACKEND_CUDA;
    if (c->cuDevicePrimaryCtxRetain(&c->cu_ctx, c->cu_dev) != 0 || c->cuCtxSetCurrent(c->cu_ctx) != 0) return false;
    const char* cands[3]; int nc = 0; if (kpath && kpath[0]) cands[nc++] = kpath;
    cands[nc++] = "build/gpusc_kernel.cubin"; cands[nc++] = "./gpusc_kernel.cubin";
    return load_mod(c, cands, nc);
}

static void init_cpu(GpuscContext* c) {
    unsigned nt = std::max<unsigned>(std::thread::hardware_concurrency(), 1u);
    c->kind = GPUSC_BACKEND_CPU; c->bname = "CPU Reference"; c->dname = "Host CPU (" + std::to_string(nt) + " threads)"; c->max_workers = nt;
}

static void cleanup_gpu(GpuscContext* c) {
    if (c->kind == GPUSC_BACKEND_HIP && c->lib) {
        for (GpuBuf* b : {&c->b_sc, &c->b_in, &c->b_job, &c->b_out, &c->b_cur, &c->b_res, &c->b_tun, &c->b_cost, &c->b_ord}) if (b->ptr) c->hipFree(reinterpret_cast<void*>(b->ptr));
        if (c->hipHostFree) for (HostBuf* h : {&c->h_in, &c->h_job, &c->h_out, &c->h_res, &c->h_cost}) if (h->ptr) c->hipHostFree(h->ptr);
        if (c->mod) c->mod_unload(c->mod);
    } else if (c->kind == GPUSC_BACKEND_CUDA && c->cu_ctx) {
        c->cuCtxSetCurrent(c->cu_ctx);
        for (GpuBuf* b : {&c->b_sc, &c->b_in, &c->b_job, &c->b_out, &c->b_cur, &c->b_res, &c->b_tun, &c->b_cost, &c->b_ord}) if (b->ptr) c->cuMemFree(b->ptr);
        if (c->cuMemFreeHost) for (HostBuf* h : {&c->h_in, &c->h_job, &c->h_out, &c->h_res, &c->h_cost}) if (h->ptr) c->cuMemFreeHost(h->ptr);
        if (c->mod) c->mod_unload(c->mod);
        c->cuDevicePrimaryCtxRelease(c->cu_dev);
    }
    if (c->lib) dlclose(c->lib);
    c->lib = c->mod = c->fn = c->cu_ctx = nullptr;
    c->b_sc = c->b_in = c->b_job = c->b_out = c->b_cur = c->b_res = c->b_tun = c->b_cost = c->b_ord = {};
    c->h_in = c->h_job = c->h_out = c->h_res = c->h_cost = {};
}

static inline void put_u32(uint8_t* p, size_t off, uint32_t v) { std::memcpy(p + off, &v, 4); }
static inline void put_u64(uint8_t* p, size_t off, uint64_t v) { std::memcpy(p + off, &v, 8); }

extern "C" {

GpuscContext* gpusc_create(GpuscBackendKind backend, const char* kernel_path) {
    auto* c = new GpuscContext();
    bool ok = (backend == GPUSC_BACKEND_HIP) ? init_hip(c, kernel_path) :
              (backend == GPUSC_BACKEND_CUDA) ? init_cuda(c, kernel_path) :
              (backend == GPUSC_BACKEND_CPU) ? (init_cpu(c), true) :
              (init_hip(c, kernel_path) || (cleanup_gpu(c), init_cuda(c, kernel_path)) || (cleanup_gpu(c), init_cpu(c), true));
    if (!ok) { cleanup_gpu(c); delete c; return nullptr; }
    return c;
}
void gpusc_destroy(GpuscContext* c) { if (c) { cleanup_gpu(c); delete c; } }
const char* gpusc_backend_name(const GpuscContext* c) { return c ? c->bname.c_str() : "None"; }
const char* gpusc_device_name(const GpuscContext* c)  { return c ? c->dname.c_str() : "None"; }

void* gpusc_alloc_pinned(GpuscContext* c, size_t bytes) {
    if (!c || !bytes) return nullptr;
    void* p = nullptr;
    if (c->kind == GPUSC_BACKEND_HIP && c->hipHostMalloc) { if (c->hipHostMalloc(&p, bytes, 0) != 0) return nullptr; }
    else if (c->kind == GPUSC_BACKEND_CUDA && c->cuMemAllocHost) { if (c->cuMemAllocHost(&p, bytes) != 0) return nullptr; }
    else if (!(p = std::malloc(bytes))) return nullptr;
    c->user_pinned.push_back(p); return p;
}
void gpusc_free_pinned(GpuscContext* c, void* ptr) {
    if (!c || !ptr) return;
    for (size_t i = 0; i < c->user_pinned.size(); ++i)
        if (c->user_pinned[i] == ptr) { c->user_pinned[i] = c->user_pinned.back(); c->user_pinned.pop_back(); break; }
    if (c->kind == GPUSC_BACKEND_HIP && c->hipHostFree) c->hipHostFree(ptr);
    else if (c->kind == GPUSC_BACKEND_CUDA && c->cuMemFreeHost) c->cuMemFreeHost(ptr);
    else std::free(ptr);
}

GpuscTune gpusc_tune(GpuscTargetKind target, uint32_t index) {
    // Found by tests/tune_search.cpp and confirmed by timing the finalists
    GpuscTune t = target <= GPUSC_TARGET_RDNA4 ? GpuscTune{7, 2, 3, 0, 2, 1, 6, 0, 32, 1, 0, 0, 24, 0, 4, 0} : GpuscTune{8, 8, 2, 0, 1, 0, 4, 0, 32, 0, 0, 7, 24, 8, 4, 0};
    if (index & 1u) t.unroll = 8;
    if (index > 1u) { t.w_noise = 2; t.seed = uint16_t(index); }
    return t;
}

GpuscStatus gpusc_compile_batch(
    GpuscContext* c, GpuscTargetKind target, const uint8_t* in_buf, size_t in_bytes,
    const GpuscShaderJob* jobs, uint32_t njobs, uint8_t* out_buf, size_t out_cap_bytes,
    GpuscShaderResult* res_out, GpuscBatchStats* stats)
{
    GpuscTune t = gpusc_tune(target, 0);
    return gpusc_compile_search(c, target, in_buf, in_bytes, jobs, njobs, &t, 1, out_buf, out_cap_bytes, res_out, nullptr, nullptr, stats);
}

GpuscStatus gpusc_compile_search(
    GpuscContext* c, GpuscTargetKind target, const uint8_t* in_buf, size_t in_bytes,
    const GpuscShaderJob* jobs, uint32_t njobs, const GpuscTune* tunes, uint32_t ntunes,
    uint8_t* out_buf, size_t out_cap_bytes, GpuscShaderResult* res_out, uint32_t* chosen, uint32_t* costs_out, GpuscBatchStats* stats)
{
    if (!c || !in_buf || !jobs || !out_buf || !res_out || uint32_t(target) > uint32_t(GPUSC_TARGET_SM89) ||
        out_cap_bytes > 0xFFFFFFFFull || (reinterpret_cast<uintptr_t>(out_buf) & 3u))
        return GPUSC_ERR_INVALID_ARG;
    if (!tunes || !ntunes) return GPUSC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < ntunes; ++i)
        if (tunes[i].window < 3u || tunes[i].window > 32u || tunes[i].lat > 31u || tunes[i].ra > 2u || tunes[i].nv > 7u || tunes[i].lits > 16u || tunes[i].unroll > 8u || (tunes[i].unroll & (tunes[i].unroll - 1u))) return GPUSC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < njobs; ++i)
        if (jobs[i].input_offset > in_bytes || jobs[i].input_size > in_bytes - jobs[i].input_offset) return GPUSC_ERR_INVALID_ARG;
    if (!njobs) { if (stats) *stats = {}; return GPUSC_OK; }

    auto t0 = Clock::now();
    bool rank = ntunes > 1u || costs_out; size_t ncost = size_t(njobs) * ntunes;
    std::vector<uint32_t> own; uint32_t* costs = costs_out;
    if (rank && !costs && (chosen || c->kind == GPUSC_BACKEND_CPU)) { own.resize(ncost); costs = own.data(); }
    uint32_t workers = uint32_t(std::min<size_t>(rank ? ncost : njobs, c->max_workers)), tgt = uint32_t(target), ocap32 = uint32_t(out_cap_bytes), out_written = 0;
    uint32_t align = (target <= GPUSC_TARGET_RDNA4) ? 4u : 16u;
    double up_ms = 0, kern_ms = 0, dn_ms = 0;
    if (c->kind == GPUSC_BACKEND_CPU && workers > njobs) workers = njobs;

    auto calc_written = [&]() -> uint32_t {
        uint32_t hi = 0;
        for (uint32_t i = 0; i < njobs; ++i)
            if (res_out[i].status == GPUSC_OK) hi = std::max(hi, res_out[i].output_offset + ((res_out[i].output_bytes + align - 1u) & ~(align - 1u)));
        return hi;
    };

    if (c->kind == GPUSC_BACKEND_CPU) {
        std::atomic<uint32_t> nxt{0}; uint64_t cursor = 0;
        auto run = [&]() { auto sc = std::make_unique<gpusc::Scratch>(); for (uint32_t i = nxt.fetch_add(1, std::memory_order_relaxed); i < njobs; i = nxt.fetch_add(1, std::memory_order_relaxed)) {
            uint32_t t = 0;
            if (rank) { uint32_t* ci = costs + size_t(i) * ntunes; for (uint32_t k = 0; k < ntunes; ++k) ci[k] = sc->try_one(in_buf, jobs[i], tgt, tunes[k]); t = gpusc::best_tune(ci, ntunes); }
            sc->compile_one(in_buf, jobs[i], tgt, tunes[t], out_buf, ocap32, &cursor, res_out[i]);
        } };
        if (workers <= 1) run();
        else { std::vector<std::thread> ths; ths.reserve(workers); for (uint32_t t = 0; t < workers; ++t) ths.emplace_back(run); for (auto& th : ths) th.join(); }
        out_written = calc_written(); kern_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    } else {
        if (c->kind == GPUSC_BACKEND_CUDA && c->cuCtxSetCurrent(c->cu_ctx) != 0) return GPUSC_ERR_GPU_RUNTIME;
        size_t sc_b = size_t(workers) * sizeof(gpusc::Scratch), jb_b = size_t(njobs) * sizeof(GpuscShaderJob), rs_b = size_t(njobs) * sizeof(GpuscShaderResult), tn_b = size_t(ntunes) * sizeof(GpuscTune);
        if (!ensure_dev(c, c->b_sc, sc_b) || !ensure_dev(c, c->b_in, in_bytes) || !ensure_dev(c, c->b_job, jb_b) ||
            !ensure_dev(c, c->b_out, out_cap_bytes) || !ensure_dev(c, c->b_cur, 24) || !ensure_dev(c, c->b_res, rs_b) ||
            !ensure_dev(c, c->b_tun, tn_b) || !ensure_dev(c, c->b_cost, rank ? ncost * 4u : 4u) || !ensure_dev(c, c->b_ord, size_t(njobs) * 4u)) return GPUSC_ERR_GPU_RUNTIME;
        uint64_t zero[3] = {}; // output bytes used, work handed out in pass 0 and 1
        // Largest first: a big shader started last would leave the GPU waiting for it. Copies of a shader go side by side, told
        // apart by a few words (mostly the container's digest); a mix-up only costs time.
        struct Key { uint64_t h; uint32_t size, job; };
        std::vector<Key> keys(njobs); std::vector<uint32_t> order(njobs); uint32_t uniq = 1;
        for (uint32_t i = 0; i < njobs; ++i) {
            uint64_t h = 0; uint32_t n = jobs[i].input_size;
            if (n >= 32u) for (uint32_t o : {4u, 12u, n / 2u, n - 8u}) { uint64_t x; std::memcpy(&x, in_buf + jobs[i].input_offset + o, 8); h = (h ^ x) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
            keys[i] = {h, n, i};
        }
        std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) { return a.size != b.size ? a.size > b.size : (a.h != b.h ? a.h < b.h : a.job < b.job); });
        for (uint32_t i = 0; i < njobs; ++i) { order[i] = keys[i].job; if (i && (keys[i].h != keys[i - 1u].h || keys[i].size != keys[i - 1u].size)) ++uniq; }
        if (!stage_h2d(c, c->b_in.ptr, c->h_in, in_buf, in_bytes) || !stage_h2d(c, c->b_job.ptr, c->h_job, jobs, jb_b) || !copy_h2d(c, c->b_cur.ptr, zero, 24) || !copy_h2d(c, c->b_ord.ptr, order.data(), size_t(njobs) * 4u) || !copy_h2d(c, c->b_tun.ptr, tunes, tn_b)) return GPUSC_ERR_GPU_RUNTIME;
        auto t1 = Clock::now();
        void* args[] = {&c->b_in.ptr, &c->b_job.ptr, &njobs, &tgt, &c->b_out.ptr, &ocap32, &c->b_cur.ptr, &c->b_res.ptr, &c->b_sc.ptr, &workers, &c->b_tun.ptr, &ntunes, &c->b_cost.ptr, nullptr, &c->b_ord.ptr, nullptr};
        int err = 0;
        for (uint32_t pass = rank ? 0u : 1u; pass < 2u && !err; ++pass) {
            // One active lane per wave is fastest per shader; more pay off once every wave has several shaders to get through, or
            // when neighbours work on the same shader (copies, or different tunes in pass 0) and so do run together
            size_t n = pass ? njobs : ncost;
            uint32_t lanes = uint32_t(std::min<size_t>(std::max<size_t>(n / (size_t(c->max_waves) * 4u) + 1u, n / uniq), 8u)), spread = 1;
            while (spread * lanes < c->wave) spread *= 2u;
            args[13] = &pass; args[15] = &spread;
            err = c->launch(c->fn, (workers * spread + c->block_sz - 1u) / c->block_sz, 1, 1, c->block_sz, 1, 1, 0, nullptr, args, nullptr) || c->sync();
        }
        auto t2 = Clock::now();
        if (err != 0 || !stage_d2h(c, res_out, c->h_res, c->b_res.ptr, rs_b)) return GPUSC_ERR_GPU_RUNTIME;
        if (rank && costs && !stage_d2h(c, costs, c->h_cost, c->b_cost.ptr, ncost * 4u)) return GPUSC_ERR_GPU_RUNTIME;
        out_written = calc_written();
        if (out_written && !stage_d2h(c, out_buf, c->h_out, c->b_out.ptr, out_written)) return GPUSC_ERR_GPU_RUNTIME;
        auto t3 = Clock::now();
        up_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        kern_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        dn_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    }
    if (chosen) for (uint32_t i = 0; i < njobs; ++i) chosen[i] = rank ? gpusc::best_tune(costs + size_t(i) * ntunes, ntunes) : 0u;
    if (stats) {
        uint32_t ok = 0, fail = 0; for (uint32_t i = 0; i < njobs; ++i) (res_out[i].status == GPUSC_OK ? ok : fail)++;
        *stats = {up_ms, kern_ms, dn_ms, up_ms + kern_ms + dn_ms, ok, fail, c->block_sz, workers, out_written};
    }
    return GPUSC_OK;
}

size_t gpusc_wrap_hsaco(GpuscTargetKind target, const uint8_t* code, size_t code_bytes, uint32_t num_vgprs, uint32_t lds_bytes, uint8_t* out_elf, size_t out_cap) {
    if (!code || !out_elf || target > GPUSC_TARGET_RDNA4 || (code_bytes & 3u) || code_bytes > RDNA_TEXT || lds_bytes > 65536u || out_cap < RDNA_TOT) return 0;
    std::memcpy(out_elf, _gpusc_rdna_elf_bin, RDNA_PRE);
    std::memcpy(out_elf + RDNA_PRE, code, code_bytes);
    uint32_t nop = (target == GPUSC_TARGET_RDNA2) ? 0xBF800000u : 0xBF9F0000u;
    for (size_t off = code_bytes; off < RDNA_TEXT; off += 4) std::memcpy(out_elf + RDNA_PRE + off, &nop, 4);
    std::memcpy(out_elf + RDNA_PRE + RDNA_TEXT, _gpusc_rdna_elf_bin + RDNA_PRE, RDNA_SUF);
    static constexpr uint8_t MACH[3] = {0x36, 0x41, 0x48}; // gfx1030, gfx1100, gfx1200
    out_elf[0x30] = MACH[target];
    uint32_t lds_a = (lds_bytes + 511u) & ~511u;
    put_u32(out_elf, 0x880, lds_a);
    uint8_t lds_be[4] = {uint8_t(lds_a >> 24), uint8_t(lds_a >> 16), uint8_t(lds_a >> 8), uint8_t(lds_a)};
    std::memcpy(out_elf + 0x60B, lds_be, 4);
    if (target == GPUSC_TARGET_RDNA2) { uint32_t r3; std::memcpy(&r3, out_elf + 0x8AC, 4); r3 &= ~0x0FF0u; std::memcpy(out_elf + 0x8AC, &r3, 4); }
    uint32_t vg = (num_vgprs && num_vgprs <= 256u) ? num_vgprs : 128u, gran = vg > 8u ? ((vg + 7u) / 8u - 1u) : 0u;
    out_elf[0x8B0] = uint8_t((out_elf[0x8B0] & 0xC0u) | (gran & 0x3Fu));
    return RDNA_TOT;
}
size_t gpusc_hsaco_size(void) { return RDNA_TOT; }

size_t gpusc_cubin_size(size_t code_bytes) {
    if (code_bytes > SIZE_MAX - SASS_PRE - SASS_SUF - SASS_SHARED - 128u) return 0;
    size_t csz = code_bytes ? ((code_bytes + 127u) & ~size_t(127u)) : 128u;
    return SASS_PRE + csz + SASS_SUF + SASS_SHARED;
}
size_t gpusc_wrap_cubin(GpuscTargetKind target, const uint8_t* code, size_t code_bytes, uint32_t num_regs, uint32_t lds_bytes, uint8_t* out_elf, size_t out_cap) {
    if (!code || !out_elf || lds_bytes > 49152u || target < GPUSC_TARGET_SM75 || target > GPUSC_TARGET_SM89 || (code_bytes & 15u)) return 0;
    size_t tot = gpusc_cubin_size(code_bytes);
    if (!tot || out_cap < tot) return 0;
    size_t csz = tot - SASS_PRE - SASS_SUF - SASS_SHARED;
    static constexpr uint32_t SM[4] = {75, 80, 86, 89};
    uint32_t sm = SM[target - GPUSC_TARGET_SM75], regs = (num_regs >= 8u && num_regs <= 255u) ? num_regs : 32u;
    std::memcpy(out_elf, _gpusc_sass_elf_bin, SASS_PRE);
    std::memcpy(out_elf + SASS_PRE, code, code_bytes);
    uint32_t first_exit = 0, last_exit = 0; bool any_exit = false;
    for (size_t off = 0; off + 16 <= code_bytes; off += 16) {
        uint64_t lo; std::memcpy(&lo, code + off, 8);
        if ((lo & 0xFFFull) == 0x94Dull) { if (!any_exit) { first_exit = uint32_t(off); any_exit = true; } last_exit = uint32_t(off); }
    }
    for (size_t off = code_bytes; off < csz; off += 16) {
        put_u64(out_elf, SASS_PRE + off, 0x0000000000007918ull);
        put_u64(out_elf, SASS_PRE + off + 8, 0x000FC00000000000ull);
    }
    uint8_t* suf = out_elf + SASS_PRE + csz;
    std::memcpy(suf, _gpusc_sass_elf_bin + SASS_PRE, SASS_SUF);
    uint64_t shoff = SASS_PRE + csz, phoff = shoff + SASS_PH_OFF;
    put_u64(out_elf, 0x20, phoff);
    put_u64(out_elf, 0x28, shoff);
    put_u32(out_elf, 0x30, 0x06000004u | (sm << 8));
    put_u64(out_elf, 0x288 + 8 * 24 + 16, csz); // sym[8] gpusc_main st_size
    put_u32(out_elf, 0x494 + 8, regs);          // EIATTR_REGCOUNT in .nv.info
    put_u32(out_elf, 0x538, first_exit);        // EIATTR_EXIT_INSTR_OFFSETS[0]
    put_u32(out_elf, 0x53C, last_exit);         // EIATTR_EXIT_INSTR_OFFSETS[1]
    put_u64(suf, 13 * 64 + 32, csz);            // SH[13] .text.gpusc_main sh_size
    put_u32(suf, 13 * 64 + 44, (regs << 24) | 8u);
    put_u64(suf, SASS_PH_OFF + 0 * 56 + 8, phoff);
    put_u64(suf, SASS_PH_OFF + 2 * 56 + 8, phoff);
    put_u64(suf, SASS_PH_OFF + 1 * 56 + 32, (SASS_PRE - 0x580) + csz);
    put_u64(suf, SASS_PH_OFF + 1 * 56 + 40, (SASS_PRE - 0x580) + csz);
    if (!lds_bytes) { std::memset(suf + SASS_SUF, 0, SASS_SHARED); return tot; }
    // Shared memory: NOBITS section 14 (.nv.shared.gpusc_main) after .text and a writable PT_LOAD before the trailing one
    constexpr size_t PH = SASS_PH_OFF + 64;
    std::memmove(suf + PH, suf + SASS_PH_OFF, 3 * 56);
    std::memmove(suf + PH + 3 * 56, suf + PH + 2 * 56, 56);
    std::memset(suf + SASS_PH_OFF, 0, 64);
    std::memset(suf + PH + 2 * 56, 0, 56);
    uint32_t lds = (lds_bytes + 3u) & ~3u;
    put_u32(suf, SASS_PH_OFF, SASS_SHARED_NAME); put_u32(suf, SASS_PH_OFF + 4, 8u); put_u64(suf, SASS_PH_OFF + 8, 0x43u); // name, SHT_NOBITS, WAI
    put_u64(suf, SASS_PH_OFF + 24, shoff); put_u64(suf, SASS_PH_OFF + 32, lds);
    put_u32(suf, SASS_PH_OFF + 44, 13u); put_u64(suf, SASS_PH_OFF + 48, 16u);                                            // sh_info = .text, align
    put_u32(suf, PH + 2 * 56, 1u); put_u32(suf, PH + 2 * 56 + 4, 6u); put_u64(suf, PH + 2 * 56 + 8, shoff);                 // PT_LOAD, RW
    put_u64(suf, PH + 2 * 56 + 40, lds); put_u64(suf, PH + 2 * 56 + 48, 8u);
    phoff += 64;
    put_u64(out_elf, 0x20, phoff);
    put_u64(suf, PH + 0 * 56 + 8, phoff); put_u64(suf, PH + 0 * 56 + 32, 4 * 56); put_u64(suf, PH + 0 * 56 + 40, 4 * 56);
    put_u64(suf, PH + 1 * 56 + 40, (SASS_PRE - 0x580) + csz);
    put_u64(suf, PH + 3 * 56 + 8, phoff); put_u64(suf, PH + 3 * 56 + 32, 4 * 56); put_u64(suf, PH + 3 * 56 + 40, 4 * 56);
    out_elf[0x38] = 4; out_elf[0x3C] = 15;                                                                                // e_phnum, e_shnum
    return tot;
}

} // extern "C"
