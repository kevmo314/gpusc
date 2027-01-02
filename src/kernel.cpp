#include "pipeline.hpp"

// pass 0: estimate the cost of every (shader, tune) pair. pass 1: emit every shader under its cheapest tune.
// Lanes of one wave / warp working on unrelated shaders mostly run one after the other, so only every `spread`-th lane works,
// and it takes the next piece of work whenever it is done with one.
extern "C" KERNEL void gpusc_compile_batch_kernel(
    const uint8_t*         packed_dxil,
    const GpuscShaderJob* jobs,
    uint32_t               num_jobs,
    uint32_t               target,
    uint8_t*               packed_out,
    uint32_t               packed_out_cap,
    uint64_t*              out_cursor,
    GpuscShaderResult*    results_out,
    gpusc::Scratch*       scratch_pool,
    uint32_t               num_workers,
    const GpuscTune*      tunes,
    uint32_t               num_tunes,
    uint32_t*              costs,
    uint32_t               pass,
    const uint32_t*       order,
    uint32_t               spread)
{
    uint32_t tid = gpusc::gpu_tid(), w = tid / spread;
    if (tid % spread || w >= num_workers) return;
    gpusc::Scratch& sc = scratch_pool[w];
    uint64_t n = pass ? num_jobs : uint64_t(num_jobs) * num_tunes;
    for (uint64_t k = gpusc::gpu_atomic_add64(out_cursor + 1 + pass, 1); k < n; k = gpusc::gpu_atomic_add64(out_cursor + 1 + pass, 1)) {
        if (pass == 0) {
            uint32_t j = order[k / num_tunes], t = uint32_t(k % num_tunes);
            costs[size_t(j) * num_tunes + t] = sc.try_one(packed_dxil, jobs[j], target, tunes[t]);
        } else {
            uint32_t j = order[k], t = num_tunes > 1u ? gpusc::best_tune(costs + size_t(j) * num_tunes, num_tunes) : 0u;
            sc.compile_one(packed_dxil, jobs[j], target, tunes[t], packed_out, packed_out_cap, out_cursor, results_out[j]);
        }
    }
}
