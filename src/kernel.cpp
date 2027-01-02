#include "pipeline.hpp"

// pass 0: estimate the cost of every (shader, tune) pair; neighbouring lanes take the same shader under different tunes, so they
// decode it in lockstep. pass 1: emit every shader under its cheapest tune.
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
    uint32_t               pass)
{
    uint32_t tid = gpusc::gpu_tid();
    if (tid >= num_workers) return;
    gpusc::Scratch& sc = scratch_pool[tid];
    if (pass == 0) {
        for (uint64_t k = tid, n = uint64_t(num_jobs) * num_tunes; k < n; k += num_workers)
            costs[k] = sc.try_one(packed_dxil, jobs[k / num_tunes], target, tunes[k % num_tunes]);
        return;
    }
    for (uint32_t j = tid; j < num_jobs; j += num_workers) {
        uint32_t t = num_tunes > 1u ? gpusc::best_tune(costs + size_t(j) * num_tunes, num_tunes) : 0u;
        sc.compile_one(packed_dxil, jobs[j], target, tunes[t], packed_out, packed_out_cap, out_cursor, results_out[j]);
    }
}
