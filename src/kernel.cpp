#include "pipeline.hpp"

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
    uint32_t               num_workers)
{
    uint32_t tid = gpusc::gpu_tid();
    if (tid >= num_workers) return;
    gpusc::Scratch& sc = scratch_pool[tid];
    for (uint32_t j = tid; j < num_jobs; j += num_workers)
        sc.compile_one(packed_dxil, jobs[j], target, packed_out, packed_out_cap, out_cursor, results_out[j]);
}
