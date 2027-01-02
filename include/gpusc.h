#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { GPUSC_BACKEND_AUTO = 0, GPUSC_BACKEND_HIP = 1, GPUSC_BACKEND_CUDA = 2, GPUSC_BACKEND_CPU = 3 } GpuscBackendKind;

typedef enum {
    GPUSC_TARGET_RDNA2 = 0, // AMD gfx1030 (RX 6000)
    GPUSC_TARGET_RDNA3 = 1, // AMD gfx1100 (RX 7000)
    GPUSC_TARGET_RDNA4 = 2, // AMD gfx1200 (RX 9000)
    GPUSC_TARGET_SM75  = 3, // NVIDIA Turing (RTX 20)
    GPUSC_TARGET_SM80  = 4, // NVIDIA Ampere (A100)
    GPUSC_TARGET_SM86  = 5, // NVIDIA Ampere (RTX 30)
    GPUSC_TARGET_SM89  = 6, // NVIDIA Ada Lovelace (RTX 40)
} GpuscTargetKind;

typedef enum {
    GPUSC_OK = 0, GPUSC_ERR_INVALID_ARG = 1, GPUSC_ERR_BAD_DXBC = 2, GPUSC_ERR_NO_DXIL_PART = 3,
    GPUSC_ERR_BAD_BITCODE = 4, GPUSC_ERR_UNSUPPORTED_OP = 5, GPUSC_ERR_OUT_OF_SCRATCH = 6,
    GPUSC_ERR_OUTPUT_TOO_SMALL = 7, GPUSC_ERR_GPU_RUNTIME = 8,
} GpuscStatus;

typedef struct { uint32_t input_offset, input_size; } GpuscShaderJob;

typedef struct {
    uint32_t status, output_offset, output_bytes, shader_kind, num_instructions, num_vgprs, lds_bytes, error_detail;
} GpuscShaderResult;

typedef struct {
    double   upload_ms, kernel_ms, download_ms, total_ms;
    uint32_t succeeded, failed, block_size, active_workers, output_bytes_total;
} GpuscBatchStats;

typedef struct GpuscContext GpuscContext;

GpuscContext* gpusc_create(GpuscBackendKind backend, const char* kernel_path);
void          gpusc_destroy(GpuscContext* ctx);
const char*   gpusc_backend_name(const GpuscContext* ctx);
const char*   gpusc_device_name(const GpuscContext* ctx);
void*         gpusc_alloc_pinned(GpuscContext* ctx, size_t bytes);
void          gpusc_free_pinned(GpuscContext* ctx, void* ptr);

GpuscStatus gpusc_compile_batch(
    GpuscContext* ctx, GpuscTargetKind target,
    const uint8_t* packed_dxil, size_t packed_dxil_bytes,
    const GpuscShaderJob* jobs, uint32_t num_jobs,
    uint8_t* packed_out, size_t packed_out_cap_bytes,
    GpuscShaderResult* results_out, GpuscBatchStats* stats_out);

size_t gpusc_wrap_hsaco(GpuscTargetKind target, const uint8_t* code, size_t code_bytes, uint32_t num_vgprs, uint32_t lds_bytes, uint8_t* out_elf, size_t out_cap);
size_t gpusc_hsaco_size(void);
size_t gpusc_wrap_cubin(GpuscTargetKind target, const uint8_t* sass_code, size_t code_bytes, uint32_t num_regs, uint32_t lds_bytes, uint8_t* out_elf, size_t out_cap);
size_t gpusc_cubin_size(size_t code_bytes);

#ifdef __cplusplus
}
#endif
