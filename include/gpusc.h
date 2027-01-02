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

// Heuristic weights of the code generator. They only trade speed: results are bit-identical under every setting.
typedef struct {
    uint8_t  lat, w_lat;     // scheduler: assumed result latency in issue slots, penalty per slot an operand is still missing
    uint8_t  w_height;       // favour the longest remaining dependency chain
    uint8_t  w_kill;         // favour instructions ending live ranges
    uint8_t  w_phi, w_fuse, w_upd; // favour readers of loop variables, delay fused multiplies, delay overwriting a loop variable
    uint8_t  w_noise;        // random priority 0..w_noise drawn from `seed`
    uint8_t  window;         // longest run scheduled at once, 3..32
    uint8_t  free_cmp;       // 1: a branch or select condition may move away from its user
    uint8_t  ra;             // register choice: 0 = lowest free (AMD: alternating parity), 1 = lowest free, 2 = rotating
    uint8_t  nv;             // NVIDIA, sum of: 1 = operands read together go to different register banks, 2 = mark operands reused by the
                             // next instruction, 4 = spread adds, moves and shifts over the integer and multiply pipes
    uint8_t  licm;           // most loop-invariant values to compute ahead of their loop
    uint8_t  lits;           // NVIDIA: most literals used inside loops to keep in registers, 0..16
    uint8_t  unroll;         // most copies of a small counted loop's body per pass: 0/1 = off, 2, 4, 8
    uint16_t seed;
} GpuscTune;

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

// Compile every shader under each of `num_tunes` settings in parallel, keep the one with the lowest estimated run time (ties: lowest index).
// Optional outputs: chosen_out[num_jobs] = index kept, costs_out[num_jobs * num_tunes] = estimates (0xFFFFFFFF = failed).
GpuscStatus gpusc_compile_search(
    GpuscContext* ctx, GpuscTargetKind target,
    const uint8_t* packed_dxil, size_t packed_dxil_bytes,
    const GpuscShaderJob* jobs, uint32_t num_jobs,
    const GpuscTune* tunes, uint32_t num_tunes,
    uint8_t* packed_out, size_t packed_out_cap_bytes,
    GpuscShaderResult* results_out, uint32_t* chosen_out, uint32_t* costs_out, GpuscBatchStats* stats_out);

// Setting `index` of the built-in search list; 0 is the default gpusc_compile_batch uses.
GpuscTune gpusc_tune(GpuscTargetKind target, uint32_t index);

size_t gpusc_wrap_hsaco(GpuscTargetKind target, const uint8_t* code, size_t code_bytes, uint32_t num_vgprs, uint32_t lds_bytes, uint8_t* out_elf, size_t out_cap);
size_t gpusc_hsaco_size(void);
size_t gpusc_wrap_cubin(GpuscTargetKind target, const uint8_t* sass_code, size_t code_bytes, uint32_t num_regs, uint32_t lds_bytes, uint8_t* out_elf, size_t out_cap);
size_t gpusc_cubin_size(size_t code_bytes);

#ifdef __cplusplus
}
#endif
