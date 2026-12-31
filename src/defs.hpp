#pragma once
#include <gpusc.h>

#if defined(__CUDACC__)
#define HD       __host__ __device__
#define HD_FAST  __host__ __device__ __forceinline__
#define HD_STAGE __host__ __device__ __noinline__
#define KERNEL   __global__
#elif defined(__HIP__) || defined(__HIPCC__)
#define HD       __attribute__((host, device))
#define HD_FAST  __attribute__((host, device, always_inline)) inline
#define HD_STAGE __attribute__((host, device, noinline))
#define KERNEL   __attribute__((global))
#else
#define HD
#define HD_FAST  __attribute__((always_inline)) inline
#define HD_STAGE
#define KERNEL
#endif

namespace gpusc {

HD_FAST uint32_t gpu_tid() {
#if defined(__CUDA_ARCH__)
    return blockIdx.x * blockDim.x + threadIdx.x;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x();
#else
    return 0;
#endif
}
HD_FAST uint64_t gpu_atomic_add64(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__)
    return uint64_t(atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v)));
#else
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}
HD_FAST uint32_t rd_u32(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24); }
HD_FAST void mem_zero(void* dst, size_t n) { uint8_t* d = static_cast<uint8_t*>(dst); for (size_t i = 0; i < n; ++i) d[i] = 0; }
HD_FAST bool str_eq(const char* a, const char* b) { while (*a && *b && *a == *b) { ++a; ++b; } return *a == 0 && *b == 0; }
HD_FAST uint32_t ctz64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return x ? uint32_t(__ffsll(static_cast<long long>(x)) - 1) : 64u;
#else
    return x ? uint32_t(__builtin_ctzll(x)) : 64u;
#endif
}

namespace dxil {
constexpr uint32_t FOURCC_DXBC = 0x43425844u, FOURCC_DXIL = 0x4C495844u, SHADER_COMPUTE = 5;
constexpr uint32_t AB_END = 0, AB_SUB = 1, AB_DEF = 2, AB_UNAB = 3, AB_FIRST = 4;
constexpr uint32_t BLK_INFO = 0, BLK_MOD = 8, BLK_CONST = 11, BLK_FUNC = 12, BLK_VST = 14, BLK_META = 15, BLK_TYPE = 17;
constexpr uint32_t MOD_VER = 1, MOD_GV = 7, MOD_FN = 8, MOD_ALIAS = 9;
constexpr uint32_t TY_NUM = 1, TY_VOID = 2, TY_FLOAT = 3, TY_DOUBLE = 4, TY_INT = 7, TY_PTR = 8, TY_FN_OLD = 9;
constexpr uint32_t TY_HALF = 10, TY_ARRAY = 11, TY_VEC = 12, TY_SNAME = 19, TY_SANON = 18, TY_SNAMED = 20, TY_FN = 21;
constexpr uint32_t CST_SETTYPE = 1, CST_NULL = 2, CST_UNDEF = 3, CST_INT = 4, CST_WIDE = 5, CST_FLT = 6, CST_AGG = 7, CST_CE_GEP = 20, CST_DATA = 22;
constexpr uint32_t VST_ENTRY = 1;
constexpr uint32_t MD_STR = 1, MD_VAL = 2, MD_NODE = 3, MD_NAME = 4, MD_DNODE = 5, MD_LOC = 6, MD_OLDNODE = 7, MD_NAMED = 10;
constexpr uint32_t FN_DECLBB = 1, FN_BINOP = 2, FN_CAST = 3, FN_RET = 10, FN_BR = 11, FN_SWITCH = 12;
constexpr uint32_t FN_UNREACH = 15, FN_PHI = 16, FN_ALLOCA = 19, FN_LOAD = 20, FN_EXTVAL = 26, FN_CMP2 = 28, FN_VSEL = 29;
constexpr uint32_t FN_CALL = 34, FN_ATOMICRMW = 38, FN_GEP = 43, FN_STORE = 44, FN_CMPXCHG = 46;
constexpr uint32_t RES_SRV = 0, RES_UAV = 1, RES_CBV = 2, RES_SMP = 3;
constexpr uint32_t RK_TEX1D = 1, RK_TEX2D = 2, RK_TEX3D = 3, RK_TEXCUBE = 4, RK_TEX1DA = 5, RK_TEX2DA = 6, RK_TEX2DMS = 7, RK_TEX2DMSA = 8, RK_TEXCUBEA = 9;
constexpr uint32_t RK_TYPED = 10, RK_RAW = 11, RK_STRUCT = 12, RK_CB = 13, RK_SMP = 14, RK_RTAS = 16;
constexpr uint32_t OP_FABS = 6, OP_SAT = 7, OP_ISNAN = 8, OP_ISINF = 9, OP_ISFIN = 10;
constexpr uint32_t OP_COS = 12, OP_SIN = 13, OP_TAN = 14, OP_ACOS = 15, OP_ASIN = 16, OP_ATAN = 17;
constexpr uint32_t OP_EXP = 21, OP_FRC = 22, OP_LOG = 23, OP_SQRT = 24, OP_RSQRT = 25;
constexpr uint32_t OP_RNE = 26, OP_RNI = 27, OP_RPI = 28, OP_RZ = 29;
constexpr uint32_t OP_BFREV = 30, OP_CNTB = 31, OP_FBLO = 32, OP_FBHI = 33, OP_FBSHI = 34;
constexpr uint32_t OP_FMAX = 35, OP_FMIN = 36, OP_IMAX = 37, OP_IMIN = 38, OP_UMAX = 39, OP_UMIN = 40;
constexpr uint32_t OP_FMAD = 46, OP_FMA = 47, OP_IMAD = 48, OP_UMAD = 49;
constexpr uint32_t OP_IBFE = 51, OP_UBFE = 52, OP_BFI = 53, OP_DOT2 = 54, OP_DOT3 = 55, OP_DOT4 = 56;
constexpr uint32_t OP_CREATE_HANDLE = 57, OP_CBUF_LEGACY = 59;
constexpr uint32_t OP_SAMPLE = 60, OP_SAMPLE_BIAS = 61, OP_SAMPLE_LVL = 62, OP_SAMPLE_GRAD = 63, OP_SAMPLE_CMP = 64, OP_SAMPLE_CMPL = 65;
constexpr uint32_t OP_TEX_LOAD = 66, OP_TEX_STORE = 67, OP_BUF_LOAD = 68, OP_BUF_STORE = 69;
constexpr uint32_t OP_BUF_CNT = 70, OP_CHK_MAPPED = 71, OP_GET_DIM = 72, OP_TEX_GATHER = 73;
constexpr uint32_t OP_ATOMIC = 78, OP_CMPXCHG = 79, OP_BARRIER = 80, OP_CALC_LOD = 81;
constexpr uint32_t OP_DDX_C = 83, OP_DDY_C = 84, OP_DDX_F = 85, OP_DDY_F = 86;
constexpr uint32_t OP_TID = 93, OP_GID = 94, OP_GTID = 95, OP_FTID = 96;
constexpr uint32_t OP_MAKE_DBL = 101, OP_SPLIT_DBL = 102;
constexpr uint32_t OP_WAVE_READ_AT = 117, OP_WAVE_READ_FIRST = 118, OP_WAVE_ACTIVE_OP = 119, OP_QUAD_OP = 123;
constexpr uint32_t OP_F32_TO_F16 = 130, OP_F16_TO_F32 = 131, OP_RAW_LOAD = 139, OP_RAW_STORE = 140;
constexpr uint32_t OP_RQ_ALLOC = 178, OP_RQ_TRACE = 179, OP_RQ_PROCEED = 180, OP_RQ_ABORT = 181, OP_RQ_COMMIT_TRI = 182, OP_RQ_COMMIT_PROC = 183;
constexpr uint32_t OP_RQ_STATE_MIN = 184, OP_RQ_STATE_MAX = 215;
constexpr uint32_t OP_ANNOTATE_HDL = 216, OP_CREATE_HDL_BIND = 217, OP_CREATE_HDL_HEAP = 218;
} // namespace dxil

} // namespace gpusc
