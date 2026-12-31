#include <stdint.h>
#ifdef __CUDACC__
#define K __global__
#define DEV __device__
static DEV inline uint32_t gid_() { return blockIdx.x * blockDim.x + threadIdx.x; }
static DEV inline float sinf_(float x) { return __sinf(x); }
static DEV inline float sqrtf_(float x) { return sqrtf(x); }
#else
#define K __attribute__((global))
#define DEV __attribute__((device))
static DEV inline uint32_t gid_() {
    return __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x() + __builtin_amdgcn_workitem_id_x();
}
static DEV inline float sinf_(float x) { return __builtin_sinf(x); }
static DEV inline float sqrtf_(float x) { return __builtin_sqrtf(x); }
#endif
static DEV inline float fmaxf_(float a, float b) { return a > b ? a : b; }
static DEV inline float fminf_(float a, float b) { return a < b ? a : b; }
static DEV inline float sat_(float x) { return fmaxf_(0.0f, fminf_(1.0f, x)); }
static DEV inline float aces_(float x) { return sat_((x*(2.51f*x + 0.03f)) / (x*(2.43f*x + 0.59f) + 0.14f)); }
static DEV inline void nrm_(float& x, float& y, float& z) { float l = sqrtf_(x*x+y*y+z*z); x/=l; y/=l; z/=l; }

extern "C" K void ref_sine_affine(const float* cb, const float* srv, float* uav) {
    uint32_t i = gid_(); uint32_t n = *(const uint32_t*)(cb + 2);
    if (i >= n) return;
    uav[i] = sinf_(srv[i]) * cb[0] + cb[1];
}
extern "C" K void ref_matrix_skinning(const float* cb, const float* srv, float* uav) {
    uint32_t i = gid_(); uint32_t n = *(const uint32_t*)(cb + 16);
    if (i >= n) return;
    const float* p = srv + i * 4; float* o = uav + i * 4;
    for (int r = 0; r < 4; ++r) o[r] = cb[r*4]*p[0] + cb[r*4+1]*p[1] + cb[r*4+2]*p[2] + cb[r*4+3]*p[3];
}
extern "C" K void ref_bloom_threshold(const float* cb, const float* srv, float* uav) {
    uint32_t i = gid_(); uint32_t n = *(const uint32_t*)(cb + 3);
    if (i >= n) return;
    float r = srv[i*4]*cb[2], g = srv[i*4+1]*cb[2], b = srv[i*4+2]*cb[2];
    float br = fmaxf_(r, fmaxf_(g, b));
    float soft = fmaxf_(0.0f, fminf_(2.0f * cb[1], br - cb[0] + cb[1]));
    soft = (soft * soft) / (4.0f * cb[1] + 1e-5f);
    float c = fmaxf_(soft, br - cb[0]) / fmaxf_(br, 1e-5f);
    uav[i*4] = aces_(r + r*c*0.25f); uav[i*4+1] = aces_(g + g*c*0.25f); uav[i*4+2] = aces_(b + b*c*0.25f); uav[i*4+3] = 1.0f;
}
extern "C" K void ref_lighting_pbr(const float* cb, const float* srv, float* uav) {
    uint32_t i = gid_(); uint32_t n = *(const uint32_t*)(cb + 14);
    if (i >= n) return;
    float nx=srv[i*4], ny=srv[i*4+1], nz=srv[i*4+2]; nrm_(nx,ny,nz);
    float lx=cb[0], ly=cb[1], lz=cb[2]; nrm_(lx,ly,lz);
    float vx=cb[4], vy=cb[5], vz=cb[6]; nrm_(vx,vy,vz);
    float hx=lx+vx, hy=ly+vy, hz=lz+vz; nrm_(hx,hy,hz);
    float nl = fmaxf_(nx*lx+ny*ly+nz*lz, 0.0f), nv = fmaxf_(nx*vx+ny*vy+nz*vz, 0.001f);
    float nh = fmaxf_(nx*hx+ny*hy+nz*hz, 0.0f), vh = fmaxf_(vx*hx+vy*hy+vz*hz, 0.0f);
    float r = cb[12], m = cb[13], a = fmaxf_(r*r, 0.001f), a2 = a*a;
    float dn = nh*nh*(a2 - 1.0f) + 1.0f, D = a2 / (3.14159265f*dn*dn + 1e-6f);
    float k = (r + 1.0f)*(r + 1.0f)*0.125f;
    float G = (nv/(nv*(1.0f-k)+k)) * (nl/(nl*(1.0f-k)+k));
    float f0 = 0.04f + (0.9f - 0.04f)*m, om = 1.0f - vh, om2 = om*om;
    float F = f0 + (1.0f - f0)*(om2*om2*om);
    float sp = (D*G*F)/(4.0f*nv*nl + 0.001f), df = (1.0f - m)/3.14159265f;
    uav[i*4] = (df+sp)*cb[8]*nl; uav[i*4+1] = (df+sp)*cb[9]*nl; uav[i*4+2] = (df+sp)*cb[10]*nl; uav[i*4+3] = 1.0f;
}
extern "C" K void ref_mandelbrot(const uint32_t* cb, const float* srv, uint32_t* uav) {
    uint32_t i = gid_(); uint32_t mi = cb[0], n = cb[1]; float sc = *(const float*)(cb + 2);
    if (i >= n) return;
    float cx = srv[i*2]*sc, cy = srv[i*2+1]*sc, zx = 0, zy = 0; uint32_t it = 0;
    for (uint32_t k = 0; k < mi; ++k) {
        float nx = zx*zx - zy*zy + cx, ny = 2.0f*zx*zy + cy;
        zx = nx; zy = ny;
        if (zx*zx + zy*zy > 4.0f) break;
        it = k + 1;
    }
    uav[i] = it;
}
extern "C" K void ref_sdf_raymarch(const float* cb, const float* srv, float* uav) {
    uint32_t i = gid_(); uint32_t n = *(const uint32_t*)(cb + 8), ms = *(const uint32_t*)(cb + 9);
    if (i >= n) return;
    float rx = srv[i*4], ry = srv[i*4+1], rz = srv[i*4+2];
    float l = sqrtf_(rx*rx+ry*ry+rz*rz); rx/=l; ry/=l; rz/=l;
    float t = 0.0f;
    for (uint32_t s = 0; s < ms; ++s) {
        float px = cb[0]+rx*t - cb[4], py = cb[1]+ry*t - cb[5], pz = cb[2]+rz*t - cb[6];
        float sdf = sqrtf_(px*px+py*py+pz*pz) - cb[7];
        t += fmaxf_(sdf, 0.0f);
        if (sdf < 0.001f || t > 100.0f) break;
    }
    uav[i] = fminf_(t, 100.0f);
}
