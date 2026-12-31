cbuffer FractalCB : register(b0) {
    uint maxIter;
    uint count;
    float scale;
    float pad;
};
StructuredBuffer<float2> inC : register(t0);
RWStructuredBuffer<uint> outIter : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float2 c = inC[tid.x] * scale;
    float zx = 0.0, zy = 0.0;
    uint iter = 0;
    for (uint i = 0; i < maxIter; ++i) {
        float nx = zx * zx - zy * zy + c.x;
        float ny = 2.0 * zx * zy + c.y;
        zx = nx; zy = ny;
        if (zx * zx + zy * zy > 4.0) break;
        iter = i + 1;
    }
    outIter[tid.x] = iter;
}
