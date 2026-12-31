cbuffer Params : register(b0) {
    uint iters;
    uint count;
    float decay;
    float pad;
};
StructuredBuffer<float> inVal : register(t0);
RWStructuredBuffer<float> outVal : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float x = inVal[tid.x];
    float acc = 0.0;
    float w = 1.0;
    for (uint i = 0; i < iters; ++i) {
        acc += sin(x + (float)i * 0.25) * w;
        w *= decay;
    }
    outVal[tid.x] = acc;
}
