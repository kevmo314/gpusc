cbuffer Params : register(b0) {
    float scale;
    float bias;
    uint count;
    uint pad;
};
StructuredBuffer<float> inBuf : register(t0);
RWStructuredBuffer<float> outBuf : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float x = inBuf[tid.x];
    float y = sin(x) * scale + bias;
    outBuf[tid.x] = y;
}
