cbuffer TrigCB : register(b0) {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
StructuredBuffer<float> inX : register(t0);
RWStructuredBuffer<float> outY : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float x = clamp(inX[tid.x], -0.8, 0.8);
    float y = sin(x) + cos(x) + tan(x * 0.5) + asin(x) + acos(x) + atan(x)
            + exp2(x) + log2(x + 2.0) + ceil(x) + trunc(x);
    outY[tid.x] = y;
}
