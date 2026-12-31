cbuffer Params : register(b0) {
    float t0;
    float t1;
    uint count;
    uint pad;
};
StructuredBuffer<float> inVal : register(t0);
RWStructuredBuffer<float> outVal : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float x = inVal[tid.x];
    float res;
    if (x < t0) {
        res = x * x + 1.0;
    } else if (x < t1) {
        res = cos(x) * 2.0;
    } else {
        res = sqrt(abs(x)) - 0.5;
    }
    outVal[tid.x] = (tid.x & 1u) != 0u ? res : -res;
}
