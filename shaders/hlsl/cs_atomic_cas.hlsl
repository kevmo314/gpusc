cbuffer CasCB : register(b0) {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
StructuredBuffer<uint> inVals : register(t0);
RWStructuredBuffer<uint> outMax : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint v = inVals[tid.x];
    uint prev;
    InterlockedCompareExchange(outMax[tid.x & 7u], 0u, v, prev);
}
