cbuffer Params : register(b0) {
    uint count;
    uint numBins;
    uint pad0;
    uint pad1;
};
StructuredBuffer<uint> inVals : register(t0);
RWStructuredBuffer<uint> outHist : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint v = inVals[tid.x];
    uint bin = v % numBins;
    uint orig;
    InterlockedAdd(outHist[bin], 1u, orig);
}
