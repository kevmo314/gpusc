cbuffer BitCB : register(b0) {
    int shiftAmt;
    uint count;
    uint pad0;
    uint pad1;
};
StructuredBuffer<int> inA : register(t0);
RWStructuredBuffer<uint> outB : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    int s = inA[tid.x];
    uint u = asuint(s);
    int clamped = max(min(s, 1000), -1000);
    uint lo = firstbitlow(u | 1u);
    uint hi = firstbithigh(u | 1u);
    uint cnt = countbits(u);
    int arith = clamped >> (shiftAmt & 7);
    outB[tid.x] = (asuint(arith) ^ (lo << 8) ^ (hi << 16)) + cnt;
}
