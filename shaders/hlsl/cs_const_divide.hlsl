cbuffer DivCB : register(b0) {
    uint count;
    uint bias;
};
StructuredBuffer<uint> inVals : register(t0);
RWStructuredBuffer<uint> outVals : register(u0);

// Division and remainder by constants, integer multiply-add and min/max chains
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint x = inVals[tid.x];
    int  s = int(x);
    uint h = (x / 7u) ^ ((x % 7u) * 3u);
    h = h * 31u + (x / 10u);
    h = h * 31u + (x % 1000u);
    h = h * 31u + ((x >> 16) / 10u) + ((x >> 16) % 10u);
    h = h * 31u + uint(s / 7) + uint(s % -10);
    h = h * 31u + uint(s / -641);
    h = h * 747796405u + 2891336453u;
    h ^= x * bias + 0x40000000u; // the constant is also the encoding of 2.0
    outVals[tid.x] = h + uint(min(max(s, -1000), 70000)) + max(min(x, 5000u), 17u);
}
