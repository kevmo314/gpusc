cbuffer Params : register(b0) {
    uint seed;
    uint count;
    uint pad0;
    uint pad1;
};
StructuredBuffer<uint> inKeys : register(t0);
RWStructuredBuffer<uint> outHashes : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint v = inKeys[tid.x] ^ seed;
    v = (v ^ 61u) ^ (v >> 16u);
    v = v * 9u;
    v = v ^ (v >> 4u);
    v = v * 0x27d4eb2du;
    v = v ^ (v >> 15u);
    uint bits = countbits(v);
    uint rev  = reversebits(v);
    outHashes[tid.x] = (v + bits) ^ (rev & 0xFFFFu);
}
