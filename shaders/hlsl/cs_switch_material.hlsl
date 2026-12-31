cbuffer MatCB : register(b0) {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
StructuredBuffer<uint> inMatId : register(t0);
RWStructuredBuffer<float> outRough : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint id = inMatId[tid.x] & 3u;
    float r = 0.5;
    switch (id) {
        case 0u: r = 0.12; break;
        case 1u: r = 0.38; break;
        case 2u: r = 0.72; break;
        default: r = 0.95; break;
    }
    outRough[tid.x] = r;
}
