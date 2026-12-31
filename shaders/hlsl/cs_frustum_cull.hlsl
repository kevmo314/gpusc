cbuffer CullCB : register(b0) {
    float4 p0;
    float4 p1;
    float4 p2;
    float4 p3;
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
StructuredBuffer<float4> inSpheres : register(t0);
RWStructuredBuffer<uint> outVisible : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float4 s = inSpheres[tid.x];
    float3 c = s.xyz;
    float r = s.w;
    bool vis = (dot(p0.xyz, c) + p0.w >= -r) &&
               (dot(p1.xyz, c) + p1.w >= -r) &&
               (dot(p2.xyz, c) + p2.w >= -r) &&
               (dot(p3.xyz, c) + p3.w >= -r);
    if (vis) {
        uint slot;
        InterlockedAdd(outVisible[0], 1u, slot);
        outVisible[slot + 1u] = tid.x;
    }
}
