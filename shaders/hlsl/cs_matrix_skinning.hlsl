cbuffer SkinCB : register(b0) {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
StructuredBuffer<float4> inPos : register(t0);
RWStructuredBuffer<float4> outPos : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float4 p = inPos[tid.x];
    float4 r;
    r.x = dot(row0, p);
    r.y = dot(row1, p);
    r.z = dot(row2, p);
    r.w = dot(row3, p);
    outPos[tid.x] = r;
}
