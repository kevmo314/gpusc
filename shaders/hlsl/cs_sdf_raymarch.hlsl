cbuffer RayCB : register(b0) {
    float4 camPos;
    float4 sphere; /* xyz = center, w = radius */
    uint count;
    uint maxSteps;
    uint pad0;
    uint pad1;
};
StructuredBuffer<float4> inRays : register(t0);
RWStructuredBuffer<float> outDist : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float3 rd = normalize(inRays[tid.x].xyz);
    float t = 0.0;
    for (uint i = 0; i < maxSteps; ++i) {
        float3 p = camPos.xyz + rd * t;
        float3 d = p - sphere.xyz;
        float sdf = sqrt(dot(d, d)) - sphere.w;
        t += max(sdf, 0.0);
        if (sdf < 0.001 || t > 100.0) break;
    }
    outDist[tid.x] = min(t, 100.0);
}
