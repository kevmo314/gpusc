cbuffer Params : register(b0) {
    float4 refDir;
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
StructuredBuffer<float4> inVecs : register(t0);
RWStructuredBuffer<float> outVals : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float4 v = inVecs[tid.x];
    float len = sqrt(max(dot(v.xyz, v.xyz), 1e-6));
    float3 n = v.xyz * rsqrt(max(dot(v.xyz, v.xyz), 1e-6));
    float d = saturate(dot(n, refDir.xyz));
    float f = floor(abs(v.w)) + frac(abs(v.w)) * 0.5;
    outVals[tid.x] = lerp(d, len, 0.25) + clamp(f, 0.0, 10.0);
}
