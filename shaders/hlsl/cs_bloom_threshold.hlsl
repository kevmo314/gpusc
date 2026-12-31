cbuffer BloomCB : register(b0) {
    float threshold;
    float knee;
    float exposure;
    uint count;
};
StructuredBuffer<float4> inHDR : register(t0);
RWStructuredBuffer<float4> outLDR : register(u0);

float3 aces(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float3 c = inHDR[tid.x].rgb * exposure;
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-5);
    float contrib = max(soft, br - threshold) / max(br, 1e-5);
    float3 bloom = c * contrib;
    outLDR[tid.x] = float4(aces(c + bloom * 0.25), 1.0);
}
