cbuffer LightCB : register(b0) {
    float4 lightDir;
    float4 viewDir;
    float4 lightColor;
    float roughness;
    float metallic;
    uint count;
    uint pad;
};
StructuredBuffer<float4> inNormals : register(t0);
RWStructuredBuffer<float4> outRadiance : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float3 N = normalize(inNormals[tid.x].xyz);
    float3 L = normalize(lightDir.xyz);
    float3 V = normalize(viewDir.xyz);
    float3 H = normalize(L + V);

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.001);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    float a = max(roughness * roughness, 0.001);
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * denom * denom + 1e-6);

    float k = (roughness + 1.0);
    k = (k * k) * 0.125;
    float Gv = NdotV / (NdotV * (1.0 - k) + k);
    float Gl = NdotL / (NdotL * (1.0 - k) + k);
    float G = Gv * Gl;

    float f0 = lerp(0.04, 0.9, metallic);
    float oneMinus = 1.0 - VdotH;
    float oneMinus2 = oneMinus * oneMinus;
    float F = f0 + (1.0 - f0) * (oneMinus2 * oneMinus2 * oneMinus);

    float spec = (D * G * F) / (4.0 * NdotV * NdotL + 0.001);
    float diff = (1.0 - metallic) * (1.0 / 3.14159265);
    float3 col = (diff + spec) * lightColor.xyz * NdotL;
    outRadiance[tid.x] = float4(col, 1.0);
}
