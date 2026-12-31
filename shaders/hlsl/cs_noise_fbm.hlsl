cbuffer NoiseCB : register(b0) {
    float freq;
    uint count;
    uint pad0;
    uint pad1;
};
StructuredBuffer<float2> inCoords : register(t0);
RWStructuredBuffer<float> outNoise : register(u0);

float hash21(float2 p) {
    float h = dot(p, float2(127.1, 311.7));
    return frac(sin(h) * 43758.5453);
}

float vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    float2 p = inCoords[tid.x] * freq;
    float val = 0.5 * vnoise(p) + 0.25 * vnoise(p * 2.0) + 0.125 * vnoise(p * 4.0);
    outNoise[tid.x] = val;
}
