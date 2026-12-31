cbuffer Params : register(b0) {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};
ByteAddressBuffer inRaw : register(t0);
RWByteAddressBuffer outRaw : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    uint byteOff = tid.x * 4u;
    float a = asfloat(inRaw.Load(byteOff));
    float b = a * 2.5 + 1.25;
    outRaw.Store(byteOff, asuint(b));
}
