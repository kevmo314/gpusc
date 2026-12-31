cbuffer SortCB : register(b0) {
    uint j;
    uint k;
    uint count;
    uint pad;
};
StructuredBuffer<float> inKeys : register(t0);
RWStructuredBuffer<float> outKeys : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= count) return;
    uint ixj = i ^ j;
    float a = inKeys[i];
    float b = inKeys[ixj < count ? ixj : i];
    bool asc = ((i & k) == 0u);
    bool takeMin = (i < ixj) ? asc : !asc;
    outKeys[i] = takeMin ? min(a, b) : max(a, b);
}
