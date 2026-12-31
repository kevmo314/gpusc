cbuffer SimParams : register(b0) {
    float dt;
    float gravity;
    float restitution;
    uint count;
};

struct Particle {
    float4 pos_life;
    float4 vel_mass;
};

StructuredBuffer<Particle> inParticles : register(t0);
RWStructuredBuffer<Particle> outParticles : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= count) return;
    Particle p = inParticles[tid.x];
    float3 pos = p.pos_life.xyz;
    float3 vel = p.vel_mass.xyz;
    float life = p.pos_life.w - dt;

    vel.y += gravity * dt;
    pos += vel * dt;

    if (pos.y < 0.0) {
        pos.y = 0.0;
        vel.y = -vel.y * restitution;
        vel.x *= 0.95;
        vel.z *= 0.95;
    }

    Particle outP;
    outP.pos_life = float4(pos, max(life, 0.0));
    outP.vel_mass = float4(vel, p.vel_mass.w);
    outParticles[tid.x] = outP;
}
