// EclipseRL – C interface of the GPU simulator.
// Every tick runs these kernels, a whole step is captured into one CUDA graph:
//   1. kCarPreTickT : one thread per car. Controls, wheels, forces.
//   2. kFastStepT   : one thread per match. Closed-form step if nothing touches anything, otherwise the match goes on a list.
//   3. kCarTrisT, kTriGjkT, kCarArenaT : contacts between car bodies and the arena, for the cars of the listed matches. One
//                     thread per car, then per (car, triangle), then per car again.
//   4. kSlowStepT   : one thread per listed match. All other contacts and Bullet's solver.
// Every stage only gets work that is really there, so threads of a warp do similar things. Results do not depend on the order.
// Compact bit-packed SoA state fits entirely in L2 cache (16,384 arenas: 7.6 MB 1v1, 13.1 MB 2v2, 18.6 MB 3v3).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cstddef>
#include <cuda_runtime.h>
#include "../core/sim.cuh"
#include "../host/arena_host.h"
#include "eclipse_sim.h"

using namespace esim;

static thread_local std::string g_err;
#define CKR(x, ret) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { g_err = std::string(#x) + ": " + cudaGetErrorString(e_); return ret; } } while (0)

ESIM_API const char* esim_last_error() { return g_err.c_str(); }
ESIM_API int esim_version() { return 6; }

__constant__ CarConst cBodies[N_BODIES];

// ---------------------------------------------------------------- compact L2-resident SoA layout
// Word w of sim i lives at g[(size_t)w * nSims + i] -> 100% coalesced 128-byte transactions across warps.
constexpr int BALL_WN = 13;          // pos(3), vel(3), ang(3), sleeping, bpCell, bpKey, bpSeq
constexpr int CAR_W0  = BALL_WN;     // 13
constexpr int CAR_WN  = 42;          // 168 bytes/car (bit-packed flags, no non-persistent wheel/force fields)

template <int NC> constexpr int PAD_W0_T()  { return CAR_W0 + NC * CAR_WN; }
template <int NC> constexpr int PAD_WN_T()  { return 19 + 2 * NC; } // 17 packed u16 cooldowns + 2 inactiveMask + 2*NC prevLocked
template <int NC> constexpr int TICK_W_T()  { return PAD_W0_T<NC>() + PAD_WN_T<NC>(); }
template <int NC> constexpr int TOTAL_W_T() { return TICK_W_T<NC>() + 1; }

__device__ __forceinline__ float ldF(const uint32_t* __restrict__ g, int w, int i, int n) { return __uint_as_float(g[(size_t)w * n + i]); }
__device__ __forceinline__ int   ldI(const uint32_t* __restrict__ g, int w, int i, int n) { return (int)g[(size_t)w * n + i]; }
__device__ __forceinline__ uint32_t ldU(const uint32_t* __restrict__ g, int w, int i, int n) { return g[(size_t)w * n + i]; }
__device__ __forceinline__ void stF(uint32_t* __restrict__ g, int w, int i, int n, float v) { g[(size_t)w * n + i] = __float_as_uint(v); }
__device__ __forceinline__ void stI(uint32_t* __restrict__ g, int w, int i, int n, int v) { g[(size_t)w * n + i] = (uint32_t)v; }
__device__ __forceinline__ void stU(uint32_t* __restrict__ g, int w, int i, int n, uint32_t v) { g[(size_t)w * n + i] = v; }

__device__ __forceinline__ V3 ldV3(const uint32_t* __restrict__ g, int w, int i, int n) {
    return v3(ldF(g, w, i, n), ldF(g, w + 1, i, n), ldF(g, w + 2, i, n));
}
__device__ __forceinline__ void stV3(uint32_t* __restrict__ g, int w, int i, int n, V3 v) {
    stF(g, w, i, n, v.x); stF(g, w + 1, i, n, v.y); stF(g, w + 2, i, n, v.z);
}

__device__ __forceinline__ void ldBall(BallState& b, const uint32_t* __restrict__ g, int i, int n) {
    b.pos = ldV3(g, 0, i, n);
    b.vel = ldV3(g, 3, i, n);
    b.ang = ldV3(g, 6, i, n);
    b.velCache = zero3();
    b.sleeping = ldI(g, 9, i, n);
    b.bpCell   = ldI(g, 10, i, n);
    b.bpKey    = ldI(g, 11, i, n);
    b.bpSeq    = ldI(g, 12, i, n);
}
__device__ __forceinline__ void stBall(const BallState& b, uint32_t* __restrict__ g, int i, int n) {
    stV3(g, 0, i, n, b.pos);
    stV3(g, 3, i, n, b.vel);
    stV3(g, 6, i, n, b.ang);
    stI(g, 9, i, n, b.sleeping);
    stI(g, 10, i, n, b.bpCell);
    stI(g, 11, i, n, b.bpKey);
    stI(g, 12, i, n, b.bpSeq);
}

__device__ __forceinline__ uint32_t packCarFlags(const CarState& k) {
    uint32_t f = 0;
    f |= (uint32_t)(k.team != 0)            << 0;
    f |= (uint32_t)(k.onGround != 0)        << 1;
    f |= (uint32_t)(k.hasJumped != 0)       << 2;
    f |= (uint32_t)(k.hasDoubleJumped != 0) << 3;
    f |= (uint32_t)(k.hasFlipped != 0)      << 4;
    f |= (uint32_t)(k.isFlipping != 0)      << 5;
    f |= (uint32_t)(k.isJumping != 0)       << 6;
    f |= (uint32_t)(k.isBoosting != 0)      << 7;
    f |= (uint32_t)(k.isSupersonic != 0)    << 8;
    f |= (uint32_t)(k.isAutoFlipping != 0)  << 9;
    f |= (uint32_t)(k.isDemoed != 0)        << 10;
    f |= (uint32_t)(k.worldContact != 0)    << 11;
    f |= (uint32_t)(k.lastJump != 0)        << 12;
    f |= (uint32_t)(k.justRespawned != 0)   << 13;
    f |= ((uint32_t)(k.wheelContacts & 0xF))        << 14;
    f |= ((uint32_t)((k.bumpOther + 1) & 0xF))      << 18;
    f |= (uint32_t)(k.autoFlipTorqueScale > 0.f)    << 22;
    return f;
}

__device__ __forceinline__ void unpackCarFlags(CarState& k, uint32_t f) {
    k.team            = (f >> 0) & 1u;
    k.onGround        = (f >> 1) & 1u;
    k.hasJumped       = (f >> 2) & 1u;
    k.hasDoubleJumped = (f >> 3) & 1u;
    k.hasFlipped      = (f >> 4) & 1u;
    k.isFlipping      = (f >> 5) & 1u;
    k.isJumping       = (f >> 6) & 1u;
    k.isBoosting      = (f >> 7) & 1u;
    k.isSupersonic    = (f >> 8) & 1u;
    k.isAutoFlipping  = (f >> 9) & 1u;
    k.isDemoed        = (f >> 10) & 1u;
    k.worldContact    = (f >> 11) & 1u;
    k.lastJump        = (f >> 12) & 1u;
    k.justRespawned   = (f >> 13) & 1u;
    k.wheelContacts   = (int)((f >> 14) & 0xFu);
    k.bumpOther       = (int)((f >> 18) & 0xFu) - 1;
    k.autoFlipTorqueScale = ((f >> 22) & 1u) ? 1.f : -1.f;
}

__device__ __forceinline__ void ldCar(CarState& k, const uint32_t* __restrict__ g, int c, int i, int n) {
    const int b = CAR_W0 + c * CAR_WN;
    k.pos = ldV3(g, b + 0, i, n);
    k.vel = ldV3(g, b + 3, i, n);
    k.ang = ldV3(g, b + 6, i, n);
    k.rot.r0 = ldV3(g, b + 9, i, n);
    k.rot.r1 = ldV3(g, b + 12, i, n);
    k.rot.r2 = ldV3(g, b + 15, i, n);
    k.velCache = zero3();
    k.flipRelTorque = v3(ldF(g, b + 18, i, n), ldF(g, b + 19, i, n), 0.f);
    k.worldContactNormal = ldV3(g, b + 20, i, n);
    k.boost               = ldF(g, b + 23, i, n);
    k.jumpTime            = ldF(g, b + 24, i, n);
    k.flipTime            = ldF(g, b + 25, i, n);
    k.wheelNormal         = v3(ldF(g, b + 26, i, n), ldF(g, b + 30, i, n), ldF(g, b + 33, i, n));
    k.airTimeSinceJump    = ldF(g, b + 27, i, n);
    k.handbrakeVal        = ldF(g, b + 28, i, n);
    k.boostingTime        = ldF(g, b + 29, i, n);
    k.supersonicTime      = ldF(g, b + 31, i, n);
    k.autoFlipTimer       = ldF(g, b + 32, i, n);
    k.bumpCooldown        = ldF(g, b + 34, i, n);
    k.demoRespawnTimer    = ldF(g, b + 35, i, n);
    unpackCarFlags(k, ldU(g, b + 36, i, n));
    k.ballTouchTick    = ldI(g, b + 37, i, n);
    k.extraImpulseTick = ldI(g, b + 38, i, n);
    k.rngState         = ldI(g, b + 39, i, n);
    k.bpCell           = ldI(g, b + 40, i, n);
    k.bpKey            = ldI(g, b + 41, i, n);
    k.totalForce = zero3();
    k.totalTorque = zero3();
}

__device__ __forceinline__ void stCar(const CarState& k, uint32_t* __restrict__ g, int c, int i, int n) {
    const int b = CAR_W0 + c * CAR_WN;
    stV3(g, b + 0, i, n, k.pos);
    stV3(g, b + 3, i, n, k.vel);
    stV3(g, b + 6, i, n, k.ang);
    stV3(g, b + 9, i, n, k.rot.r0);
    stV3(g, b + 12, i, n, k.rot.r1);
    stV3(g, b + 15, i, n, k.rot.r2);
    stF(g, b + 18, i, n, k.flipRelTorque.x);
    stF(g, b + 19, i, n, k.flipRelTorque.y);
    stV3(g, b + 20, i, n, k.worldContactNormal);
    stF(g, b + 23, i, n, k.boost);
    stF(g, b + 24, i, n, k.jumpTime);
    stF(g, b + 25, i, n, k.flipTime);
    stF(g, b + 26, i, n, k.wheelNormal.x);
    stF(g, b + 27, i, n, k.airTimeSinceJump);
    stF(g, b + 28, i, n, k.handbrakeVal);
    stF(g, b + 29, i, n, k.boostingTime);
    stF(g, b + 30, i, n, k.wheelNormal.y);
    stF(g, b + 31, i, n, k.supersonicTime);
    stF(g, b + 32, i, n, k.autoFlipTimer);
    stF(g, b + 33, i, n, k.wheelNormal.z);
    stF(g, b + 34, i, n, k.bumpCooldown);
    stF(g, b + 35, i, n, k.demoRespawnTimer);
    stU(g, b + 36, i, n, packCarFlags(k));
    stI(g, b + 37, i, n, k.ballTouchTick);
    stI(g, b + 38, i, n, k.extraImpulseTick);
    stI(g, b + 39, i, n, k.rngState);
    stI(g, b + 40, i, n, k.bpCell);
    stI(g, b + 41, i, n, k.bpKey);
}

// Fast pad load/store: skips all 17 cooldown words when inactiveMask == 0!
template <int NC>
__device__ __forceinline__ void ldPadsT(PadState& p, const uint32_t* __restrict__ g, int i, int n) {
    const int b = PAD_W0_T<NC>();
    const uint64_t mask = (uint64_t)ldU(g, b + 17, i, n) | ((uint64_t)ldU(g, b + 18, i, n) << 32);
    if (mask == 0ull) {
#pragma unroll
        for (int k = 0; k < N_PADS; k++) p.cooldown[k] = 0.f;
    } else {
        for (int w = 0; w < 17; w++) {
            const uint32_t pk = ldU(g, b + w, i, n);
            p.cooldown[2 * w]     = (float)(pk & 0xFFFFu) * TICK_DT;
            p.cooldown[2 * w + 1] = (float)(pk >> 16) * TICK_DT;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const uint32_t lo = ldU(g, b + 19 + 2 * c, i, n);
        const uint32_t hi = ldU(g, b + 20 + 2 * c, i, n);
        p.prevLocked[c] = (uint64_t)lo | ((uint64_t)hi << 32);
    }
    for (int c = NC; c < 6; c++) p.prevLocked[c] = 0ull;
}

template <int NC>
__device__ __forceinline__ void stPadsT(const PadState& p, uint32_t* __restrict__ g, int i, int n) {
    const int b = PAD_W0_T<NC>();
    uint64_t mask = 0ull;
    for (int w = 0; w < 17; w++) {
        const uint32_t t0 = (uint32_t)rintf(p.cooldown[2 * w] * 120.f);
        const uint32_t t1 = (uint32_t)rintf(p.cooldown[2 * w + 1] * 120.f);
        if (t0) mask |= 1ull << (2 * w);
        if (t1) mask |= 1ull << (2 * w + 1);
        stU(g, b + w, i, n, (t0 & 0xFFFFu) | ((t1 & 0xFFFFu) << 16));
    }
    stU(g, b + 17, i, n, (uint32_t)(mask & 0xFFFFFFFFull));
    stU(g, b + 18, i, n, (uint32_t)(mask >> 32));
#pragma unroll
    for (int c = 0; c < NC; c++) {
        stU(g, b + 19 + 2 * c, i, n, (uint32_t)(p.prevLocked[c] & 0xFFFFFFFFull));
        stU(g, b + 20 + 2 * c, i, n, (uint32_t)(p.prevLocked[c] >> 32));
    }
}

__device__ __forceinline__ void stFT(float* __restrict__ ft, int c, int i, int n, V3 f, V3 t) {
    const size_t base = (size_t)(c * 6) * n + i;
    ft[base + (size_t)0 * n] = f.x; ft[base + (size_t)1 * n] = f.y; ft[base + (size_t)2 * n] = f.z;
    ft[base + (size_t)3 * n] = t.x; ft[base + (size_t)4 * n] = t.y; ft[base + (size_t)5 * n] = t.z;
}
__device__ __forceinline__ V3 ldVel0(const float* __restrict__ ft, int nCars, int c, int i, int n) { return ldV3((const uint32_t*)ft, 6 * nCars + 3 * c, i, n); }
__device__ __forceinline__ void ldFT(const float* __restrict__ ft, int c, int i, int n, V3& f, V3& t) {
    const size_t base = (size_t)(c * 6) * n + i;
    f = v3(ft[base + (size_t)0 * n], ft[base + (size_t)1 * n], ft[base + (size_t)2 * n]);
    t = v3(ft[base + (size_t)3 * n], ft[base + (size_t)4 * n], ft[base + (size_t)5 * n]);
}

// ---------------------------------------------------------------- kickoff & controls
__device__ __forceinline__ unsigned hmix(unsigned a, unsigned b, unsigned c)
{
    unsigned h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}

template <int NC>
__device__ __noinline__ void kickoffT(BallState& ball, CarState* cars, PadState& pads, int& tick, unsigned key, float spawnZ, int nBlue,
                                      const SimCfg& cfg = simCfgDefaultSoccar())
{
    ball = {};
    ball.pos = v3(0.f, 0.f, cfg.ballRestZ_UU() * UU_TO_BT);
    if (cfg.mode == MODE_HOOPS) {
        ball.vel = v3(0.f, 0.f, HOOPS_KICKOFF_POPUP_VZ * UU_TO_BT);
        ball.sleeping = 0;
    }
    padsInit(pads);
    tick = 0;
    const float initBoost = cfg.infiniteBoost ? 100.f : 33.3f;
    for (int c = 0; c < NC; c++) {
        cars[c] = {};
        cars[c].team = c < nBlue ? 0 : 1;
        cars[c].rot = identity3();
        cars[c].boost = initBoost;
        cars[c].onGround = 1;
        cars[c].bumpOther = -1; cars[c].ballTouchTick = -1; cars[c].extraImpulseTick = -1000000;
    }
    bpInitProxies(ball, cars, NC);
    int order[5] = {0, 1, 2, 3, 4};
    for (int i = 4; i > 0; i--) {
        const int j = (int)(hmix(key, (unsigned)i, 3u) % (unsigned)(i + 1));
        const int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    (void)spawnZ;
    if (cfg.isDefaultSoccar) kickoffCars(cars, NC, order);
    else kickoffCarsMode(cars, NC, order, cfg.mode, initBoost);
    for (int c = 0; c < NC; c++) cars[c].rngState = (int)hmix(key, (unsigned)c, 11u);
}

template <int NC>
__device__ __noinline__ void kickoffKeepBroadphaseT(BallState& ball, CarState* cars, PadState& pads, int& tick, unsigned key, float spawnZ, int nBlue,
                                                    const SimCfg& cfg = simCfgDefaultSoccar())
{
    const int savedTick = tick;
    BpSave bs;
    bpSave(bs, ball, cars, NC);
    kickoffT<NC>(ball, cars, pads, tick, key, spawnZ, nBlue, cfg);
    bpRestore(bs, ball, cars, NC);
    tick = savedTick;
}

__device__ __forceinline__ Controls loadCtl(const float* __restrict__ ctl, int i, int c, int nCars)
{
    const float* p = ctl + ((size_t)i * nCars + c) * ESIM_CTL_W;
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    Controls k;
    k.throttle = fminf(fmaxf(a.x, -1.f), 1.f);
    k.steer = fminf(fmaxf(a.y, -1.f), 1.f);
    k.pitch = fminf(fmaxf(a.z, -1.f), 1.f);
    k.yaw = fminf(fmaxf(a.w, -1.f), 1.f);
    k.roll = fminf(fmaxf(b.x, -1.f), 1.f);
    k.jump = b.y > 0.5f;
    k.boost = b.z > 0.5f;
    k.handbrake = b.w > 0.5f;
    return k;
}

struct Aux {
    int32_t* touched;       // [nSims] bit c = car c touched the ball during the current step
    float*   ft;            // [9 * NC * nSims] totalForce, totalTorque & velocity at the start of the tick between Stage 1 and Stage 2/4
    uint8_t* respawnDue;    // [nSims] 1 if a demoed car may come back in the next tick
    int32_t* slowList;      // [nSims] compacted slow sim indices
    int32_t* slowCount;     // [3] slow sims on the current tick, cars in them that are close to the arena, triangles close to those
    int32_t* nearList;      // [NC * nSims] those cars, as (position in slowList) + car * nSims
    uint32_t* hitCount;     // [NC * nSims] contacts of the car with the arena, bit 31: touched it. Same index as nearList
    int32_t* triCount;      // [NC * nSims] triangles close to the car or TRIS_IN_PLACE. Same index
    int32_t* triFirst;      // [NC * nSims] where they begin in the three lists of all close triangles:
    int32_t* triSlot;       // [triRoom] index of the car
    int32_t* tris;          // [triRoom] triangle, after the GJK ~triangle if it is no contact
    float*   triHits;       // [7 * triRoom] normal, point and distance
    int32_t  triRoom;
    float*   hits;          // [HIT_WORDS * NC * nSims] the contacts themselves, see StoredHits
    // Contact points the game keeps for the next tick, only read and written by cars that touch something. A stamp is the
    // tick << 4 | number of points, see keptCount.
    uint32_t* keptStamp;    // [(NC + pairs) * nSims] per car (arena), then per pair of cars
    KeptPoint* keptArena;   // [nSims * NC * KEPT_POINTS] whole points one after the other: few cars need them
    KeptPoint* keptPair;    // [nSims * pairs * MANIFOLD_POINTS]
    int32_t* noTouchTicks;  // [nSims] physics ticks since the last ball touch (esim_transition)
    int32_t* epTicks;       // [nSims] physics ticks since the episode started (esim_transition)
    uint32_t* dCounter;     // [1] monotonic step counter on GPU (for graph reuse)
    uint32_t seed;
    int32_t nBlue;
    // Global contact-solver workspace (Goal 4: eliminates ~19 KB/thread local stack VRAM in kSlowStepT)
    PRow*       solverRows;
    FRow*       solverFr;
    CCManifold* solverCcm;
    int32_t     solverStride;
    // Mode-specific GPU state buffers (NULL when not used by the active mode -> zero VRAM overhead for Soccar)
    int8_t*  hsTargetTeam;    // [nSims] Heatseeker: -1 neutral, 0 blue goal (-Y), 1 orange goal (+Y)
    float*   hsSpeed;         // [nSims] Heatseeker: current target speed (uu/s)
    int16_t* hsCooldown;      // [nSims] Heatseeker: touch/backboard escalation cooldown ticks
    uint8_t* dsTiles;         // [nSims * 140] Dropshot: tile damage 0/1/2
    uint8_t* dsBallCharge;    // [nSims] Dropshot: ball charge 0/1/2
    int8_t*  dsLastTeam;      // [nSims] Dropshot: last touching team (-1/0/1)
    float*   dsAccumForce;    // [nSims] Dropshot: accumulated hit impulse (uu/s)
    int16_t* dsCooldown;      // [nSims] Dropshot: bounce/touch cooldown ticks
    float*   dsPrevBallVz;    // [nSims] Dropshot: ball vel.z from previous tick (BT/s)
    uint8_t* rmbPowerup;      // [nSims * NC] Rumble: powerup ID 0..11
    float*   rmbTimer;        // [nSims * NC] Rumble: charge or active timer (s)
    uint8_t* rmbActive;       // [nSims * NC] Rumble: 0/1 active flag
    float*   rmbDisruptTimer; // [nSims * NC] Rumble: Disruptor debuff timer on this car (s)
    int8_t*  rmbSpikeCar;     // [nSims] Rumble: -1 or car index holding ball on spikes
    float*   rmbSpikeOff;     // [nSims * 3] Rumble: ball local-frame offset on spikes (BT)
    float*   rmbFreezeTimer;  // [nSims] Rumble: Freezer timer on ball (s)
    const uint8_t* useItem;   // [nSims * NC] Rumble: caller-owned GPU trigger buffer (0/1)
};

template <int NC>
__device__ __forceinline__ void resetModeStateT(const Aux& aux, const SimCfg& cfg, int i)
{
    if (cfg.mode == MODE_HEATSEEKER) {
        if (aux.hsTargetTeam) aux.hsTargetTeam[i] = -1;
        if (aux.hsSpeed) aux.hsSpeed[i] = 0.f;
        if (aux.hsCooldown) aux.hsCooldown[i] = 0;
    } else if (cfg.mode == MODE_DROPSHOT) {
        if (aux.dsTiles) {
            uint8_t* t = aux.dsTiles + (size_t)i * DS_NUM_TILES;
            for (int k = 0; k < DS_NUM_TILES; k++) t[k] = 0;
        }
        if (aux.dsBallCharge) aux.dsBallCharge[i] = 0;
        if (aux.dsLastTeam) aux.dsLastTeam[i] = -1;
        if (aux.dsAccumForce) aux.dsAccumForce[i] = 0.f;
        if (aux.dsCooldown) aux.dsCooldown[i] = 0;
        if (aux.dsPrevBallVz) aux.dsPrevBallVz[i] = 0.f;
    } else if (cfg.mode == MODE_RUMBLE) {
        const size_t base = (size_t)i * NC;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            if (aux.rmbPowerup) aux.rmbPowerup[base + c] = PWR_NONE;
            if (aux.rmbTimer) aux.rmbTimer[base + c] = RUMBLE_CHARGE_TIME;
            if (aux.rmbActive) aux.rmbActive[base + c] = 0;
            if (aux.rmbDisruptTimer) aux.rmbDisruptTimer[base + c] = 0.f;
        }
        if (aux.rmbSpikeCar) aux.rmbSpikeCar[i] = -1;
        if (aux.rmbFreezeTimer) aux.rmbFreezeTimer[i] = 0.f;
    }
}

template <int NC> constexpr int PAIRS_T() { return NC * (NC - 1) / 2; }
__device__ __forceinline__ uint32_t keptStampOf(int tick, int count) { return (uint32_t)tick << 4 | (uint32_t)count; }
__device__ __forceinline__ int keptCount(uint32_t stamp, int tick) { return stamp >> 4 == ((uint32_t)(tick - 1) & 0x0FFFFFFFu) ? (int)(stamp & 15u) : 0; }

template <int NC>
__device__ __forceinline__ void forgetContacts(const Aux& aux, int i, int nSims)
{
    for (int k = 0; k < NC + PAIRS_T<NC>(); k++) aux.keptStamp[(size_t)k * nSims + i] = 0;
}

// Contacts between car bodies and the arena, found by kCarArenaT for the match at position `at` of slowList.
constexpr int MAX_TRIS = 250;          // per car; with more, or without room in the lists, the car does everything itself
constexpr int TRIS_IN_PLACE = -1;
constexpr int HIT_W = 8, HIT_WORDS = 3 + CAR_MAX_ROWS * HIT_W;
template <int NC>
struct StoredHits {
    const Aux& aux;
    size_t at, nSims, stride;
    int i, tick;
    int n[MAX_CARS_SIM];
    __device__ __forceinline__ float word(int c, int w) const { return aux.hits[(size_t)w * stride + c * nSims + at]; }
    __device__ __forceinline__ V3 vec(int c, int w) const { return v3(word(c, w), word(c, w + 1), word(c, w + 2)); }
    __device__ __forceinline__ void find(const ArenaView&, CarState* cars, const bool*, int nCars, const CarConst&)
    {
        for (int c = 0; c < nCars; c++) {
            const uint32_t v = aux.hitCount[c * nSims + at];
            n[c] = (int)(v & 0xFFu);
            if (v >> 31) { cars[c].worldContact = 1; cars[c].worldContactNormal = vec(c, 0); }
        }
    }
    __device__ __forceinline__ int count(int c) const { return n[c]; }
    __device__ __forceinline__ int obj(int c, int j) const { return __float_as_int(word(c, 3 + j * HIT_W)); }
    __device__ __forceinline__ CarHit get(int c, int j) const
    {
        const int w = 3 + j * HIT_W;
        return {vec(c, w + 1), vec(c, w + 4), word(c, w + 7), __float_as_int(word(c, w))};
    }
    __device__ __forceinline__ KeptPoint* pairPoints(int pair) const { return aux.keptPair + ((size_t)i * PAIRS_T<NC>() + pair) * MANIFOLD_POINTS; }
    __device__ __forceinline__ int pairCount(int pair) const { return keptCount(aux.keptStamp[(size_t)(NC + pair) * nSims + i], tick); }
    __device__ __forceinline__ KeptPoint pairPoint(int pair, int j) const { return pairPoints(pair)[j]; }
    __device__ __forceinline__ void keepPair(int pair, const CPoint* pt, int count)
    {
        aux.keptStamp[(size_t)(NC + pair) * nSims + i] = keptStampOf(tick, count);
        KeptPoint* p = pairPoints(pair);
        for (int j = 0; j < count; j++) p[j] = {pt[j].locA, pt[j].locB, pt[j].n, 0};
    }
};

// ---------------------------------------------------------------- Stage 1: controls, wheels and forces of every car
// Wheels can stand on another car or push the ball, so close cars influence each other in this stage. To get the same result
// in every run they are processed in the order of RocketSim, one after the other, by the thread of the first car in the
// group. Returns the cars thread `self` has to process as a bit mask: only itself in most cases, 0 if another thread does it.
// Reads nothing that this stage writes: positions only change when a car respawns, and then the whole match is one group.
template <int NC>
__device__ __forceinline__ unsigned carsToProcess(const uint32_t* __restrict__ g, int i, int nSims, const Aux& aux, const CarConst& K, int self, float ballR = BALL_R_BT)
{
    if (aux.respawnDue[i]) return self == 0 ? (1u << NC) - 1u : 0u;
    const V3 bp = ldV3(g, 0, i, nSims);
    const float rb = K.boundingR + ballR + 1.5f, rc = 2.f * K.boundingR + 1.5f;
    V3 pos[NC];
    bool atBall[NC];
    unsigned group[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        pos[c] = ldV3(g, CAR_W0 + c * CAR_WN, i, nSims);
        const V3 d = pos[c] - bp;
        atBall[c] = dot(d, d) <= rb * rb;
        unsigned m = 1u << c;
#pragma unroll
        for (int o = 0; o < c; o++) {
            const V3 q = pos[c] - pos[o];
            if (dot(q, q) <= rc * rc || (atBall[c] && atBall[o])) m |= group[o];
        }
        group[c] = m;
#pragma unroll
        for (int o = 0; o < c; o++) if ((m >> o) & 1u) group[o] = m;
    }
    unsigned mine = 0;
#pragma unroll
    for (int c = 0; c < NC; c++) if (c == self) mine = group[c];
    return (mine & ((1u << self) - 1u)) ? 0u : mine;
}

template <int NC>
__device__ __forceinline__ void preTickCar(const ArenaView& A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
                                           const Aux& aux, int bodyId, const SimCfg& cfg, int i, int c, bool multiCar)
{
    CarState car;
    ldCar(car, g, c, i, nSims);
    const CarConst& K = cBodies[bodyId];
    Controls ctl = loadCtl(ctlIn, i, c, NC);
    if (cfg.mode == MODE_RUMBLE && aux.rmbDisruptTimer && aux.rmbDisruptTimer[(size_t)i * NC + c] > 0.f) {
        ctl.throttle = 1.f;
        ctl.boost = 1;
        ctl.handbrake = 0;
        car.boost = 100.f;
    }

    // Lightweight proximity check using ONLY positions before reading full ball/other-car state!
    const float ballR = cfg.ballR_BT();
    BallState ballLocal;
    BallState* pBall = nullptr;
    {
        const V3 bp = ldV3(g, 0, i, nSims);
        const V3 db = car.pos - bp;
        const float r = K.boundingR + ballR + 1.5f;
        if (dot(db, db) <= r * r) {
            ballLocal.pos = bp;
            ballLocal.vel = ldV3(g, 3, i, nSims);
            ballLocal.ang = ldV3(g, 6, i, nSims);
            pBall = &ballLocal;
        }
    }
    CarPoseLite otherCars[NC];
    CarPoseLite* pCars = nullptr;
    {
        const float r = 2.f * K.boundingR + 1.5f;
        const float r2 = r * r;
        bool anyNear = false;
#pragma unroll
        for (int oc = 0; oc < NC; oc++) {
            if (oc == c) continue;
            const int ob = CAR_W0 + oc * CAR_WN;
            const uint32_t oflags = ldU(g, ob + 36, i, nSims);
            if ((oflags >> 10) & 1u) continue; // demoed
            const V3 op = ldV3(g, ob + 0, i, nSims);
            const V3 dc = car.pos - op;
            if (dot(dc, dc) <= r2) { anyNear = true; break; }
        }
        if (anyNear) {
#pragma unroll
            for (int oc = 0; oc < NC; oc++) {
                if (oc == c) {
                    otherCars[oc] = {car.pos, car.vel, car.ang, car.rot, car.isDemoed};
                    continue;
                }
                const int ob = CAR_W0 + oc * CAR_WN;
                otherCars[oc].pos = ldV3(g, ob + 0, i, nSims);
                otherCars[oc].vel = ldV3(g, ob + 3, i, nSims);
                otherCars[oc].ang = ldV3(g, ob + 6, i, nSims);
                otherCars[oc].rot.r0 = ldV3(g, ob + 9, i, nSims);
                otherCars[oc].rot.r1 = ldV3(g, ob + 12, i, nSims);
                otherCars[oc].rot.r2 = ldV3(g, ob + 15, i, nSims);
                otherCars[oc].isDemoed = (ldU(g, ob + 36, i, nSims) >> 10) & 1u;
            }
            pCars = otherCars;
        }
    }

    DynWheelOut dynOut;
    carPreTick<CarPoseLite>(A, car, ctl, K, TICK_DT, pBall, pCars, NC, c, &dynOut, cfg);

    // Wheels push the ball or the car they stand on right away: the cars of this group that follow see the new speed, as in
    // the game. Everything that is close enough to be pushed belongs to the group, so no other thread touches it.
    for (int d = 0; d < dynOut.count; d++) {
        const DynWheelImp& p = dynOut.imp[d];
        const int w = p.target ? CAR_W0 + (p.target - 1) * CAR_WN + 3 : 3;       // velocity, followed by the spin
        stV3(g, w, i, nSims, ldV3(g, w, i, nSims) + p.dVel);
        stV3(g, w + 3, i, nSims, ldV3(g, w + 3, i, nSims) + p.dAng);
        if (!p.target) stI(g, 9, i, nSims, 0);      // wakes the ball up
    }

    stCar(car, g, c, i, nSims);
    stFT(aux.ft, c, i, nSims, car.totalForce, car.totalTorque);
    if (!multiCar && (pBall || pCars)) stV3((uint32_t*)aux.ft, 6 * NC + 3 * c, i, nSims, car.vel0);     // only hits need it
}


// FREEZE_ON_GOAL: a match that scored stands still for the remaining ticks of the step, so its final state survives.
template <int NC, bool FREEZE_ON_GOAL>
__global__ void __launch_bounds__(128)
kCarPreTickT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
             int32_t* __restrict__ goal, Aux aux, int bodyId, SimCfg cfg, int subTick)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0) {
        aux.slowCount[0] = aux.slowCount[1] = aux.slowCount[2] = 0;
        if (subTick == 0) (*aux.dCounter)++;
    }
    if (tid >= nSims * NC) return;
    const int self = tid / nSims;
    const int i = tid - self * nSims;
    if (subTick == 0 && self == 0) {
        aux.touched[i] = 0;
        goal[i] = 0;
    }
    if constexpr (FREEZE_ON_GOAL) {
        if (subTick > 0 && goal[i] != 0) return;
    }
    unsigned todo = carsToProcess<NC>(g, i, nSims, aux, cBodies[bodyId], self, cfg.ballR_BT());
    const bool multiCar = (todo & (todo - 1u)) != 0u;
    if (multiCar) {
        // Save start-of-tick vel0 for all cars in the interaction group before wheel-on-car pushes mutate vel
        for (unsigned m = todo; m; m &= m - 1u) {
            const int c = __ffs(m) - 1;
            stV3((uint32_t*)aux.ft, 6 * NC + 3 * c, i, nSims, ldV3(g, CAR_W0 + c * CAR_WN + 3, i, nSims));
        }
    }
    for (; todo; todo &= todo - 1u)
        preTickCar<NC>(A, g, nSims, ctlIn, aux, bodyId, cfg, i, __ffs(todo) - 1, multiCar);
}

// ---------------------------------------------------------------- Stage 2: Zero-stack fast path + warp compaction
// Does the match need the full contact solver in this tick? Otherwise nothing touches anything (or only the ball the floor).
template <int NC>
__device__ __forceinline__ bool needsContacts(const ArenaView& A, const uint32_t* __restrict__ g, int nSims, const Aux& aux,
                                              int bodyId, const SimCfg& cfg, int i)
{
    const CarConst& K = cBodies[bodyId];
    BallState ball;
    ldBall(ball, g, i, nSims);
    const float ballR = cfg.ballR_BT();
    const float extraR = fmaxf(0.f, ballR - BALL_R_BT);
    // Check if ball is outside safe octagonal interior (needs arena meshes/walls/goals)
    bool needFull = (extraR == 0.f) ? !inBallSafe(A, ball.pos) : !inBallSafeR(A, ball.pos, extraR);

    const float cbR = K.boundingR + ballR + 0.12f;
    const float cbR2 = cbR * cbR;
    const float ccR = 2.f * K.boundingR + 0.12f;
    const float ccR2 = ccR * ccR;

    // Quick load car positions & check fast-path eligibility BEFORE loading full car state
    V3 cPos[NC];
    uint32_t cFlags[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int cb = CAR_W0 + c * CAR_WN;
        cPos[c] = ldV3(g, cb + 0, i, nSims);
        cFlags[c] = ldU(g, cb + 36, i, nSims);
    }
    if (!needFull) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            if ((cFlags[c] >> 10) & 1u) continue; // isDemoed
            if ((cFlags[c] >> 13) & 1u) continue; // justRespawned
            const int cb = CAR_W0 + c * CAR_WN;
            const V3 r0 = ldV3(g, cb + 9, i, nSims);
            const V3 r1 = ldV3(g, cb + 12, i, nSims);
            const V3 r2 = ldV3(g, cb + 15, i, nSims);
            const M3 rot = {r0, r1, r2};
            const V3 cOrig = mul(rot, K.hitboxOfs) + cPos[c];
            if (!inBallSafe(A, cOrig)) { needFull = true; break; }
            const float floorZ = fabsf(r2.x) * K.halfExt.x + fabsf(r2.y) * K.halfExt.y + fabsf(r2.z) * K.halfExt.z;
            if ((cOrig.z - floorZ) < K.contactThr) { needFull = true; break; }
            const V3 db = cPos[c] - ball.pos;
            if (dot(db, db) <= cbR2) { needFull = true; break; }
            for (int c2 = c + 1; c2 < NC; c2++) {
                if (((cFlags[c2] >> 10) & 1u) || ((cFlags[c2] >> 13) & 1u)) continue;
                const V3 dc = cPos[c] - cPos[c2];
                if (dot(dc, dc) <= ccR2) { needFull = true; break; }
            }
            if (needFull) break;
        }
    }
    return needFull;
}

template <int NC, bool FREEZE_ON_GOAL>
__device__ __forceinline__ void stepFree(const ArenaView& A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
                                         int32_t* __restrict__ goal, const Aux& aux, int bodyId, const SimCfg& cfg, int subTick, int i)
{
    const CarConst& K = cBodies[bodyId];
    BallState ball;
    ldBall(ball, g, i, nSims);

    // ---- ZERO-STACK FAST PATH (open-air OR flat-floor ball + 1 scalar CarState reused per car!) ----
    PadState pads;
    ldPadsT<NC>(pads, g, i, nSims);
    int tick = ldI(g, TICK_W_T<NC>(), i, nSims);

    PadTick pt;
    padsPreTick(pads, pt);

    const bool frozenBall = (cfg.mode == MODE_RUMBLE && aux.rmbFreezeTimer && aux.rmbFreezeTimer[i] > 0.f);
    if (frozenBall) {
        ball.vel = zero3(); ball.ang = zero3(); ball.sleeping = 1;
    } else {
        const bool skipFloor = (cfg.mode == MODE_DROPSHOT) && dropshotOverHole(aux.dsTiles + (size_t)i * DS_NUM_TILES, ball.pos);
        ballTickSafeInterior(ball, cfg, skipFloor);
        ballFinish(ball, cfg);
    }
    stBall(ball, g, i, nSims);

    float carBoost[NC];
    bool respawn = false;
    for (int c = 0; c < NC; c++) {
        CarState car;
        ldCar(car, g, c, i, nSims);
        if (car.justRespawned) {
            car.justRespawned = 0;
        } else {
            ldFT(aux.ft, c, i, nSims, car.totalForce, car.totalTorque);
            carIntegrateFree(car, K, cfg);
        }
        Controls ctl = loadCtl(ctlIn, i, c, NC);
        if (cfg.mode == MODE_RUMBLE && aux.rmbDisruptTimer && aux.rmbDisruptTimer[(size_t)i * NC + c] > 0.f) {
            ctl.throttle = 1.f; ctl.boost = 1; ctl.handbrake = 0;
        }
        carPostTick(car, ctl);
        carFinish(car, cfg);
        padsCheckCar(pads, pt, car, c, K, cfg.mode);
        carBoost[c] = car.boost;
        respawn |= car.isDemoed && car.demoRespawnTimer <= 2.f * TICK_DT;
        stCar(car, g, c, i, nSims);
    }

    // Inline padsPostTick updating ONLY boost word of any car that picked up a pad
    if (cfg.mode != MODE_DROPSHOT) {
        uint64_t taken = 0;
        for (int c = NC - 1; c >= 0; c--) {
            const uint64_t own = pt.cur[c] & ~taken;
            pads.prevLocked[c] = own;
            taken |= own;
        }
        uint64_t m = taken;
        while (m) {
            const int p = lowBit(m);
            m &= m - 1;
            if (pads.cooldown[p] == 0.f) {
                int owner = 0;
                for (int c = 0; c < NC; c++) if ((pads.prevLocked[c] >> p) & 1ull) owner = c;
                carBoost[owner] = fminf(carBoost[owner] + (p < 6 ? 100.f : 12.f), 100.f);
                stF(g, CAR_W0 + owner * CAR_WN + 23, i, nSims, carBoost[owner]);
                pads.cooldown[p] = p < 6 ? 10.f : 4.f;
            }
        }
    }
    tick++;

    // Extra modes (e.g. Dropshot floor-hole goal inside safe interior) can score during stepFree
    if (!cfg.isDefaultSoccar) {
        const int gHit = ballScoredMode(ball, cfg);
        if (gHit) {
            if (!goal[i]) goal[i] = gHit;
            if constexpr (!FREEZE_ON_GOAL) {
                CarState cars[NC];
#pragma unroll
                for (int c = 0; c < NC; c++) ldCar(cars[c], g, c, i, nSims);
                const unsigned key = hmix(aux.seed, (unsigned)i, (*aux.dCounter) * 31u + (unsigned)subTick);
                kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, K.spawnZ, aux.nBlue, cfg);
                forgetContacts<NC>(aux, i, nSims);
                resetModeStateT<NC>(aux, cfg, i);
                stBall(ball, g, i, nSims);
#pragma unroll
                for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
                respawn = true;
            }
        }
    }

    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
    aux.respawnDue[i] = respawn;
}

// Appends the values of all threads of a warp with `mine` to a list, in one piece. Returns the position, -1 without `mine`.
__device__ __forceinline__ int appendTo(int32_t* list, int32_t* count, bool mine, int value)
{
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, mine);
    if (!mask) return -1;
    const int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(count, __popc(mask));
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    if (!mine) return -1;
    const int pos = base + __popc(mask & ((1u << lane) - 1u));
    list[pos] = value;
    return pos;
}

template <int NC, bool FREEZE_ON_GOAL>
__global__ void __launch_bounds__(128, 4)
kFastStepT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
           int32_t* __restrict__ goal, Aux aux, int bodyId, SimCfg cfg, int subTick)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = i < nSims;
    bool frozen = false;
    if constexpr (FREEZE_ON_GOAL) frozen = valid && subTick > 0 && goal[i] != 0;
    const bool needFull = valid && !frozen && needsContacts<NC>(A, g, nSims, aux, bodyId, cfg, i);

    // Warp-aggregated compaction of slow sims into aux.slowList!
    const int at = appendTo(aux.slowList, &aux.slowCount[0], valid && needFull, i);
#pragma unroll
    for (int c = 0; c < NC; c++) {      // and of their cars that may touch the arena
        bool near = false;
        if (at >= 0) {
            const int cb = CAR_W0 + c * CAR_WN;
            const uint32_t fl = ldU(g, cb + 36, i, nSims);
            const M3 rot = {ldV3(g, cb + 9, i, nSims), ldV3(g, cb + 12, i, nSims), ldV3(g, cb + 15, i, nSims)};
            near = !((fl >> 10) & 1u) && !((fl >> 13) & 1u) && carNearArena(A, ldV3(g, cb, i, nSims), rot, cBodies[bodyId]);
            aux.hitCount[(size_t)c * nSims + at] = 0;
        }
        appendTo(aux.nearList, &aux.slowCount[1], near, at + c * nSims);
    }

    if (valid && !frozen && !needFull) stepFree<NC, FREEZE_ON_GOAL>(A, g, nSims, ctlIn, goal, aux, bodyId, cfg, subTick, i);
}

// ---------------------------------------------------------------- Stage 3: contacts between car bodies and the arena
// The most expensive search of all. Three kernels, so that nobody waits for a car that is close to many triangles: list the
// close triangles of every car, run the GJK for every (car, triangle), put the contacts together in the order of Bullet.
struct NearCar {
    int slot, i;
    V3 pos;
    M3 rot;
};
template <int NC>
__device__ __forceinline__ NearCar loadNear(const uint32_t* g, int nSims, const Aux& aux, int slot)
{
    const int c = slot / nSims, i = aux.slowList[slot - c * nSims], cb = CAR_W0 + c * CAR_WN;
    return {slot, i, ldV3(g, cb, i, nSims), {ldV3(g, cb + 9, i, nSims), ldV3(g, cb + 12, i, nSims), ldV3(g, cb + 15, i, nSims)}};
}

template <int NC>
__global__ void __launch_bounds__(128)
kCarTrisT(ArenaView A, const uint32_t* __restrict__ g, int nSims, Aux aux, int bodyId)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= aux.slowCount[1]) return;
    const NearCar car = loadNear<NC>(g, nSims, aux, aux.nearList[tid]);
    const CarConst& K = cBodies[bodyId];
    const V3 cOrig = mul(car.rot, K.hitboxOfs) + car.pos;
    uint16_t found[MAX_TRIS];
    int n = 0;
    if (!inBallSafe(A, cOrig)) {
        CarWorldCtx x;
        x.pos = car.pos; x.rot = car.rot; x.thr = K.contactThr;
        TriSearch search(A, x, K, cOrig);
        TriData tri;
        for (int ti; (ti = search.next(tri)) >= 0; n++) {
            if (n == MAX_TRIS) { n = TRIS_IN_PLACE; break; }
            found[n] = (uint16_t)ti;
        }
    }
    if (n > 0) {
        const int at = atomicAdd(&aux.slowCount[2], n);
        if (at + n <= aux.triRoom) {
            aux.triFirst[car.slot] = at;
            for (int k = 0; k < n; k++) { aux.triSlot[at + k] = car.slot; aux.tris[at + k] = found[k]; }
        } else {                                        // no room left
            for (int k = at; k < aux.triRoom; k++) aux.triSlot[k] = -1;
            n = TRIS_IN_PLACE;
        }
    }
    aux.triCount[car.slot] = n;
}

template <int NC>
__global__ void __launch_bounds__(64)
kTriGjkT(ArenaView A, const uint32_t* __restrict__ g, int nSims, Aux aux, int bodyId)
{
    const CarConst& K = cBodies[bodyId];
    const int n = min(aux.slowCount[2], aux.triRoom);
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < n; t += gridDim.x * blockDim.x) {
        if (aux.triSlot[t] < 0) continue;
        const NearCar car = loadNear<NC>(g, nSims, aux, aux.triSlot[t]);
        const V3 cOrig = mul(car.rot, K.hitboxOfs) + car.pos;
        V3 nB, pB;
        float d;
        const int ti = aux.tris[t];
        if (carTriGjk(car.rot, cOrig, K, loadTri(A.tris + ti), nB, pB, d)) {
            const float v[7] = {nB.x, nB.y, nB.z, pB.x, pB.y, pB.z, d};
#pragma unroll
            for (int j = 0; j < 7; j++) aux.triHits[(size_t)j * aux.triRoom + t] = v[j];
        } else {
            aux.tris[t] = ~ti;
        }
    }
}

struct StoredTris {
    const ArenaView& A;
    const Aux& aux;
    int n, at;
    __device__ __forceinline__ int next(TriData& tri, bool& hit, V3& nB, V3& pB, float& d)
    {
        if (n-- <= 0) return -1;
        const int t = at++;
        const int ti = aux.tris[t];
        hit = ti >= 0;
        if (!hit) return ~ti;
        tri = loadTri(A.tris + ti);
        auto v = [&](int j) { return aux.triHits[(size_t)j * aux.triRoom + t]; };
        nB = v3(v(0), v(1), v(2)); pB = v3(v(3), v(4), v(5)); d = v(6);
        return ti;
    }
};

template <int NC>
__global__ void __launch_bounds__(64, 2)
kCarArenaT(ArenaView A, const uint32_t* __restrict__ g, int nSims, Aux aux, int bodyId)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= aux.slowCount[1]) return;
    const NearCar car = loadNear<NC>(g, nSims, aux, aux.nearList[tid]);
    const int slot = car.slot;
    const int nTris = aux.triCount[slot];
    StoredTris tris{A, aux, nTris, nTris > 0 ? aux.triFirst[slot] : 0};
    CarHit hit[CAR_MAX_ROWS];
    bool touches; V3 normal;
    const int c = slot / nSims, tick = ldI(g, TICK_W_T<NC>(), car.i, nSims);
    KeptSet keep;
    uint32_t& stamp = aux.keptStamp[(size_t)c * nSims + car.i];
    KeptPoint* const kept = aux.keptArena + ((size_t)car.i * NC + c) * KEPT_POINTS;
    keep.n = keptCount(stamp, tick);
    for (int j = 0; j < keep.n; j++) keep.p[j] = kept[j];
    const int n = carArenaHits(A, car.pos, car.rot, cBodies[bodyId], hit, touches, normal, nTris == TRIS_IN_PLACE ? nullptr : &tris, &keep);
    if (!touches && n == 0) return;
    stamp = keptStampOf(tick, keep.n);
    for (int j = 0; j < keep.n; j++) kept[j] = keep.p[j];
    const size_t stride = (size_t)nSims * NC;
    float* p = aux.hits + slot;
    auto put = [&](V3 v) { p[0] = v.x; p[stride] = v.y; p[2 * stride] = v.z; p += 3 * stride; };
    put(normal);
    for (int j = 0; j < n; j++) {
        *p = __int_as_float(hit[j].obj); p += stride;
        put(hit[j].n);
        put(hit[j].rel);
        *p = hit[j].dist; p += stride;
    }
    aux.hitCount[slot] = (uint32_t)n | (touches ? 1u << 31 : 0u);
}

// ---------------------------------------------------------------- Stage 4: Compacted slow Bullet contact solver
template <int NC, bool FREEZE_ON_GOAL>
__device__ __forceinline__ void stepContacts(const ArenaView& A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
                                             int32_t* __restrict__ goal, const Aux& aux, int bodyId, const SimCfg& cfg,
                                             int subTick, int i, int at, int slot)
{
    const CarConst& K = cBodies[bodyId];
    BallState ball;
    CarState cars[NC];
    PadState pads;
    ldBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) {
        ldCar(cars[c], g, c, i, nSims);
        ldFT(aux.ft, c, i, nSims, cars[c].totalForce, cars[c].totalTorque);
        cars[c].vel0 = ldVel0(aux.ft, NC, c, i, nSims);
    }
    ldPadsT<NC>(pads, g, i, nSims);
    int tick = ldI(g, TICK_W_T<NC>(), i, nSims);

    PadTick pt;
    padsPreTick(pads, pt);
    StoredHits<NC> hits{aux, (size_t)at, (size_t)nSims, (size_t)nSims * NC, i, tick, {}};
    const bool skipBallFloor = (cfg.mode == MODE_DROPSHOT) && dropshotOverHole(aux.dsTiles + (size_t)i * DS_NUM_TILES, ball.pos);
    uint8_t powerHitterMask = 0u;
    bool ballFrozen = false;
    if (cfg.mode == MODE_RUMBLE) {
        if (aux.rmbFreezeTimer && aux.rmbFreezeTimer[i] > 0.f) ballFrozen = true;
        if (aux.rmbPowerup && aux.rmbActive) {
            const size_t base = (size_t)i * NC;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                if (aux.rmbPowerup[base + c] == PWR_POWER_HITTER && aux.rmbActive[base + c])
                    powerHitterMask |= (uint8_t)(1u << c);
            }
        }
    }
    physicsStepFullT<NC>(A, ball, cars, NC, K, tick, hits,
                         aux.solverRows + slot, aux.solverFr + slot, aux.solverStride,
                         aux.solverCcm + slot, aux.solverStride,
                         cfg, skipBallFloor, powerHitterMask, ballFrozen);

    int bits = aux.touched[i];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        Controls ctl = loadCtl(ctlIn, i, c, NC);
        if (cfg.mode == MODE_RUMBLE && aux.rmbDisruptTimer && aux.rmbDisruptTimer[(size_t)i * NC + c] > 0.f) {
            ctl.throttle = 1.f; ctl.boost = 1; ctl.handbrake = 0;
        }
        carPostTick(cars[c], ctl);
        carFinish(cars[c], cfg);
        padsCheckCar(pads, pt, cars[c], c, K, cfg.mode);
    }
    if (cfg.mode != MODE_DROPSHOT) padsPostTick(pads, pt, cars, NC);
    ballFinish(ball, cfg);
    tick++;

#pragma unroll
    for (int c = 0; c < NC; c++)
        if (cars[c].ballTouchTick == tick - 1) bits |= 1 << c;
    aux.touched[i] = bits;

    const int gHit = ballScoredMode(ball, cfg);
    if (gHit) {
        if (!goal[i]) goal[i] = gHit;
        if constexpr (!FREEZE_ON_GOAL) {
            const unsigned key = hmix(aux.seed, (unsigned)i, (*aux.dCounter) * 31u + (unsigned)subTick);
            kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, K.spawnZ, aux.nBlue, cfg);
            forgetContacts<NC>(aux, i, nSims);
            resetModeStateT<NC>(aux, cfg, i);
        }
    }

    bool respawn = false;
#pragma unroll
    for (int c = 0; c < NC; c++) respawn |= cars[c].isDemoed && cars[c].demoRespawnTimer <= 2.f * TICK_DT;
    aux.respawnDue[i] = respawn;
    stBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
}

template <int NC, bool FREEZE_ON_GOAL>
__global__ void __launch_bounds__(64, 2)
kSlowStepT(ArenaView A, uint32_t* __restrict__ g, int nSims, const float* __restrict__ ctlIn,
           int32_t* __restrict__ goal, Aux aux, int bodyId, SimCfg cfg, int subTick)
{
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int nSlow = *aux.slowCount;
    for (int tid = slot; tid < nSlow; tid += stride) {
        const int i = aux.slowList[tid];
        stepContacts<NC, FREEZE_ON_GOAL>(A, g, nSims, ctlIn, goal, aux, bodyId, cfg, subTick, i, tid, slot);
    }
}

// ---------------------------------------------------------------- Stage 5: Extra-mode post-tick (Heatseeker, Dropshot, Rumble)
// NEVER launched for Soccar, Hoops, or Snowday (zero overhead on Soccar!).
template <int NC, bool FREEZE_ON_GOAL>
__global__ void __launch_bounds__(128)
kModePostTickT(uint32_t* __restrict__ g, int nSims, int32_t* __restrict__ goal, Aux aux, int bodyId, SimCfg cfg, int subTick)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if constexpr (FREEZE_ON_GOAL) {
        if (goal[i] != 0) return;
    }
    const int tick = ldI(g, TICK_W_T<NC>(), i, nSims);
    const CarConst& K = cBodies[bodyId];

    // ---- HEATSEEKER ----
    if (cfg.mode == MODE_HEATSEEKER) {
        BallState ball;
        ldBall(ball, g, i, nSims);
        int cd = (int)aux.hsCooldown[i];
        if (cd > 0) cd--;

        int touchCar = -1;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const int cb = CAR_W0 + c * CAR_WN;
            if (ldI(g, cb + 37, i, nSims) == tick - 1) { touchCar = c; break; }
        }
        int target = (int)aux.hsTargetTeam[i];
        float spd = aux.hsSpeed[i];
        if (touchCar >= 0 && cd <= 0) {
            const int team = (int)(ldU(g, CAR_W0 + touchCar * CAR_WN + 36, i, nSims) & 1u);
            target = 1 - team; // Blue (0) hits toward Orange (+Y, 1); Orange (1) hits toward Blue (-Y, 0)
            // Real 120 Hz Heatseeker: first hit targets HS_INIT_SPEED + HS_SPEED_INC (2985 uu/s), no instant snap
            spd = (spd < HS_INIT_SPEED) ? fminf(HS_INIT_SPEED + HS_SPEED_INC, fminf(HS_MAX_SPEED, cfg.ballMaxSpeed))
                                        : fminf(spd + HS_SPEED_INC, fminf(HS_MAX_SPEED, cfg.ballMaxSpeed));
            cd = 18;
            ball.sleeping = 0;
        } else if (target >= 0 && cd <= 0) {
            const float xUU = ball.pos.x * BT_TO_UU;
            const float yUU = ball.pos.y * BT_TO_UU;
            const float zUU = ball.pos.z * BT_TO_UU;
            const bool hitBackboard = (target == 1 && yUU > 4950.f && ball.vel.y < -80.f * UU_TO_BT) ||
                                      (target == 0 && yUU < -4950.f && ball.vel.y > 80.f * UU_TO_BT);
            const bool outsideGoal = (fabsf(xUU) > 893.f || zUU > 643.f);
            if (hitBackboard && outsideGoal) {
                target = 1 - target;
                spd = fminf(fmaxf(spd, HS_INIT_SPEED) + HS_SPEED_INC, fminf(HS_MAX_SPEED, cfg.ballMaxSpeed));
                cd = 24;
            }
        }
        if (target >= 0) {
            const float targetY = (target == 1) ? ARENA_EXTENT_Y : -ARENA_EXTENT_Y;
            const V3 toGoal = v3(0.f, targetY * UU_TO_BT, HS_GOAL_TARGET_Z * UU_TO_BT) - ball.pos;
            const V3 dirToGoal = safeNormalized(toGoal);
            const float curSpd = len(ball.vel);
            const float desSpd = fmaxf(spd, HS_INIT_SPEED + HS_SPEED_INC) * UU_TO_BT;
            if (curSpd < 1e-4f) {
                ball.vel = dirToGoal * desSpd;
            } else {
                const V3 curDir = ball.vel * (1.f / curSpd);
                const float bx = HS_BLEND_XY * TICK_DT, bz = HS_BLEND_Z * TICK_DT;
                const V3 newDir = safeNormalized(v3(
                    curDir.x + (dirToGoal.x - curDir.x) * bx,
                    curDir.y + (dirToGoal.y - curDir.y) * bx,
                    curDir.z + (dirToGoal.z - curDir.z) * bz));
                const float newSpd = curSpd + (desSpd - curSpd) * HS_SPEED_ALPHA;
                ball.vel = newDir * newSpd;
            }
            ball.sleeping = 0;
            ballFinish(ball, cfg);
            stBall(ball, g, i, nSims);
        }
        aux.hsTargetTeam[i] = (int8_t)target;
        aux.hsSpeed[i] = spd;
        aux.hsCooldown[i] = (int16_t)cd;
        return;
    }

    // ---- DROPSHOT ----
    if (cfg.mode == MODE_DROPSHOT) {
        BallState ball;
        ldBall(ball, g, i, nSims);
        int cd = (int)aux.dsCooldown[i];
        if (cd > 0) cd--;

        // Check car touches for ball charging
        int touchCar = -1;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const int cb = CAR_W0 + c * CAR_WN;
            if (ldI(g, cb + 37, i, nSims) == tick - 1) { touchCar = c; break; }
        }
        if (touchCar >= 0) {
            const int cb = CAR_W0 + touchCar * CAR_WN;
            const int team = (int)(ldU(g, cb + 36, i, nSims) & 1u);
            aux.dsLastTeam[i] = (int8_t)team;
            if (cd <= 0) {
                const V3 cv = ldV3(g, cb + 3, i, nSims);
                const float relSpd = len((ball.vel - cv) * BT_TO_UU);
                const float acc = aux.dsAccumForce[i] + fmaxf(relSpd, 1300.f);
                aux.dsAccumForce[i] = acc;
                aux.dsBallCharge[i] = (acc >= DS_CHARGE_THRESH_2) ? 2 : ((acc >= DS_CHARGE_THRESH_1) ? 1 : 0);
                cd = 10;
            }
        }

        // Check floor bounce impact on opponent half to damage tiles
        const float zUU = ball.pos.z * BT_TO_UU;
        const float prevVz = aux.dsPrevBallVz[i];
        const int lastTeam = (int)aux.dsLastTeam[i];
        if (lastTeam >= 0 && cd <= 0 && prevVz < -160.f * UU_TO_BT && ball.vel.z >= -60.f * UU_TO_BT &&
            zUU <= cfg.ballRadius + 24.f && zUU >= -10.f) {
            const int tIdx = dropshotFindTile(ball.pos.x * BT_TO_UU, ball.pos.y * BT_TO_UU);
            if (tIdx >= 0) {
                const int tileTeam = (tIdx >= DS_SIDE_TILES) ? 1 : 0;
                uint8_t* tiles = aux.dsTiles + (size_t)i * DS_NUM_TILES;
                if (tileTeam != lastTeam && tiles[tIdx] < 2) {
                    dropshotDamageTiles(tiles, tIdx, (int)aux.dsBallCharge[i]);
                    aux.dsBallCharge[i] = 0;
                    aux.dsAccumForce[i] = 0.f;
                    cd = 18;
                }
            }
        }
        aux.dsPrevBallVz[i] = ball.vel.z;
        aux.dsCooldown[i] = (int16_t)cd;
        return;
    }

    // ---- RUMBLE (all 11 powerups) ----
    if (cfg.mode == MODE_RUMBLE) {
        BallState ball;
        ldBall(ball, g, i, nSims);
        CarState cars[NC];
        bool anyTouch = false;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            ldCar(cars[c], g, c, i, nSims);
            if (cars[c].ballTouchTick == tick - 1) anyTouch = true;
        }
        const size_t base = (size_t)i * NC;
        bool ballDirty = false;
        bool carsDirty = false;

        // Freezer timer: shatters immediately on any car touch
        float freezeT = aux.rmbFreezeTimer[i];
        if (freezeT > 0.f) {
            if (anyTouch) {
                freezeT = 0.f;
            } else {
                freezeT = fmaxf(0.f, freezeT - TICK_DT);
                ball.vel = zero3(); ball.ang = zero3(); ball.sleeping = 1;
                ballDirty = true;
            }
        }

        // Decrement Disruptor debuffs
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float dtR = aux.rmbDisruptTimer[base + c];
            if (dtR > 0.f) aux.rmbDisruptTimer[base + c] = fmaxf(0.f, dtR - TICK_DT);
        }

        int8_t spikeCar = aux.rmbSpikeCar[i];
        if (spikeCar >= 0 && spikeCar < NC && cars[spikeCar].isDemoed) spikeCar = -1;

        auto findClosestOpp = [&](int self) -> int {
            int best = -1;
            float bestD2 = 1e18f;
            for (int o = 0; o < NC; o++) {
                if (o == self || cars[o].team == cars[self].team || cars[o].isDemoed) continue;
                const float d2 = len2(cars[o].pos - cars[self].pos);
                if (d2 < bestD2) { bestD2 = d2; best = o; }
            }
            return best;
        };

#pragma unroll 1
        for (int c = 0; c < NC; c++) {
            uint8_t pwr = aux.rmbPowerup[base + c];
            float tmr = aux.rmbTimer[base + c];
            uint8_t act = aux.rmbActive[base + c];

            if (cars[c].isDemoed) {
                if (act && pwr == PWR_SPIKES && spikeCar == c) spikeCar = -1;
                if (act) { pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME; }
                aux.rmbPowerup[base + c] = pwr; aux.rmbTimer[base + c] = tmr; aux.rmbActive[base + c] = act;
                continue;
            }

            if (pwr == PWR_NONE) {
                tmr -= TICK_DT;
                if (tmr <= 0.f) {
                    const unsigned h = hmix(aux.seed ^ (unsigned)tick, (unsigned)i, (unsigned)c * 37u + (*aux.dCounter) * 13u + 1u);
                    pwr = (uint8_t)((h % (unsigned)N_POWERUPS) + 1u);
                    tmr = 0.f;
                    act = 0;
                }
            } else if (!act) {
                const bool trigger = (aux.useItem != nullptr) && (aux.useItem[base + c] != 0);
                if (trigger) {
                    const float dBallUU = len(ball.pos - cars[c].pos) * BT_TO_UU;
                    if (pwr == PWR_HAYMAKER) {
                        if (dBallUU <= RMB_HAYMAKER_RANGE) {
                            const float travel = fmaxf(0.f, (dBallUU - 180.f) / RMB_HAYMAKER_SPEED);
                            if (travel <= TICK_DT) {
                                const V3 dhat = safeNormalized(ball.pos - cars[c].pos);
                                const float vcD = dot(cars[c].vel * BT_TO_UU, dhat);
                                const float vbD = dot(ball.vel * BT_TO_UU, dhat);
                                const float imp = fmaxf(1000.f, RMB_HAYMAKER_BASE_IMP + RMB_HAYMAKER_CAR_SCALE * vcD + RMB_HAYMAKER_BALL_SCALE * vbD);
                                ball.vel += dhat * (imp * UU_TO_BT);
                                ball.sleeping = 0; freezeT = 0.f; spikeCar = -1; ballDirty = true;
                                pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                            } else {
                                act = 2; tmr = travel;
                            }
                        }
                    } else if (pwr == PWR_BOOT) {
                        const int opp = findClosestOpp(c);
                        if (opp >= 0) {
                            const float dOppUU = len(cars[opp].pos - cars[c].pos) * BT_TO_UU;
                            if (dOppUU <= RMB_BOOT_RANGE) {
                                const float travel = fmaxf(0.f, (dOppUU - 180.f) / RMB_BOOT_SPEED);
                                if (travel <= TICK_DT) {
                                    const V3 dp = cars[opp].pos - cars[c].pos;
                                    const V3 dxy = safeNormalized(v3(dp.x, dp.y, 0.f));
                                    const V3 dir = safeNormalized(dxy + v3(0.f, 0.f, RMB_BOOT_UP_RATIO));
                                    cars[opp].vel += dir * (RMB_BOOT_IMPULSE * UU_TO_BT);
                                    cars[opp].ang = cross(v3(0.f, 0.f, 1.f), dxy) * CAR_MAX_ANG_SPEED;
                                    cars[opp].onGround = 0;
                                    carsDirty = true;
                                    pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                                } else {
                                    act = 2; tmr = travel;
                                }
                            }
                        }
                    } else if (pwr == PWR_SWAPPER) {
                        const int opp = findClosestOpp(c);
                        if (opp >= 0) {
                            act = 2;
                            tmr = RMB_SWAPPER_DELAY;
                        }
                    } else if (pwr == PWR_DISRUPTOR) {
                        const int opp = findClosestOpp(c);
                        if (opp >= 0) {
                            aux.rmbDisruptTimer[base + opp] = RMB_DISRUPTOR_DUR;
                            cars[opp].boost = 100.f;
                            carsDirty = true;
                            act = 1;
                            tmr = RMB_DISRUPTOR_DUR;
                        }
                    } else if (pwr == PWR_FREEZER) {
                        if (dBallUU <= RMB_FREEZER_RANGE) {
                            spikeCar = -1;
                            act = 2;
                            tmr = RMB_FREEZER_RAMP_DUR;
                        }
                    } else if (pwr == PWR_PLUNGER) {
                        if (dBallUU <= RMB_PLUNGER_RANGE) {
                            const float travel = fmaxf(0.f, (dBallUU - 150.f) / RMB_PLUNGER_SPEED);
                            if (travel <= TICK_DT) {
                                const V3 u = safeNormalized(cars[c].pos - ball.pos);
                                const float bSpd = len(ball.vel);
                                const float vAway = fmaxf(0.f, -dot(ball.vel, u));
                                if (bSpd > 1e-4f && vAway > 0.f) ball.vel = ball.vel * fmaxf(0.f, 1.f - vAway / bSpd);
                                ball.vel += u * (RMB_PLUNGER_PULL * UU_TO_BT * TICK_DT);
                                ball.sleeping = 0; freezeT = 0.f; spikeCar = -1; ballDirty = true;
                                act = 1; tmr = RMB_PLUNGER_DUR;
                            } else {
                                act = 2; tmr = travel;
                            }
                        }
                    } else if (pwr == PWR_GRAPPLE) {
                        if (dBallUU <= RMB_GRAPPLE_RANGE) {
                            const float travel = fmaxf(0.f, (dBallUU - 180.f) / RMB_GRAPPLE_SPEED);
                            if (travel <= TICK_DT) {
                                act = 1; tmr = RMB_GRAPPLE_DUR;
                            } else {
                                act = 2; tmr = travel;
                            }
                        }
                    } else {
                        act = 1;
                        tmr = rumbleDuration(pwr);
                    }
                }
            } else if (act == 2) {
                // In-flight projectile / wind-up phase (Haymaker, Boot, Swapper, Plunger, Grapple, Freezer ramp)
                tmr -= TICK_DT;
                if (pwr == PWR_FREEZER) {
                    if (anyTouch) {
                        pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                    } else if (tmr <= 0.f) {
                        freezeT = RMB_FREEZER_HOLD_DUR;
                        ball.vel = zero3(); ball.ang = zero3(); ball.sleeping = 1;
                        spikeCar = -1; ballDirty = true;
                        act = 1; tmr = RMB_FREEZER_HOLD_DUR;
                    } else {
                        // Zero-gravity linear speed deceleration to 0 over exact 0.50s ramp (measured in real RL!)
                        ball.vel.z -= cfg.gravity * UU_TO_BT * TICK_DT;
                        const float s = fmaxf(0.f, tmr / (tmr + TICK_DT));
                        ball.vel = ball.vel * s;
                        ball.ang = ball.ang * s;
                        ballDirty = true;
                    }
                } else if (tmr <= 0.f) {
                    if (pwr == PWR_HAYMAKER) {
                        const V3 dhat = safeNormalized(ball.pos - cars[c].pos);
                        const float vcD = dot(cars[c].vel * BT_TO_UU, dhat);
                        const float vbD = dot(ball.vel * BT_TO_UU, dhat);
                        const float imp = fmaxf(1000.f, RMB_HAYMAKER_BASE_IMP + RMB_HAYMAKER_CAR_SCALE * vcD + RMB_HAYMAKER_BALL_SCALE * vbD);
                        ball.vel += dhat * (imp * UU_TO_BT);
                        ball.sleeping = 0; freezeT = 0.f; spikeCar = -1; ballDirty = true;
                        pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                    } else if (pwr == PWR_BOOT) {
                        const int opp = findClosestOpp(c);
                        if (opp >= 0) {
                            const V3 dp = cars[opp].pos - cars[c].pos;
                            const V3 dxy = safeNormalized(v3(dp.x, dp.y, 0.f));
                            const V3 dir = safeNormalized(dxy + v3(0.f, 0.f, RMB_BOOT_UP_RATIO));
                            cars[opp].vel += dir * (RMB_BOOT_IMPULSE * UU_TO_BT);
                            cars[opp].ang = cross(v3(0.f, 0.f, 1.f), dxy) * CAR_MAX_ANG_SPEED;
                            cars[opp].onGround = 0;
                            carsDirty = true;
                        }
                        pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                    } else if (pwr == PWR_SWAPPER) {
                        const int opp = findClosestOpp(c);
                        if (opp >= 0) {
                            const V3 tp = cars[c].pos, tv = cars[c].vel, ta = cars[c].ang;
                            const M3 tr = cars[c].rot;
                            cars[c].pos = cars[opp].pos; cars[c].vel = cars[opp].vel; cars[c].ang = cars[opp].ang; cars[c].rot = cars[opp].rot;
                            cars[opp].pos = tp; cars[opp].vel = tv; cars[opp].ang = ta; cars[opp].rot = tr;
                            forgetContacts<NC>(aux, i, nSims);
                            carsDirty = true;
                        }
                        pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                    } else if (pwr == PWR_PLUNGER) {
                        const V3 u = safeNormalized(cars[c].pos - ball.pos);
                        const float bSpd = len(ball.vel);
                        const float vAway = fmaxf(0.f, -dot(ball.vel, u));
                        if (bSpd > 1e-4f && vAway > 0.f) ball.vel = ball.vel * fmaxf(0.f, 1.f - vAway / bSpd);
                        ball.vel += u * (RMB_PLUNGER_PULL * UU_TO_BT * TICK_DT);
                        ball.sleeping = 0; freezeT = 0.f; spikeCar = -1; ballDirty = true;
                        act = 1; tmr = RMB_PLUNGER_DUR;
                    } else if (pwr == PWR_GRAPPLE) {
                        act = 1; tmr = RMB_GRAPPLE_DUR;
                    } else {
                        pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                    }
                }
            } else {
                tmr -= TICK_DT;
                if (pwr == PWR_SPIKES) {
                    const float attachR = K.boundingR + cfg.ballR_BT() + 5.f * UU_TO_BT;
                    if (spikeCar == c) {
                        const V3 locOff = v3(aux.rmbSpikeOff[(size_t)i * 3 + 0],
                                             aux.rmbSpikeOff[(size_t)i * 3 + 1],
                                             aux.rmbSpikeOff[(size_t)i * 3 + 2]);
                        const V3 wOff = mul(cars[c].rot, locOff);
                        ball.pos = cars[c].pos + wOff;
                        ball.vel = cars[c].vel + cross(cars[c].ang, wOff);
                        ball.sleeping = 0;
                        freezeT = 0.f;
                        ballDirty = true;
                    } else if (spikeCar < 0) {
                        const V3 d = ball.pos - cars[c].pos;
                        const float dist = len(d);
                        if (cars[c].ballTouchTick == tick - 1 || dist <= attachR) {
                            spikeCar = (int8_t)c;
                            act = 3;
                            tmr = RMB_SPIKES_CARRY_DUR;
                            V3 locOff = mulT(cars[c].rot, d);
                            const float minOff = K.halfExt.x + cfg.ballR_BT() * 0.7f;
                            if (len(locOff) < 1e-3f) locOff = v3(minOff, 0.f, 0.f);
                            aux.rmbSpikeOff[(size_t)i * 3 + 0] = locOff.x;
                            aux.rmbSpikeOff[(size_t)i * 3 + 1] = locOff.y;
                            aux.rmbSpikeOff[(size_t)i * 3 + 2] = locOff.z;
                            ball.vel = cars[c].vel;
                            ball.sleeping = 0;
                            freezeT = 0.f;
                            ballDirty = true;
                        }
                    }
                } else if (pwr == PWR_PLUNGER) {
                    if (cars[c].ballTouchTick == tick - 1) {
                        tmr = 0.f;
                    } else {
                        const V3 d = cars[c].pos - ball.pos;
                        const float dist = len(d);
                        if (dist > 1e-3f && dist < 3500.f * UU_TO_BT) {
                            ball.vel += (d * (1.f / dist)) * (RMB_PLUNGER_PULL * UU_TO_BT * TICK_DT);
                            ball.sleeping = 0; freezeT = 0.f; ballDirty = true;
                        }
                    }
                } else if (pwr == PWR_MAGNET) {
                    const V3 d = cars[c].pos - ball.pos;
                    const float distUU = len(d) * BT_TO_UU;
                    if (distUU > 10.f && distUU < RMB_MAGNET_RANGE) {
                        const float ramp = fminf(1.f, fmaxf(0.f, (distUU - 93.f) / 280.f));
                        const float str = RMB_MAGNET_ACCEL * ramp;
                        ball.vel += (d * (1.f / (distUU * UU_TO_BT))) * (str * UU_TO_BT * TICK_DT);
                        ball.sleeping = 0; freezeT = 0.f; ballDirty = true;
                    }
                } else if (pwr == PWR_GRAPPLE) {
                    const V3 d = ball.pos - cars[c].pos;
                    const float dist = len(d);
                    if (cars[c].ballTouchTick == tick - 1 || dist < K.boundingR + cfg.ballR_BT() + 25.f * UU_TO_BT) {
                        tmr = 0.f;
                    } else if (dist > 1e-3f) {
                        cars[c].vel = (d * (1.f / dist)) * (RMB_GRAPPLE_PULL_SPEED * UU_TO_BT);
                        cars[c].onGround = 0;
                        carsDirty = true;
                    }
                } else if (pwr == PWR_TORNADO) {
                    const V3 upAxis = col2(cars[c].rot);
                    // Vortex on ball (real RL cylinder: r_xy <= 400 uu, -100 <= z_rel <= 650 uu)
                    {
                        const V3 offUU = (ball.pos - cars[c].pos) * BT_TO_UU;
                        const float rxy = sqrtf(offUU.x * offUU.x + offUU.y * offUU.y);
                        if (rxy > 1.f && rxy <= RMB_TORNADO_RADIUS && offUU.z >= -100.f && offUU.z <= RMB_TORNADO_HEIGHT) {
                            const V3 rHat = v3(-offUU.x / rxy, -offUU.y / rxy, 0.f);
                            const V3 tHat = v3(-offUU.y / rxy, offUU.x / rxy, 0.f);
                            const float aIn = (rxy > 320.f) ? 1550.f : 2400.f;
                            const float aUp = (offUU.z < 360.f) ? 1430.f : 350.f;
                            ball.vel += (rHat * aIn + tHat * 800.f + v3(0.f, 0.f, aUp)) * (UU_TO_BT * TICK_DT);
                            ball.ang += upAxis * (6.f * TICK_DT);
                            ball.sleeping = 0; freezeT = 0.f; ballDirty = true;
                        }
                    }
                    // Vortex on opposing cars
                    for (int o = 0; o < NC; o++) {
                        if (o == c || cars[o].team == cars[c].team || cars[o].isDemoed) continue;
                        const V3 offUU = (cars[o].pos - cars[c].pos) * BT_TO_UU;
                        const float rxy = sqrtf(offUU.x * offUU.x + offUU.y * offUU.y);
                        if (rxy > 1.f && rxy <= RMB_TORNADO_RADIUS && offUU.z >= -100.f && offUU.z <= RMB_TORNADO_HEIGHT) {
                            const V3 rHat = v3(-offUU.x / rxy, -offUU.y / rxy, 0.f);
                            const V3 tHat = v3(-offUU.y / rxy, offUU.x / rxy, 0.f);
                            const float aIn = (rxy > 320.f) ? 1400.f : 2400.f;
                            const float aUp = cars[o].onGround ? 1400.f : 480.f;
                            cars[o].vel += (rHat * aIn + tHat * 810.f + v3(0.f, 0.f, aUp)) * (UU_TO_BT * TICK_DT);
                            cars[o].ang += v3(1.5f, 1.5f, 3.5f) * TICK_DT;
                            cars[o].onGround = 0;
                            carsDirty = true;
                        }
                    }
                } else if (pwr == PWR_FREEZER) {
                    if (freezeT <= 0.f) tmr = 0.f;
                }
                if (tmr <= 0.f) {
                    if (pwr == PWR_SPIKES && spikeCar == c) spikeCar = -1;
                    pwr = PWR_NONE; act = 0; tmr = RUMBLE_CHARGE_TIME;
                }
            }

            aux.rmbPowerup[base + c] = pwr;
            aux.rmbTimer[base + c] = tmr;
            aux.rmbActive[base + c] = act;
        }

        aux.rmbSpikeCar[i] = spikeCar;
        aux.rmbFreezeTimer[i] = freezeT;

        if (ballDirty) {
            ballFinish(ball, cfg);
            stBall(ball, g, i, nSims);
        }
        if (carsDirty) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
                carFinish(cars[c], cfg);
                stCar(cars[c], g, c, i, nSims);
            }
        }
        const int gHit = ballScoredMode(ball, cfg);
        if (gHit) {
            if (!goal[i]) goal[i] = gHit;
            if constexpr (!FREEZE_ON_GOAL) {
                PadState pads;
                ldPadsT<NC>(pads, g, i, nSims);
                int tk = tick;
                const unsigned key = hmix(aux.seed, (unsigned)i, (*aux.dCounter) * 31u + (unsigned)subTick);
                kickoffKeepBroadphaseT<NC>(ball, cars, pads, tk, key, K.spawnZ, aux.nBlue, cfg);
                forgetContacts<NC>(aux, i, nSims);
                resetModeStateT<NC>(aux, cfg, i);
                stBall(ball, g, i, nSims);
#pragma unroll
                for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
                stPadsT<NC>(pads, g, i, nSims);
                stI(g, TICK_W_T<NC>(), i, nSims, tk);
                aux.respawnDue[i] = 1;
            }
        }
    }
}

// ---------------------------------------------------------------- Reset / Export / SetState (zero-stack!)
template <int NC>
__global__ void kResetT(uint32_t* __restrict__ g, int nSims, const uint8_t* __restrict__ mask,
                        Aux aux, unsigned counter, int fresh, int bodyId, SimCfg cfg)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    const unsigned key = hmix(aux.seed, (unsigned)i, 0xA5A5u + counter);
    const float spawnZ = cBodies[bodyId].spawnZ;
    BallState ball;
    CarState cars[NC];
    PadState pads;
    int tick = 0;
    if (fresh) {
        kickoffT<NC>(ball, cars, pads, tick, key, spawnZ, aux.nBlue, cfg);
    } else {
        ldBall(ball, g, i, nSims);
        for (int c = 0; c < NC; c++) ldCar(cars[c], g, c, i, nSims);
        tick = ldI(g, TICK_W_T<NC>(), i, nSims);
        kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, spawnZ, aux.nBlue, cfg);
    }
    stBall(ball, g, i, nSims);
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
    aux.touched[i] = 0;
    forgetContacts<NC>(aux, i, nSims);
    resetModeStateT<NC>(aux, cfg, i);
    aux.respawnDue[i] = 1;
    aux.noTouchTicks[i] = 0;
    aux.epTicks[i] = 0;
}

// Zero-stack direct SoA export: reads ONLY the exported fields + 2-word pad inactiveMask!
template <int NC>
__device__ __forceinline__ void exportSimT(const uint32_t* g, int i, int nSims, int bits, float* out)
{
    constexpr int W = ESIM_BALL_W + NC * ESIM_CAR_W + ESIM_PADS_W;
    float* o = out + (size_t)i * W;
    o[0] = ldF(g, 0, i, nSims) * BT_TO_UU;
    o[1] = ldF(g, 1, i, nSims) * BT_TO_UU;
    o[2] = ldF(g, 2, i, nSims) * BT_TO_UU;
    o[3] = ldF(g, 3, i, nSims) * BT_TO_UU;
    o[4] = ldF(g, 4, i, nSims) * BT_TO_UU;
    o[5] = ldF(g, 5, i, nSims) * BT_TO_UU;
    o[6] = ldF(g, 6, i, nSims);
    o[7] = ldF(g, 7, i, nSims);
    o[8] = ldF(g, 8, i, nSims);
    o += 9;
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int cb = CAR_W0 + c * CAR_WN;
        o[0] = ldF(g, cb + 0, i, nSims) * BT_TO_UU;
        o[1] = ldF(g, cb + 1, i, nSims) * BT_TO_UU;
        o[2] = ldF(g, cb + 2, i, nSims) * BT_TO_UU;
        o[3] = ldF(g, cb + 3, i, nSims) * BT_TO_UU;
        o[4] = ldF(g, cb + 4, i, nSims) * BT_TO_UU;
        o[5] = ldF(g, cb + 5, i, nSims) * BT_TO_UU;
        o[6] = ldF(g, cb + 6, i, nSims);
        o[7] = ldF(g, cb + 7, i, nSims);
        o[8] = ldF(g, cb + 8, i, nSims);
        // col0(rot) = (r0.x, r1.x, r2.x), col2(rot) = (r0.z, r1.z, r2.z)
        o[9]  = ldF(g, cb + 9, i, nSims);
        o[10] = ldF(g, cb + 12, i, nSims);
        o[11] = ldF(g, cb + 15, i, nSims);
        o[12] = ldF(g, cb + 11, i, nSims);
        o[13] = ldF(g, cb + 14, i, nSims);
        o[14] = ldF(g, cb + 17, i, nSims);
        const uint32_t fl = ldU(g, cb + 36, i, nSims);
        const int onGnd = (fl >> 1) & 1u;
        const int hasDJ = (fl >> 3) & 1u;
        const int hasFl = (fl >> 4) & 1u;
        const float atsj = ldF(g, cb + 27, i, nSims);
        const bool hasFlip = onGnd || (!hasFl && !hasDJ && atsj < DOUBLEJUMP_MAX_DELAY);
        o[15] = ldF(g, cb + 23, i, nSims);
        o[16] = (float)onGnd;
        o[17] = hasFlip ? 1.f : 0.f;
        o[18] = (float)((fl >> 10) & 1u);
        o[19] = (float)((fl >> 0) & 1u);
        o[20] = (bits >> c) & 1 ? 1.f : 0.f;
        o[21] = (float)((fl >> 8) & 1u);
        o += 22;
    }
    const int pb = PAD_W0_T<NC>();
    const uint64_t inactive = (uint64_t)ldU(g, pb + 17, i, nSims) | ((uint64_t)ldU(g, pb + 18, i, nSims) << 32);
#pragma unroll
    for (int p = 0; p < N_PADS; p++) o[p] = ((inactive >> p) & 1ull) ? 0.f : 1.f;
}

template <int NC>
__global__ void kExportT(const uint32_t* __restrict__ g, int nSims, const Aux aux, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nSims) exportSimT<NC>(g, i, nSims, aux.touched[i], out);
}

template <int NC>
__device__ __forceinline__ void exportSimExtT(const uint32_t* g, int i, int nSims, int bits, float* out)
{
    constexpr int W = ESIM_BALL_W + NC * ESIM_CAR_EXT_W + ESIM_PADS_W;
    float* o = out + (size_t)i * W;
    o[0] = ldF(g, 0, i, nSims) * BT_TO_UU;
    o[1] = ldF(g, 1, i, nSims) * BT_TO_UU;
    o[2] = ldF(g, 2, i, nSims) * BT_TO_UU;
    o[3] = ldF(g, 3, i, nSims) * BT_TO_UU;
    o[4] = ldF(g, 4, i, nSims) * BT_TO_UU;
    o[5] = ldF(g, 5, i, nSims) * BT_TO_UU;
    o[6] = ldF(g, 6, i, nSims);
    o[7] = ldF(g, 7, i, nSims);
    o[8] = ldF(g, 8, i, nSims);
    o += 9;
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const int cb = CAR_W0 + c * CAR_WN;
        o[0] = ldF(g, cb + 0, i, nSims) * BT_TO_UU;
        o[1] = ldF(g, cb + 1, i, nSims) * BT_TO_UU;
        o[2] = ldF(g, cb + 2, i, nSims) * BT_TO_UU;
        o[3] = ldF(g, cb + 3, i, nSims) * BT_TO_UU;
        o[4] = ldF(g, cb + 4, i, nSims) * BT_TO_UU;
        o[5] = ldF(g, cb + 5, i, nSims) * BT_TO_UU;
        o[6] = ldF(g, cb + 6, i, nSims);
        o[7] = ldF(g, cb + 7, i, nSims);
        o[8] = ldF(g, cb + 8, i, nSims);
        o[9]  = ldF(g, cb + 9, i, nSims);
        o[10] = ldF(g, cb + 12, i, nSims);
        o[11] = ldF(g, cb + 15, i, nSims);
        o[12] = ldF(g, cb + 11, i, nSims);
        o[13] = ldF(g, cb + 14, i, nSims);
        o[14] = ldF(g, cb + 17, i, nSims);
        const uint32_t fl = ldU(g, cb + 36, i, nSims);
        const int onGnd = (fl >> 1) & 1u;
        const int hasDJ = (fl >> 3) & 1u;
        const int hasFl = (fl >> 4) & 1u;
        const float atsj = ldF(g, cb + 27, i, nSims);
        const bool hasFlip = onGnd || (!hasFl && !hasDJ && atsj < DOUBLEJUMP_MAX_DELAY);
        o[15] = ldF(g, cb + 23, i, nSims);
        o[16] = (float)onGnd;
        o[17] = hasFlip ? 1.f : 0.f;
        o[18] = (float)((fl >> 10) & 1u);
        o[19] = (float)((fl >> 0) & 1u);
        o[20] = (bits >> c) & 1 ? 1.f : 0.f;
        o[21] = (float)((fl >> 8) & 1u);
        o[22] = (float)((fl >> 2) & 1u);    // has_jumped
        o[23] = (float)hasDJ;               // has_double_jumped
        o[24] = (float)hasFl;               // has_flipped
        o[25] = (float)((fl >> 5) & 1u);    // is_flipping
        o[26] = (float)((fl >> 6) & 1u);    // is_jumping
        o[27] = atsj;                       // air_time_since_jump
        o[28] = ldF(g, cb + 24, i, nSims);  // jump_time
        o[29] = ldF(g, cb + 25, i, nSims);  // flip_time
        o[30] = ldF(g, cb + 28, i, nSims);  // handbrake_val
        o[31] = ldF(g, cb + 31, i, nSims);  // supersonic_time
        o[32] = ldF(g, cb + 29, i, nSims);  // boosting_time
        o[33] = ldF(g, cb + 35, i, nSims);  // demo_respawn_timer
        o[34] = (float)((fl >> 11) & 1u);   // world_contact
        o[35] = ldF(g, cb + 20, i, nSims);  // world_contact_normal.x
        o[36] = ldF(g, cb + 21, i, nSims);  // world_contact_normal.y
        o[37] = ldF(g, cb + 22, i, nSims);  // world_contact_normal.z
        o[38] = (float)((fl >> 14) & 0xFu); // wheel_contacts_mask
        o[39] = ldF(g, cb + 18, i, nSims);  // flip_rel_torque.x
        o[40] = ldF(g, cb + 19, i, nSims);  // flip_rel_torque.y
        o[41] = (float)((fl >> 12) & 1u);   // last_jump
        o += ESIM_CAR_EXT_W;
    }
    const int pb = PAD_W0_T<NC>();
    const uint64_t inactive = (uint64_t)ldU(g, pb + 17, i, nSims) | ((uint64_t)ldU(g, pb + 18, i, nSims) << 32);
    if (inactive == 0ull) {
#pragma unroll
        for (int p = 0; p < N_PADS; p++) o[p] = 0.f;
    } else {
        for (int w = 0; w < 17; w++) {
            const uint32_t pk = ldU(g, pb + w, i, nSims);
            o[2 * w]     = (float)(pk & 0xFFFFu) * TICK_DT;
            o[2 * w + 1] = (float)(pk >> 16) * TICK_DT;
        }
    }
}

template <int NC>
__global__ void kExportExtT(const uint32_t* __restrict__ g, int nSims, const Aux aux, float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nSims) exportSimExtT<NC>(g, i, nSims, aux.touched[i], out);
}

// ---------------------------------------------------------------- Transition: final state, episode end, reset, new state
template <int NC>
__global__ void __launch_bounds__(128)
kFinishTransitionT(uint32_t* g, int nSims, int tickSkip, int maxTicks, int noTouchTicks, int bodyId, SimCfg cfg,
                   const int32_t* __restrict__ goal, Aux aux, uint8_t* __restrict__ done,
                   float* finalOut, float* stateOut)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    const int bits = aux.touched[i];
    exportSimT<NC>(g, i, nSims, bits, finalOut);

    const int nt = bits ? 0 : aux.noTouchTicks[i] + tickSkip;
    const int et = aux.epTicks[i] + tickSkip;
    const bool scored = goal[i] != 0;
    const bool timeout = !scored && ((maxTicks > 0 && et >= maxTicks) || (noTouchTicks > 0 && nt >= noTouchTicks));
    done[i] = scored ? 1 : (timeout ? 2 : 0);
    if (!scored && !timeout) {
        aux.noTouchTicks[i] = nt;
        aux.epTicks[i] = et;
        exportSimT<NC>(g, i, nSims, bits, stateOut);
        return;
    }

    BallState ball;
    CarState cars[NC];
    PadState pads;
    ldBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) ldCar(cars[c], g, c, i, nSims);
    int tick = ldI(g, TICK_W_T<NC>(), i, nSims);
    const unsigned key = hmix(aux.seed, (unsigned)i, (*aux.dCounter) * 31u + 7u);
    kickoffKeepBroadphaseT<NC>(ball, cars, pads, tick, key, cBodies[bodyId].spawnZ, aux.nBlue, cfg);
    stBall(ball, g, i, nSims);
#pragma unroll
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, tick);
    aux.touched[i] = 0;
    forgetContacts<NC>(aux, i, nSims);
    resetModeStateT<NC>(aux, cfg, i);
    aux.respawnDue[i] = 1;
    aux.noTouchTicks[i] = 0;
    aux.epTicks[i] = 0;
    exportSimT<NC>(g, i, nSims, 0, stateOut);
}

// Direct-from-SoA ball prediction: only computes arenas with dirtyMask == NULL || dirtyMask[i] != 0.
__global__ void __launch_bounds__(64)
kPredictBallLive(ArenaView A, const uint32_t* __restrict__ g, int nSims, const uint8_t* __restrict__ dirtyMask,
                 float* __restrict__ out, int nSteps, int tickSkip, SimCfg cfg)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (dirtyMask && !dirtyMask[i]) return;
    BallState b{};
    b.pos = ldV3(g, 0, i, nSims);
    b.vel = ldV3(g, 3, i, nSims);
    b.ang = ldV3(g, 6, i, nSims);
    float* row = out + (size_t)i * (size_t)nSteps * 6;
    bool scored = ballScoredMode(b, cfg) != 0;
    for (int step = 0; step < nSteps; step++) {
        for (int t = 0; t < tickSkip && !scored; t++) {
            ballTickAlone(A, b, cfg);
            ballFinish(b, cfg);
            scored = ballScoredMode(b, cfg) != 0;
        }
        row[0] = b.pos.x * BT_TO_UU; row[1] = b.pos.y * BT_TO_UU; row[2] = b.pos.z * BT_TO_UU;
        row[3] = b.vel.x * BT_TO_UU; row[4] = b.vel.y * BT_TO_UU; row[5] = b.vel.z * BT_TO_UU;
        row += 6;
    }
}

// ---------------------------------------------------------------- Ball prediction (no cars, live state untouched)
__global__ void __launch_bounds__(64)
kPredictBall(ArenaView A, int nSims, int stateW, const float* __restrict__ stateIn, float* __restrict__ out,
             int nSteps, int tickSkip, SimCfg cfg)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    const float* st = stateIn + (size_t)i * stateW;
    BallState b{};
    b.pos = v3(st[0], st[1], st[2]) * UU_TO_BT;
    b.vel = v3(st[3], st[4], st[5]) * UU_TO_BT;
    b.ang = v3(st[6], st[7], st[8]);
    float* row = out + (size_t)i * (size_t)(nSteps + 1) * 9;
    for (int j = 0; j < 9; j++) row[j] = st[j];
    bool scored = ballScoredMode(b, cfg) != 0;
    for (int step = 1; step <= nSteps; step++) {
        for (int t = 0; t < tickSkip && !scored; t++) {
            ballTickAlone(A, b, cfg);
            ballFinish(b, cfg);
            scored = ballScoredMode(b, cfg) != 0;
        }
        row += 9;
        row[0] = b.pos.x * BT_TO_UU; row[1] = b.pos.y * BT_TO_UU; row[2] = b.pos.z * BT_TO_UU;
        row[3] = b.vel.x * BT_TO_UU; row[4] = b.vel.y * BT_TO_UU; row[5] = b.vel.z * BT_TO_UU;
        row[6] = b.ang.x;            row[7] = b.ang.y;            row[8] = b.ang.z;
    }
}

// ---------------------------------------------------------------- Mode-state export & set kernels
__global__ void kExportModeState(int nSims, int nCars, Aux aux, SimCfg cfg,
                                 uint8_t* __restrict__ tilesOut, int32_t* __restrict__ ballChargeOut,
                                 int32_t* __restrict__ targetTeamOut, int32_t* __restrict__ powerupOut,
                                 float* __restrict__ powerupTimerOut, uint8_t* __restrict__ powerupActiveOut)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (tilesOut && aux.dsTiles) {
        const uint8_t* src = aux.dsTiles + (size_t)i * DS_NUM_TILES;
        uint8_t* dst = tilesOut + (size_t)i * DS_NUM_TILES;
        for (int k = 0; k < DS_NUM_TILES; k++) dst[k] = src[k];
    }
    if (ballChargeOut) {
        ballChargeOut[i] = aux.dsBallCharge ? (int32_t)aux.dsBallCharge[i] : 0;
    }
    if (targetTeamOut) {
        targetTeamOut[i] = aux.hsTargetTeam ? (int32_t)aux.hsTargetTeam[i] : -1;
    }
    if (powerupOut || powerupTimerOut || powerupActiveOut) {
        const size_t base = (size_t)i * (size_t)nCars;
        for (int c = 0; c < nCars; c++) {
            if (powerupOut) powerupOut[base + c] = aux.rmbPowerup ? (int32_t)aux.rmbPowerup[base + c] : 0;
            if (powerupTimerOut) powerupTimerOut[base + c] = aux.rmbTimer ? aux.rmbTimer[base + c] : 0.f;
            if (powerupActiveOut) powerupActiveOut[base + c] = (aux.rmbActive && aux.rmbActive[base + c] != 0) ? 1 : 0;
        }
    }
}

__global__ void kSetDropshotState(int nSims, Aux aux, const uint8_t* __restrict__ tilesIn,
                                  const int32_t* __restrict__ ballChargeIn, const int32_t* __restrict__ lastTeamIn,
                                  const uint8_t* __restrict__ mask)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    if (tilesIn && aux.dsTiles) {
        const uint8_t* src = tilesIn + (size_t)i * DS_NUM_TILES;
        uint8_t* dst = aux.dsTiles + (size_t)i * DS_NUM_TILES;
        for (int k = 0; k < DS_NUM_TILES; k++) dst[k] = src[k] > 2 ? 2 : src[k];
    }
    if (ballChargeIn && aux.dsBallCharge) {
        const int ch = ballChargeIn[i];
        aux.dsBallCharge[i] = (uint8_t)(ch < 0 ? 0 : (ch > 2 ? 2 : ch));
        aux.dsAccumForce[i] = (ch >= 2) ? DS_CHARGE_THRESH_2 : ((ch == 1) ? DS_CHARGE_THRESH_1 : 0.f);
    }
    if (lastTeamIn && aux.dsLastTeam) {
        aux.dsLastTeam[i] = (int8_t)lastTeamIn[i];
    }
}

__global__ void kSetRumbleState(int nSims, int nCars, Aux aux, const int32_t* __restrict__ powerupIn,
                                const float* __restrict__ timerIn, const uint8_t* __restrict__ activeIn,
                                const uint8_t* __restrict__ mask)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    const size_t base = (size_t)i * (size_t)nCars;
    for (int c = 0; c < nCars; c++) {
        if (powerupIn && aux.rmbPowerup) {
            const int p = powerupIn[base + c];
            aux.rmbPowerup[base + c] = (uint8_t)(p < 0 ? 0 : (p > N_POWERUPS ? N_POWERUPS : p));
        }
        if (timerIn && aux.rmbTimer) aux.rmbTimer[base + c] = fmaxf(timerIn[base + c], 0.f);
        if (activeIn && aux.rmbActive) aux.rmbActive[base + c] = activeIn[base + c] ? 1 : 0;
        if (aux.rmbDisruptTimer) aux.rmbDisruptTimer[base + c] = 0.f;
    }
    if (aux.rmbSpikeCar) aux.rmbSpikeCar[i] = -1;
    if (aux.rmbFreezeTimer) aux.rmbFreezeTimer[i] = 0.f;
}

template <int NC>
__global__ void kSetStateT(uint32_t* __restrict__ g, int nSims, const float* __restrict__ in,
                           const uint8_t* __restrict__ mask, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    constexpr int W = ESIM_BALL_W + NC * ESIM_CAR_W + ESIM_PADS_W;
    const float* s = in + (size_t)i * W;
    BallState ball{};
    ball.pos = v3(s[0], s[1], s[2]) * UU_TO_BT;
    ball.vel = v3(s[3], s[4], s[5]) * UU_TO_BT;
    ball.ang = v3(s[6], s[7], s[8]);
    s += 9;
    CarState cars[NC];
    for (int c = 0; c < NC; c++) {
        CarState& k = cars[c];
        k = {};
        k.pos = v3(s[0], s[1], s[2]) * UU_TO_BT;
        k.vel = v3(s[3], s[4], s[5]) * UU_TO_BT;
        k.ang = v3(s[6], s[7], s[8]);
        const V3 fwd = safeNormalized(v3(s[9], s[10], s[11]));
        const V3 up  = safeNormalized(v3(s[12], s[13], s[14]));
        const V3 rgt = safeNormalized(cross(up, fwd));
        const V3 up2 = safeNormalized(cross(fwd, rgt));
        k.rot = fromCols(fwd, rgt, up2);
        k.boost = s[15];
        k.onGround = s[16] > 0.5f ? 1 : 0;
        if (k.onGround) { k.wheelContacts = 15; k.wheelNormal = up2; }
        const bool hasFlip = s[17] > 0.5f;
        if (!k.onGround && !hasFlip) k.hasFlipped = 1;
        k.isDemoed = s[18] > 0.5f ? 1 : 0;
        k.team = s[19] > 0.5f ? 1 : 0;
        k.isSupersonic = s[21] > 0.5f ? 1 : 0;
        k.bumpOther = -1; k.ballTouchTick = -1; k.extraImpulseTick = -1000000;
        k.rngState = (int)hmix(aux.seed, (unsigned)i, (unsigned)c + 17u);
        s += 22;
    }
    PadState pads{};
    padsInit(pads);
    for (int p = 0; p < N_PADS; p++) {
        if (s[p] < 0.5f) pads.cooldown[p] = p < 6 ? 10.f : 4.f;
    }
    bpInitProxies(ball, cars, NC);
    stBall(ball, g, i, nSims);
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, 0);
    aux.touched[i] = 0;
    forgetContacts<NC>(aux, i, nSims);
    aux.respawnDue[i] = 1;
    aux.noTouchTicks[i] = 0;
    aux.epTicks[i] = 0;
}

template <int NC>
__global__ void kSetStateExtT(uint32_t* __restrict__ g, int nSims, const float* __restrict__ in,
                              const uint8_t* __restrict__ mask, Aux aux)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nSims) return;
    if (mask && !mask[i]) return;
    constexpr int W = ESIM_BALL_W + NC * ESIM_CAR_EXT_W + ESIM_PADS_W;
    const float* s = in + (size_t)i * W;
    BallState ball{};
    ball.pos = v3(s[0], s[1], s[2]) * UU_TO_BT;
    ball.vel = v3(s[3], s[4], s[5]) * UU_TO_BT;
    ball.ang = v3(s[6], s[7], s[8]);
    s += 9;
    CarState cars[NC];
    for (int c = 0; c < NC; c++) {
        CarState& k = cars[c];
        k = {};
        k.pos = v3(s[0], s[1], s[2]) * UU_TO_BT;
        k.vel = v3(s[3], s[4], s[5]) * UU_TO_BT;
        k.ang = v3(s[6], s[7], s[8]);
        const V3 fwd = safeNormalized(v3(s[9], s[10], s[11]));
        const V3 up  = safeNormalized(v3(s[12], s[13], s[14]));
        const V3 rgt = safeNormalized(cross(up, fwd));
        const V3 up2 = safeNormalized(cross(fwd, rgt));
        k.rot = fromCols(fwd, rgt, up2);
        k.boost = s[15];
        k.onGround = s[16] > 0.5f ? 1 : 0;
        k.isDemoed = s[18] > 0.5f ? 1 : 0;
        k.team = s[19] > 0.5f ? 1 : 0;
        k.isSupersonic = s[21] > 0.5f ? 1 : 0;
        k.hasJumped = s[22] > 0.5f ? 1 : 0;
        k.hasDoubleJumped = s[23] > 0.5f ? 1 : 0;
        k.hasFlipped = s[24] > 0.5f ? 1 : 0;
        k.isFlipping = s[25] > 0.5f ? 1 : 0;
        k.isJumping = s[26] > 0.5f ? 1 : 0;
        k.airTimeSinceJump = s[27];
        k.jumpTime = s[28];
        k.flipTime = s[29];
        k.handbrakeVal = s[30];
        k.supersonicTime = s[31];
        k.boostingTime = s[32];
        k.demoRespawnTimer = s[33];
        k.worldContact = s[34] > 0.5f ? 1 : 0;
        k.worldContactNormal = v3(s[35], s[36], s[37]);
        k.wheelContacts = ((int)rintf(s[38])) & 0xF;
        if (k.onGround && k.wheelContacts == 0) k.wheelContacts = 15;
        if (k.onGround || k.wheelContacts != 0) k.wheelNormal = up2;
        k.flipRelTorque = v3(s[39], s[40], 0.f);
        k.lastJump = s[41] > 0.5f ? 1 : 0;
        k.bumpOther = -1; k.ballTouchTick = -1; k.extraImpulseTick = -1000000;
        k.rngState = (int)hmix(aux.seed, (unsigned)i, (unsigned)c + 17u);
        s += ESIM_CAR_EXT_W;
    }
    PadState pads{};
    padsInit(pads);
    for (int p = 0; p < N_PADS; p++) {
        pads.cooldown[p] = s[p] > 0.f ? s[p] : 0.f;
    }
    bpInitProxies(ball, cars, NC);
    stBall(ball, g, i, nSims);
    for (int c = 0; c < NC; c++) stCar(cars[c], g, c, i, nSims);
    stPadsT<NC>(pads, g, i, nSims);
    stI(g, TICK_W_T<NC>(), i, nSims, 0);
    aux.touched[i] = 0;
    forgetContacts<NC>(aux, i, nSims);
    aux.respawnDue[i] = 1;
    aux.noTouchTicks[i] = 0;
    aux.epTicks[i] = 0;
}

// ---------------------------------------------------------------- host side + CUDA Graph capture
struct Arena {
    ArenaView dv;
    std::vector<void*> allocs;
};

// Arguments of a step call. A captured graph is only valid for exactly these.
struct StepArgs {
    const float* ctl = nullptr;
    const float* prevCtl = nullptr;
    int latency = 0;
    int32_t* goal = nullptr;
    uint8_t* done = nullptr;        // the members from here on are only used by esim_transition
    float* finalOut = nullptr;
    float* stateOut = nullptr;
    float* extOut = nullptr;
    int maxTicks = 0, noTouchTicks = 0;
    bool operator==(const StepArgs& o) const {
        return ctl == o.ctl && prevCtl == o.prevCtl && latency == o.latency && goal == o.goal &&
               done == o.done && finalOut == o.finalOut && stateOut == o.stateOut &&
               extOut == o.extOut && maxTicks == o.maxTicks && noTouchTicks == o.noTouchTicks;
    }
};

struct StepGraph {
    cudaGraphExec_t exec = nullptr;
    StepArgs args;
    void clear() {
        if (exec) cudaGraphExecDestroy(exec);
        exec = nullptr;
    }
};

struct Env {
    Arena* arena;
    int nSims, nCars, tickSkip;
    int bodyId = BODY_OCTANE;
    int maxSlowBlocks = 1;
    SimCfg cfg = simCfgDefaultSoccar();
    unsigned counter = 0;
    uint32_t* state = nullptr;
    Aux aux{};
    // Cached CUDA graphs for zero-overhead multi-tick step launches
    StepGraph stepGraph, transitionGraph, stepLatencyGraph, transitionLatencyGraph, stepLatencyFreezeGraph;
};

static SimCfg cfgFromMutators(int mode, const EsimMutators* m)
{
    SimCfg c = simCfgForMode(mode);
    if (m) {
        c.gravity         = m->gravity;
        c.ballRadius      = m->ball_radius;
        c.ballRestitution = m->ball_restitution;
        c.ballMaxSpeed    = m->ball_max_speed;
        c.boostStrength   = m->boost_strength;
        c.boostRecharge   = m->boost_recharge;
        c.infiniteBoost   = m->infinite_boost ? 1 : 0;
        c.demoMode        = m->demo_mode;
        c.carMaxSpeed     = m->car_max_speed;
    }
    simCfgFinalize(c);
    return c;
}

static void invalidateGraphs(Env* e) {
    e->stepGraph.clear();
    e->transitionGraph.clear();
    e->stepLatencyGraph.clear();
    e->transitionLatencyGraph.clear();
    e->stepLatencyFreezeGraph.clear();
}

static bool needsModePostTick(const SimCfg& cfg) {
    return cfg.mode == MODE_HEATSEEKER || cfg.mode == MODE_DROPSHOT || cfg.mode == MODE_RUMBLE;
}

template <int NC, bool TRANSITION>
static void enqueueStepT(Env* e, const StepArgs& a, cudaStream_t s) {
    const int n = e->nSims;
    const int bsCar = 128, nbCar = (n * NC + bsCar - 1) / bsCar;
    const int bsFast = 128, nbFast = (n + bsFast - 1) / bsFast;
    const int bsSlow = 64, nbSlow = e->maxSlowBlocks, nbNear = (n * NC + bsSlow - 1) / bsSlow;
    const int nbTri = std::min((e->aux.triRoom + bsSlow - 1) / bsSlow, 512);     // fills any GPU, every thread takes several if needed
    const bool modePost = needsModePostTick(e->cfg);
    for (int t = 0; t < e->tickSkip; t++) {
        const float* cPtr = (t < a.latency && a.prevCtl != nullptr) ? a.prevCtl : a.ctl;
        kCarPreTickT<NC, TRANSITION><<<nbCar, bsCar, 0, s>>>(e->arena->dv, e->state, n, cPtr, a.goal, e->aux, e->bodyId, e->cfg, t);
        kFastStepT<NC, TRANSITION><<<nbFast, bsFast, 0, s>>>(e->arena->dv, e->state, n, cPtr, a.goal, e->aux, e->bodyId, e->cfg, t);
        kCarTrisT<NC><<<nbCar, bsCar, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kTriGjkT<NC><<<nbTri, bsSlow, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kCarArenaT<NC><<<nbNear, bsSlow, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kSlowStepT<NC, TRANSITION><<<nbSlow, bsSlow, 0, s>>>(e->arena->dv, e->state, n, cPtr, a.goal, e->aux, e->bodyId, e->cfg, t);
        if (modePost)
            kModePostTickT<NC, TRANSITION><<<nbFast, bsFast, 0, s>>>(e->state, n, a.goal, e->aux, e->bodyId, e->cfg, t);
    }
    if constexpr (TRANSITION)
        kFinishTransitionT<NC><<<nbFast, bsFast, 0, s>>>(e->state, n, e->tickSkip, a.maxTicks, a.noTouchTicks, e->bodyId, e->cfg,
                                                         a.goal, e->aux, a.done, a.finalOut, a.stateOut);
}

template <int NC>
static void enqueueStepFreezeExtT(Env* e, const StepArgs& a, cudaStream_t s) {
    const int n = e->nSims;
    const int bsCar = 128, nbCar = (n * NC + bsCar - 1) / bsCar;
    const int bsFast = 128, nbFast = (n + bsFast - 1) / bsFast;
    const int bsSlow = 64, nbSlow = e->maxSlowBlocks, nbNear = (n * NC + bsSlow - 1) / bsSlow;
    const int nbTri = std::min((e->aux.triRoom + bsSlow - 1) / bsSlow, 512);
    const bool modePost = needsModePostTick(e->cfg);
    for (int t = 0; t < e->tickSkip; t++) {
        const float* cPtr = (t < a.latency && a.prevCtl != nullptr) ? a.prevCtl : a.ctl;
        kCarPreTickT<NC, true><<<nbCar, bsCar, 0, s>>>(e->arena->dv, e->state, n, cPtr, a.goal, e->aux, e->bodyId, e->cfg, t);
        kFastStepT<NC, true><<<nbFast, bsFast, 0, s>>>(e->arena->dv, e->state, n, cPtr, a.goal, e->aux, e->bodyId, e->cfg, t);
        kCarTrisT<NC><<<nbCar, bsCar, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kTriGjkT<NC><<<nbTri, bsSlow, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kCarArenaT<NC><<<nbNear, bsSlow, 0, s>>>(e->arena->dv, e->state, n, e->aux, e->bodyId);
        kSlowStepT<NC, true><<<nbSlow, bsSlow, 0, s>>>(e->arena->dv, e->state, n, cPtr, a.goal, e->aux, e->bodyId, e->cfg, t);
        if (modePost)
            kModePostTickT<NC, true><<<nbFast, bsFast, 0, s>>>(e->state, n, a.goal, e->aux, e->bodyId, e->cfg, t);
    }
    if (a.extOut != nullptr)
        kExportExtT<NC><<<nbFast, bsFast, 0, s>>>(e->state, n, e->aux, a.extOut);
}

static void enqueueStepFreezeExt(Env* e, const StepArgs& a, cudaStream_t s) {
    switch (e->nCars) {
        case 2: enqueueStepFreezeExtT<2>(e, a, s); break;
        case 3: enqueueStepFreezeExtT<3>(e, a, s); break;
        case 4: enqueueStepFreezeExtT<4>(e, a, s); break;
        case 5: enqueueStepFreezeExtT<5>(e, a, s); break;
        default: enqueueStepFreezeExtT<6>(e, a, s); break;
    }
}

template <bool TRANSITION>
static void enqueueStep(Env* e, const StepArgs& a, cudaStream_t s) {
    switch (e->nCars) {
        case 2: enqueueStepT<2, TRANSITION>(e, a, s); break;
        case 3: enqueueStepT<3, TRANSITION>(e, a, s); break;
        case 4: enqueueStepT<4, TRANSITION>(e, a, s); break;
        case 5: enqueueStepT<5, TRANSITION>(e, a, s); break;
        default: enqueueStepT<6, TRANSITION>(e, a, s); break;
    }
}

template <class T> static T* upload(const std::vector<T>& v, std::vector<void*>& allocs)
{
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T) + 16) != cudaSuccess) return nullptr;
    allocs.push_back(d);
    if (cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    return d;
}

static void* uploadArenaHost(const ArenaHost& ah)
{
    Arena* a = new Arena;
    ArenaView dv = ah.view();
    auto& al = a->allocs;
    dv.tris = upload(ah.tris, al);
    dv.triInfo = upload(ah.edgeInfo, al);
    dv.triMesh = upload(ah.meshOf, al);
    dv.ballGrid.cellStart = upload(ah.ballGrid.cellStart, al);
    dv.ballGrid.cellTris = upload(ah.ballGrid.cellTris, al);
    dv.carGrid.cellStart = dv.ballGrid.cellStart;
    dv.carGrid.cellTris = dv.ballGrid.cellTris;
    dv.wheelGrid.cellStart = upload(ah.wheelGrid.cellStart, al);
    dv.wheelGrid.cellTris = upload(ah.wheelGrid.cellTris, al);
    dv.bpCellStart = upload(ah.bpCellStart, al);
    dv.bpCellStatics = upload(ah.bpCellStatics, al);
    dv.staticAabb = upload(ah.staticAabb, al);
    for (void* p : al) if (!p) { g_err = "cudaMalloc/cudaMemcpy failed while uploading the arena"; return nullptr; }
    a->dv = dv;
    CarConst bodies[N_BODIES];
    for (int b = 0; b < N_BODIES; b++) carConstInitBody(bodies[b], b);
    CKR(cudaMemcpyToSymbol(cBodies, bodies, sizeof(bodies)), nullptr);
    return a;
}

ESIM_API void* esim_arena_load(const char* meshDir)
{
    ArenaHost ah;
    if (!ah.load(meshDir)) { g_err = std::string("could not load collision meshes from ") + meshDir; return nullptr; }
    return uploadArenaHost(ah);
}

ESIM_API void* esim_arena_load_mode(const char* meshDir, int mode)
{
    if (mode < 0 || mode >= N_MODES) { g_err = "invalid mode id (must be 0..5)"; return nullptr; }
    ArenaHost ah;
    if (!ah.loadMode(meshDir ? meshDir : "", mode)) {
        g_err = std::string("could not load/generate arena for mode ") + std::to_string(mode);
        return nullptr;
    }
    return uploadArenaHost(ah);
}

ESIM_API void esim_arena_free(void* arena)
{
    Arena* a = (Arena*)arena;
    if (!a) return;
    for (void* p : a->allocs) cudaFree(p);
    delete a;
}

ESIM_API int esim_state_width(int nCars) { return ESIM_BALL_W + nCars * ESIM_CAR_W + ESIM_PADS_W; }

ESIM_API void* esim_create_mode(void* arena, int nSims, int nBlue, int nOrange, int tickSkip,
                                uint32_t seed, int mode, const EsimMutators* mutators)
{
    if (!arena) { g_err = "arena is NULL"; return nullptr; }
    if (mode < 0 || mode >= N_MODES) { g_err = "invalid mode id (must be 0..5)"; return nullptr; }
    if (nBlue < 1 || nOrange < 1 || nBlue > 5 || nOrange > 5 || (nBlue + nOrange) > MAX_CARS_SIM) {
        g_err = "n_blue and n_orange must be >= 1 with n_blue + n_orange <= 6"; return nullptr;
    }
    if (nSims < 1 || tickSkip < 1) { g_err = "n_sims and tick_skip must be >= 1"; return nullptr; }
    const int nCars = nBlue + nOrange;
    Env* e = new Env;
    e->arena = (Arena*)arena;
    e->nSims = nSims; e->nCars = nCars; e->tickSkip = tickSkip;
    e->bodyId = BODY_OCTANE;
    e->cfg = cfgFromMutators(mode, mutators);
    e->counter = 0;
    e->aux.nBlue = nBlue;
    int totalW = 0, maxRows = 32;
    switch (nCars) {
        case 2: totalW = TOTAL_W_T<2>(); maxRows = PSolverT<2>::MAX_ROWS; break;
        case 3: totalW = TOTAL_W_T<3>(); maxRows = PSolverT<3>::MAX_ROWS; break;
        case 4: totalW = TOTAL_W_T<4>(); maxRows = PSolverT<4>::MAX_ROWS; break;
        case 5: totalW = TOTAL_W_T<5>(); maxRows = PSolverT<5>::MAX_ROWS; break;
        default: totalW = TOTAL_W_T<6>(); maxRows = PSolverT<6>::MAX_ROWS; break;
    }
    int dev = 0, smCount = 24;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, dev);
    e->maxSlowBlocks = std::min((nSims + 63) / 64, std::max(1, smCount * 2));
    e->aux.solverStride = e->maxSlowBlocks * 64;

    const int pairs = nCars * (nCars - 1) / 2;
    const int maxPairs = pairs > 0 ? pairs : 1;

    CKR(cudaMalloc(&e->state, (size_t)totalW * 4 * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.touched, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.ft, (size_t)9 * nCars * nSims * sizeof(float)), nullptr);
    CKR(cudaMalloc(&e->aux.respawnDue, (size_t)nSims), nullptr);
    CKR(cudaMalloc(&e->aux.slowList, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.slowCount, 3 * sizeof(int32_t)), nullptr);
    CKR(cudaMalloc(&e->aux.triCount, sizeof(int32_t) * nCars * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.triFirst, sizeof(int32_t) * nCars * nSims), nullptr);
    e->aux.triRoom = 2 * nCars * nSims + 4096;       // a car is close to 0.1 triangles on average
    CKR(cudaMalloc(&e->aux.triSlot, sizeof(int32_t) * e->aux.triRoom), nullptr);
    CKR(cudaMalloc(&e->aux.tris, sizeof(int32_t) * e->aux.triRoom), nullptr);
    CKR(cudaMalloc(&e->aux.triHits, 7 * sizeof(float) * e->aux.triRoom), nullptr);
    CKR(cudaMalloc(&e->aux.nearList, sizeof(int32_t) * nCars * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.hitCount, sizeof(uint32_t) * nCars * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.hits, (size_t)HIT_WORDS * nCars * nSims * sizeof(float)), nullptr);
    CKR(cudaMalloc(&e->aux.keptStamp, sizeof(uint32_t) * (nCars + pairs) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.keptArena, sizeof(KeptPoint) * nCars * KEPT_POINTS * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.keptPair, sizeof(KeptPoint) * pairs * MANIFOLD_POINTS * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.noTouchTicks, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.epTicks, sizeof(int32_t) * nSims), nullptr);
    CKR(cudaMalloc(&e->aux.dCounter, sizeof(uint32_t)), nullptr);
    // Global contact-solver buffers (replaces ~19 KB/thread local stack memory)
    CKR(cudaMalloc(&e->aux.solverRows, sizeof(PRow) * (size_t)maxRows * (size_t)e->aux.solverStride), nullptr);
    CKR(cudaMalloc(&e->aux.solverFr,   sizeof(FRow) * (size_t)maxRows * (size_t)e->aux.solverStride), nullptr);
    CKR(cudaMalloc(&e->aux.solverCcm,  sizeof(CCManifold) * (size_t)maxPairs * (size_t)e->aux.solverStride), nullptr);

    // Mode-specific GPU buffers (allocated ONLY for the active mode)
    if (mode == MODE_HEATSEEKER) {
        CKR(cudaMalloc(&e->aux.hsTargetTeam, sizeof(int8_t) * nSims), nullptr);
        CKR(cudaMalloc(&e->aux.hsSpeed, sizeof(float) * nSims), nullptr);
        CKR(cudaMalloc(&e->aux.hsCooldown, sizeof(int16_t) * nSims), nullptr);
    } else if (mode == MODE_DROPSHOT) {
        CKR(cudaMalloc(&e->aux.dsTiles, (size_t)nSims * DS_NUM_TILES), nullptr);
        CKR(cudaMalloc(&e->aux.dsBallCharge, (size_t)nSims), nullptr);
        CKR(cudaMalloc(&e->aux.dsLastTeam, (size_t)nSims), nullptr);
        CKR(cudaMalloc(&e->aux.dsAccumForce, sizeof(float) * nSims), nullptr);
        CKR(cudaMalloc(&e->aux.dsCooldown, sizeof(int16_t) * nSims), nullptr);
        CKR(cudaMalloc(&e->aux.dsPrevBallVz, sizeof(float) * nSims), nullptr);
    } else if (mode == MODE_RUMBLE) {
        CKR(cudaMalloc(&e->aux.rmbPowerup, (size_t)nSims * nCars), nullptr);
        CKR(cudaMalloc(&e->aux.rmbTimer, sizeof(float) * nSims * nCars), nullptr);
        CKR(cudaMalloc(&e->aux.rmbActive, (size_t)nSims * nCars), nullptr);
        CKR(cudaMalloc(&e->aux.rmbDisruptTimer, sizeof(float) * nSims * nCars), nullptr);
        CKR(cudaMalloc(&e->aux.rmbSpikeCar, sizeof(int8_t) * nSims), nullptr);
        CKR(cudaMalloc(&e->aux.rmbSpikeOff, sizeof(float) * 3 * nSims), nullptr);
        CKR(cudaMalloc(&e->aux.rmbFreezeTimer, sizeof(float) * nSims), nullptr);
    }

    CKR(cudaMemset(e->aux.slowCount, 0, 3 * sizeof(int32_t)), nullptr);
    CKR(cudaMemset(e->aux.dCounter, 0, sizeof(uint32_t)), nullptr);
    e->aux.seed = seed;
    const int bs = 128, nb = (nSims + bs - 1) / bs;
    switch (nCars) {
        case 2: kResetT<2><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId, e->cfg); break;
        case 3: kResetT<3><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId, e->cfg); break;
        case 4: kResetT<4><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId, e->cfg); break;
        case 5: kResetT<5><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId, e->cfg); break;
        default: kResetT<6><<<nb, bs>>>(e->state, nSims, nullptr, e->aux, 0u, 1, e->bodyId, e->cfg); break;
    }
    CKR(cudaDeviceSynchronize(), nullptr);
    return e;
}

ESIM_API void* esim_create_asym(void* arena, int nSims, int nBlue, int nOrange, int tickSkip, uint32_t seed)
{
    return esim_create_mode(arena, nSims, nBlue, nOrange, tickSkip, seed, MODE_SOCCAR, nullptr);
}

ESIM_API void* esim_create(void* arena, int nSims, int nCars, int tickSkip, uint32_t seed)
{
    if (nCars < 2 || nCars > MAX_CARS_SIM || nCars % 2) { g_err = "n_cars must be 2, 4 or 6"; return nullptr; }
    return esim_create_asym(arena, nSims, nCars / 2, nCars / 2, tickSkip, seed);
}

ESIM_API void esim_free(void* env)
{
    Env* e = (Env*)env;
    if (!e) return;
    invalidateGraphs(e);
    cudaFree(e->state);
    cudaFree(e->aux.touched);
    cudaFree(e->aux.ft);
    cudaFree(e->aux.respawnDue);
    cudaFree(e->aux.slowList);
    cudaFree(e->aux.slowCount);
    cudaFree(e->aux.nearList);
    cudaFree(e->aux.hitCount);
    cudaFree(e->aux.hits);
    cudaFree(e->aux.triCount);
    cudaFree(e->aux.triFirst);
    cudaFree(e->aux.triSlot);
    cudaFree(e->aux.tris);
    cudaFree(e->aux.triHits);
    cudaFree(e->aux.keptStamp);
    cudaFree(e->aux.keptArena);
    cudaFree(e->aux.keptPair);
    cudaFree(e->aux.noTouchTicks);
    cudaFree(e->aux.epTicks);
    cudaFree(e->aux.dCounter);
    cudaFree(e->aux.solverRows);
    cudaFree(e->aux.solverFr);
    cudaFree(e->aux.solverCcm);
    if (e->aux.hsTargetTeam) cudaFree(e->aux.hsTargetTeam);
    if (e->aux.hsSpeed) cudaFree(e->aux.hsSpeed);
    if (e->aux.hsCooldown) cudaFree(e->aux.hsCooldown);
    if (e->aux.dsTiles) cudaFree(e->aux.dsTiles);
    if (e->aux.dsBallCharge) cudaFree(e->aux.dsBallCharge);
    if (e->aux.dsLastTeam) cudaFree(e->aux.dsLastTeam);
    if (e->aux.dsAccumForce) cudaFree(e->aux.dsAccumForce);
    if (e->aux.dsCooldown) cudaFree(e->aux.dsCooldown);
    if (e->aux.dsPrevBallVz) cudaFree(e->aux.dsPrevBallVz);
    if (e->aux.rmbPowerup) cudaFree(e->aux.rmbPowerup);
    if (e->aux.rmbTimer) cudaFree(e->aux.rmbTimer);
    if (e->aux.rmbActive) cudaFree(e->aux.rmbActive);
    if (e->aux.rmbDisruptTimer) cudaFree(e->aux.rmbDisruptTimer);
    if (e->aux.rmbSpikeCar) cudaFree(e->aux.rmbSpikeCar);
    if (e->aux.rmbSpikeOff) cudaFree(e->aux.rmbSpikeOff);
    if (e->aux.rmbFreezeTimer) cudaFree(e->aux.rmbFreezeTimer);
    delete e;
}

ESIM_API int esim_set_body(void* env, int bodyId)
{
    Env* e = (Env*)env;
    if (!e || bodyId < 0 || bodyId >= N_BODIES) { g_err = "invalid body_id (must be 0..5)"; return 1; }
    if (e->bodyId != bodyId) {
        e->bodyId = bodyId;
        invalidateGraphs(e);
    }
    return 0;
}

ESIM_API int esim_set_mutators(void* env, const EsimMutators* mutators)
{
    Env* e = (Env*)env;
    if (!e) { g_err = "env is NULL"; return 1; }
    e->cfg = cfgFromMutators(e->cfg.mode, mutators);
    invalidateGraphs(e);
    return 0;
}

ESIM_API int esim_set_use_item_buf(void* env, const uint8_t* useItem)
{
    Env* e = (Env*)env;
    if (!e) { g_err = "env is NULL"; return 1; }
    if (e->aux.useItem != useItem) {
        e->aux.useItem = useItem;
        invalidateGraphs(e);
    }
    return 0;
}

ESIM_API int esim_export_mode_state(void* env, uint8_t* tilesOut, int32_t* ballChargeOut,
                                    int32_t* targetTeamOut, int32_t* powerupOut,
                                    float* powerupTimerOut, uint8_t* powerupActiveOut,
                                    void* stream)
{
    Env* e = (Env*)env;
    if (!e) { g_err = "env is NULL"; return 1; }
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    kExportModeState<<<nb, bs, 0, (cudaStream_t)stream>>>(
        e->nSims, e->nCars, e->aux, e->cfg,
        tilesOut, ballChargeOut, targetTeamOut, powerupOut, powerupTimerOut, powerupActiveOut);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_set_dropshot_state(void* env, const uint8_t* tilesIn, const int32_t* ballChargeIn,
                                     const int32_t* lastTeamIn, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    if (!e) { g_err = "env is NULL"; return 1; }
    if (e->cfg.mode != MODE_DROPSHOT) { g_err = "env is not in dropshot mode"; return 1; }
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    kSetDropshotState<<<nb, bs, 0, (cudaStream_t)stream>>>(e->nSims, e->aux, tilesIn, ballChargeIn, lastTeamIn, mask);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_set_rumble_state(void* env, const int32_t* powerupIn, const float* timerIn,
                                   const uint8_t* activeIn, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    if (!e) { g_err = "env is NULL"; return 1; }
    if (e->cfg.mode != MODE_RUMBLE) { g_err = "env is not in rumble mode"; return 1; }
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    kSetRumbleState<<<nb, bs, 0, (cudaStream_t)stream>>>(e->nSims, e->nCars, e->aux, powerupIn, timerIn, activeIn, mask);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_reset(void* env, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    const unsigned cnt = e->counter++;
    switch (e->nCars) {
        case 2: kResetT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId, e->cfg); break;
        case 3: kResetT<3><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId, e->cfg); break;
        case 4: kResetT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId, e->cfg); break;
        case 5: kResetT<5><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId, e->cfg); break;
        default: kResetT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, mask, e->aux, cnt, 0, e->bodyId, e->cfg); break;
    }
    CKR(cudaGetLastError(), 1);
    return 0;
}

template <bool TRANSITION>
static int launchStep(Env* e, StepGraph& g, const StepArgs& a, cudaStream_t s)
{
    // The caller records a graph of its own: become part of it.
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (s && cudaStreamIsCapturing(s, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        enqueueStep<TRANSITION>(e, a, s);
        CKR(cudaGetLastError(), 1);
        return 0;
    }
    // Captured into a CUDA graph on the first call. PyTorch passes its own stream; for the default stream a temporary
    // one is used for the capture.
    if (!g.exec || !(g.args == a)) {
        g.clear();
        cudaStream_t capStream = s;
        const bool ownStream = (capStream == nullptr);
        if (ownStream) CKR(cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking), 1);
        cudaError_t ce = cudaStreamBeginCapture(capStream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
            enqueueStep<TRANSITION>(e, a, capStream);
            cudaGraph_t graph = nullptr;
            ce = cudaStreamEndCapture(capStream, &graph);
            if (ce == cudaSuccess && graph != nullptr) {
                ce = cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
                if (ce == cudaSuccess) g.args = a;
                else g.exec = nullptr;
            }
        }
        if (ownStream) cudaStreamDestroy(capStream);
    }
    if (g.exec) {
        CKR(cudaGraphLaunch(g.exec, s), 1);
        return 0;
    }
    // Fallback direct enqueue if capture was not permitted (e.g. caller is capturing an outer graph)
    enqueueStep<TRANSITION>(e, a, s);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_step(void* env, const float* ctl, int32_t* goal, void* stream)
{
    Env* e = (Env*)env;
    StepArgs a;
    a.ctl = ctl; a.goal = goal;
    return launchStep<false>(e, e->stepGraph, a, (cudaStream_t)stream);
}

ESIM_API int esim_transition(void* env, const float* ctl, int32_t* goal, uint8_t* done, float* finalOut, float* stateOut,
                             int maxTicks, int noTouchTicks, void* stream)
{
    Env* e = (Env*)env;
    StepArgs a;
    a.ctl = ctl; a.goal = goal; a.done = done; a.finalOut = finalOut; a.stateOut = stateOut;
    a.maxTicks = maxTicks; a.noTouchTicks = noTouchTicks;
    return launchStep<true>(e, e->transitionGraph, a, (cudaStream_t)stream);
}

ESIM_API int esim_predict_ball(void* env, const float* stateIn, float* out, int nSteps, int tickSkip, void* stream)
{
    Env* e = (Env*)env;
    if (nSteps < 1 || tickSkip < 1) { g_err = "n_steps and tick_skip must be >= 1"; return 1; }
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kPredictBall<<<nb, bs, 0, (cudaStream_t)stream>>>(e->arena->dv, e->nSims, esim_state_width(e->nCars), stateIn, out,
                                                      nSteps, tickSkip, e->cfg);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_export(void* env, float* out, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    switch (e->nCars) {
        case 2: kExportT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        case 3: kExportT<3><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        case 4: kExportT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        case 5: kExportT<5><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        default: kExportT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
    }
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_set_state(void* env, const float* stateIn, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    switch (e->nCars) {
        case 2: kSetStateT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        case 3: kSetStateT<3><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        case 4: kSetStateT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        case 5: kSetStateT<5><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        default: kSetStateT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
    }
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_state_ext_width(int nCars) { return ESIM_BALL_W + nCars * ESIM_CAR_EXT_W + ESIM_PADS_W; }

ESIM_API int esim_export_ext(void* env, float* out, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    switch (e->nCars) {
        case 2: kExportExtT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        case 3: kExportExtT<3><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        case 4: kExportExtT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        case 5: kExportExtT<5><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
        default: kExportExtT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, e->aux, out); break;
    }
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_set_state_ext(void* env, const float* stateIn, const uint8_t* mask, void* stream)
{
    Env* e = (Env*)env;
    cudaStream_t s = (cudaStream_t)stream;
    const int bs = 128, nb = (e->nSims + bs - 1) / bs;
    switch (e->nCars) {
        case 2: kSetStateExtT<2><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        case 3: kSetStateExtT<3><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        case 4: kSetStateExtT<4><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        case 5: kSetStateExtT<5><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
        default: kSetStateExtT<6><<<nb, bs, 0, s>>>(e->state, e->nSims, stateIn, mask, e->aux); break;
    }
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_step_latency(void* env, const float* prevCtl, const float* ctl, int latency,
                               int32_t* goal, void* stream)
{
    Env* e = (Env*)env;
    if (latency < 0 || latency > e->tickSkip) { g_err = "latency must be in [0, tick_skip]"; return 1; }
    StepArgs a;
    a.ctl = ctl; a.prevCtl = prevCtl; a.latency = latency; a.goal = goal;
    return launchStep<false>(e, e->stepLatencyGraph, a, (cudaStream_t)stream);
}

ESIM_API int esim_transition_latency(void* env, const float* prevCtl, const float* ctl, int latency,
                                     int32_t* goal, uint8_t* done, float* finalOut, float* stateOut,
                                     int maxTicks, int noTouchTicks, void* stream)
{
    Env* e = (Env*)env;
    if (latency < 0 || latency > e->tickSkip) { g_err = "latency must be in [0, tick_skip]"; return 1; }
    StepArgs a;
    a.ctl = ctl; a.prevCtl = prevCtl; a.latency = latency; a.goal = goal;
    a.done = done; a.finalOut = finalOut; a.stateOut = stateOut;
    a.maxTicks = maxTicks; a.noTouchTicks = noTouchTicks;
    return launchStep<true>(e, e->transitionLatencyGraph, a, (cudaStream_t)stream);
}

ESIM_API int esim_step_latency_freeze(void* env, const float* prevCtl, const float* ctl, int latency,
                                      int32_t* goal, float* extOut, void* stream)
{
    Env* e = (Env*)env;
    if (latency < 0 || latency > e->tickSkip) { g_err = "latency must be in [0, tick_skip]"; return 1; }
    StepArgs a;
    a.ctl = ctl; a.prevCtl = prevCtl; a.latency = latency; a.goal = goal; a.extOut = extOut;
    cudaStream_t s = (cudaStream_t)stream;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (s && cudaStreamIsCapturing(s, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        enqueueStepFreezeExt(e, a, s);
        CKR(cudaGetLastError(), 1);
        return 0;
    }
    StepGraph& g = e->stepLatencyFreezeGraph;
    if (!g.exec || !(g.args == a)) {
        g.clear();
        cudaStream_t capStream = s;
        const bool ownStream = (capStream == nullptr);
        if (ownStream) CKR(cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking), 1);
        cudaError_t ce = cudaStreamBeginCapture(capStream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
            enqueueStepFreezeExt(e, a, capStream);
            cudaGraph_t graph = nullptr;
            ce = cudaStreamEndCapture(capStream, &graph);
            if (ce == cudaSuccess && graph != nullptr) {
                ce = cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0);
                cudaGraphDestroy(graph);
                if (ce == cudaSuccess) g.args = a;
                else g.exec = nullptr;
            }
        }
        if (ownStream) cudaStreamDestroy(capStream);
    }
    if (g.exec) {
        CKR(cudaGraphLaunch(g.exec, s), 1);
        return 0;
    }
    enqueueStepFreezeExt(e, a, s);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_predict_ball_live(void* env, const uint8_t* dirtyMask, float* out,
                                    int nSteps, int tickSkip, void* stream)
{
    Env* e = (Env*)env;
    if (nSteps < 1 || tickSkip < 1) { g_err = "n_steps and tick_skip must be >= 1"; return 1; }
    const int bs = 64, nb = (e->nSims + bs - 1) / bs;
    kPredictBallLive<<<nb, bs, 0, (cudaStream_t)stream>>>(e->arena->dv, e->state, e->nSims, dirtyMask, out,
                                                          nSteps, tickSkip, e->cfg);
    CKR(cudaGetLastError(), 1);
    return 0;
}

// ---------------------------------------------------------------- Fused PPO discrete loss & action sampling kernels
// Portable BF16 <-> FP32 bit conversions (works on all CUDA archs including sm_75 Turing).
__device__ __forceinline__ float bf16ToF32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t f32ToBf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // preserve NaN
    u += 0x7FFFu + ((u >> 16) & 1u); // round-to-nearest-even
    return (uint16_t)(u >> 16);
}
template <bool BF16>
__device__ __forceinline__ float ldLogit(const void* ptr, size_t idx) {
    if constexpr (BF16) return bf16ToF32(((const uint16_t*)ptr)[idx]);
    else return ((const float*)ptr)[idx];
}
template <bool BF16>
__device__ __forceinline__ void stLogit(void* ptr, size_t idx, float v) {
    if constexpr (BF16) ((uint16_t*)ptr)[idx] = f32ToBf16(v);
    else ((float*)ptr)[idx] = v;
}
__device__ __forceinline__ float warpMax(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ float warpSum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

template <bool BF16>
__global__ void __launch_bounds__(128)
kPpoLossT(const void* __restrict__ logits, const int64_t* __restrict__ act,
          const float* __restrict__ logpOld, const float* __restrict__ adv,
          const float* __restrict__ val, const float* __restrict__ ret,
          const float* __restrict__ hyper, int B, int A, float invB,
          void* __restrict__ dlogits, float* __restrict__ dval, float* __restrict__ rowLosses)
{
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warpId >= B) return;
    const size_t base = (size_t)warpId * (size_t)A;
    const int a = (int)act[warpId];
    const float clip = hyper[0], vfCoef = hyper[1], entCoef = hyper[2];
    const float advB = adv[warpId];
    const float lpOld = logpOld[warpId];

    if (A <= 128) {
        float z[4];
        float m = -3.402823466e38f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = lane + 32 * j;
            if (k < A) {
                z[j] = ldLogit<BF16>(logits, base + k);
                m = fmaxf(m, z[j]);
            }
        }
        m = warpMax(m);
        float e[4];
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = lane + 32 * j;
            if (k < A) {
                e[j] = expf(z[j] - m);
                s += e[j];
            }
        }
        s = warpSum(s);
        const float lse = m + logf(s);
        const float invS = 1.f / s;
        float h = 0.f, lpA = 0.f;
        float p[4], lp[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = lane + 32 * j;
            if (k < A) {
                p[j] = e[j] * invS;
                lp[j] = z[j] - lse;
                h -= p[j] * lp[j];
                if (k == a) lpA = lp[j];
            }
        }
        h = warpSum(h);
        lpA = warpSum(lpA);

        const float ratio = expf(lpA - lpOld);
        const float surr1 = ratio * advB;
        const float rc = fminf(fmaxf(ratio, 1.f - clip), 1.f + clip);
        const float surr2 = rc * advB;
        const float gLp = (surr1 <= surr2) ? (-ratio * advB * invB) : 0.f;
        const float entScale = entCoef * invB;

#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = lane + 32 * j;
            if (k < A) {
                const float dl = gLp * ((k == a ? 1.f : 0.f) - p[j]) + entScale * p[j] * (lp[j] + h);
                stLogit<BF16>(dlogits, base + k, dl);
            }
        }
        if (lane == 0) {
            const float diff = val[warpId] - ret[warpId];
            dval[warpId] = (2.f * vfCoef * invB) * diff;
            float* rl = rowLosses + (size_t)warpId * 4;
            rl[0] = -fminf(surr1, surr2);
            rl[1] = diff * diff;
            rl[2] = h;
            rl[3] = fabsf(ratio - 1.f) > clip ? 1.f : 0.f;
        }
    } else {
        float m = -3.402823466e38f;
        for (int k = lane; k < A; k += 32) m = fmaxf(m, ldLogit<BF16>(logits, base + k));
        m = warpMax(m);
        float s = 0.f;
        for (int k = lane; k < A; k += 32) s += expf(ldLogit<BF16>(logits, base + k) - m);
        s = warpSum(s);
        const float lse = m + logf(s);
        const float invS = 1.f / s;
        float h = 0.f, lpA = 0.f;
        for (int k = lane; k < A; k += 32) {
            const float zk = ldLogit<BF16>(logits, base + k);
            const float pk = expf(zk - m) * invS;
            const float lpk = zk - lse;
            h -= pk * lpk;
            if (k == a) lpA = lpk;
        }
        h = warpSum(h);
        lpA = warpSum(lpA);
        const float ratio = expf(lpA - lpOld);
        const float surr1 = ratio * advB;
        const float rc = fminf(fmaxf(ratio, 1.f - clip), 1.f + clip);
        const float surr2 = rc * advB;
        const float gLp = (surr1 <= surr2) ? (-ratio * advB * invB) : 0.f;
        const float entScale = entCoef * invB;
        for (int k = lane; k < A; k += 32) {
            const float zk = ldLogit<BF16>(logits, base + k);
            const float pk = expf(zk - m) * invS;
            const float lpk = zk - lse;
            const float dl = gLp * ((k == a ? 1.f : 0.f) - pk) + entScale * pk * (lpk + h);
            stLogit<BF16>(dlogits, base + k, dl);
        }
        if (lane == 0) {
            const float diff = val[warpId] - ret[warpId];
            dval[warpId] = (2.f * vfCoef * invB) * diff;
            float* rl = rowLosses + (size_t)warpId * 4;
            rl[0] = -fminf(surr1, surr2);
            rl[1] = diff * diff;
            rl[2] = h;
            rl[3] = fabsf(ratio - 1.f) > clip ? 1.f : 0.f;
        }
    }
}

template <bool BF16>
__global__ void __launch_bounds__(128)
kSampleLogitsT(const void* __restrict__ logits, const float* __restrict__ u, int B, int A,
               int64_t* __restrict__ actOut, float* __restrict__ logpOut)
{
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warpId >= B) return;
    const size_t base = (size_t)warpId * (size_t)A;

    if (u == nullptr) {
        // Deterministic argmax + log_softmax(max)
        float bestV = -3.402823466e38f;
        int bestK = 0;
        for (int k = lane; k < A; k += 32) {
            const float zk = ldLogit<BF16>(logits, base + k);
            if (zk > bestV || (zk == bestV && k < bestK)) { bestV = zk; bestK = k; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bestV, off);
            const int ok = __shfl_xor_sync(0xFFFFFFFFu, bestK, off);
            if (ov > bestV || (ov == bestV && ok < bestK)) { bestV = ov; bestK = ok; }
        }
        float s = 0.f;
        for (int k = lane; k < A; k += 32) s += expf(ldLogit<BF16>(logits, base + k) - bestV);
        s = warpSum(s);
        if (lane == 0) {
            actOut[warpId] = (int64_t)bestK;
            logpOut[warpId] = -logf(s);
        }
        return;
    }

    if (A <= 128) {
        // Contiguous chunk per lane so warp inclusive scan follows exact action order 0..A-1
        const int perLane = (A + 31) >> 5;
        const int start = lane * perLane;
        float z[4];
        float m = -3.402823466e38f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = start + j;
            if (j < perLane && k < A) {
                z[j] = ldLogit<BF16>(logits, base + k);
                m = fmaxf(m, z[j]);
            }
        }
        m = warpMax(m);
        float e[4];
        float localSum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int k = start + j;
            if (j < perLane && k < A) {
                e[j] = expf(z[j] - m);
                localSum += e[j];
            }
        }
        // 5-step warp inclusive prefix sum
        float pref = localSum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float n = __shfl_up_sync(0xFFFFFFFFu, pref, off);
            if (lane >= off) pref += n;
        }
        const float sumExp = __shfl_sync(0xFFFFFFFFu, pref, 31);
        const float lse = m + logf(sumExp);
        const float laneStart = pref - localSum;
        const float target = fminf(u[warpId] * sumExp, sumExp * (1.f - 1e-7f));
        const unsigned hitMask = __ballot_sync(0xFFFFFFFFu, (laneStart <= target && target < pref));
        if (hitMask != 0u) {
            const int winLane = __ffs(hitMask) - 1;
            if (lane == winLane) {
                float acc = laneStart;
                int chosen = start;
                float chosenZ = z[0];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int k = start + j;
                    if (j < perLane && k < A) {
                        acc += e[j];
                        chosen = k;
                        chosenZ = z[j];
                        if (acc > target) break;
                    }
                }
                actOut[warpId] = (int64_t)chosen;
                logpOut[warpId] = chosenZ - lse;
            }
        } else if (lane == 0) {
            const float zLast = ldLogit<BF16>(logits, base + (A - 1));
            actOut[warpId] = (int64_t)(A - 1);
            logpOut[warpId] = zLast - lse;
        }
    } else {
        float m = -3.402823466e38f;
        for (int k = lane; k < A; k += 32) m = fmaxf(m, ldLogit<BF16>(logits, base + k));
        m = warpMax(m);
        float s = 0.f;
        for (int k = lane; k < A; k += 32) s += expf(ldLogit<BF16>(logits, base + k) - m);
        s = warpSum(s);
        const float lse = m + logf(s);
        const float target = fminf(u[warpId] * s, s * (1.f - 1e-7f));
        float running = 0.f;
        for (int baseK = 0; baseK < A; baseK += 32) {
            const int k = baseK + lane;
            const float zk = k < A ? ldLogit<BF16>(logits, base + k) : 0.f;
            const float ek = k < A ? expf(zk - m) : 0.f;
            float pref = ek;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float n = __shfl_up_sync(0xFFFFFFFFu, pref, off);
                if (lane >= off) pref += n;
            }
            const float blockEnd = running + __shfl_sync(0xFFFFFFFFu, pref, 31);
            const unsigned hitMask = __ballot_sync(0xFFFFFFFFu, k < A && (running + pref - ek <= target) && (target < running + pref));
            if (hitMask != 0u) {
                const int winLane = __ffs(hitMask) - 1;
                if (lane == winLane) {
                    actOut[warpId] = (int64_t)k;
                    logpOut[warpId] = zk - lse;
                }
                return;
            }
            running = blockEnd;
        }
        if (lane == 0) {
            const float zLast = ldLogit<BF16>(logits, base + (A - 1));
            actOut[warpId] = (int64_t)(A - 1);
            logpOut[warpId] = zLast - lse;
        }
    }
}

ESIM_API int esim_ppo_loss(const void* logits, int logitsBf16, const int64_t* act,
                           const float* logpOld, const float* adv, const float* val, const float* ret,
                           const float* hyper, int B, int A, int totalB,
                           void* dlogits, float* dval, float* rowLosses, void* stream)
{
    if (B < 1 || A < 1) { g_err = "B and A must be >= 1"; return 1; }
    const int warpsPerBlock = 4;
    const int nb = (B + warpsPerBlock - 1) / warpsPerBlock;
    const float invB = 1.f / (float)(totalB > 0 ? totalB : B);
    cudaStream_t s = (cudaStream_t)stream;
    if (logitsBf16)
        kPpoLossT<true><<<nb, warpsPerBlock * 32, 0, s>>>(logits, act, logpOld, adv, val, ret, hyper, B, A, invB, dlogits, dval, rowLosses);
    else
        kPpoLossT<false><<<nb, warpsPerBlock * 32, 0, s>>>(logits, act, logpOld, adv, val, ret, hyper, B, A, invB, dlogits, dval, rowLosses);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_sample_logits(const void* logits, int logitsBf16, const float* u, int B, int A,
                                int64_t* actOut, float* logpOut, void* stream)
{
    if (B < 1 || A < 1) { g_err = "B and A must be >= 1"; return 1; }
    const int warpsPerBlock = 4;
    const int nb = (B + warpsPerBlock - 1) / warpsPerBlock;
    cudaStream_t s = (cudaStream_t)stream;
    if (logitsBf16)
        kSampleLogitsT<true><<<nb, warpsPerBlock * 32, 0, s>>>(logits, u, B, A, actOut, logpOut);
    else
        kSampleLogitsT<false><<<nb, warpsPerBlock * 32, 0, s>>>(logits, u, B, A, actOut, logpOut);
    CKR(cudaGetLastError(), 1);
    return 0;
}

// ---------------------------------------------------------------- Fused DefaultObs & DefaultReward kernels
__global__ void __launch_bounds__(128)
kDefaultObs(const float* __restrict__ state, const float* __restrict__ prevAction,
            const int32_t* __restrict__ mirror, const int32_t* __restrict__ gatherIdx,
            int nSims, int nCars, int nBlue, int maxTeam, float* __restrict__ out)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = nSims * nCars;
    if (tid >= total) return;
    const int i = tid / nCars;
    const int c = tid - i * nCars;
    const bool isOrange = c >= nBlue;
    const float bsg = isOrange ? -1.f : 1.f;
    constexpr float POS = 1.f / 2300.f;
    constexpr float VEL = 1.f / 2300.f;
    constexpr float ANG = 1.f / 3.14159265358979323846f;

    const int stateW = ESIM_BALL_W + nCars * ESIM_CAR_W + ESIM_PADS_W;
    const int nSlots = 2 * maxTeam;
    const int obsW = 9 + 8 + 34 + nSlots * 19;
    const float* st = state + (size_t)i * stateW;
    const float* pa = prevAction + (size_t)tid * 8;
    float* o = out + (size_t)tid * obsW;

    // Ball (9)
    o[0] = st[0] * (POS * bsg); o[1] = st[1] * (POS * bsg); o[2] = st[2] * POS;
    o[3] = st[3] * (VEL * bsg); o[4] = st[4] * (VEL * bsg); o[5] = st[5] * VEL;
    o[6] = st[6] * (ANG * bsg); o[7] = st[7] * (ANG * bsg); o[8] = st[8] * ANG;
    o += 9;

    // Prev action (8)
#pragma unroll
    for (int j = 0; j < 8; j++) o[j] = pa[j];
    o += 8;

    // Pads (34)
    const float* pads = st + ESIM_BALL_W + nCars * ESIM_CAR_W;
    if (isOrange) {
        for (int p = 0; p < ESIM_PADS_W; p++) o[p] = pads[mirror[p]];
    } else {
        for (int p = 0; p < ESIM_PADS_W; p++) o[p] = pads[p];
    }
    o += ESIM_PADS_W;

    // Cars (nSlots * 19)
    const int32_t* gRow = gatherIdx + c * nSlots;
    const int zeroSlot = 2 * nCars;
    for (int slot = 0; slot < nSlots; slot++) {
        const int g = gRow[slot];
        if (g == zeroSlot) {
#pragma unroll
            for (int j = 0; j < 19; j++) o[j] = 0.f;
        } else {
            const bool flip = g >= nCars;
            const int sc = flip ? (g - nCars) : g;
            const float sg = flip ? -1.f : 1.f;
            const float* cs = st + ESIM_BALL_W + sc * ESIM_CAR_W;
            o[0]  = cs[0]  * (POS * sg); o[1]  = cs[1]  * (POS * sg); o[2]  = cs[2]  * POS;
            o[3]  = cs[9]  * sg;         o[4]  = cs[10] * sg;         o[5]  = cs[11];
            o[6]  = cs[12] * sg;         o[7]  = cs[13] * sg;         o[8]  = cs[14];
            o[9]  = cs[3]  * (VEL * sg); o[10] = cs[4]  * (VEL * sg); o[11] = cs[5]  * VEL;
            o[12] = cs[6]  * (ANG * sg); o[13] = cs[7]  * (ANG * sg); o[14] = cs[8]  * ANG;
            o[15] = cs[15] * 0.01f;
            o[16] = cs[16];
            o[17] = cs[17];
            o[18] = cs[18];
        }
        o += 19;
    }
}

__global__ void __launch_bounds__(256)
kDefaultReward(const float* __restrict__ finalState, const int32_t* __restrict__ goal,
               int nSims, int nCars, int nBlue,
               float wGoal, float wTouch, float wVelToBall, float wBallToGoal, float wFaceBall,
               float* __restrict__ rewOut, double* __restrict__ blockSums)
{
    __shared__ double shSum[5][256];
    __shared__ double shAbs[5][256];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x;
    const int total = nSims * nCars;

    float r[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    if (tid < total) {
        const int i = tid / nCars;
        const int c = tid - i * nCars;
        const float sign = c < nBlue ? 1.f : -1.f;
        const int stateW = ESIM_BALL_W + nCars * ESIM_CAR_W + ESIM_PADS_W;
        const float* st = finalState + (size_t)i * stateW;
        const float* cs = st + ESIM_BALL_W + c * ESIM_CAR_W;

        const int g = goal[i];
        const float gDiff = (g == 1 ? 1.f : 0.f) - (g == 2 ? 1.f : 0.f);
        r[0] = (wGoal * gDiff) * sign;
        if (wTouch != 0.f) r[1] = wTouch * cs[20];
        if (wVelToBall != 0.f || wFaceBall != 0.f) {
            const float dx = st[0] - cs[0];
            const float dy = st[1] - cs[1];
            const float dz = st[2] - cs[2];
            const float invD = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1.f));
            if (wVelToBall != 0.f)
                r[2] = (wVelToBall / 2300.f) * ((cs[3] * dx + cs[4] * dy + cs[5] * dz) * invD);
            if (wFaceBall != 0.f)
                r[3] = wFaceBall * ((cs[9] * dx + cs[10] * dy + cs[11] * dz) * invD);
        }
        if (wBallToGoal != 0.f) {
            const float dx = -st[0];
            const float dy = 5120.f * sign - st[1];
            const float dz = (642.775f * 0.5f) - st[2];
            const float invG = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1.f));
            const float dotBg = st[3] * dx + st[4] * dy + st[5] * dz;
            r[4] = (wBallToGoal / 6000.f) * (dotBg * invG);
        }
        rewOut[tid] = r[0] + r[1] + r[2] + r[3] + r[4];
    }

#pragma unroll
    for (int k = 0; k < 5; k++) {
        shSum[k][tx] = (double)r[k];
        shAbs[k][tx] = (double)fabsf(r[k]);
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) {
#pragma unroll
            for (int k = 0; k < 5; k++) {
                shSum[k][tx] += shSum[k][tx + stride];
                shAbs[k][tx] += shAbs[k][tx + stride];
            }
        }
        __syncthreads();
    }
    if (tx == 0) {
        double* out = blockSums + (size_t)blockIdx.x * 10;
#pragma unroll
        for (int k = 0; k < 5; k++) {
            out[k] = shSum[k][0];
            out[5 + k] = shAbs[k][0];
        }
    }
}

ESIM_API int esim_default_obs(const float* state, const float* prevAction,
                              const int32_t* mirror, const int32_t* gatherIdx,
                              int nSims, int nCars, int nBlue, int maxTeam,
                              float* out, void* stream)
{
    if (nSims < 1 || nCars < 1 || maxTeam < 1) { g_err = "invalid dimensions for esim_default_obs"; return 1; }
    const int total = nSims * nCars;
    const int nb = (total + 127) / 128;
    kDefaultObs<<<nb, 128, 0, (cudaStream_t)stream>>>(state, prevAction, mirror, gatherIdx, nSims, nCars, nBlue, maxTeam, out);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_default_reward(const float* finalState, const int32_t* goal,
                                 int nSims, int nCars, int nBlue,
                                 float wGoal, float wTouch, float wVelToBall,
                                 float wBallToGoal, float wFaceBall,
                                 float* rewOut, double* blockSums, void* stream)
{
    if (nSims < 1 || nCars < 1) { g_err = "invalid dimensions for esim_default_reward"; return 1; }
    const int total = nSims * nCars;
    const int nb = (total + 255) / 256;
    kDefaultReward<<<nb, 256, 0, (cudaStream_t)stream>>>(
        finalState, goal, nSims, nCars, nBlue, wGoal, wTouch, wVelToBall, wBallToGoal, wFaceBall, rewOut, blockSums);
    CKR(cudaGetLastError(), 1);
    return 0;
}

// ---------------------------------------------------------------- Fused deterministic RMSNorm (BF16/FP32)
constexpr int RMS_DW_CHUNKS = 32;

template <bool BF16>
__global__ void __launch_bounds__(128)
kRmsNormFwdT(const void* __restrict__ x, const float* __restrict__ weight, float eps,
             int B, int D, void* __restrict__ y, float* __restrict__ invRms)
{
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warpId >= B) return;
    const size_t base = (size_t)warpId * (size_t)D;
    if (D <= 512) {
        float xv[16];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int k = lane + 32 * j;
            if (k < D) {
                const float v = ldLogit<BF16>(x, base + k);
                xv[j] = v;
                ss += v * v;
            }
        }
        ss = warpSum(ss);
        const float r = rsqrtf(ss / (float)D + eps);
        if (lane == 0 && invRms) invRms[warpId] = r;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int k = lane + 32 * j;
            if (k < D) stLogit<BF16>(y, base + k, xv[j] * r * weight[k]);
        }
    } else {
        float ss = 0.f;
        for (int k = lane; k < D; k += 32) {
            const float v = ldLogit<BF16>(x, base + k);
            ss += v * v;
        }
        ss = warpSum(ss);
        const float r = rsqrtf(ss / (float)D + eps);
        if (lane == 0 && invRms) invRms[warpId] = r;
        for (int k = lane; k < D; k += 32) {
            const float v = ldLogit<BF16>(x, base + k);
            stLogit<BF16>(y, base + k, v * r * weight[k]);
        }
    }
}

template <bool BF16>
__global__ void __launch_bounds__(128)
kRmsNormBwdDxT(const void* __restrict__ x, const void* __restrict__ dy, const float* __restrict__ weight,
               const float* __restrict__ invRms, int B, int D, void* __restrict__ dx)
{
    const int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warpId >= B) return;
    const size_t base = (size_t)warpId * (size_t)D;
    const float r = invRms[warpId];
    const float scale = (r * r) / (float)D;
    if (D <= 512) {
        float xv[16], gw[16];
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int k = lane + 32 * j;
            if (k < D) {
                const float xk = ldLogit<BF16>(x, base + k);
                const float gwk = ldLogit<BF16>(dy, base + k) * weight[k];
                xv[j] = xk;
                gw[j] = gwk;
                dot += gwk * xk;
            }
        }
        dot = warpSum(dot);
        const float c = scale * dot;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int k = lane + 32 * j;
            if (k < D) stLogit<BF16>(dx, base + k, r * (gw[j] - c * xv[j]));
        }
    } else {
        float dot = 0.f;
        for (int k = lane; k < D; k += 32) {
            dot += ldLogit<BF16>(dy, base + k) * weight[k] * ldLogit<BF16>(x, base + k);
        }
        dot = warpSum(dot);
        const float c = scale * dot;
        for (int k = lane; k < D; k += 32) {
            const float xk = ldLogit<BF16>(x, base + k);
            const float gwk = ldLogit<BF16>(dy, base + k) * weight[k];
            stLogit<BF16>(dx, base + k, r * (gwk - c * xk));
        }
    }
}

template <bool BF16>
__global__ void __launch_bounds__(64)
kRmsNormBwdDwPartT(const void* __restrict__ x, const void* __restrict__ dy, const float* __restrict__ invRms,
                   int B, int D, float* __restrict__ dwScratch)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int chunk = blockIdx.y;
    if (k >= D) return;
    const int bStart = (int)(((int64_t)chunk * B) / RMS_DW_CHUNKS);
    const int bEnd = (int)(((int64_t)(chunk + 1) * B) / RMS_DW_CHUNKS);
    float acc = 0.f;
    for (int b = bStart; b < bEnd; b++) {
        const size_t idx = (size_t)b * (size_t)D + (size_t)k;
        acc += ldLogit<BF16>(dy, idx) * ldLogit<BF16>(x, idx) * invRms[b];
    }
    dwScratch[(size_t)chunk * (size_t)D + (size_t)k] = acc;
}

__global__ void __launch_bounds__(64)
kRmsNormBwdDwSum(const float* __restrict__ dwScratch, int D, float* __restrict__ dwOut)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= D) return;
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < RMS_DW_CHUNKS; c++) acc += dwScratch[(size_t)c * (size_t)D + (size_t)k];
    dwOut[k] = acc;
}

ESIM_API int esim_rmsnorm_fwd(const void* x, int isBf16, const float* weight, float eps,
                              int B, int D, void* y, float* invRms, void* stream)
{
    if (B < 1 || D < 1) { g_err = "invalid dimensions for esim_rmsnorm_fwd"; return 1; }
    const int warpsPerBlock = 4;
    const int nb = (B + warpsPerBlock - 1) / warpsPerBlock;
    cudaStream_t s = (cudaStream_t)stream;
    if (isBf16)
        kRmsNormFwdT<true><<<nb, warpsPerBlock * 32, 0, s>>>(x, weight, eps, B, D, y, invRms);
    else
        kRmsNormFwdT<false><<<nb, warpsPerBlock * 32, 0, s>>>(x, weight, eps, B, D, y, invRms);
    CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_rmsnorm_bwd(const void* x, const void* dy, int isBf16, const float* weight,
                              const float* invRms, int B, int D,
                              void* dx, float* dwScratch, float* dwOut, void* stream)
{
    if (B < 1 || D < 1) { g_err = "invalid dimensions for esim_rmsnorm_bwd"; return 1; }
    const int warpsPerBlock = 4;
    const int nb = (B + warpsPerBlock - 1) / warpsPerBlock;
    const int nbD = (D + 63) / 64;
    dim3 gridDw(nbD, RMS_DW_CHUNKS);
    cudaStream_t s = (cudaStream_t)stream;
    if (isBf16) {
        kRmsNormBwdDxT<true><<<nb, warpsPerBlock * 32, 0, s>>>(x, dy, weight, invRms, B, D, dx);
        kRmsNormBwdDwPartT<true><<<gridDw, 64, 0, s>>>(x, dy, invRms, B, D, dwScratch);
    } else {
        kRmsNormBwdDxT<false><<<nb, warpsPerBlock * 32, 0, s>>>(x, dy, weight, invRms, B, D, dx);
        kRmsNormBwdDwPartT<false><<<gridDw, 64, 0, s>>>(x, dy, invRms, B, D, dwScratch);
    }
    kRmsNormBwdDwSum<<<nbD, 64, 0, s>>>(dwScratch, D, dwOut);
    CKR(cudaGetLastError(), 1);
    return 0;
}
