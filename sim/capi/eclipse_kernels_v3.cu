// EclipseRL v3.0 – Fused CUDA kernels for ExtObs & Configurable Multi-Reward.
// Single-pass, 100% deterministic, zero atomics, FP32 & BF16 output support, CUDA-graph capturable.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "eclipse_kernels_v3.h"

namespace esim_v3 {

static thread_local std::string g_err;

#define V3_CKR(x, ret) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        esim_v3::g_err = std::string(#x) + ": " + cudaGetErrorString(e_); \
        return ret; \
    } \
} while (0)

// Portable FP32 -> BF16 round-to-nearest-even conversion (sm_75..sm_120).
__device__ __forceinline__ uint16_t f32ToBf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); // preserve NaN
    u += 0x7FFFu + ((u >> 16) & 1u); // round-to-nearest-even
    return (uint16_t)(u >> 16);
}

template <bool BF16>
__device__ __forceinline__ void stOut(void* __restrict__ ptr, size_t idx, float v) {
    if constexpr (BF16) ((uint16_t*)ptr)[idx] = f32ToBf16(v);
    else ((float*)ptr)[idx] = v;
}

__device__ __forceinline__ float finiteOrZero(float v) {
    return isfinite(v) ? v : 0.f;
}

// ---------------------------------------------------------------- ExtObs constant tables
constexpr float POS_SCALE = 1.f / 2300.f;
constexpr float VEL_SCALE = 1.f / 2300.f;
constexpr float ANG_SCALE = 1.f / 3.14159265358979323846f;

__constant__ float cBallScaleNorm[9] = {
    POS_SCALE, POS_SCALE, POS_SCALE,
    VEL_SCALE, VEL_SCALE, VEL_SCALE,
    ANG_SCALE, ANG_SCALE, ANG_SCALE
};

__constant__ float cBallScaleFlip[9] = {
    -POS_SCALE, -POS_SCALE, POS_SCALE,
    -VEL_SCALE, -VEL_SCALE, VEL_SCALE,
    -ANG_SCALE, -ANG_SCALE, ANG_SCALE
};

// Source index in ESIM_V3_CAR_EXT_W (42 floats) for each of the 26 ExtObs car features.
// Note: ExtObs places is_jumping (26) BEFORE is_flipping (25), matching eclipse_rl/env.py.
__constant__ int cCarExtSrcIdx[26] = {
    0, 1, 2,       // 0..2:   car_pos
    9, 10, 11,     // 3..5:   car_forward
    12, 13, 14,    // 6..8:   car_up
    3, 4, 5,       // 9..11:  car_vel
    6, 7, 8,       // 12..14: car_ang
    15,            // 15:     boost
    16,            // 16:     on_ground
    17,            // 17:     has_flip
    18,            // 18:     is_demoed
    22,            // 19:     has_jumped
    26,            // 20:     is_jumping
    25,            // 21:     is_flipping
    27,            // 22:     air_time_since_jump
    28,            // 23:     jump_time
    29,            // 24:     flip_time
    30             // 25:     handbrake_val
};

__constant__ float cCarExtScaleNorm[26] = {
    POS_SCALE, POS_SCALE, POS_SCALE,
    1.f, 1.f, 1.f,
    1.f, 1.f, 1.f,
    VEL_SCALE, VEL_SCALE, VEL_SCALE,
    ANG_SCALE, ANG_SCALE, ANG_SCALE,
    0.01f, 1.f, 1.f, 1.f,
    1.f, 1.f, 1.f, 1.f / 1.5f, 1.f / 0.2f, 1.f / 0.65f, 1.f
};

__constant__ float cCarExtScaleFlip[26] = {
    -POS_SCALE, -POS_SCALE, POS_SCALE,
    -1.f, -1.f, 1.f,
    -1.f, -1.f, 1.f,
    -VEL_SCALE, -VEL_SCALE, VEL_SCALE,
    -ANG_SCALE, -ANG_SCALE, ANG_SCALE,
    0.01f, 1.f, 1.f, 1.f,
    1.f, 1.f, 1.f, 1.f / 1.5f, 1.f / 0.2f, 1.f / 0.65f, 1.f
};

// ---------------------------------------------------------------- Fused ExtObs kernel
// 1 warp (32 threads) per agent -> 100% coalesced global writes and L1 broadcast reads of sim state.
// Lookup tables live in __shared__ (not __constant__) so divergent per-lane feature indices never serialize.
template <bool BF16>
__global__ void __launch_bounds__(128)
kExtObsT(const float* __restrict__ extState, const float* __restrict__ prevAction,
         const int32_t* __restrict__ mirror, const int32_t* __restrict__ gatherIdx,
         int nSims, int nCars, int nBlue, int maxTeam, void* __restrict__ out)
{
    __shared__ int sCarSrc[26];
    __shared__ float sCarScale[2][26];
    __shared__ float sBallScale[2][9];
    __shared__ int32_t sMirror[ESIM_V3_PADS_W];

    const int tx = threadIdx.x;
    if (tx < 26) {
        sCarSrc[tx] = cCarExtSrcIdx[tx];
        sCarScale[0][tx] = cCarExtScaleNorm[tx];
        sCarScale[1][tx] = cCarExtScaleFlip[tx];
    } else if (tx < 26 + 9) {
        const int b = tx - 26;
        sBallScale[0][b] = cBallScaleNorm[b];
        sBallScale[1][b] = cBallScaleFlip[b];
    } else if (tx < 26 + 9 + ESIM_V3_PADS_W) {
        const int p = tx - (26 + 9);
        sMirror[p] = mirror[p];
    }
    __syncthreads();

    const int warpId = (blockIdx.x * blockDim.x + tx) >> 5;
    const int lane = tx & 31;
    const int total = nSims * nCars;
    if (warpId >= total) return;

    const int i = warpId / nCars;
    const int c = warpId - i * nCars;
    const int isOrange = c >= nBlue ? 1 : 0;

    const int stateW = ESIM_V3_BALL_W + nCars * ESIM_V3_CAR_EXT_W + ESIM_V3_PADS_W;
    const int nSlots = 2 * maxTeam;
    const int obsW = ESIM_V3_BALL_W + ESIM_V3_CTL_W + ESIM_V3_PADS_W + nSlots * ESIM_V3_EXT_OBS_CAR_W;

    const float* st = extState + (size_t)i * (size_t)stateW;
    const float* pa = prevAction + (size_t)warpId * (size_t)ESIM_V3_CTL_W;
    const float* pads = st + ESIM_V3_BALL_W + nCars * ESIM_V3_CAR_EXT_W;
    const int32_t* gRow = gatherIdx + c * nSlots;
    const int zeroSlot = 2 * nCars;
    const size_t outBase = (size_t)warpId * (size_t)obsW;

    for (int k = lane; k < obsW; k += 32) {
        float val = 0.f;
        if (k < 9) {
            val = __ldg(st + k) * sBallScale[isOrange][k];
        } else if (k < 17) {
            val = __ldg(pa + (k - 9));
        } else if (k < 51) {
            const int p = k - 17;
            const int srcP = isOrange ? sMirror[p] : p;
            const float cd = __ldg(pads + srcP);
            val = fminf(fmaxf(1.f - cd * 0.1f, 0.f), 1.f);
        } else {
            const unsigned int rem = (unsigned int)(k - 51);
            const int slot = (int)(rem / 26u);
            const int feat = (int)(rem - (unsigned int)slot * 26u);
            const int g = __ldg(gRow + slot);
            if (g != zeroSlot) {
                const int flip = g >= nCars ? 1 : 0;
                const int sc = flip ? (g - nCars) : g;
                const float* cs = st + ESIM_V3_BALL_W + sc * ESIM_V3_CAR_EXT_W;
                val = __ldg(cs + sCarSrc[feat]) * sCarScale[flip][feat];
            }
        }
        stOut<BF16>(out, outBase + (size_t)k, val);
    }
}

// ---------------------------------------------------------------- Fused Configurable Multi-Reward kernel
constexpr float BACK_WALL_Y = 5120.f;
constexpr float GOAL_HEIGHT = 642.775f;
constexpr float INV_CAR_MAX_SPEED = 1.f / 2300.f;
constexpr float INV_BALL_MAX_SPEED = 1.f / 6000.f;
constexpr float BUMP_DIST_SQ = 300.f * 300.f;
constexpr float BUMP_DV_MIN_SQ = 300.f * 300.f;

__device__ __forceinline__ double warpSumF64(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

template <bool WITH_SUMS>
struct BlockSumShmem {
    double sum[ESIM_V3_NUM_REWARD_TERMS][ESIM_V3_REW_BLOCK_SIZE / 32];
    double abs[ESIM_V3_NUM_REWARD_TERMS][ESIM_V3_REW_BLOCK_SIZE / 32];
};
template <>
struct BlockSumShmem<false> {};

template <bool WITH_SUMS>
struct ThreadSumAcc {
    double sum[ESIM_V3_NUM_REWARD_TERMS];
    double abs[ESIM_V3_NUM_REWARD_TERMS];
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int k = 0; k < ESIM_V3_NUM_REWARD_TERMS; k++) { sum[k] = 0.0; abs[k] = 0.0; }
    }
    __device__ __forceinline__ void add(int k, float v) {
        sum[k] += (double)v;
        abs[k] += (double)fabsf(v);
    }
};
template <>
struct ThreadSumAcc<false> {
    __device__ __forceinline__ void clear() {}
    __device__ __forceinline__ void add(int, float) {}
};

// 1 thread per sim -> single-pass, zero atomics for bump/demo attribution, team_spirit, and zero_sum!
// Optional deterministic per-block float64 term sums via warp-shuffle + 896 B shared memory.
template <bool BF16, bool WITH_SUMS>
__global__ void __launch_bounds__(ESIM_V3_REW_BLOCK_SIZE)
kConfigurableRewardT(const float* __restrict__ curState, const float* __restrict__ prevState,
                     const int32_t* __restrict__ goal,
                     int nSims, int nCars, int nBlue, int carStride,
                     EsimRewardWeights w, void* __restrict__ rewOut, double* __restrict__ blockSums)
{
    __shared__ BlockSumShmem<WITH_SUMS> sh;
    (void)sh;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    ThreadSumAcc<WITH_SUMS> acc;
    acc.clear();

    if (i < nSims) {
        const int stateW = ESIM_V3_BALL_W + nCars * carStride + ESIM_V3_PADS_W;
        const float* curSt = curState + (size_t)i * (size_t)stateW;
        const float* prevSt = (prevState != nullptr) ? (prevState + (size_t)i * (size_t)stateW) : curSt;
        const int g = __ldg(goal + i);

        // Ball kinematics (loaded once per sim)
        const float bpX = __ldg(curSt + 0), bpY = __ldg(curSt + 1), bpZ = __ldg(curSt + 2);
        const float bvX = __ldg(curSt + 3), bvY = __ldg(curSt + 4), bvZ = __ldg(curSt + 5);

        float ballDvNorm = 0.f;
        if (w.hard_touch != 0.f) {
            const float dvx = bvX - __ldg(prevSt + 3);
            const float dvy = bvY - __ldg(prevSt + 4);
            const float dvz = bvZ - __ldg(prevSt + 5);
            ballDvNorm = sqrtf(fmaxf(dvx * dvx + dvy * dvy + dvz * dvz, 0.f)) * INV_BALL_MAX_SPEED;
        }

        // Ball-to-goal for blue (+1) and orange (-1), computed once per sim
        float b2gBlue = 0.f, b2gOrange = 0.f;
        if (w.ball_to_goal != 0.f) {
            const float gx = -bpX;
            const float gz = (GOAL_HEIGHT * 0.5f) - bpZ;
            const float gyB = BACK_WALL_Y - bpY;
            const float gyO = -BACK_WALL_Y - bpY;
            const float invGB = rsqrtf(fmaxf(gx * gx + gyB * gyB + gz * gz, 1.f));
            const float invGO = rsqrtf(fmaxf(gx * gx + gyO * gyO + gz * gz, 1.f));
            b2gBlue = (w.ball_to_goal * INV_BALL_MAX_SPEED) * ((bvX * gx + bvY * gyB + bvZ * gz) * invGB);
            b2gOrange = (w.ball_to_goal * INV_BALL_MAX_SPEED) * ((bvX * gx + bvY * gyO + bvZ * gz) * invGO);
        }

        // Pairwise bump & demo attribution (strictly inside sim i -> zero atomics)
        float bumpCnt[ESIM_V3_MAX_CARS];
        float demoCnt[ESIM_V3_MAX_CARS];
        if (w.bump != 0.f) {
            for (int c = 0; c < nCars; c++) bumpCnt[c] = 0.f;
            for (int o = 0; o < nCars; o++) {
                const float* po = prevSt + ESIM_V3_BALL_W + o * carStride;
                const float* co = curSt + ESIM_V3_BALL_W + o * carStride;
                if (__ldg(po + 18) >= 0.5f || __ldg(co + 18) >= 0.5f) continue;
                const float dvx = __ldg(co + 3) - __ldg(po + 3);
                const float dvy = __ldg(co + 4) - __ldg(po + 4);
                const float dvz = __ldg(co + 5) - __ldg(po + 5);
                if (!(dvx * dvx + dvy * dvy + dvz * dvz >= BUMP_DV_MIN_SQ)) continue;

                const bool oOrange = (o >= nBlue);
                const int aStart = oOrange ? 0 : nBlue;
                const int aEnd = oOrange ? nBlue : nCars;
                const float poX = __ldg(po + 0), poY = __ldg(po + 1), poZ = __ldg(po + 2);
                const float coX = __ldg(co + 0), coY = __ldg(co + 1), coZ = __ldg(co + 2);
                int bestA = -1;
                float bestD2 = BUMP_DIST_SQ + 1.f;
                for (int a = aStart; a < aEnd; a++) {
                    const float* pa = prevSt + ESIM_V3_BALL_W + a * carStride;
                    const float* ca = curSt + ESIM_V3_BALL_W + a * carStride;
                    if (__ldg(pa + 18) >= 0.5f || __ldg(ca + 18) >= 0.5f) continue;
                    const float px = poX - __ldg(pa + 0), py = poY - __ldg(pa + 1), pz = poZ - __ldg(pa + 2);
                    const float cx = coX - __ldg(ca + 0), cy = coY - __ldg(ca + 1), cz = coZ - __ldg(ca + 2);
                    const float d2 = fminf(px * px + py * py + pz * pz, cx * cx + cy * cy + cz * cz);
                    if (d2 <= BUMP_DIST_SQ) {
                        const float projPrev = dvx * px + dvy * py + dvz * pz;
                        const float projCur = dvx * cx + dvy * cy + dvz * cz;
                        if ((projPrev > 0.f || projCur > 0.f) && d2 < bestD2) {
                            bestD2 = d2;
                            bestA = a;
                        }
                    }
                }
                if (bestA >= 0) bumpCnt[bestA] += 1.f;
            }
        }
        if (w.demo != 0.f) {
            for (int c = 0; c < nCars; c++) demoCnt[c] = 0.f;
            for (int o = 0; o < nCars; o++) {
                const float* po = prevSt + ESIM_V3_BALL_W + o * carStride;
                const float* co = curSt + ESIM_V3_BALL_W + o * carStride;
                if (!(__ldg(po + 18) < 0.5f && __ldg(co + 18) > 0.5f)) continue;
                const bool oOrange = (o >= nBlue);
                const int aStart = oOrange ? 0 : nBlue;
                const int aEnd = oOrange ? nBlue : nCars;
                const float poX = __ldg(po + 0), poY = __ldg(po + 1), poZ = __ldg(po + 2);
                int bestA = -1;
                float bestD2 = 3.402823466e38f;
                for (int a = aStart; a < aEnd; a++) {
                    const float* pa = prevSt + ESIM_V3_BALL_W + a * carStride;
                    if (__ldg(pa + 18) >= 0.5f) continue;
                    const float px = poX - __ldg(pa + 0), py = poY - __ldg(pa + 1), pz = poZ - __ldg(pa + 2);
                    const float d2 = px * px + py * py + pz * pz;
                    if (d2 < bestD2) {
                        bestD2 = d2;
                        bestA = a;
                    }
                }
                if (bestA >= 0) demoCnt[bestA] += 1.f;
            }
        }

        // Per-car individual 14-term rewards
        float rInd[ESIM_V3_MAX_CARS];
        float sumBlue = 0.f;
        float sumOrange = 0.f;
        const bool needTeamAgg = (w.team_spirit != 0.f || w.zero_sum != 0.f);

        for (int c = 0; c < nCars; c++) {
            const bool isOrange = (c >= nBlue);
            const float* cs = curSt + ESIM_V3_BALL_W + c * carStride;
            const float* ps = prevSt + ESIM_V3_BALL_W + c * carStride;

            float r[ESIM_V3_NUM_REWARD_TERMS];
#pragma unroll
            for (int k = 0; k < ESIM_V3_NUM_REWARD_TERMS; k++) r[k] = 0.f;

            // 0: goal, 1: concede
            if (w.goal != 0.f) {
                const bool scored = (!isOrange && g == 1) || (isOrange && g == 2);
                r[0] = scored ? w.goal : 0.f;
            }
            if (w.concede != 0.f) {
                const bool conceded = (!isOrange && g == 2) || (isOrange && g == 1);
                r[1] = conceded ? w.concede : 0.f;
            }

            // 2: touch, 3: hard_touch, 4: air_touch
            const float touched = (w.touch != 0.f || w.hard_touch != 0.f || w.air_touch != 0.f)
                                  ? __ldg(cs + 20) : 0.f;
            const float onGround = (w.air_touch != 0.f || w.air != 0.f) ? __ldg(cs + 16) : 1.f;
            const float curDemo = (w.air != 0.f || w.boost_pickup != 0.f || w.boost_held != 0.f || w.demoed != 0.f)
                                  ? __ldg(cs + 18) : 0.f;
            const float prevDemo = (w.boost_pickup != 0.f || w.demoed != 0.f) ? __ldg(ps + 18) : 0.f;

            if (w.touch != 0.f) r[2] = w.touch * touched;
            if (w.hard_touch != 0.f) r[3] = w.hard_touch * touched * ballDvNorm;
            if (w.air_touch != 0.f) r[4] = w.air_touch * touched * (onGround < 0.5f ? 1.f : 0.f);

            // 5: ball_to_goal
            if (w.ball_to_goal != 0.f) r[5] = isOrange ? b2gOrange : b2gBlue;

            // 6: to_ball, 7: face_ball
            if (w.to_ball != 0.f || w.face_ball != 0.f) {
                const float dx = bpX - __ldg(cs + 0);
                const float dy = bpY - __ldg(cs + 1);
                const float dz = bpZ - __ldg(cs + 2);
                const float invD = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1.f));
                if (w.to_ball != 0.f) {
                    const float dotVb = __ldg(cs + 3) * dx + __ldg(cs + 4) * dy + __ldg(cs + 5) * dz;
                    r[6] = (w.to_ball * INV_CAR_MAX_SPEED) * (dotVb * invD);
                }
                if (w.face_ball != 0.f) {
                    const float dotFb = __ldg(cs + 9) * dx + __ldg(cs + 10) * dy + __ldg(cs + 11) * dz;
                    r[7] = w.face_ball * (dotFb * invD);
                }
            }

            // 8: air
            if (w.air != 0.f) {
                r[8] = (onGround < 0.5f && curDemo < 0.5f) ? w.air : 0.f;
            }

            // 9: boost_pickup, 10: boost_held
            if (w.boost_pickup != 0.f || w.boost_held != 0.f) {
                const float curBoost = __ldg(cs + 15);
                if (w.boost_pickup != 0.f) {
                    if (prevDemo < 0.5f && curDemo < 0.5f) {
                        const float db = fminf(fmaxf((curBoost - __ldg(ps + 15)) * 0.01f, 0.f), 1.f);
                        r[9] = w.boost_pickup * db;
                    }
                }
                if (w.boost_held != 0.f) {
                    if (curDemo < 0.5f) {
                        r[10] = w.boost_held * fminf(fmaxf(curBoost * 0.01f, 0.f), 1.f);
                    }
                }
            }

            // 11: bump, 12: demo, 13: demoed
            if (w.bump != 0.f) r[11] = w.bump * bumpCnt[c];
            if (w.demo != 0.f) r[12] = w.demo * demoCnt[c];
            if (w.demoed != 0.f) {
                r[13] = (prevDemo < 0.5f && curDemo > 0.5f) ? w.demoed : 0.f;
            }

            float totalCar = 0.f;
#pragma unroll
            for (int k = 0; k < ESIM_V3_NUM_REWARD_TERMS; k++) {
                const float rk = finiteOrZero(r[k]);
                totalCar += rk;
                acc.add(k, rk);
            }
            totalCar = finiteOrZero(totalCar);
            rInd[c] = totalCar;
            if (needTeamAgg) {
                if (isOrange) sumOrange += totalCar;
                else sumBlue += totalCar;
            }
        }

        // Write outputs (applying team_spirit & zero_sum if enabled)
        const size_t outBase = (size_t)i * (size_t)nCars;
        if (needTeamAgg) {
            const float ts = fminf(fmaxf(w.team_spirit, 0.f), 1.f);
            const float zs = fminf(fmaxf(w.zero_sum, 0.f), 1.f);
            const int nOrange = nCars - nBlue;
            const float meanBlue = (nBlue > 0) ? (sumBlue / (float)nBlue) : 0.f;
            const float meanOrange = (nOrange > 0) ? (sumOrange / (float)nOrange) : 0.f;
            const float oneMinusTs = 1.f - ts;
            for (int c = 0; c < nCars; c++) {
                const bool isOrange = (c >= nBlue);
                const float teamMean = isOrange ? meanOrange : meanBlue;
                const float oppMean = isOrange ? meanBlue : meanOrange;
                const float val = finiteOrZero(oneMinusTs * rInd[c] + ts * teamMean - zs * oppMean);
                stOut<BF16>(rewOut, outBase + (size_t)c, val);
            }
        } else {
            for (int c = 0; c < nCars; c++) {
                stOut<BF16>(rewOut, outBase + (size_t)c, rInd[c]);
            }
        }
    }

    if constexpr (WITH_SUMS) {
        const int tx = threadIdx.x;
        const int lane = tx & 31;
        const int warpId = tx >> 5;
#pragma unroll
        for (int k = 0; k < ESIM_V3_NUM_REWARD_TERMS; k++) {
            const double ws = warpSumF64(acc.sum[k]);
            const double wa = warpSumF64(acc.abs[k]);
            if (lane == 0) {
                sh.sum[k][warpId] = ws;
                sh.abs[k][warpId] = wa;
            }
        }
        __syncthreads();
        if (tx < ESIM_V3_NUM_REWARD_TERMS) {
            double s = 0.0, a = 0.0;
#pragma unroll
            for (int wIdx = 0; wIdx < ESIM_V3_REW_BLOCK_SIZE / 32; wIdx++) {
                s += sh.sum[tx][wIdx];
                a += sh.abs[tx][wIdx];
            }
            double* outBlock = blockSums + (size_t)blockIdx.x * (size_t)(2 * ESIM_V3_NUM_REWARD_TERMS);
            outBlock[tx] = s;
            outBlock[ESIM_V3_NUM_REWARD_TERMS + tx] = a;
        }
    }
}

} // namespace esim_v3

ESIM_API int esim_v3_version() { return 3; }

ESIM_API const char* esim_v3_last_error() { return esim_v3::g_err.c_str(); }

ESIM_API int esim_ext_obs(const float* ext_state, const float* prev_action,
                          const int32_t* mirror, const int32_t* gather_idx,
                          int n_sims, int n_cars, int n_blue, int max_team,
                          int out_bf16, void* out, void* stream)
{
    if (!ext_state || !prev_action || !mirror || !gather_idx || !out) {
        esim_v3::g_err = "null pointer passed to esim_ext_obs";
        return 1;
    }
    if (n_sims < 1 || n_cars < 1 || max_team < 1 || n_blue < 0 || n_blue > n_cars) {
        esim_v3::g_err = "invalid dimensions for esim_ext_obs";
        return 1;
    }
    const int total = n_sims * n_cars;
    const int warpsPerBlock = 4;
    const int nb = (total + warpsPerBlock - 1) / warpsPerBlock;
    cudaStream_t s = (cudaStream_t)stream;
    if (out_bf16) {
        esim_v3::kExtObsT<true><<<nb, warpsPerBlock * 32, 0, s>>>(
            ext_state, prev_action, mirror, gather_idx, n_sims, n_cars, n_blue, max_team, out);
    } else {
        esim_v3::kExtObsT<false><<<nb, warpsPerBlock * 32, 0, s>>>(
            ext_state, prev_action, mirror, gather_idx, n_sims, n_cars, n_blue, max_team, out);
    }
    V3_CKR(cudaGetLastError(), 1);
    return 0;
}

ESIM_API int esim_configurable_reward(const float* cur_state, const float* prev_state,
                                      const int32_t* goal,
                                      int n_sims, int n_cars, int n_blue, int car_stride,
                                      const EsimRewardWeights* weights,
                                      int out_bf16, void* rew_out, double* block_sums,
                                      void* stream)
{
    if (!cur_state || !goal || !weights || !rew_out) {
        esim_v3::g_err = "null pointer passed to esim_configurable_reward";
        return 1;
    }
    if (n_sims < 1 || n_cars < 1 || n_cars > ESIM_V3_MAX_CARS || n_blue < 0 || n_blue > n_cars) {
        esim_v3::g_err = "invalid dimensions for esim_configurable_reward";
        return 1;
    }
    if (car_stride != ESIM_V3_CAR_W && car_stride != ESIM_V3_CAR_EXT_W) {
        esim_v3::g_err = "car_stride must be ESIM_V3_CAR_W (22) or ESIM_V3_CAR_EXT_W (42)";
        return 1;
    }
    const EsimRewardWeights w = *weights;
    const int nb = (n_sims + ESIM_V3_REW_BLOCK_SIZE - 1) / ESIM_V3_REW_BLOCK_SIZE;
    cudaStream_t s = (cudaStream_t)stream;
    const bool withSums = (block_sums != nullptr);
    if (out_bf16) {
        if (withSums) {
            esim_v3::kConfigurableRewardT<true, true><<<nb, ESIM_V3_REW_BLOCK_SIZE, 0, s>>>(
                cur_state, prev_state, goal, n_sims, n_cars, n_blue, car_stride, w, rew_out, block_sums);
        } else {
            esim_v3::kConfigurableRewardT<true, false><<<nb, ESIM_V3_REW_BLOCK_SIZE, 0, s>>>(
                cur_state, prev_state, goal, n_sims, n_cars, n_blue, car_stride, w, rew_out, block_sums);
        }
    } else {
        if (withSums) {
            esim_v3::kConfigurableRewardT<false, true><<<nb, ESIM_V3_REW_BLOCK_SIZE, 0, s>>>(
                cur_state, prev_state, goal, n_sims, n_cars, n_blue, car_stride, w, rew_out, block_sums);
        } else {
            esim_v3::kConfigurableRewardT<false, false><<<nb, ESIM_V3_REW_BLOCK_SIZE, 0, s>>>(
                cur_state, prev_state, goal, n_sims, n_cars, n_blue, car_stride, w, rew_out, block_sums);
        }
    }
    V3_CKR(cudaGetLastError(), 1);
    return 0;
}
