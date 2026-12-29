// EclipseRL v3.0 – Fused CUDA kernels for ExtObs & Configurable Multi-Reward.
// Single-pass, 100% deterministic, zero atomics, FP32 & BF16 output support, CUDA-graph capturable.
#pragma once
#include <stdint.h>

#ifndef ESIM_API
#ifdef __cplusplus
#define ESIM_EXTERN_C extern "C"
#else
#define ESIM_EXTERN_C
#endif
#ifdef _WIN32
#define ESIM_API ESIM_EXTERN_C __declspec(dllexport)
#else
#define ESIM_API ESIM_EXTERN_C __attribute__((visibility("default")))
#endif
#endif

#define ESIM_V3_BALL_W 9
#define ESIM_V3_CAR_W 22
#define ESIM_V3_CAR_EXT_W 42
#define ESIM_V3_PADS_W 34
#define ESIM_V3_CTL_W 8
#define ESIM_V3_EXT_OBS_CAR_W 26

#define ESIM_V3_NUM_REWARD_TERMS 14
#define ESIM_V3_NUM_REWARD_PARAMS 16
#define ESIM_V3_REW_BLOCK_SIZE 128
#define ESIM_V3_MAX_CARS 16

// 14 standard Rocket League reward weights + team_spirit + zero_sum (16 floats, 64 bytes).
// Every term is linear: reward_term[k] = weight[k] * feature[k].
// Pass negative weights for penalties (e.g., concede = -10.0f, demoed = -5.0f).
typedef struct EsimRewardWeights {
    float goal;          // 0: own team scored (0 or 1)
    float concede;       // 1: opponent team scored (0 or 1)
    float touch;         // 2: car touched the ball during the step (0 or 1)
    float hard_touch;    // 3: touched * ||ball_vel_cur - ball_vel_prev|| / 6000
    float air_touch;     // 4: touched * (on_ground < 0.5)
    float ball_to_goal;  // 5: dot(ball_vel, unit_dir_to_opp_goal) / 6000
    float to_ball;       // 6: dot(car_vel, unit_dir_to_ball) / 2300
    float face_ball;     // 7: dot(car_forward, unit_dir_to_ball)
    float air;           // 8: (on_ground < 0.5 && is_demoed < 0.5)
    float boost_pickup;  // 9: clamp((cur_boost - prev_boost) / 100, 0, 1) when alive in prev & cur
    float boost_held;    // 10: clamp(cur_boost / 100, 0, 1) when alive
    float bump;          // 11: bumped alive opponent (proximity <= 300 UU, impulse >= 300 UU/s away)
    float demo;          // 12: demoed opponent (attributed to closest alive opposing car in prev_state)
    float demoed;        // 13: car transitioned from alive to demoed (0 or 1)
    float team_spirit;   // 14: blend in [0, 1] between individual reward and own team mean
    float zero_sum;      // 15: subtract clamp(zero_sum, 0, 1) * opponent team mean
} EsimRewardWeights;

// Version and last error string for v3 kernels.
ESIM_API int esim_v3_version();
ESIM_API const char* esim_v3_last_error();

// Single-pass fused ExtObs builder (warp-cooperative, 100% coalesced writes, FP32 or BF16 output).
//   ext_state:   [n_sims][9 + n_cars * 42 + 34] float32 device buffer (as exported by esim_export_ext)
//   prev_action: [n_sims][n_cars][8] float32 device buffer
//   mirror:      [34] int32 device buffer (pad mirror indices for orange team)
//   gather_idx:  [n_cars][2 * max_team] int32 device buffer (0..n_cars-1 blue, n_cars..2*n_cars-1 orange, 2*n_cars zero)
//   out_bf16:    0 -> float32 output, nonzero -> bfloat16 output
//   out:         [n_sims * n_cars][51 + 2 * max_team * 26] float32 or bfloat16 device buffer
ESIM_API int esim_ext_obs(const float* ext_state, const float* prev_action,
                          const int32_t* mirror, const int32_t* gather_idx,
                          int n_sims, int n_cars, int n_blue, int max_team,
                          int out_bf16, void* out, void* stream);

// Single-pass fused configurable 14-term RL reward + team_spirit + zero_sum + optional deterministic block_sums.
//   cur_state:   [n_sims][9 + n_cars * car_stride + 34] float32 device buffer (car_stride = 22 or 42)
//   prev_state:  [n_sims][9 + n_cars * car_stride + 34] float32 device buffer (may be NULL -> treated as cur_state)
//   goal:        [n_sims] int32 device buffer (0 none, 1 blue scored, 2 orange scored)
//   car_stride:  ESIM_V3_CAR_W (22) for standard State or ESIM_V3_CAR_EXT_W (42) for StateExt
//   weights:     host pointer to EsimRewardWeights (16 floats, passed by value into the kernel -> CUDA-graph safe)
//   out_bf16:    0 -> float32 rew_out, nonzero -> bfloat16 rew_out
//   rew_out:     [n_sims][n_cars] float32 or bfloat16 device buffer
//   block_sums:  optional [num_blocks][2][14] float64 device buffer (may be NULL);
//                num_blocks = (n_sims + ESIM_V3_REW_BLOCK_SIZE - 1) / ESIM_V3_REW_BLOCK_SIZE;
//                row 0 = signed sums, row 1 = abs sums of the 14 individual weighted terms.
ESIM_API int esim_configurable_reward(const float* cur_state, const float* prev_state,
                                      const int32_t* goal,
                                      int n_sims, int n_cars, int n_blue, int car_stride,
                                      const EsimRewardWeights* weights,
                                      int out_bf16, void* rew_out, double* block_sums,
                                      void* stream);
