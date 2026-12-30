// EclipseRL – C interface of the GPU simulator (loaded from Python via ctypes).
// All buffers passed in are CUDA device pointers owned by the caller (e.g. torch tensors).
#pragma once
#include <stdint.h>

#ifdef _WIN32
#define ESIM_API extern "C" __declspec(dllexport)
#else
#define ESIM_API extern "C" __attribute__((visibility("default")))
#endif

// Layout of one sim in the exported state (floats, Unreal units / seconds / radians):
//   ball:  pos(3) vel(3) angvel(3)                                           -> ESIM_BALL_W
//   car c: pos(3) vel(3) angvel(3) forward(3) up(3)
//          boost(0..100) on_ground has_flip is_demoed team touched supersonic -> ESIM_CAR_W
//   pads:  34 values, 1 = available, 0 = on cooldown                          -> ESIM_PADS_W
#define ESIM_BALL_W 9
#define ESIM_CAR_W 22
// Extended car state (for full RLBot/RocketSim observation parity and exact state replay):
//   0..21:  identical to ESIM_CAR_W
//   22: has_jumped, 23: has_double_jumped, 24: has_flipped, 25: is_flipping, 26: is_jumping,
//   27: air_time_since_jump, 28: jump_time, 29: flip_time, 30: handbrake_val, 31: supersonic_time,
//   32: boosting_time, 33: demo_respawn_timer, 34: world_contact, 35..37: world_contact_normal(3),
//   38: wheel_contacts_mask(0..15), 39..40: flip_rel_torque(2), 41: last_jump
//   pads_ext: 34 continuous cooldowns in seconds (0 = available)
#define ESIM_CAR_EXT_W 42
#define ESIM_PADS_W 34
// Controls per car (floats): throttle steer pitch yaw roll jump boost handbrake
#define ESIM_CTL_W 8

ESIM_API const char* esim_last_error();
ESIM_API int esim_version();

// Loads the Soccar collision meshes (folder with the RocketSim .cmf dumps) and uploads them to the GPU.
ESIM_API void* esim_arena_load(const char* mesh_dir);
ESIM_API void esim_arena_free(void* arena);

// n_cars = 2, 4 or 6 (cars 0..n/2-1 blue, the rest orange). tick_skip = physics ticks per step (120 Hz).
ESIM_API void* esim_create(void* arena, int n_sims, int n_cars, int tick_skip, uint32_t seed);
// Asymmetric mode: n_blue >= 1, n_orange >= 1, n_blue + n_orange <= 6 (cars 0..n_blue-1 blue, rest orange).
ESIM_API void* esim_create_asym(void* arena, int n_sims, int n_blue, int n_orange, int tick_skip, uint32_t seed);
ESIM_API void esim_free(void* env);
ESIM_API int esim_state_width(int n_cars);

// Body preset IDs (Psyonix exact hitboxes):
//   0 = Octane, 1 = Dominus, 2 = Plank, 3 = Breakout, 4 = Hybrid, 5 = Merc
#define ESIM_BODY_OCTANE   0
#define ESIM_BODY_DOMINUS  1
#define ESIM_BODY_PLANK    2
#define ESIM_BODY_BREAKOUT 3
#define ESIM_BODY_HYBRID   4
#define ESIM_BODY_MERC     5

// Random kickoff for every sim with mask[i] != 0 (mask == NULL: all sims).
ESIM_API int esim_reset(void* env, const uint8_t* mask, void* stream);
// Runs tick_skip ticks with fixed controls [n_sims][n_cars][8]. goal[i] is set to 0 (no goal), 1 (blue scored) or
// 2 (orange scored); a sim with a goal is reset to a new kickoff inside the step.
ESIM_API int esim_step(void* env, const float* controls, int32_t* goal, void* stream);
// Like esim_step, but made for training: also ends episodes on time limits and keeps the last state of an episode.
//   done[i]        0 = running, 1 = goal (terminal), 2 = time limit (truncated)
//   final_out      state at the end of the step, before any reset [n_sims][state_width]
//   state_out      state after matches with done != 0 got a new random kickoff; equal to final_out for the others
//   max_ticks      episode length limit, no_touch_ticks: limit without a ball touch (physics ticks, 0 = off)
// A match that scores stands still for the rest of the step. Resets and written states restart both limits.
ESIM_API int esim_transition(void* env, const float* controls, int32_t* goal, uint8_t* done, float* final_out,
                             float* state_out, int max_ticks, int no_touch_ticks, void* stream);
// Flight of the ball without cars, from the ball in state_in [n_sims][state_width]. Writes pos(3) vel(3) angvel(3) after
// 0, 1, ..., n_steps steps of tick_skip ticks to out [n_sims][n_steps + 1][9]. Stops at a goal. Does not change the sims.
ESIM_API int esim_predict_ball(void* env, const float* state_in, float* out, int n_steps, int tick_skip, void* stream);
// Writes the state of all sims to out [n_sims][state_width].
ESIM_API int esim_export(void* env, float* out, void* stream);
// Sets the car body preset (0..5, default Octane=0) for all cars in env.
ESIM_API int esim_set_body(void* env, int body_id);
// Writes arbitrary states [n_sims][state_width] (same layout as esim_export) into sims where mask[i] != 0 (mask == NULL: all sims).
ESIM_API int esim_set_state(void* env, const float* state_in, const uint8_t* mask, void* stream);
// Extended state width/export/set (ESIM_BALL_W + n_cars * ESIM_CAR_EXT_W + ESIM_PADS_W).
ESIM_API int esim_state_ext_width(int n_cars);
ESIM_API int esim_export_ext(void* env, float* out, void* stream);
ESIM_API int esim_set_state_ext(void* env, const float* state_in, const uint8_t* mask, void* stream);
// Latency-aware step/transition: ticks t < latency use prev_controls, t >= latency use controls (single CUDA graph).
ESIM_API int esim_step_latency(void* env, const float* prev_controls, const float* controls, int latency,
                               int32_t* goal, void* stream);
ESIM_API int esim_transition_latency(void* env, const float* prev_controls, const float* controls, int latency,
                                     int32_t* goal, uint8_t* done, float* final_out, float* state_out,
                                     int max_ticks, int no_touch_ticks, void* stream);
// Latency-aware step with FREEZE_ON_GOAL=true (scored arenas freeze, no auto-reset) + fused export_ext in one CUDA graph.
ESIM_API int esim_step_latency_freeze(void* env, const float* prev_controls, const float* controls, int latency,
                                      int32_t* goal, float* ext_out, void* stream);
// Direct-from-SoA ball trajectory prediction for arenas where dirty_mask == NULL or dirty_mask[i] != 0.
// Writes pos(3), vel(3) in UU for steps 1..n_steps (each step = tick_skip ticks) to out [n_sims][n_steps][6].
ESIM_API int esim_predict_ball_live(void* env, const uint8_t* dirty_mask, float* out,
                                    int n_steps, int tick_skip, void* stream);
// Fused discrete PPO policy + entropy + value loss and analytical backward (100% deterministic, zero atomics).
// logits / dlogits: [B][A] (bfloat16 if logits_bf16 != 0 else float32).
// act: [B] int64; logp_old, adv, val, ret, dval: [B] float32; hyper: [4] float32 (clip, vf_coef, ent_coef, max_grad_norm).
// total_b: full minibatch denominator for gradient scaling (<= 0 uses B), allowing L2-cache micro-batching.
// row_losses: [B][4] float32 per-row (pg, vloss, entropy, clipped) for deterministic mean reduction.
ESIM_API int esim_ppo_loss(const void* logits, int logits_bf16, const int64_t* act,
                           const float* logp_old, const float* adv, const float* val, const float* ret,
                           const float* hyper, int B, int A, int total_b,
                           void* dlogits, float* dval, float* row_losses, void* stream);
// Fused discrete action sampling + log-prob from logits [B][A] (bfloat16 if logits_bf16 != 0 else float32).
// u: [B] uniform floats in [0, 1) (if NULL: deterministic argmax). Writes act_out [B] int64 and logp_out [B] float32.
ESIM_API int esim_sample_logits(const void* logits, int logits_bf16, const float* u, int B, int A,
                                int64_t* act_out, float* logp_out, void* stream);
// Fused DefaultObs builder: reads sim state [n_sims][state_width] and prev_action [n_sims][n_cars][8] directly into
// out [n_sims * n_cars][9 + 8 + 34 + 2 * max_team * 19] in a single coalesced pass.
ESIM_API int esim_default_obs(const float* state, const float* prev_action,
                              const int32_t* mirror, const int32_t* gather_idx,
                              int n_sims, int n_cars, int n_blue, int max_team,
                              float* out, void* stream);
// Fused DefaultReward + deterministic per-block term sums (block_size = 256, num_blocks = (n_sims*n_cars + 255) / 256).
// block_sums: [num_blocks][2][5] float64 (row 0 = signed sums, row 1 = abs sums; slots: goal, touch, vel, face, b2g).
ESIM_API int esim_default_reward(const float* final_state, const int32_t* goal,
                                 int n_sims, int n_cars, int n_blue,
                                 float w_goal, float w_touch, float w_vel_to_ball,
                                 float w_ball_to_goal, float w_face_ball,
                                 float* rew_out, double* block_sums, void* stream);
// Fused deterministic RMSNorm forward & backward (BF16 or FP32 x/y/dy/dx, FP32 weight/dweight/inv_rms).
// dw_scratch: [32][D] float32 deterministic partial sums buffer (zero atomics).
ESIM_API int esim_rmsnorm_fwd(const void* x, int is_bf16, const float* weight, float eps,
                              int B, int D, void* y, float* inv_rms, void* stream);
ESIM_API int esim_rmsnorm_bwd(const void* x, const void* dy, int is_bf16, const float* weight,
                              const float* inv_rms, int B, int D,
                              void* dx, float* dw_scratch, float* dw_out, void* stream);

// ---------------------------------------------------------------- EclipseRL v3.0 Extra Modes & Mutators
#define ESIM_MODE_SOCCAR     0
#define ESIM_MODE_HEATSEEKER 1
#define ESIM_MODE_HOOPS      2
#define ESIM_MODE_SNOWDAY    3
#define ESIM_MODE_DROPSHOT   4
#define ESIM_MODE_RUMBLE     5
#define ESIM_MODE_CUSTOM     6

#define ESIM_DEMO_NORMAL     0
#define ESIM_DEMO_ON_CONTACT 1
#define ESIM_DEMO_DISABLED   2

#define ESIM_PWR_NONE         0
#define ESIM_PWR_SPIKES       1
#define ESIM_PWR_PLUNGER      2
#define ESIM_PWR_HAYMAKER     3
#define ESIM_PWR_BOOT         4
#define ESIM_PWR_MAGNET       5
#define ESIM_PWR_GRAPPLE      6
#define ESIM_PWR_DISRUPTOR    7
#define ESIM_PWR_FREEZER      8
#define ESIM_PWR_POWER_HITTER 9
#define ESIM_PWR_SWAPPER      10
#define ESIM_PWR_TORNADO      11

#define ESIM_DROPSHOT_TILES 140

typedef struct EsimMutators {
    float gravity;          // uu/s^2 (default -650.0)
    float ball_radius;      // uu (default 91.24999)
    float ball_restitution; // default 0.6
    float ball_max_speed;   // uu/s (default 6000.0)
    float boost_strength;   // multiplier (default 1.0)
    float boost_recharge;   // boost/sec when not boosting (default 0.0)
    int32_t infinite_boost; // 0 or 1
    int32_t demo_mode;      // 0=normal, 1=on_contact, 2=disabled
    float car_max_speed;    // uu/s (default 2300.0)
} EsimMutators;

// Mode-aware arena loader: loads <mesh_dir>/<mode>/*.cmf if present, else generates exact procedural geometry.
ESIM_API void* esim_arena_load_mode(const char* mesh_dir, int mode);

// Creates a simulator batch with a specific game mode and optional mutators (NULL = mode defaults).
ESIM_API void* esim_create_mode(void* arena, int n_sims, int n_blue, int n_orange, int tick_skip,
                                uint32_t seed, int mode, const EsimMutators* mutators);

// Updates mutators on an existing env (invalidates cached CUDA graphs).
ESIM_API int esim_set_mutators(void* env, const EsimMutators* mutators);

// Registers a persistent GPU buffer [n_sims][n_cars] uint8 for Rumble use_item triggers (NULL = none).
ESIM_API int esim_set_use_item_buf(void* env, const uint8_t* use_item);

// Exports mode-specific state tensors on GPU (any NULL output pointer is skipped).
ESIM_API int esim_export_mode_state(void* env, uint8_t* tiles_out, int32_t* ball_charge_out,
                                    int32_t* target_team_out, int32_t* powerup_out,
                                    float* powerup_timer_out, uint8_t* powerup_active_out,
                                    void* stream);

// Directly sets Dropshot tiles [n_sims][140] uint8, ball_charge [n_sims] int32, and last_team [n_sims] int32.
ESIM_API int esim_set_dropshot_state(void* env, const uint8_t* tiles_in, const int32_t* ball_charge_in,
                                     const int32_t* last_team_in, const uint8_t* mask, void* stream);

// Directly sets Rumble powerup [n_sims][n_cars] int32, timer [n_sims][n_cars] float32, active [n_sims][n_cars] uint8.
ESIM_API int esim_set_rumble_state(void* env, const int32_t* powerup_in, const float* timer_in,
                                   const uint8_t* active_in, const uint8_t* mask, void* stream);

// ---------------------------------------------------------------- EclipseRL v3.1 Custom Maps & Match Clock
// Loads any folder of .cmf collision meshes + optional arena.json (goals, spawns, boost_pads, bounds, gravity_z).
ESIM_API void* esim_arena_load_custom(const char* arena_dir);

// Reads back custom arena metadata (bounds[3] = extent_x, extent_y, ceiling_z in UU; gravity_z; custom boost pads).
// Any output pointer may be NULL.
ESIM_API int esim_arena_get_custom_info(void* arena, float* bounds_out, float* gravity_out, int32_t* has_gravity_out,
                                        int32_t* n_pads_out, float* pad_pos_out, uint8_t* pad_big_out);

// Enables (match_length_s > 0) or disables (<= 0) per-arena regulation clock, 0-second keep-up rule, and sudden-death OT.
ESIM_API int esim_set_match_length(void* env, float match_length_s);

// Exports match clock & score tensors on GPU (any NULL output pointer is skipped).
ESIM_API int esim_export_match_state(void* env, float* time_remaining_out, int32_t* blue_score_out,
                                     int32_t* orange_score_out, uint8_t* is_overtime_out,
                                     uint8_t* match_ended_out, void* stream);

// Directly sets match clock & score tensors on GPU for masked arenas (mask == NULL: all sims).
ESIM_API int esim_set_match_state(void* env, const float* time_remaining_in, const int32_t* blue_score_in,
                                  const int32_t* orange_score_in, const uint8_t* is_overtime_in,
                                  const uint8_t* match_ended_in, const uint8_t* mask, void* stream);
