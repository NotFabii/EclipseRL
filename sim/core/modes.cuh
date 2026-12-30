// EclipseRL v3.0 – Extra Modes & Mutators configuration, geometry helpers, and mode-specific mechanics.
// Supports: Soccar, Heatseeker, Hoops, Snowday, Dropshot (140 hex tiles), and Rumble (all 11 powerups).
// All coordinates internally in Bullet units (1 BT = 50 UU) unless suffixed with UU.
#pragma once
#include <cstdint>
#include "vmath.cuh"
#include "consts.cuh"

namespace esim {

// ---------------------------------------------------------------- Mode / Demo / Powerup IDs
enum GameMode : int {
    MODE_SOCCAR     = 0,
    MODE_HEATSEEKER = 1,
    MODE_HOOPS      = 2,
    MODE_SNOWDAY    = 3,
    MODE_DROPSHOT   = 4,
    MODE_RUMBLE     = 5,
    MODE_CUSTOM     = 6,
    N_MODES         = 7
};

// ---------------------------------------------------------------- Custom & Non-Standard Arena Config (v3.1)
constexpr int MAX_CUSTOM_GOALS  = 8;
constexpr int MAX_CUSTOM_SPAWNS = 8;
constexpr int MAX_CUSTOM_PADS   = 34;

struct CustomGoal {
    int32_t scoringTeam;   // 1 = blue scores when ball enters, 2 = orange scores
    int32_t kind;          // 0 = unused, 1 = AABB box [min, max] (UU), 2 = Y-plane (maxY > 0: y > minY + ballR; else y < minY - ballR)
    float minX, minY, minZ;
    float maxX, maxY, maxZ;
};

struct CustomArenaCfg {
    int32_t enabled;       // 1 if loaded as custom arena
    int32_t hasGravity;    // 1 if arena.json specified gravity_z
    float   gravityZ;      // uu/s^2 (default GRAVITY_Z)
    float   extentX;       // uu
    float   extentY;       // uu
    float   ceilingZ;      // uu
    int32_t hasSidePlanes; // 0/1
    int32_t nGoals;        // 0 = fallback to standard Soccar goals
    CustomGoal goals[MAX_CUSTOM_GOALS];
    int32_t nBlueSpawns;   // 0 = fallback to standard spawns
    float   blueSpawns[MAX_CUSTOM_SPAWNS][4];   // x, y, z, yaw (UU, rad)
    int32_t nOrangeSpawns;
    float   orangeSpawns[MAX_CUSTOM_SPAWNS][4]; // x, y, z, yaw (UU, rad)
    int32_t hasBallSpawn;
    float   ballSpawn[3];  // x, y, z (UU)
    int32_t nPads;         // 0 = fallback to standard 34 Soccar pads
    float   padPos[MAX_CUSTOM_PADS][3]; // x, y, z (UU)
    uint8_t padBig[MAX_CUSTOM_PADS];    // 1 = big pad (100 boost, 10s), 0 = small pad (12 boost, 4s)
};

ESIM_HD CustomArenaCfg customArenaCfgDefault()
{
    CustomArenaCfg c{};
    c.enabled = 0;
    c.hasGravity = 0;
    c.gravityZ = GRAVITY_Z;
    c.extentX = ARENA_EXTENT_X;
    c.extentY = ARENA_EXTENT_Y;
    c.ceilingZ = ARENA_HEIGHT;
    c.hasSidePlanes = 1;
    return c;
}

ESIM_HD int customCheckGoal(V3 posBT, float ballRadiusUU, const CustomArenaCfg& cm)
{
    const float x = posBT.x * BT_TO_UU;
    const float y = posBT.y * BT_TO_UU;
    const float z = posBT.z * BT_TO_UU;
    for (int g = 0; g < cm.nGoals; g++) {
        const CustomGoal& cg = cm.goals[g];
        if (cg.kind == 1) {
            if (x >= cg.minX && x <= cg.maxX && y >= cg.minY && y <= cg.maxY && z >= cg.minZ && z <= cg.maxZ)
                return cg.scoringTeam;
        } else if (cg.kind == 2) {
            if (cg.maxY > 0.f) {
                if (y > cg.minY + ballRadiusUU) return cg.scoringTeam;
            } else {
                if (y < cg.minY - ballRadiusUU) return cg.scoringTeam;
            }
        }
    }
    return 0;
}

enum DemoMode : int {
    DEMO_NORMAL     = 0,
    DEMO_ON_CONTACT = 1,
    DEMO_DISABLED   = 2
};

enum RumblePowerup : int {
    PWR_NONE         = 0,
    PWR_SPIKES       = 1,
    PWR_PLUNGER      = 2,
    PWR_HAYMAKER     = 3,
    PWR_BOOT         = 4,
    PWR_MAGNET       = 5,
    PWR_GRAPPLE      = 6,
    PWR_DISRUPTOR    = 7,
    PWR_FREEZER      = 8,
    PWR_POWER_HITTER = 9,
    PWR_SWAPPER      = 10,
    PWR_TORNADO      = 11,
    N_POWERUPS       = 11
};

// ---------------------------------------------------------------- Mode-specific Rocket League constants
// Hoops
constexpr float HOOPS_EXTENT_X         = 2966.f;
constexpr float HOOPS_EXTENT_Y         = 3581.f;
constexpr float HOOPS_HEIGHT           = 1820.f;
constexpr float HOOPS_RIM_Y            = 3232.f;
constexpr float HOOPS_RIM_Z            = 365.f;
constexpr float HOOPS_RIM_RX           = 720.f;
constexpr float HOOPS_RIM_RY           = 349.f;
constexpr float HOOPS_BALL_RADIUS      = 96.3831f;
constexpr float HOOPS_BALL_RESTITUTION = 0.600f;    // measured 0.5999 on real 120 Hz Hoops backboard & floor
constexpr float HOOPS_GOAL_TRIGGER_Z   = 275.f;     // measured <276.2 uu on real 120 Hz Hoops swish
constexpr float HOOPS_KICKOFF_POPUP_VZ = 1000.f;

// Snowday (hockey puck — measured on real 120 Hz Snowday recordings)
constexpr float PUCK_RADIUS            = 118.36543f;// real RL CylinderShape diameter 236.730865 / 2
constexpr float PUCK_HEIGHT            = 66.5f;     // real RL CylinderShape height 66.50
constexpr float PUCK_HALF_H            = 31.05f;    // real RL resting center z = 31.04 uu
constexpr float PUCK_MASS_BT           = 50.f;      // RocketSim / real RL puck mass (vs 30.0 Soccar ball)
constexpr float PUCK_RESTITUTION       = 0.1f;
constexpr float PUCK_FRICTION          = 0.15f;     // matches real flat ice decel (-179 uu/s^2) w/ ground stick
constexpr float PUCK_STICK_ACCEL_UU    = 256.f;     // real RL downward ground-stick accel (-2.13 uu/s per tick)

// Heatseeker (fitted to real 120 Hz Heatseeker recordings)
constexpr float HS_INIT_SPEED          = 2900.f;
constexpr float HS_SPEED_INC           = 85.f;
constexpr float HS_MAX_SPEED           = 4600.f;
constexpr float HS_GOAL_TARGET_Z       = 350.f;
constexpr float HS_BLEND_XY            = 1.30f;     // rad/s-scale horizontal homing blend (full real gravity)
constexpr float HS_BLEND_Z             = 0.65f;     // vertical homing blend (full real gravity)
constexpr float HS_SPEED_ALPHA         = 0.305f;    // per-tick exponential ramp to target speed

// Dropshot (hexagonal arena + 140 hex floor tiles: 70 blue on -Y, 70 orange on +Y)
constexpr int   DS_NUM_TILES           = 140;
constexpr int   DS_SIDE_TILES          = 70;
constexpr float DS_APOTHEM_Y           = 4655.f;    // flat back walls at y = +/- 4655
constexpr float DS_CIRCUM_X            = 5375.f;    // side hexagon vertices at x = +/- 5375, y = 0
constexpr float DS_HEIGHT              = 2020.f;
constexpr float DS_BALL_RADIUS         = 100.2565f;
constexpr float DS_BALL_FRICTION       = 0.245f;    // measured on real 120 Hz SSL Dropshot bounces (394/1604 = 0.246)
constexpr float DS_BOOST_RECHARGE      = 10.f;      // passive boost recharge (boost/s)
constexpr float DS_TILE_DX             = 768.f;     // flat-to-flat hex width (uu)
constexpr float DS_TILE_DY             = 665.10751f;// 768 * sqrt(3)/2 row-to-row center distance (uu)
constexpr float DS_HEX_R               = 443.40501f;// 768 / sqrt(3) circumradius (uu)
constexpr float DS_CHARGE_THRESH_1     = 2500.f;
constexpr float DS_CHARGE_THRESH_2     = 5000.f;

// Rumble (calibrated against 262 real 120 Hz Rocket League recordings)
constexpr float RUMBLE_CHARGE_TIME     = 10.f;
constexpr float RMB_HAYMAKER_RANGE     = 2300.f;    // max activation distance (uu)
constexpr float RMB_HAYMAKER_SPEED     = 8600.f;    // spring travel speed (uu/s, offset 180 uu)
constexpr float RMB_HAYMAKER_BASE_IMP  = 2666.7f;   // static impulse (80,000 / 30 ball mass, uu/s)
constexpr float RMB_HAYMAKER_CAR_SCALE = 0.834f;    // car vel projection along hit dir
constexpr float RMB_HAYMAKER_BALL_SCALE= -0.141f;   // ball vel projection along hit dir
constexpr float RMB_BOOT_RANGE         = 2300.f;    // max activation distance (uu)
constexpr float RMB_BOOT_SPEED         = 7800.f;    // boot travel speed (uu/s, offset 180 uu)
constexpr float RMB_BOOT_IMPULSE       = 2450.f;    // kick impulse magnitude (uu/s, clamped by carMaxSpeed)
constexpr float RMB_BOOT_UP_RATIO      = 0.40f;     // vertical / horizontal kick ratio
constexpr float RMB_PLUNGER_RANGE      = 2300.f;    // max activation distance (uu)
constexpr float RMB_PLUNGER_SPEED      = 8500.f;    // plunger travel speed (uu/s, offset 150 uu)
constexpr float RMB_PLUNGER_PULL       = 2400.f;    // constant pull acceleration toward car (uu/s^2)
constexpr float RMB_PLUNGER_DUR        = 1.30f;     // active pull duration after attach (s)
constexpr float RMB_GRAPPLE_RANGE      = 2300.f;    // max activation distance (uu)
constexpr float RMB_GRAPPLE_SPEED      = 8600.f;    // rope travel speed (uu/s, offset 180 uu)
constexpr float RMB_GRAPPLE_PULL_SPEED = 2300.f;    // reel speed toward ball (CAR_MAX_SPEED, uu/s)
constexpr float RMB_GRAPPLE_DUR        = 1.80f;     // max grapple duration (s)
constexpr float RMB_MAGNET_RANGE       = 1200.f;    // attraction radius (uu)
constexpr float RMB_MAGNET_ACCEL       = 1850.f;    // plateau pull acceleration (uu/s^2)
constexpr float RMB_MAGNET_DUR         = 6.0f;      // active duration (s)
constexpr float RMB_SPIKES_ACTIVE_DUR  = 6.0f;      // unattached spikes duration (s)
constexpr float RMB_SPIKES_CARRY_DUR   = 4.5f;      // carry duration after ball attaches (s)
constexpr float RMB_FREEZER_RANGE      = 2300.f;    // max activation distance (uu)
constexpr float RMB_FREEZER_RAMP_DUR   = 0.50f;     // zero-g linear speed ramp to 0 (s)
constexpr float RMB_FREEZER_HOLD_DUR   = 3.50f;     // solid frozen hold duration (s; 0.50 + 3.50 = 4.00s)
constexpr float RMB_SWAPPER_DELAY      = 0.75f;     // exact 90-tick wind-up before swap (s)
constexpr float RMB_DISRUPTOR_DUR      = 5.0f;      // forced boost duration (s)
constexpr float RMB_POWER_HITTER_DUR   = 10.0f;     // active duration (s)
constexpr float RMB_POWER_HITTER_SCALE = 1.65f;     // total ball-hit dv multiplier (measured 1.62-1.67x)
constexpr float RMB_TORNADO_DUR        = 6.0f;      // active duration (s)
constexpr float RMB_TORNADO_RADIUS     = 400.f;     // vortex horizontal radius (uu)
constexpr float RMB_TORNADO_HEIGHT     = 650.f;     // vortex vertical height above car (uu)

// ---------------------------------------------------------------- Runtime Simulation Config (Mutators + Mode)
struct SimCfg {
    int   mode;             // GameMode (0..5)
    float gravity;          // uu/s^2 (default -650)
    float ballRadius;       // uu (default 91.24999)
    float ballRestitution;  // default 0.6
    float ballFriction;     // default 0.35 (snowday: 0.1)
    float ballMaxSpeed;     // uu/s (default 6000)
    float boostStrength;    // multiplier (default 1.0)
    float boostRecharge;    // boost/s when not boosting (default 0.0; dropshot: 10.0)
    int   infiniteBoost;    // 0/1
    int   demoMode;         // 0=normal, 1=on_contact, 2=disabled
    float carMaxSpeed;      // uu/s (default 2300)
    int   isDefaultSoccar;  // 1 iff exact v2.2.1 Soccar defaults (enables bit-exact fast path)

    ESIM_HD float ballR_BT() const {
        return isDefaultSoccar ? (BALL_RADIUS * UU_TO_BT) : (ballRadius * UU_TO_BT);
    }
    ESIM_HD float ballMassBT() const {
        return (mode == MODE_SNOWDAY) ? PUCK_MASS_BT : BALL_MASS_BT;
    }
    ESIM_HD float ballInvMass() const {
        return (mode == MODE_SNOWDAY) ? (1.f / PUCK_MASS_BT) : (1.f / BALL_MASS_BT);
    }
    ESIM_HD float ballInvI() const {
        if (isDefaultSoccar) return 1.f / (0.4f * BALL_MASS_BT * (BALL_RADIUS * UU_TO_BT) * (BALL_RADIUS * UU_TO_BT));
        const float r = ballRadius * UU_TO_BT;
        const float m = ballMassBT();
        const float k = (mode == MODE_SNOWDAY) ? 0.5f : 0.4f;
        return 1.f / fmaxf(k * m * r * r, 1e-4f);
    }
    ESIM_HD float ballContactThr() const {
        if (isDefaultSoccar) return CONTACT_BREAKING_FRAC * (BALL_RADIUS * UU_TO_BT + 0.08f);
        return CONTACT_BREAKING_FRAC * (ballRadius * UU_TO_BT + 0.08f);
    }
    ESIM_HD float ballRestZ_UU() const {
        if (mode == MODE_SNOWDAY) return PUCK_HALF_H + 0.5f;
        if (isDefaultSoccar) return BALL_REST_Z;
        return ballRadius + 1.90f;
    }
    ESIM_HD float ballRestitutionVal() const {
        return isDefaultSoccar ? BALL_RESTITUTION : ballRestitution;
    }
    ESIM_HD float ballFrictionVal() const {
        return isDefaultSoccar ? BALL_FRICTION : ballFriction;
    }
};

ESIM_HD SimCfg simCfgDefaultSoccar()
{
    SimCfg c;
    c.mode = MODE_SOCCAR;
    c.gravity = GRAVITY_Z;
    c.ballRadius = BALL_RADIUS;
    c.ballRestitution = BALL_RESTITUTION;
    c.ballFriction = BALL_FRICTION;
    c.ballMaxSpeed = BALL_MAX_SPEED;
    c.boostStrength = 1.f;
    c.boostRecharge = 0.f;
    c.infiniteBoost = 0;
    c.demoMode = DEMO_NORMAL;
    c.carMaxSpeed = 2300.f;
    c.isDefaultSoccar = 1;
    return c;
}

ESIM_HD SimCfg simCfgForMode(int mode)
{
    SimCfg c = simCfgDefaultSoccar();
    c.mode = mode;
    if (mode == MODE_HOOPS) {
        c.ballRadius = HOOPS_BALL_RADIUS;
        c.ballRestitution = HOOPS_BALL_RESTITUTION;
        c.isDefaultSoccar = 0;
    } else if (mode == MODE_SNOWDAY) {
        c.ballRadius = PUCK_RADIUS;
        c.ballRestitution = PUCK_RESTITUTION;
        c.ballFriction = PUCK_FRICTION;
        c.isDefaultSoccar = 0;
    } else if (mode == MODE_DROPSHOT) {
        c.ballRadius = DS_BALL_RADIUS;
        c.ballFriction = DS_BALL_FRICTION;
        c.boostRecharge = DS_BOOST_RECHARGE;
        c.isDefaultSoccar = 0;
    } else if (mode != MODE_SOCCAR) {
        c.isDefaultSoccar = 0;
    }
    return c;
}

ESIM_HD void simCfgFinalize(SimCfg& c)
{
    // Clamp parameters to physically safe, NaN-free ranges
    if (!(c.ballRadius > 10.f && c.ballRadius < 500.f)) c.ballRadius = BALL_RADIUS;
    if (!(c.ballRestitution >= 0.f && c.ballRestitution <= 2.f)) c.ballRestitution = BALL_RESTITUTION;
    if (!(c.ballFriction >= 0.f && c.ballFriction <= 5.f)) c.ballFriction = BALL_FRICTION;
    if (!(c.ballMaxSpeed >= 100.f && c.ballMaxSpeed <= 50000.f)) c.ballMaxSpeed = BALL_MAX_SPEED;
    if (!(c.boostStrength >= 0.f && c.boostStrength <= 20.f)) c.boostStrength = 1.f;
    if (!(c.boostRecharge >= 0.f && c.boostRecharge <= 500.f)) c.boostRecharge = 0.f;
    if (!(c.carMaxSpeed >= 100.f && c.carMaxSpeed <= 20000.f)) c.carMaxSpeed = 2300.f;
    if (!(c.gravity >= -10000.f && c.gravity <= 10000.f)) c.gravity = GRAVITY_Z;
    if (c.demoMode < DEMO_NORMAL || c.demoMode > DEMO_DISABLED) c.demoMode = DEMO_NORMAL;
    c.infiniteBoost = c.infiniteBoost ? 1 : 0;
    c.isDefaultSoccar = (c.mode == MODE_SOCCAR &&
                         c.gravity == GRAVITY_Z &&
                         c.ballRadius == BALL_RADIUS &&
                         c.ballRestitution == BALL_RESTITUTION &&
                         c.ballFriction == BALL_FRICTION &&
                         c.ballMaxSpeed == BALL_MAX_SPEED &&
                         c.boostStrength == 1.f &&
                         c.boostRecharge == 0.f &&
                         c.infiniteBoost == 0 &&
                         c.demoMode == DEMO_NORMAL &&
                         c.carMaxSpeed == 2300.f) ? 1 : 0;
}

// ---------------------------------------------------------------- Snowday puck support distance
// Exact cylinder support function along unit normal n (assuming upright puck axis z=(0,0,1)).
ESIM_HD float puckEffRadiusBT(V3 n, float puckR_BT)
{
    const float h = PUCK_HALF_H * UU_TO_BT;
    const float nz = fminf(fabsf(n.z), 1.f);
    const float nxy = sqrtf(fmaxf(0.f, 1.f - nz * nz));
    return h * nz + puckR_BT * nxy;
}

// ---------------------------------------------------------------- Hoops goal detection
// Vertical downward-through-hoop scoring inside the rim ellipse (x/RX)^2 + ((|y|-RIM_Y)/RY)^2 <= 1.
// Returns 0 = no goal, 1 = blue scored (+Y hoop), 2 = orange scored (-Y hoop).
ESIM_HD int hoopsCheckGoal(V3 posBT, V3 velBT)
{
    if (velBT.z >= 0.f) return 0;
    const float x = posBT.x * BT_TO_UU;
    const float y = posBT.y * BT_TO_UU;
    const float z = posBT.z * BT_TO_UU;
    if (z >= HOOPS_GOAL_TRIGGER_Z) return 0;
    const float ex = x / HOOPS_RIM_RX;
    const float ey = (fabsf(y) - HOOPS_RIM_Y) / HOOPS_RIM_RY;
    if (ex * ex + ey * ey <= 1.0f) {
        return y > 0.f ? 1 : 2;
    }
    return 0;
}

// ---------------------------------------------------------------- Dropshot 140 hex tile geometry
// 7 rows per side: 13, 12, 11, 10, 9, 8, 7 = 70 tiles per side (0..69 Blue y<0, 70..139 Orange y>0).
ESIM_HD void dropshotTileCenterUU(int idx, float& cx, float& cy)
{
    constexpr int rowCnt[7]   = {13, 12, 11, 10, 9, 8, 7};
    constexpr int rowStart[7] = {0, 13, 25, 36, 46, 55, 63};
    const int side = idx >= DS_SIDE_TILES ? 1 : 0;
    const int local = idx - side * DS_SIDE_TILES;
    int r = 6;
    for (int k = 0; k < 6; k++) {
        if (local < rowStart[k + 1]) { r = k; break; }
    }
    const int c = local - rowStart[r];
    cx = ((float)c - 0.5f * (float)(rowCnt[r] - 1)) * DS_TILE_DX;
    cy = (side == 0 ? -1.f : 1.f) * ((float)r + 0.5f) * DS_TILE_DY;
}

// Exact O(1) Voronoi hex tile lookup for world point (xUU, yUU). Returns 0..139 or -1 if outside grid.
ESIM_HD int dropshotFindTile(float xUU, float yUU)
{
    constexpr int rowCnt[7]   = {13, 12, 11, 10, 9, 8, 7};
    constexpr int rowStart[7] = {0, 13, 25, 36, 46, 55, 63};
    const int side = yUU >= 0.f ? 1 : 0;
    const float ay = fabsf(yUU);
    int r0 = (int)floorf(ay / DS_TILE_DY);
    if (r0 < 0) r0 = 0;
    if (r0 > 6) r0 = 6;
    int best = -1;
    float bestD2 = (DS_HEX_R * 1.05f) * (DS_HEX_R * 1.05f);
    const int rLo = r0 > 0 ? r0 - 1 : 0;
    const int rHi = r0 < 6 ? r0 + 1 : 6;
    for (int r = rLo; r <= rHi; r++) {
        const int n = rowCnt[r];
        const float cy = (side == 0 ? -1.f : 1.f) * ((float)r + 0.5f) * DS_TILE_DY;
        const float dy = yUU - cy;
        const float cf = xUU / DS_TILE_DX + 0.5f * (float)(n - 1);
        int c0 = (int)rintf(cf);
        const int cLo = c0 - 1 > 0 ? c0 - 1 : 0;
        const int cHi = c0 + 1 < n - 1 ? c0 + 1 : n - 1;
        for (int c = cLo; c <= cHi; c++) {
            const float cx = ((float)c - 0.5f * (float)(n - 1)) * DS_TILE_DX;
            const float dx = xUU - cx;
            const float d2 = dx * dx + dy * dy;
            if (d2 < bestD2) {
                bestD2 = d2;
                best = side * DS_SIDE_TILES + rowStart[r] + c;
            }
        }
    }
    return best;
}

// Damage center tile + ring 1 (charge=1, up to 7 tiles) or ring 2 (charge=2, up to 19 tiles) on the same half.
ESIM_HD void dropshotDamageTiles(uint8_t* tiles, int centerIdx, int charge)
{
    if (centerIdx < 0 || centerIdx >= DS_NUM_TILES) return;
    if (charge <= 0) {
        if (tiles[centerIdx] < 2) tiles[centerIdx]++;
        return;
    }
    float cx0, cy0;
    dropshotTileCenterUU(centerIdx, cx0, cy0);
    const float maxD = (charge == 1) ? (DS_TILE_DX * 1.15f) : (DS_TILE_DX * 2.15f);
    const float maxD2 = maxD * maxD;
    const int base = (centerIdx >= DS_SIDE_TILES) ? DS_SIDE_TILES : 0;
    for (int k = 0; k < DS_SIDE_TILES; k++) {
        const int idx = base + k;
        float cx, cy;
        dropshotTileCenterUU(idx, cx, cy);
        const float dx = cx - cx0, dy = cy - cy0;
        if (dx * dx + dy * dy <= maxD2) {
            if (tiles[idx] < 2) tiles[idx]++;
        }
    }
}

// Check if ball is over a broken tile (damage == 2) so floor contact is skipped and ball falls into the hole.
ESIM_HD bool dropshotOverHole(const uint8_t* tiles, V3 ballPosBT)
{
    if (!tiles) return false;
    const int idx = dropshotFindTile(ballPosBT.x * BT_TO_UU, ballPosBT.y * BT_TO_UU);
    return idx >= 0 && tiles[idx] >= 2;
}

// Dropshot goal detection: ball fell through a broken tile hole below z = -ballRadius.
// Returns 0 = no goal, 1 = blue scored (hole on Orange +Y half), 2 = orange scored (hole on Blue -Y half).
ESIM_HD int dropshotCheckGoal(V3 posBT, float ballRadiusUU)
{
    const float zUU = posBT.z * BT_TO_UU;
    if (zUU < -ballRadiusUU * 0.75f) {
        return posBT.y >= 0.f ? 1 : 2;
    }
    return 0;
}

// ---------------------------------------------------------------- Rumble powerup durations
ESIM_HD float rumbleDuration(int pwr)
{
    switch (pwr) {
        case PWR_SPIKES:       return RMB_SPIKES_ACTIVE_DUR;
        case PWR_PLUNGER:      return RMB_PLUNGER_DUR;
        case PWR_HAYMAKER:     return 0.f;
        case PWR_BOOT:         return 0.f;
        case PWR_MAGNET:       return RMB_MAGNET_DUR;
        case PWR_GRAPPLE:      return RMB_GRAPPLE_DUR;
        case PWR_DISRUPTOR:    return RMB_DISRUPTOR_DUR;
        case PWR_FREEZER:      return RMB_FREEZER_HOLD_DUR;
        case PWR_POWER_HITTER: return RMB_POWER_HITTER_DUR;
        case PWR_SWAPPER:      return RMB_SWAPPER_DELAY;
        case PWR_TORNADO:      return RMB_TORNADO_DUR;
        default:               return 0.f;
    }
}

} // namespace esim
