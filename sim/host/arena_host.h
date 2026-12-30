// EclipseRL sim – builds the arena data on the host (original code, written by Claude).
// Reads the game's collision meshes (RocketSim .cmf format), computes the edge info per mesh (as Bullet does) and builds the
// candidate grid (see core/arena.cuh).
#pragma once
#include <string>
#include <vector>
#include "../core/arena.cuh"
#include "../core/modes.cuh"

namespace esim {

struct GridHost {
    std::vector<uint32_t> cellStart;
    std::vector<uint16_t> cellTris;
    V3 origin;
    float cell;
    int nx, ny, nz;
    GridView view() const
    {
        GridView g;
        g.cellStart = cellStart.data();
        g.cellTris = cellTris.data();
        g.origin = origin;
        g.invCell = 1.f / cell;
        g.nx = nx; g.ny = ny; g.nz = nz;
        return g;
    }
};

struct ArenaHost {
    std::vector<TriData> tris;
    std::vector<TriEdgeInfo> edgeInfo;   // Bullet edge info per triangle
    std::vector<uint8_t> meshOf;   // mesh index per triangle (file order, lexicographic as in RocketSim)
    std::vector<std::vector<int>> bvhOrderOf;   // per mesh: original triangle indices in traversal order
    GridHost ballGrid, carGrid, wheelGrid;
    std::vector<uint32_t> bpCellStart;   // broadphase cells (btRSBroadphase)
    std::vector<uint8_t> bpCellStatics;
    std::vector<V3> staticAabb;          // 2 * N_STATICS
    float ballSafeX = 0.f, ballSafeY = 0.f, ballSafeDiag = 0.f, ballSafeZMax = 0.f;
    float wheelSafeX = 0.f, wheelSafeY = 0.f, wheelSafeDiag = 0.f, wheelSafeZMax = 0.f;
    float extentX = ARENA_EXTENT_X * UU_TO_BT;
    float extentY = ARENA_EXTENT_Y * UU_TO_BT;
    float height = ARENA_HEIGHT * UU_TO_BT;
    int hasSidePlanes = 1;
    CustomArenaCfg customCfg = customArenaCfgDefault();

    // meshDir: folder containing soccar/mesh_*.cmf, or the .cmf files directly
    bool load(const std::string& meshDir, float cellUU = 32.f, float ballRadiusUU = 100.f, float carRadiusUU = 100.f);
    // Mode-aware arena loader: uses .cmf for soccar/hoops/dropshot if present, else generates exact procedural geometry.
    bool loadMode(const std::string& meshDir, int mode, float cellUU = 32.f, float ballRadiusUU = 100.f, float carRadiusUU = 100.f);
    // Custom arena loader: loads any folder of .cmf meshes + optional arena.json metadata.
    bool loadCustom(const std::string& arenaDir, float cellUU = 48.f, float ballRadiusUU = 115.f, float carRadiusUU = 100.f);
    ArenaView view() const
    {
        ArenaView v;
        v.tris = tris.data();
        v.triInfo = edgeInfo.data();
        v.triMesh = meshOf.data();
        v.ballGrid = ballGrid.view();
        v.carGrid = carGrid.view();
        v.wheelGrid = wheelGrid.view();
        v.bpCellStart = bpCellStart.data();
        v.bpCellStatics = bpCellStatics.data();
        v.staticAabb = staticAabb.data();
        v.ballSafeX = ballSafeX; v.ballSafeY = ballSafeY; v.ballSafeDiag = ballSafeDiag; v.ballSafeZMax = ballSafeZMax;
        v.wheelSafeX = wheelSafeX; v.wheelSafeY = wheelSafeY; v.wheelSafeDiag = wheelSafeDiag; v.wheelSafeZMax = wheelSafeZMax;
        v.extentX = extentX; v.extentY = extentY; v.height = height; v.hasSidePlanes = hasSidePlanes;
        return v;
    }
    void printStats() const;
};

} // namespace esim
