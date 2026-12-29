#pragma once
#include <stdint.h>
namespace cce {
constexpr uint32_t SCALE_TILE = 8192;
#ifndef CCE_TILE_M
#define CCE_TILE_M 256
#endif
constexpr uint32_t M = CCE_TILE_M;
static_assert(M == 64 || M == 128 || M == 256, "supported M tiles: 64, 128, 256");
constexpr uint32_t N = M == 256 ? 128 : 256;
constexpr uint32_t SLOTS = 2;
constexpr uint32_t PACK_ELEMENTS = 16384;
struct Shape {
  uint32_t seq, hidden, vocab, chunk;
  uint32_t tilesPerChunk, tilesPerBatch, panels, groups;
  uint64_t total, perGroup;
  int64_t ignore;
  uint32_t rowBlocks, cachedCols;
  uint32_t splits, band;
  uint32_t xPitch, wPitch;  // Zero selects the original contiguous operand.
  uint32_t packed;
  // W windows keep global statistics and cache indices. Only the
  // address inside the staged weight buffer is relative to firstCol.
  uint32_t firstSplit, splitCount, firstCol;
  uint32_t firstTile, window;  // Global tile offset and number of staged row tiles.
};

struct ContractPlan {
  uint32_t wide, shift, band;
};

struct ContractTile {
  uint32_t row, panel;
};

// Shared by the kernel and the host coverage checks. A band may end
// early, so use the live row count even when rotating H panels.
#ifdef __CCE_AICORE__
__aicore__
#endif
  inline ContractTile
  contractTile(uint64_t id, uint32_t tilesM, uint32_t tilesH, uint32_t band, uint32_t shift) {
  const uint64_t span = uint64_t(tilesH) * band;
  const uint32_t begin = id / span * band;
  const uint32_t count = tilesM - begin < band ? tilesM - begin : band;
  const uint64_t local = id % span;
  const uint32_t row = local % count;
  uint32_t panel = local / count;
  if (shift) panel = (panel + row * shift) % tilesH;
  if (band > 1 && ((begin / band) & 1)) panel = tilesH - 1 - panel;
  return {begin + row, panel};
}

struct GradPlan {
  uint64_t perGroup;
  ContractPlan dx, dw;
  uint32_t overlapSlabs, recomputeBand, pitch, stageSlabs, nzSlabs, extraGroups, prefixTiles;
  uint32_t dzCapacity, nzGrad;  // Elements per dZ row and full slab layout.
  uint32_t dxWeightRows = 0;    // Aligned W rows that fit after dZ in the future dX.
  uint32_t accPitch = 0;        // Optional FP32 stride, never a logical GEMM dimension.
  uint32_t borrowSlab = 0;      // Last W panel aliases its own future dW output.
};

struct GradShape {
  uint32_t tokens, hidden, vocab, stripe, groups;
  int64_t ignore;
  uint32_t sourceTokens, cachedCols;
  GradPlan plan;
  uint32_t cacheSeq, cacheRows;
};

}  // namespace cce
