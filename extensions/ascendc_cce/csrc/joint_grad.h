#pragma once
#include "cube.h"

namespace cce {

// Keep a whole dZ in L1. One H panel is enough to own both sets of
// output tiles. W and X each stay resident through their full row sweep.
struct JointGrad {
  static constexpr uint32_t D = 128;
  static constexpr uint32_t K = 128;
  // The low 256 KiB holds the slab. The upper 256 KiB is split into
  // W and X slots, each with room for 512 x 128 BF16 elements.
  LocalTensor<BF> z{TPosition::A1, 0, 131072};
  LocalTensor<BF> rhs{TPosition::B1, 262144, 131072};
  LocalTensor<BF> a{TPosition::A2, 0, 32768};
  LocalTensor<BF> b{TPosition::B2, 0, 32768};
  LocalTensor<float> c{TPosition::CO1, 0, D *D};

  __aicore__ static inline bool fits(const Shape &d) {
    return d.seq <= 512 && d.vocab <= 512 && d.seq * d.vocab <= 131072 && d.seq % D == 0 && d.vocab % D == 0 &&
           d.hidden < 65536 && d.hidden % D == 0;
  }

  // dX = dZ @ W (FP32), dW = dZ.T @ X (BF16). Only the L0A load
  // transposes dZ. Each output has a single writer per slab.
  template <bool DW, typename S>
  __aicore__ inline void run(GlobalTensor<BF> r, GlobalTensor<S> dst, uint32_t t, uint32_t j, uint32_t h) {
    const uint32_t rows = DW ? j : t;
    const uint32_t k = DW ? t : j;
    const uint32_t slot = DW ? 1 : 0;
    auto right = rhs[slot * 65536];
    WaitFlag<HardEvent::MTE1_MTE2>(slot);
    Nd2NzParams p{1, (uint16_t)k, D, 0, (uint16_t)h, (uint16_t)k, 1, 0};
    DataCopy(right, r, p);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
    const uint8_t pad[4] = {};
    SetFmatrix(1, k, pad, FmatrixMode::FMATRIX_RIGHT);
    WaitFlag<HardEvent::MTE2_MTE1>(slot);
    for (uint32_t i = 0; i < rows; i += D) {
      for (uint32_t q = 0; q < k; q += K) {
        const uint32_t bank = (q / K) % 2;
        auto l = a[bank * L0_BANK];
        auto rr = b[bank * L0_BANK];
        WaitFlag<HardEvent::M_MTE1>(L0_EVENT + bank);
        LoadData3DParamsV2Pro pa;
        pa.channelSize = j;
        pa.extConfig = loadRect(DW ? q : i, DW ? i : q, DW ? K : D, DW ? D : K);
        pa.enTranspose = DW;
        LoadData(l, z, pa);
        LoadData3DParamsV2Pro pb;
        pb.channelSize = D;
        pb.extConfig = loadRect(q, 0, K, D);
        pb.fMatrixCtrl = true;
        LoadData(rr, right, pb);
        SetFlag<HardEvent::MTE1_M>(bank);
        WaitFlag<HardEvent::MTE1_M>(bank);
        MmadParams mad(D, D, K, q + K == k ? 3 : 2, false, q == 0);
        Mmad(c, l, rr, mad);
        SetFlag<HardEvent::M_MTE1>(L0_EVENT + bank);
      }
      FixpipeParamsV220 params(D, D, D, h, false);
      if constexpr (DW) params.quantPre = QuantMode_t::F322BF16;
      params.unitFlag = 3;
      Fixpipe(dst[i * h], c, params);
    }
    SetFlag<HardEvent::MTE1_MTE2>(slot);
  }

  __aicore__ inline void process(GM_ADDR grad, GM_ADDR x, GM_ADDR w, GM_ADDR dx, GM_ADDR dw, const Shape &d,
                                 uint32_t off) {
    uint32_t t = d.seq, j = d.vocab, h = d.hidden;
    if (GetBlockIdx() * D >= h) return;
    GlobalTensor<BF> dz, hidden, weight, gc;
    GlobalTensor<float> ge;
    dz.SetGlobalBuffer((__gm__ BF *)grad);
    hidden.SetGlobalBuffer((__gm__ BF *)x);
    weight.SetGlobalBuffer((__gm__ BF *)w);
    ge.SetGlobalBuffer((__gm__ float *)dx);
    gc.SetGlobalBuffer((__gm__ BF *)dw);
    ge.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    gc.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    Nd2NzParams p{1, (uint16_t)t, (uint16_t)j, 0, (uint16_t)j, (uint16_t)t, 1, 0};
    DataCopy(z, dz, p);
    SetFlag<HardEvent::MTE2_MTE1>(2);
    const uint8_t pad[4] = {};
    SetFmatrix(1, t, pad, FmatrixMode::FMATRIX_LEFT);
    startBanks();
    WaitFlag<HardEvent::MTE2_MTE1>(2);
    for (uint32_t col = GetBlockIdx() * D; col < h; col += d.groups * D) {
      if (off) SetAtomicAdd<float>();
      run<false>(weight[col], ge[col], t, j, h);
      if (off) SetAtomicNone();
      run<true>(hidden[col], gc[col], t, j, h);
    }
    drainBanks();
  }
};

}  // namespace cce
