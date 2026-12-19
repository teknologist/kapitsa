#include "common.h"
#include "nemochonk.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// K is a multiple of 32. Each K step consumes one MXFP4 scale group per weight row.
template <uint BM, bool EXPERT>
NI_INLINE void nct_tile(device const uchar* w, device const bfloat* x, device bfloat* out, uint K, uint N,
                        uint mode, uint first, uint end, uint col, device const uint* gather, device const uint* scatter,
                        uint tid, uint sg, threadgroup bfloat* xs, threadgroup bfloat* ws) {
  constexpr uint SM = BM / 2, SN = 32, BK = 32, BN = 64;
  const uint sm = sg / 2, sn = sg % 2;
  constexpr auto desc = matmul2d_descriptor(SM, SN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using tile = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
  auto a0 = tile(xs + sm * SM * BK, dextents<int32_t, 2>(BK, SM));
  auto a1 = tile(xs + (BM + sm * SM) * BK, dextents<int32_t, 2>(BK, SM));
  auto b0 = tile(ws + sn * SN * BK, dextents<int32_t, 2>(BK, SN));
  auto b1 = tile(ws + (BN + sn * SN) * BK, dextents<int32_t, 2>(BK, SN));
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  _Pragma("clang loop unroll(full)")
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

  constexpr uint loads = BM / 32;
  uint input[loads];
  uint4 xv[loads], wa, wb;
  uint2 packed;
  float scale;
  _Pragma("clang loop unroll(full)")
  for (uint i = 0; i < loads; ++i) {
    uint r = first + i * 32 + tid / 4;
    input[i] = r < end ? (gather ? gather[r] : r) * K + (tid % 4) * 8 : 0xffffffffu;
  }
  const uint wn = col + tid / 2;
  auto load = [&](uint k) {
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < loads; ++i) {
      xv[i] = input[i] == 0xffffffffu ? uint4(0) : *(device const uint4*)(x + input[i] + k);
    }
    const uint off = wn * K + k + (tid % 2) * 16;
    if (EXPERT) {
      packed = *(device const uint2*)(w + off / 2);
      scale = as_type<float>(uint(w[nc_packed + off / 32]) << 23);
    } else {
      device const uint4* src = (device const uint4*)(w + off * 2);
      wa = src[0];
      wb = src[1];
    }
  };
  auto stage = [&](uint bank) {
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < loads; ++i)
      *(threadgroup uint4*)(xs + bank * BM * BK + (tid + 128 * i) * 8) = xv[i];
    threadgroup bfloat* dst = ws + bank * BN * BK + tid * 16;
    if (EXPERT) {
      _Pragma("clang loop unroll(full)")
      for (uint i = 0; i < 4; ++i) {
        uint v = packed[i / 2] >> ((i % 2) * 16);
        float4 f = float4(nc_e2m1[v & 15], nc_e2m1[(v >> 4) & 15], nc_e2m1[(v >> 8) & 15], nc_e2m1[(v >> 12) & 15]);
        *(threadgroup bfloat4*)(dst + i * 4) = bfloat4(f * scale);
      }
    } else {
      *(threadgroup uint4*)dst = wa;
      *(threadgroup uint4*)(dst + 8) = wb;
    }
  };
  load(0);
  stage(0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < K; k += BK) {
    if (k + BK < K) load(k + BK);
    if (first + sm * SM < end) {
      if (k & BK) op.run(a1, b1, acc);
      else op.run(a0, b0, acc);
    }
    if (k + BK < K) stage(1 - ((k / BK) & 1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)")
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto ix = acc.get_multidimensional_index(i);
    const uint r = first + sm * SM + ix[1];
    if (r >= end) continue;
    const uint dst = scatter ? scatter[r] : r;
    const uint off = dst * N + col + sn * SN + ix[0];
    nc_project(out, off, acc[i], mode);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_linear_t(device const uchar* w [[buffer(0)]], device const bfloat* x [[buffer(1)]],
                 device bfloat* y [[buffer(2)]], constant uint4& p [[buffer(3)]],
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat xs[2 * 64 * 32], ws[2 * 64 * 32];
  nct_tile<64, false>(w, x, y, p.x, p.y, p.w, g.y * 64, p.z, g.x * 64, nullptr, nullptr, tid, sg, xs, ws);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void nc_expert_t(device const uchar* a [[buffer(0)]], device const uchar* b [[buffer(1)]],
                 device const uint* slots [[buffer(2)]], device const uint* tiles [[buffer(3)]],
                 device const uint* count [[buffer(4)]], device const uint* map [[buffer(5)]],
                 device const bfloat* x [[buffer(6)]], device bfloat* y [[buffer(7)]], constant uint& cols [[buffer(8)]],
                 uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
  if (g.y >= count[0]) return;
  threadgroup bfloat xs[2 * 64 * 32], ws[2 * 64 * 32];
  tiles += g.y * 3;
  device const uchar* w = nc_plane(a, b, slots[tiles[0]], cols);
  const bool up = cols == 768;
  nct_tile<64, true>(w, x, y, cols, up ? 4096 : 768, up ? 2 : 0, tiles[1], tiles[2], g.x * 64,
                     up ? map : nullptr, up ? nullptr : map, tid, sg, xs, ws);
}

// One simdgroup reuses a tile of index keys for all four heads of 16 queries.
[[kernel, max_total_threads_per_threadgroup(32)]]
void nc_score_t(device const bfloat4* iq [[buffer(0)]], device const bfloat4* ik [[buffer(1)]],
                device const bfloat* iw [[buffer(2)]], device ushort* score [[buffer(3)]],
                constant uint4& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]]) {
  const uint row = g.y * 16, col = g.x * 32;
  if (col >= p.x + min(row + 16, p.z)) return;
  threadgroup bfloat4 keys[32 * 32], queries[16 * 32];
  constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  using tile = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
  auto k = tile((threadgroup bfloat*)keys, dextents<int32_t, 2>(128, 32));
  auto q = tile((threadgroup bfloat*)queries, dextents<int32_t, 2>(128, 16));
  auto acc = op.get_destination_cooperative_tensor<decltype(q), decltype(k), float>();
  float sums[16] = {};
  for (uint j = 0; j < 32; ++j)
    keys[j * 32 + lane] = ik[min(col + j, p.x + p.z - 1) * 32 + lane];
  for (uint h = 0; h < 4; ++h) {
    for (uint i = 0; i < 16; ++i)
      queries[i * 32 + lane] = iq[(min(row + i, p.z - 1) * 4 + h) * 32 + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    op.run(q, k, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
      const uint r = min(row + acc.get_multidimensional_index(i)[1], p.z - 1);
      sums[i] += max(0.0f, nc_bf(acc[i])) * float(iw[r * 4 + h]);
    }
  }
  _Pragma("clang loop unroll(full)")
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    const auto ix = acc.get_multidimensional_index(i);
    const uint r = row + ix[1], j = col + ix[0];
    if (r >= p.z || j > p.x + r) continue;
    score[r * p.y + j] = nc_score_key(sums[i]);
  }
}
