#include "common.h"

// ==== The Pixtral ViT (src/vision/pixtral_vit.cpp): Mistral's image tower, in the Mistral 5 Nano checkpoint ====
// Its own steps: RMSNorm, 2D RoPE on adjacent pairs, the SwiGLU product, the 2x2 patch merge and the output rows.
// The GEMMs are the bf16 prefill GEMMs (qrf_f16_*), the attention and bias + activation are vit.metal's. This file
// sorts after vit.metal, whose attention template it instantiates, and like vit.metal it holds base entry points
// only: the guard below is the one cmake/embed_kernels.cmake puts around its BASE_ONLY units.
#ifndef NI_WF_INST

// Head dimension 128 (width 2048 in 16 heads): 18,944 B of static threadgroup memory (kt 10,240 + vs 8,704).
NI_VIT_ATTN(vit_attn_d128_s4, 128, 4, 1)

// ---- RMSNorm ----
struct PvitRmsParams {
  uint rows, D, x_ld, y_ld;
  float eps;
};

// y[r] = half(x[r] / sqrt(mean(x[r]^2) + eps) * w). One simdgroup per row.
[[kernel]] void pvit_rms(const device float* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                         device half* y [[buffer(2)]], constant PvitRmsParams& p [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
  const uint r = tg * nsg + sg;
  if (r >= p.rows) return;
  const device float* xr = x + size_t(r) * p.x_ld;
  float q = 0.0f;
  for (uint i = lane; i < p.D; i += 32) q += xr[i] * xr[i];
  const float rs = metal::precise::rsqrt(simd_sum(q) / float(p.D) + p.eps);
  device half* yr = y + size_t(r) * p.y_ld;
  for (uint i = lane; i < p.D; i += 32) yr[i] = half(xr[i] * rs * float(w[i]));
}

// The same RMSNorm in place, its output kept in fp32 (ln_pre, on the patch embeddings). One simdgroup per row.
[[kernel]] void pvit_rms_f32(device float* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
                             constant PvitRmsParams& p [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint nsg [[simdgroups_per_threadgroup]]) {
  const uint r = tg * nsg + sg;
  if (r >= p.rows) return;
  device float* xr = x + size_t(r) * p.x_ld;
  float q = 0.0f;
  for (uint i = lane; i < p.D; i += 32) q += xr[i] * xr[i];
  const float rs = metal::precise::rsqrt(simd_sum(q) / float(p.D) + p.eps);
  for (uint i = lane; i < p.D; i += 32) xr[i] = xr[i] * rs * float(w[i]);
}

// ---- q / k / v with 2D RoPE ----
// qkv rows (fp32 [rows, 3 * heads * HD], from the GEMM; no bias) -> half Q, K, V [heads][N][HD] at rows r0... RoPE on
// q and k: dims 2j and 2j + 1 rotate together by angle pos * freq[j], pos = the patch's grid row for j < HD/4, its
// column after (the reference's cat(freqs_h, freqs_w) as complex pairs). Patches in row-major order, gw per row.
// Thread = (row, head, pair j < HD/2).
struct PvitRopeParams {
  uint rows, r0, N, heads, HD, gw;
};
[[kernel]] void pvit_qkv_rope(const device float* y [[buffer(0)]], const device float* freq [[buffer(1)]],
                              device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]],
                              constant PvitRopeParams& p [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
  const uint pairs = p.HD / 2, quarter = p.HD / 4;
  const uint j = gid % pairs, h = (gid / pairs) % p.heads, rr = gid / (pairs * p.heads);
  if (rr >= p.rows) return;
  const uint r = p.r0 + rr;
  const float ang = float(j < quarter ? r / p.gw : r % p.gw) * freq[j];
  const float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
  const uint W = p.heads * p.HD, c = h * p.HD + 2 * j;
  const device float* yr = y + size_t(rr) * 3 * W;
  const size_t o = (size_t(h) * p.N + r) * p.HD + 2 * j;
  for (uint m = 0; m < 2; ++m) {  // q, then k
    const float a = yr[m * W + c], b = yr[m * W + c + 1];
    device half* dst = m == 0 ? Q : K;
    dst[o] = half(a * cs - b * sn);
    dst[o + 1] = half(a * sn + b * cs);
  }
  V[o] = half(yr[2 * W + c]);
  V[o + 1] = half(yr[2 * W + c + 1]);
}

// ---- SwiGLU ----
// y rows (fp32 [rows, 2 * I], from the GEMM of w1 stacked on w3) -> out[r][c] = half(silu(w1 x) * w3 x / scale[r]),
// where scale[r] is an exact power of two >= 1 keeping the row within half's range (1.0 when max <= 32768). One
// threadgroup per row; y[r][0..I) is overwritten in place with the unscaled fp32 SwiGLU values.
struct PvitSwigluParams {
  uint rows, I, y_ld, out_ld;
};
NI_INLINE float pvit_silu(float a) {
  return a > -80.0f ? a / (1.0f + metal::precise::exp(-a)) : 0.0f;
}
[[kernel]] void pvit_swiglu(device float* y [[buffer(0)]], device half* out [[buffer(1)]],
                            device float* scale [[buffer(2)]], constant PvitSwigluParams& p [[buffer(3)]],
                            uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint nsg [[simdgroups_per_threadgroup]]) {
  if (r >= p.rows) return;
  threadgroup float smax[32];
  const uint stride = nsg * 32;
  device float* yr = y + size_t(r) * p.y_ld;
  float mx = 0.0f;
  for (uint c = tid; c < p.I; c += stride) {
    const float v = pvit_silu(yr[c]) * yr[p.I + c];
    yr[c] = v;
    mx = max(mx, abs(v));
  }
  mx = simd_max(mx);
  if (lane == 0) smax[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    mx = lane < nsg ? smax[lane] : 0.0f;
    mx = simd_max(mx);
    if (lane == 0) {
      float s = 1.0f, inv = 1.0f;
      if (mx > 32768.0f) {
        const uint e = (as_type<uint>(mx) >> 23) & 0xffu;
        const uint shift = min(e - 141u, 113u);
        s = as_type<float>((127u + shift) << 23);
        inv = as_type<float>((127u - shift) << 23);
      }
      scale[r] = s;
      smax[0] = inv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smax[0];
  device half* orow = out + size_t(r) * p.out_ld;
  for (uint c = tid; c < p.I; c += stride) orow[c] = half(yr[c] * inv);
}

// x[r][c] += y[r][c] * scale[r], undoing pvit_swiglu's per-row power-of-two scale after w2. Thread = (column, row).
struct PvitScaleAddParams {
  uint rows, D, y_ld, x_ld;
};
[[kernel]] void pvit_scale_add(const device float* y [[buffer(0)]], const device float* scale [[buffer(1)]],
                               device float* x [[buffer(2)]], constant PvitScaleAddParams& p [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, r = gid.y;
  if (c >= p.D || r >= p.rows) return;
  x[size_t(r) * p.x_ld + c] += y[size_t(r) * p.y_ld + c] * scale[r];
}

// ---- the patch merger's input ----
// Output row r = token t0 + r = (i, j) of the (rows / 2) x (gw / 2) token grid: the 2x2 patches (2i + ky, 2j + kx) as
// one row of 4 * D, value k = channel * 4 + ky * 2 + kx (the reference's unfold of the patch grid). xn: the patches'
// half rows of D, row-major, gw per row. Thread = (value, row).
struct PvitMergeParams {
  uint D, gw, t0, rows;
};
[[kernel]] void pvit_merge(const device half* xn [[buffer(0)]], device half* out [[buffer(1)]],
                           constant PvitMergeParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (k >= 4 * p.D || r >= p.rows) return;
  const uint t = p.t0 + r, mw = p.gw / 2, c = k / 4, q = k % 4;
  const uint src = (2 * (t / mw) + q / 2) * p.gw + 2 * (t % mw) + q % 2;
  out[size_t(r) * 4 * p.D + k] = xn[size_t(src) * p.D + c];
}

// ---- the embeddings ----
// y rows (fp32, token t0 + r of the token grid, `cols` per row) -> bf16 rows of out, where every image row takes
// cols + 1 rows: its tokens, then its mark's row (which the host writes). Thread = (column, row).
struct PvitOutParams {
  uint rows, D, y_ld, t0, cols;
};
[[kernel]] void pvit_out(const device float* y [[buffer(0)]], device bfloat* out [[buffer(1)]],
                         constant PvitOutParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x, r = gid.y;
  if (c >= p.D || r >= p.rows) return;
  const uint t = p.t0 + r;
  out[size_t(t + t / p.cols) * p.D + c] = bfloat(y[size_t(r) * p.y_ld + c]);
}

#endif  // NI_WF_INST
