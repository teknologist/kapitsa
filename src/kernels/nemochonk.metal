#include "common.h"
#include "nemochonk.h"

kernel void nc_embed(device const int* ids [[buffer(0)]], device const bfloat* table [[buffer(1)]],
                     device bfloat* streams [[buffer(2)]], constant uint& pos [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  uint id = uint(ids[pos + g.y]);
  bfloat v = table[min(id, 262143u) * 3072 + g.x];
  for (uint s = 0; s < 3; ++s) streams[(3 * g.y + s) * 3072 + g.x] = v;
}

// Pixtral rows, including the language model's own row marks. Copy the BF16 bits into each residual stream.
// p = first source row and source stride in BF16 values. The destination starts at the first row in this chunk.
kernel void nc_embed_image(device const ushort* src [[buffer(0)]], device ushort* streams [[buffer(1)]],
                           constant uint2& p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  ushort v = src[size_t(p.x + g.y) * p.y + g.x];
  for (uint s = 0; s < 3; ++s) streams[(3 * g.y + s) * 3072 + g.x] = v;
}

kernel void nc_read(device const bfloat* streams [[buffer(0)]], device const bfloat* read_logit [[buffer(1)]],
                    device const bfloat* norm [[buffer(2)]], device bfloat* x [[buffer(3)]],
                    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  streams += r * 9216;
  float a = sigmoid(float(read_logit[0])), b = sigmoid(float(read_logit[1])), c = sigmoid(float(read_logit[2]));
  float ss = 0, v[12];
  for (uint i = 0; i < 12; ++i) {
    uint d = t + 256 * i;
    v[i] = nc_bf(a * float(streams[d]) + b * float(streams[3072 + d]) + c * float(streams[6144 + d]));
    ss += v[i] * v[i];
  }
  float inv = rsqrt(tg_sum(ss, tmp, t, 256) / 3072.0f + 1e-5f);
  for (uint i = 0; i < 12; ++i) {
    uint d = t + 256 * i;
    x[r * 3072 + d] = bfloat(v[i] * inv * float(norm[d]));
  }
}

kernel void nc_write(device bfloat* streams [[buffer(0)]], device const bfloat* write_logit [[buffer(1)]],
                     device const bfloat* retention [[buffer(2)]], device const bfloat* x [[buffer(3)]],
                     uint2 g [[thread_position_in_grid]]) {
  float update = float(x[g.y * 3072 + g.x]);
  for (uint s = 0; s < 3; ++s) {
    uint i = (3 * g.y + s) * 3072 + g.x;
    float keep = 1.0f - 0.1f * sigmoid(-float(retention[s]));
    streams[i] = bfloat(keep * float(streams[i]) + 2.0f * sigmoid(float(write_logit[s])) * update);
  }
}

// p = input columns, output rows, token count, epilogue (BF16, FP32, squared ReLU, residual add, rounded gate).
kernel void nc_linear(device const bfloat4* w [[buffer(0)]], device const bfloat4* x [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], constant uint4& p [[buffer(3)]],
                      uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  uint row = g.x * 4 + sg, k = p.x / 4, r = g.y * 4;
  float sums[4] = {0, 0, 0, 0};
  uint n = min(4u, p.z - r);
  for (uint i = lane; i < k; i += 32) {
    float4 v = float4(w[row * k + i]);
    for (uint m = 0; m < n; ++m) sums[m] += dot(v, float4(x[(r + m) * k + i]));
  }
  for (uint m = 0; m < n; ++m) {
    float v = simd_sum(sums[m]);
    if (!lane) nc_project(out, (r + m) * p.y + row, v, p.w);
  }
}

// Only the first tile reads or writes history. Other tiles read three preceding unmodified input rows.
kernel void nc_conv(device const bfloat* x [[buffer(0)]], device const bfloat4* weights [[buffer(1)]],
                    device float* state [[buffer(2)]], device bfloat* out [[buffer(3)]],
                    constant uint4& p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
  const uint d = g.x, first = g.y * p.z, end = min(first + p.z, p.y);
  float4 v;
  for (uint i = 0; i < 3; ++i) v[i] = g.y ? float(x[(first - 3 + i) * p.x + d]) : state[d + i * p.x];
  float4 w = float4(weights[d]);
  for (uint i = first * p.x + d; i < p.x * end; i += p.x) {
    v.w = float(x[i]);
    out[i] = bfloat(silu(nc_bf(dot(w, v))));
    v.xyz = v.yzw;
  }
  if (g.y) return;
  for (uint i = 0; i < 3; ++i) state[d + i * p.x] = end == p.y ? v[i] : float(x[(p.y - 3 + i) * p.x + d]);
}

// Two value channels share each normalized key. Decay once per token before the three rank-one updates.
kernel void nc_delta(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                     device const bfloat2* v [[buffer(2)]], device const bfloat* decay [[buffer(3)]],
                     device const bfloat* beta [[buffer(4)]], device const bfloat* a_log [[buffer(5)]],
                     device const bfloat* dt_bias [[buffer(6)]], device float4* state [[buffer(7)]],
                     device bfloat2* out [[buffer(8)]], constant uint& rows [[buffer(9)]],
                     uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  uint d = g * 4 + sg, h = d / 32;
  state += d * 64 + lane;
  float4 a = state[0], b = state[32];
  for (uint r = 0; r < rows; ++r) {
    uint i = r * 24 + h;
    float factor = exp(-exp(float(a_log[h])) * softplus(float(decay[i]) + float(dt_bias[h])));
    a *= factor;
    b *= factor;
    for (uint step = 0; step < 3; ++step) {
      uint j = i * 3 + step;
      float4 key = float4(k[j * 32 + lane]);
      key = float4(bfloat4(key * rsqrt(simd_sum(dot(key, key)) + 1e-6f)));
      float2 delta = (float2(v[j * 32 + d % 32]) - simd_sum(float2(dot(a, key), dot(b, key)))) * sigmoid(float(beta[j]));
      a += delta.x * key;
      b += delta.y * key;
    }
    float4 query = float4(q[i * 32 + lane]);
    query = float4(bfloat4(query * (rsqrt(simd_sum(dot(query, query)) + 1e-6f) * 0.08838834765f)));
    float2 y = simd_sum(float2(dot(a, query), dot(b, query)));
    if (!lane) out[r * 768 + d] = bfloat2(y);
  }
  state[0] = a;
  state[32] = b;
}

// Metal fast math changes the SiLU product at BF16 ties when the gate loads from BF16 storage.
kernel void nc_gate(device bfloat* y [[buffer(0)]], device const float* gate [[buffer(1)]],
                    device const bfloat* w [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint i = 64 * g + lane;
  float a = nc_bf(float(y[i]) * silu(gate[i])), b = nc_bf(float(y[i + 32]) * silu(gate[i + 32]));
  float inv = rsqrt(simd_sum(a * a + b * b) / 64.0f + 1e-5f);
  y[i] = bfloat(a * inv * float(w[i % 1536]));
  y[i + 32] = bfloat(b * inv * float(w[i % 1536 + 32]));
}

kernel void nc_layernorm(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                         device const bfloat* b [[buffer(2)]], device bfloat* out [[buffer(3)]],
                         constant uint& dim [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  float sum = 0, ss = 0;
  x += r * dim;
  const float center = float(x[0]);
  for (uint i = t; i < dim; i += 128) sum += float(x[i]) - center;
  float mean = tg_sum(sum, tmp, t, 128) / float(dim);
  for (uint i = t; i < dim; i += 128) {
    float dx = (float(x[i]) - center) - mean;
    ss += dx * dx;
  }
  float inv = rsqrt(tg_sum(ss, tmp, t, 128) / float(dim) + 1e-6f);
  for (uint i = t; i < dim; i += 128)
    out[r * dim + i] = bfloat(((float(x[i]) - center) - mean) * inv * float(w[i]) + float(b[i]));
}

kernel void nc_score(device const bfloat4* iq [[buffer(0)]], device const bfloat4* ik [[buffer(1)]],
                     device const bfloat* iw [[buffer(2)]], device ushort* score [[buffer(3)]],
                     constant uint2& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint j = g.x * 4 + sg;
  if (j > p.x + g.y) return;
  float4 key = float4(ik[j * 32 + lane]);
  float v = 0;
  for (uint h = g.y * 4; h < g.y * 4 + 4; ++h)
    v += max(0.0f, nc_bf(simd_sum(dot(key, float4(iq[h * 32 + lane]))))) * float(iw[h]);
  if (!lane) score[g.y * p.y + j] = nc_score_key(v);
}

template <typename P>
NI_INLINE float nc_softmax(P prob, threadgroup float* tmp, uint n, uint t) {
  float hi = -INFINITY, den = 0;
  for (uint i = t; i < n; i += 256) hi = max(hi, prob[i]);
  hi = tg_max(hi, tmp, t, 256);
  for (uint i = t; i < n; i += 256) {
    prob[i] = exp(prob[i] - hi);
    den += prob[i];
  }
  return tg_sum(den, tmp, t, 256);
}

// One sparse decode row reuses the indexer's score buffer after selection.
struct NcAttention {
  bfloat4 values[8][2048][8];
  float prob[16][2048];
  float den[16];
};

kernel void nc_qk_gather(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                         device const bfloat4* v [[buffer(2)]], device const uint* indices [[buffer(3)]],
                         device NcAttention& a [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat4 keys[8 * 64];
  uint h = t / 32, lane = t % 32, first = g * 8, i = first + t / 64, c = t % 64;
  uint src = indices[i] * 64 + c;
  float4 q0 = float4(q[h * 64 + lane]), q1 = float4(q[h * 64 + lane + 32]);
  keys[t] = k[src];
  a.values[c / 8][i][c % 8] = v[src];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < 8; ++j) {
    float dotp = simd_sum(dot(q0, float4(keys[j * 64 + lane])) + dot(q1, float4(keys[j * 64 + lane + 32])));
    if (!lane) a.prob[h][first + j] = dotp / 16.0f;
  }
}

kernel void nc_attn_norm(device NcAttention& a [[buffer(0)]], uint h [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  float den = nc_softmax(a.prob[h], tmp, 2048, t);
  if (!t) a.den[h] = den;
}

kernel void nc_ordered_v(device const NcAttention& a [[buffer(0)]], device bfloat* out [[buffer(1)]],
                         uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  float sum = 0;
  {
    #pragma clang fp reassociate(off)
    #pragma clang loop unroll_count(32)
    for (uint i = 0; i < 2048; ++i) sum += a.prob[g.x][i] * float(a.values[g.y][i][t / 4][t % 4]);
  }
  out[g.x * 256 + g.y * 32 + t] = bfloat(sum / a.den[g.x]);
}

kernel void nc_attention(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                         device const bfloat* v [[buffer(2)]], device const uint* indices [[buffer(3)]],
                         device bfloat* out [[buffer(4)]], constant uint& pos [[buffer(5)]],
                         uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float prob[2048], tmp[32];
  uint lane = t % 32, start = (g.y * 16 + g.x) * 64, len = pos + g.y + 1, n = min(len, 2048u);
  indices += g.y * 2048;
  float4 q0 = float4(q[start + lane]), q1 = float4(q[start + lane + 32]);
  for (uint i = t / 32; i < n; i += 8) {
    uint j = len > 2048 ? indices[i] : i;
    float dotp = simd_sum(dot(q0, float4(k[j * 64 + lane])) + dot(q1, float4(k[j * 64 + lane + 32])));
    if (!lane) prob[i] = dotp / 16.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float den = nc_softmax(prob, tmp, n, t);
  float sum = 0;
  {
    // Overlap indirect value loads but accumulate in selection order.
    #pragma clang fp reassociate(off)
    #pragma clang loop unroll_count(64)
    for (uint i = 0; i < n; ++i) sum += prob[i] * float(v[(len > 2048 ? indices[i] : i) * 256 + t]);
  }
  out[start * 4 + t] = bfloat(sum / den);
}

// Four query heads share each indirect KV read without changing the order of either reduction.
kernel void nc_attention_group(device const bfloat4* q [[buffer(0)]], device const bfloat4* k [[buffer(1)]],
                               device const bfloat* v [[buffer(2)]], device const uint* indices [[buffer(3)]],
                               device bfloat* out [[buffer(4)]], constant uint& pos [[buffer(5)]],
                               threadgroup float4* prob [[threadgroup(0)]], uint2 g [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  uint lane = t % 32, start = (g.y * 4 + g.x) * 256, len = pos + g.y + 1, n = min(len, 2048u);
  indices += g.y * 2048;
  float4 query[8];
  for (uint i = 0; i < 8; ++i) query[i] = float4(q[start + lane + i * 32]);
  for (uint i = t / 32; i < n; i += 8) {
    uint j = len > 2048 ? indices[i] : i;
    float4 k0 = float4(k[j * 64 + lane]), k1 = float4(k[j * 64 + lane + 32]), s;
    for (uint h = 0; h < 4; ++h) s[h] = dot(query[2 * h], k0) + dot(query[2 * h + 1], k1);
    s = simd_sum(s);
    if (!lane) prob[i] = s / 16.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The scores occupy all 32 KiB. Hold the first stripe in registers during the reductions.
  threadgroup float* tmp = (threadgroup float*)prob;
  float4 first = t < n ? prob[t] : float4(-INFINITY), hi = first;
  for (uint i = t + 256; i < n; i += 256) hi = max(hi, prob[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h = 0; h < 4; ++h) hi[h] = tg_max(hi[h], tmp, t, 256);
  first = exp(first - hi);
  float4 den = first;
  for (uint i = t + 256; i < n; i += 256) {
    prob[i] = exp(prob[i] - hi);
    den += prob[i];
  }
  for (uint h = 0; h < 4; ++h) den[h] = tg_sum(den[h], tmp, t, 256);
  prob[t] = first;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 sum = 0;
  for (uint i = 0; i < n; ++i) sum += prob[i] * float(v[(len > 2048 ? indices[i] : i) * 256 + t]);
  for (uint h = 0; h < 4; ++h) out[start * 4 + 256 * h + t] = bfloat(sum[h] / den[h]);
}

// Bias changes the selected experts but never their mixture coefficients.
kernel void nc_route(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                     device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                     uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  threadgroup uint winners[16];
  threadgroup float selected[10];
  float score = sigmoid(logits[r * 512 + t]), key = score + bias[t];
  for (uint i = 0; i < 10; ++i) {
    float best = tg_max(key, tmp, t, 512);
    uint winner = simd_min(key == best ? t : 512u);
    if (t % 32 == 0) winners[t / 32] = winner;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    winner = simd_min(t % 32 < 16 ? winners[t % 32] : 512u);
    if (t == winner) {
      ids[r * 10 + i] = t;
      selected[i] = score;
      key = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t < 32) {
    float w = t < 10 ? selected[t] : 0.0f;
    float total = simd_sum(w);
    if (t < 10) weights[r * 10 + t] = (w / total) * 3.16f;
  }
}

// Four little-endian E2M1 nibbles per ushort; one shared E8M0 exponent for every 32 columns.
kernel void nc_expert(device const uchar* arena0 [[buffer(0)]], device const uchar* arena1 [[buffer(1)]],
                      device const uint* slots [[buffer(2)]], device const uint* ids [[buffer(3)]],
                      device const bfloat4* x [[buffer(4)]], device bfloat* out [[buffer(5)]],
                      constant uint& cols [[buffer(6)]],
                      uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint row = (g.x * 4 + sg) * 4, n = cols == 768 ? 4096 : 768;
  device const uchar* plane = nc_plane(arena0, arena1, slots[ids[g.y]], cols);
  device const ushort* w = (device const ushort*)plane;
  device const uchar* scales = plane + nc_packed;
  uint input = (cols == 768 ? g.y / 10 : g.y) * (cols / 4);
  float sums[4] = {};
  {
    #pragma clang fp reassociate(off)
    #pragma clang loop unroll_count(2)
    for (uint k = lane; k < cols / 4; k += 32) {
      float4 x0 = float4(x[input + k]);
      for (uint j = 0; j < 4; ++j) {
        uint off = (row + j) * (cols / 4) + k;
        uint u = w[off];
        float4 v = float4(nc_e2m1[u & 15], nc_e2m1[(u >> 4) & 15], nc_e2m1[(u >> 8) & 15], nc_e2m1[u >> 12]);
        float scale = as_type<float>(uint(scales[off / 8]) << 23);
        sums[j] += dot(v, x0) * scale;
      }
    }
  }
  for (uint j = 0; j < 4; ++j) {
    float sum = nc_bf(simd_sum(sums[j]));
    if (!lane) out[g.y * n + row + j] = cols == 768 ? nc_relu2(sum) : bfloat(sum);
  }
}

kernel void nc_combine(device const bfloat* x [[buffer(0)]], device const float* weights [[buffer(1)]],
                       device const bfloat* norm [[buffer(2)]], device bfloat* out [[buffer(3)]],
                       uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[32];
  float ss = 0, v[3] = {0, 0, 0};
  for (uint i = r * 10; i < r * 10 + 10; ++i)
    for (uint j = 0; j < 3; ++j) v[j] += weights[i] * float(x[i * 768 + t + j * 256]);
  for (uint j = 0; j < 3; ++j) {
    v[j] = nc_bf(v[j]);
    ss += v[j] * v[j];
  }
  float inv = rsqrt(tg_sum(ss, tmp, t, 256) / 768.0f + 1e-5f);
  for (uint j = 0; j < 3; ++j) {
    uint i = t + j * 256;
    out[r * 768 + i] = bfloat(v[j] * inv * float(norm[i]));
  }
}
