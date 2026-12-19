// MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1 build/nemochonk_check
// build/nemochonk_check MODEL_DIR also tests greedy decoding with a streamed expert store.
#include "bench/bench.h"
#include "engine/engine.h"
#include "metal/gpu.h"
#include "model/kparams.h"
#include "model/nemochonk.h"
#include "util/bf16.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>

namespace ni {
extern const char* const kNemoChonkTensorSource;
}
using namespace ni;

int main(int argc, char** argv) {
  bench::GpuLock lock;
  if (!bench::GpuLock::held_by_caller() && !lock.acquire()) return 2;
  Gpu::AllocationScope scope;
  auto& gpu = Gpu::get();
  auto buf = [&](size_t n) {
    auto b = gpu.alloc(n * 4);
    std::memset(b.ptr(), 0, b.size);
    return b;
  };
  int errors = 0;
  auto check = [&](const char* label, float got, float want) {
    const bool ok = std::abs(got - want) < 1e-5f;
    std::printf("%s %s: %g (expected %g)\n", ok ? "PASS" : "FAIL", label, got, want);
    errors += !ok;
  };
  auto e = gpu.begin();
  auto use = [&](const char* name, std::initializer_list<Buffer> buffers) {
    e->use(gpu.pipeline(name));
    int i = 0;
    for (auto& b : buffers) e->buf(i++, b);
  };
  auto bf = [&](size_t n) { return buf((n + 1) / 2); };
  auto embed = bf(3072), streams = bf(3 * 3072), id = buf(1), factors = bf(3), norm = bf(3072);
  auto linear = bf(4 * 3072), proj = buf(4), input = bf(3072), ln = bf(3072), zeros = buf(3072);
  for (int i = 0; i < 3072; ++i) {
    embed.as<uint16_t>()[i] = f32_to_bf16(2);
    norm.as<uint16_t>()[i] = f32_to_bf16(1);
    linear.as<uint16_t>()[i] = f32_to_bf16(1);
  }
  use("nc_embed", {id, embed, streams});
  e->val(3, 0);
  e->dispatch(12, 1, 1, 256);
  use("nc_read", {streams, factors, norm, input});
  e->dispatch(1, 1, 1, 256);
  use("nc_linear", {linear, input, proj});
  const int dims[] = {3072, 4, 1, 1};
  e->val(3, dims);
  e->dispatch(1, 1, 1, 128);
  use("nc_write", {streams, factors, factors, input});
  e->dispatch(12, 1, 1, 256);
  use("nc_layernorm", {input, norm, zeros, ln});
  e->val(4, 3072);
  e->dispatch(1, 1, 1, 128);
  auto q = bf(2 * 3072), k = bf(2 * 9216), v = bf(2 * 4608), hist = buf(3 * 3072), taps = bf(3072 * 4);
  auto decay = bf(48), beta = bf(144), b16 = bf(3072), state = buf(1536 * 128), out = bf(2 * 1536);
  q.as<uint16_t>()[0] = f32_to_bf16(1);
  taps.as<uint16_t>()[2] = taps.as<uint16_t>()[3] = f32_to_bf16(1);
  for (int r = 0; r < 2; ++r)
    for (int s = 0; s < 3; ++s) {
      k.as<uint16_t>()[9216 * r + 128 * s] = f32_to_bf16(1);
      v.as<uint16_t>()[4608 * r + 64 * s] = f32_to_bf16(1);
      v.as<uint16_t>()[4608 * r + 64 * s + 1] = f32_to_bf16(-2);
    }
  auto conv_q = bf(2 * 3072);
  use("nc_conv", {q, taps, hist, conv_q});
  const int conv[] = {3072, 2, NemoChonk::kSmallTile, 0};
  e->val(4, conv);
  e->dispatch(12, 1, 1, 256);
  use("nc_delta", {conv_q, k, v, decay, beta, b16, b16, state, out});
  e->val(9, 2);
  e->dispatch(192, 1, 1, 128);
  auto gated = bf(1536), gate = buf(1536);
  for (int i = 0; i < 1536; ++i) {
    gated.as<uint16_t>()[i] = f32_to_bf16(1);
    gate.as<float>()[i] = 1;
  }
  use("nc_gate", {gated, gate, norm});
  e->dispatch(24, 1, 1, 32);
  auto logits = buf(512), bias = buf(512), ids = buf(10), weights = buf(10);
  bias.as<float>()[1] = 5;
  logits.as<float>()[4] = 2;
  use("nc_route", {logits, bias, ids, weights});
  e->dispatch(1, 1, 1, 512);
  constexpr size_t packed = 4096 * 768 / 2, plane = packed + packed / 16;
  auto arena = buf((16384 + 2 * plane) / 4), slots = buf(512), x = bf(768), y = bf(4096), down = bf(768);
  slots.as<uint32_t>()[1] = (1u << 28) | 1;
  // Expert 1 in arena 1, page 1: low nibble +1, high nibble -2, scale 1/2.
  auto* p = arena.as<uint8_t>() + 16384;
  p[0] = 0xc2;
  p[packed] = 126;
  p[plane] = 0x04;
  p[plane + packed] = 127;
  p[4095 * 384 + 1] = 0x02;
  p[packed + 4095 * 24] = 127;
  p[plane + 3 * 2048 + 2047] = 0xc0;
  p[plane + packed + 3 * 128 + 127] = 127;
  x.as<uint16_t>()[0] = f32_to_bf16(4);
  x.as<uint16_t>()[1] = f32_to_bf16(1);
  x.as<uint16_t>()[2] = f32_to_bf16(1);
  use("nc_expert", {zeros, arena, slots, ids, x, y});
  e->val(6, 768);
  e->dispatch(4096 / 16, 1, 1, 128);
  use("nc_expert", {zeros, arena, slots, ids, y, down});
  e->val(6, 4096);
  e->dispatch(768 / 16, 1, 1, 128);
  auto routed = bf(7680), combined = bf(768);
  for (int i = 0; i < 768; ++i) routed.as<uint16_t>()[i] = f32_to_bf16(-1);
  use("nc_combine", {routed, weights, norm, combined});
  e->dispatch(1, 1, 1, 256);
  auto iq = bf(512), ik = bf(2049 * 128), iw = bf(4), scores = buf(1025), picks = buf(2048), count = buf(1);
  auto keys = bf(2049 * 256), values = bf(2049 * 256), att = bf(4096);
  iq.as<uint16_t>()[0] = f32_to_bf16(1);
  iw.as<uint16_t>()[0] = f32_to_bf16(-1);
  iq.as<uint16_t>()[129] = f32_to_bf16(1);
  iw.as<uint16_t>()[1] = f32_to_bf16(1);
  ik.as<uint16_t>()[0] = ik.as<uint16_t>()[128] = f32_to_bf16(3);
  ik.as<uint16_t>()[129] = f32_to_bf16(1.f / 1024);
  values.as<uint16_t>()[256] = f32_to_bf16(4096);
  values.as<uint16_t>()[2048 * 256] = f32_to_bf16(2048);
  use("nc_score", {iq, ik, iw, scores});
  const int span[] = {2048, 2049};
  e->val(4, span);
  e->dispatch(513, 1, 1, 128);
  use("nc_select", {scores, picks, count});
  const int select[] = {1, 4, 128, 2048, 1, 2048, 2049, 2048};
  e->val(3, select);
  e->dispatch(1, 1, 1, 1024);
  use("nc_attention", {q, keys, values, picks, att});
  e->val(5, 2048);
  e->dispatch(16, 1, 1, 256);
  e->commit_and_wait();
  check("wide residual: normalized read into FP32 projection", proj.as<float>()[0], 3072);
  check("wide residual: discount the third stream", bf16_to_f32(streams.as<uint16_t>()[9215]), 2.90625f);
  {
    // Chunk [10, 16) starts inside one image and ends inside another. Row 12 is ordinary text.
    constexpr int D = 3072, ld = D + 4;
    auto left = bf(5 * ld), right = bf(4 * D), mixed = bf(6 * 3 * D), text = buf(16);
    for (int i = 0; i < 5 * ld; ++i) left.as<uint16_t>()[i] = uint16_t(i + 1);
    for (int i = 0; i < 4 * D; ++i) right.as<uint16_t>()[i] = uint16_t(i + 20000);
    const std::vector<vision::EmbedRun> runs{{8, 4, left, 1, ld}, {13, 4, right, 0, 0}};
    e = gpu.begin_grouped();
    use("nc_embed", {text, embed, mixed});
    e->val(3, 10);
    e->dispatch(D / 256, 6, 1, 256);
    NemoChonk::encode_image_rows(*e, runs, 10, 6, mixed);
    e->commit_and_wait();
    int bad = 0;
    for (int row = 0; row < 6; ++row) {
      const auto* want = row < 2 ? left.as<uint16_t>() + (row + 3) * ld
                        : row == 2 ? embed.as<uint16_t>() : right.as<uint16_t>() + (row - 3) * D;
      for (int s = 0; s < 3; ++s)
        bad += std::memcmp(mixed.as<uint16_t>() + (3 * row + s) * D, want, D * sizeof(uint16_t)) != 0;
    }
    check("Pixtral: clipped image rows and intervening text in all three BF16 streams", bad, 0);
  }
  check("indexer: subtract the mean", bf16_to_f32(ln.as<uint16_t>()[0]), 0);
  check("GDP: normalize each gated value head", bf16_to_f32(gated.as<uint16_t>()[1535]), 1);
  check("MoE: combine then normalize latent", bf16_to_f32(combined.as<uint16_t>()[767]), -1);
  check("GDP: prior token in convolution", bf16_to_f32(conv_q.as<uint16_t>()[3072]), 0.73046875f);
  check("GDP: three updates before readout", bf16_to_f32(out.as<uint16_t>()[0]), 0.0771484375f);
  check("GDP: second token decays once", state.as<float>()[0], 0.9296875f);
  check("GDP: independent adjacent value channel", state.as<float>()[128], -1.859375f);
  check("router selection uses bias", ids.as<int>()[0], 1);
  check("router coefficient excludes bias, normalizes, and scales by 3.16", weights.as<float>()[0], 0.2936368f);
  check("MXFP4 expert stride, nibble order and E8M0 scale", bf16_to_f32(y.as<uint16_t>()[0]), 1);
  check("MXFP4: second projection in the same slot", bf16_to_f32(down.as<uint16_t>()[0]), 2);
  check("MXFP4: final expansion row contributes to the fourth down row", bf16_to_f32(down.as<uint16_t>()[3]), -2);
  check("DSA: scaled BF16 indexer score", bf16_to_f32(uint16_t(~scores.as<uint16_t>()[0])), -0.1328125f);
  check("DSA: retain the earlier BF16 tie and position 2048", bf16_to_f32(att.as<uint16_t>()[0]), 1);
  {
    std::mt19937 gen(37);
    std::uniform_real_distribution<float> rand(-1, 1);
    for (auto& b : {q, keys, values})
      for (size_t i = 0; i < b.size / 2; ++i) b.as<uint16_t>()[i] = f32_to_bf16(rand(gen));
    auto scratch = buf(524288), staged = bf(4096);
    e = gpu.begin_grouped();
    use("nc_attention", {q, keys, values, picks, att});
    e->val(5, 2048);
    e->dispatch(16, 1, 1, 256);
    use("nc_qk_gather", {q, keys, values, picks, scratch});
    e->dispatch(256, 1, 1, 512);
    use("nc_attn_norm", {scratch});
    e->dispatch(16, 1, 1, 256);
    use("nc_ordered_v", {scratch, staged});
    e->dispatch(16, 8, 1, 32);
    e->commit_and_wait();
    check("DSA: sparse decode preserves ordered attention", std::memcmp(att.ptr(), staged.ptr(), att.size), 0);
  }
  if (NemoChonk::max_chunk() > NemoChonk::kSmallTile) {
    gpu.compile_extra("NemoChonk tensor", kNemoChonkTensorSource, true);
    constexpr int M = 65, N = 128, K = 768;
    constexpr int Q = 33, L = 65;
    auto qa = bf(Q * 512), ka = bf(L * 128), wa = bf(Q * 4);
    auto old_scores = buf((Q * L + 1) / 2), new_scores = buf((Q * L + 1) / 2);
    for (int j = 0; j < L; ++j) ka.as<uint16_t>()[j * 128 + (j % 128)] = f32_to_bf16(j + 1);
    for (int i = 0; i < Q * 4; ++i) {
      wa.as<uint16_t>()[i] = f32_to_bf16(i % 2 ? -0.5f : 1);
      for (int j = 0; j < 128; ++j) qa.as<uint16_t>()[i * 128 + j] = f32_to_bf16((i + j) % 7 - 2);
    }
    auto a = bf(M * K), b = bf(N * K), ref = buf(M * N), got = buf(M * N), residual = bf(M * N);
    std::mt19937 gen(37);
    std::uniform_real_distribution<float> rand(0.01f, 0.5f);
    for (int i = 0; i < M * K; ++i) a.as<uint16_t>()[i] = f32_to_bf16(rand(gen));
    for (int i = 0; i < N * K; ++i) b.as<uint16_t>()[i] = f32_to_bf16(rand(gen));
    for (int i = 0; i < M * N; ++i) residual.as<uint16_t>()[i] = f32_to_bf16(3);
    const int fp[] = {K, N, M, 1}, add[] = {K, N, M, 3}, kv[] = {K, N, M, 0};
    for (int i = 0; i < 4096; ++i) q.as<uint16_t>()[i] = f32_to_bf16(rand(gen) - 0.25f);
    for (int i = 0; i < 2049 * 256; ++i) {
      keys.as<uint16_t>()[i] = f32_to_bf16(rand(gen) - 0.25f);
      values.as<uint16_t>()[i] = f32_to_bf16(rand(gen) - 0.25f);
    }
    auto grouped = bf(4096);
    for (int pos : {42, 2046, 2047, 2048}) {
      e = gpu.begin();
      use("nc_attention", {q, keys, values, picks, att});
      e->val(5, pos);
      e->dispatch(16, 1, 1, 256);
      use("nc_attention_group", {q, keys, values, picks, grouped});
      e->val(5, pos);
      e->tgmem(0, 2048 * 4 * sizeof(float));
      e->dispatch(4, 1, 1, 256);
      e->commit_and_wait();
      check("DSA: grouped query heads", std::memcmp(att.ptr(), grouped.ptr(), att.size), 0);
    }
    e = gpu.begin();
    auto serial = bf(M * K), sliced = bf(M * K), hist0 = buf(3 * K), hist1 = buf(3 * K);
    for (int i = 0; i < 4 * K; ++i) taps.as<uint16_t>()[i] = f32_to_bf16(rand(gen));
    for (int block : {M, NemoChonk::kSmallTile}) {
      use("nc_conv", {a, taps, block == M ? hist0 : hist1, block == M ? serial : sliced});
      const int shape[] = {K, M, block, 0};
      e->val(4, shape);
      e->dispatch(K / 256, (M + block - 1) / block, 1, 256);
    }
    const int dsa[] = {L - Q, L, Q, 0};
    use("nc_score", {qa, ka, wa, old_scores});
    e->val(4, dsa);
    e->dispatch((L + 3) / 4, Q, 1, 128);
    use("nc_score_t", {qa, ka, wa, new_scores});
    e->val(4, dsa);
    e->dispatch((L + 31) / 32, (Q + 15) / 16, 1, 32);
    use("nc_linear", {b, a, ref});
    e->val(3, fp);
    e->dispatch(N / 4, (M + 3) / 4, 1, 128);
    use("nc_linear_t", {b, a, got});
    e->val(3, fp);
    e->dispatch(N / 64, (M + 63) / 64, 1, 128);
    auto cache = bf(M * N), intermediate = bf(M * N), activated = bf(M * N);
    const int up[] = {K, N, M, 2};
    use("nc_linear", {b, a, activated});
    e->val(3, up);
    e->dispatch(N / 4, (M + 3) / 4, 1, 128);
    use("nc_linear_t", {b, a, intermediate});
    e->val(3, up);
    e->dispatch(N / 64, (M + 63) / 64, 1, 128);
    use("nc_linear_t", {b, a, cache});
    e->val(3, kv);
    e->dispatch(N / 64, (M + 63) / 64, 1, 128);
    auto gate_input = buf(M * N);
    const int gate_mode[] = {K, N, M, 4};
    use("nc_linear_t", {b, a, gate_input});
    e->val(3, gate_mode);
    e->dispatch(N / 64, (M + 63) / 64, 1, 128);
    use("nc_linear_t", {b, a, residual});
    e->val(3, add);
    e->dispatch(N / 64, (M + 63) / 64, 1, 128);

    constexpr int R = 65, P = R * 2;
    auto empty = buf(plane / 2), routes = buf(P), xr = buf(P), yr = buf(P), tiles = buf(12), nt = buf(1);
    auto latent = bf(R * 768), expansion = bf(P * 4096), result = bf(P * 768);
    // A nonzero value in the final scale group crosses all weight tiles and both buffer banks.
    p[packed - 1] = 0x3a;
    p[plane - 1] = 128;
    p[2 * plane - 1] = 128;
    p[plane + packed - 1] = 0xf0;
    for (int r = 0; r < R; ++r) {
      routes.as<int>()[2 * r + r % 2] = 1;
      latent.as<uint16_t>()[r * 768 + 766] = f32_to_bf16(1);
      latent.as<uint16_t>()[r * 768 + 767] = f32_to_bf16(1);
      latent.as<uint16_t>()[r * 768] = f32_to_bf16(r == 1 ? 2 : 4);
      latent.as<uint16_t>()[r * 768 + 1] = f32_to_bf16(1);
    }
    use("moe_bucket3", {routes, yr, xr, tiles, nt});
    e->val(5, kp::Bucket2{P, 2, 512, 64, 0});
    e->dispatch(1, 1, 1, 1024);
    use("nc_expert_t", {empty, arena, slots, tiles, nt, xr, latent, expansion});
    e->val(8, 768);
    e->dispatch(64, 5, 1, 128);
    use("nc_expert_t", {empty, arena, slots, tiles, nt, yr, expansion, result});
    e->val(8, 4096);
    e->dispatch(12, 5, 1, 128);
    e->commit_and_wait();
    check("GDP: sliced convolution including the last partial tile", std::memcmp(serial.ptr(), sliced.ptr(), serial.size), 0);
    check("GDP: sliced convolution saves the last three inputs", std::memcmp(hist0.ptr(), hist1.ptr(), hist0.size), 0);
    check("DSA: signed scores, partial key and query tiles, causal cut",
          std::memcmp(old_scores.ptr(), new_scores.ptr(), old_scores.size), 0);
    check("DSA: signed head contributions cancel before scaling", new_scores.as<uint16_t>()[30], 0x8000);
    double err[2] = {};
    int bad = 0;
    for (int i = 0; i < M * N; ++i) {
      double exact = 0;
      for (int j = 0; j < K; ++j)
        exact += double(bf16_to_f32(a.as<uint16_t>()[i / N * K + j])) * bf16_to_f32(b.as<uint16_t>()[i % N * K + j]);
      const float old = ref.as<float>()[i], value = got.as<float>()[i];
      err[0] += (old - exact) * (old - exact);
      err[1] += (value - exact) * (value - exact);
      if (intermediate.as<uint16_t>()[i] != activated.as<uint16_t>()[i] ||
          cache.as<uint16_t>()[i] != f32_to_bf16(value) ||
          gate_input.as<float>()[i] != bf16_to_f32(f32_to_bf16(value)) ||
          std::abs(int(f32_to_bf16(old)) - int(f32_to_bf16(value))) > 1 ||
          residual.as<uint16_t>()[i] != f32_to_bf16(3 + bf16_to_f32(f32_to_bf16(value)))) ++bad;
    }
    std::printf("BF16 GEMM RMS vs FP64: SIMD %.8g, matrix %.8g\n", std::sqrt(err[0] / (M * N)), std::sqrt(err[1] / (M * N)));
    check("dense: FP32 accumulation", err[0] < 1e-8 * M * N && err[1] < 1e-8 * M * N, 1);
    check("dense: within one BF16 step, packed FFN and KV, rounded gate and residual on tail rows", bad, 0);
    bad = 0;
    for (int i = 0; i < P; ++i) {
      float want = routes.as<int>()[i] && i / 2 != 1 ? 2 : 0;
      if (bf16_to_f32(result.as<uint16_t>()[i * 768]) != want) ++bad;
      if (bf16_to_f32(result.as<uint16_t>()[i * 768 + 767]) != (routes.as<int>()[i] ? -12 : 0)) ++bad;
    }
    check("grouped MXFP4: two arenas, partial tiles and original pair order", bad, 0);
  }
  if (!errors && argc == 2) {
    EngineOptions options;
    options.model_dir = argv[1];
    options.context = 4096;
    options.slots = 2;
    options.mem_budget_gb = 17;
    options.disk_cache = "0";
    const auto plan = model_plan(options.model_dir, 32);
    const char* pin = std::getenv("NI_EXPERT_STORE");
    const bool pinned = pin != nullptr;
    const std::string saved = pinned ? pin : "";
    unsetenv("NI_EXPERT_STORE");
    auto need = [&](int ctx, size_t budget) {
      return start_need(options.model_dir, {}, 32, ctx, 2, budget).bytes;
    };
    check("KV: eight layers of BF16 keys, values and index keys per token", plan.kv_per_pos, 10240);
    check("store: live state, four checkpoints and their readout storage", plan.slot_state == 158300160, 1);
    const size_t floor = 16100816194, pinned_floor = 15563945282;
    check("store: reject a budget one byte short", need(4096, floor - 1) == floor &&
              planned_group_world(plan, 2, 4096, floor - 1).st.bytes == plan.store_least - 1, 1);
    check("store: three layers fit at the exact startup budget", need(4096, floor) == floor &&
              planned_group_world(plan, 2, 4096, floor).st.bytes == plan.store_least, 1);
    check("store: long context reserves the same 32K KV as live sizing",
          need(65536, floor) == floor + (32768 - 4096) * plan.kv_per_pos, 1);
    setenv("NI_EXPERT_STORE", "5.2", 1);
    check("store: a pin pays for its actual bytes, without automatic headroom",
          need(4096, floor) == pinned_floor - plan.store_least + 5200000000, 1);
    setenv("NI_EXPERT_STORE", "all", 1);
    check("store: a full pin cannot pass the small budget",
          need(4096, floor) == pinned_floor - plan.store_least + plan.store_all, 1);
    setenv("NI_EXPERT_STORE", "5", 1);
    check("store: a pin below three layers cannot start even with a large budget", store_fit(plan, 4096).short_pin, 1);
    if (pinned) setenv("NI_EXPERT_STORE", saved.c_str(), 1);
    else unsetenv("NI_EXPERT_STORE");
    Engine engine(options);
    ChatRequest r;
    r.temperature = 0;
    r.max_tokens = 48;
    r.think_cap = 0;
    std::string system = "You reply with only a number. ";
    for (int i = 0; i < 20; ++i) system += "Be precise. ";
    r.messages = ojson::array({{{"role", "system"}, {"content", system}},
                               {{"role", "user"}, {"content", "Give the number 7."}}});
    const auto accept = [](const ChatDelta&) { return true; };
    const auto first = engine.chat(r, accept);
    r.messages[1]["content"] = "Give the number 8.";
    r.think_cap = -1;
    r.effort = "none";
    const auto next = engine.chat(r, accept);
    check("Tekken: system block before [INST] reused", next.cached_tokens, 83);
    check("hard_cap 0: no reasoning even at low effort", first.reasoning_tokens, 0);
    check("effort none: suppress the opening [THINK] token", next.think_cap == 0 && next.reasoning_tokens == 0, 1);
    check("greedy: new question after prefix restore", first.content == "7" && next.content == "8" &&
              first.finish_reason == "stop" && next.finish_reason == "stop", 1);
    const auto off_repeat = engine.chat(r, accept);
    check("Tekken: repeated thinking-off prompt includes both controls", off_repeat.cached_tokens, next.prompt_tokens);
    check("Tekken: replay retains the answer without reasoning",
          off_repeat.content == next.content && off_repeat.finish_reason == "stop" && off_repeat.reasoning_tokens == 0, 1);
    ChatRequest constrained_off = r;
    constrained_off.grammar = json_grammar(ojson{{"const", 7}});
    const auto masked_off = engine.chat(constrained_off, accept);
    check("Tekken: a cached control pair does not replay the previous sample or mask",
          masked_off.cached_tokens == next.prompt_tokens && masked_off.finish_reason == "stop" &&
              ojson::parse(masked_off.content, nullptr, false) == 7, 1);
    r.messages.push_back({{"role", "assistant"}, {"content", "Eight."}});
    r.messages.push_back({{"role", "user"}, {"content", "Give the number 9."}});
    const auto branch = engine.chat(r, accept);
    check("Tekken: restore through [/INST] before the two thinking-off controls", branch.cached_tokens,
          next.prompt_tokens - 2);
    check("greedy: new question after turn restore", branch.content == "9" && branch.finish_reason == "stop" &&
              branch.reasoning_tokens == 0, 1);
    r.messages = ojson::array({{{"role", "user"}, {"content", "What is 23 + 18? Reply with just the number."}}});
    const auto direct = engine.chat(r, accept);
    check("thinking off: no reasoning text or spurious tool marker", direct.content == "41" &&
              direct.reasoning_tokens == 0 && direct.finish_reason == "stop", 1);
    engine.prefill_history(r, direct);
    ChatRequest continued = r;
    continued.messages.push_back({{"role", "assistant"}, {"content", direct.content}});
    continued.messages.push_back({{"role", "user"}, {"content", "Add one. Reply with just the number."}});
    const auto after_history = engine.chat(continued, accept);
    check("Tekken: history prefill replaces empty controls with the answer", after_history.cached_tokens, 30);
    check("greedy: follow-up after history prefill", after_history.content == "42" &&
              after_history.reasoning_tokens == 0 && after_history.finish_reason == "stop", 1);
    r.effort = "low";
    r.max_tokens = 128;
    const auto low = engine.chat(r, accept);
    check("Tekken: enabling reasoning restores the row before the thinking-off controls",
          low.cached_tokens == low.prompt_tokens && low.prompt_tokens == direct.prompt_tokens - 2, 1);
    check("low: reasoning allowed", low.content == "41" && low.reasoning_tokens > 0, 1);
    const auto repeat = engine.chat(r, accept);
    check("Tekken: identical headerless prompt reuses all rows", repeat.cached_tokens, low.prompt_tokens);
    check("Tekken: repeated prompt samples from the same hidden row",
          repeat.content == low.content && repeat.reasoning == low.reasoning && repeat.finish_reason == low.finish_reason, 1);
    ChatRequest constrained = r;
    constrained.think_cap = 16;
    constrained.grammar = json_grammar(ojson{{"const", 7}});
    const auto masked = engine.chat(constrained, accept);
    check("Tekken: an identical prompt applies the new grammar and thinking cap",
          masked.cached_tokens == low.prompt_tokens && masked.reasoning_tokens <= 16 &&
              ojson::parse(masked.content, nullptr, false) == 7 && masked.finish_reason == "stop", 1);
    r.messages.push_back({{"role", "assistant"}, {"content", "Forty-one."}});
    r.messages.push_back({{"role", "user"}, {"content", "Add one. Reply with just the number."}});
    const auto follow = engine.chat(r, accept);
    check("Tekken: rewritten history restores the entire headerless prompt", follow.cached_tokens, low.prompt_tokens);
    check("greedy: new question after headerless restore", follow.content == "42" && follow.finish_reason == "stop", 1);

    // Cancel at a chunk boundary, after admission, then change only the unprocessed tail.
    std::string doc;
    for (int i = 0; i < 3000; ++i) doc += " filler";
    r.messages = ojson::array({{{"role", "user"}, {"content", doc + " Give the number 7."}}});
    r.live = std::make_shared<LiveDecode>();
    int polls = 0;
    const auto stopped = engine.chat(r, accept, nullptr, [&] { return r.live->phase == 1 && ++polls == 2; });
    const int done = r.live->read.load();
    check("prefill: cancelled after a completed chunk",
          stopped.finish_reason == "cancelled" && done > 0 && done < stopped.prompt_tokens, 1);
    r.live.reset();
    r.messages[0]["content"] = doc + " Give the number 8.";
    r.max_tokens = 1;
    const auto retry = engine.chat(r, accept);
    check("prefill: a changed tail keeps the cancelled request's completed rows", retry.cached_tokens, done);
    ChatRequest near_limit = r;
    std::string extra;
    for (int i = retry.prompt_tokens + 2; i < options.context - 16; ++i) extra += " filler";
    near_limit.messages.push_back({{"role", "user"}, {"content", extra}});
    const auto extended = engine.chat(near_limit, accept);
    check("prefill: slot selection still compares matches in the last 64 context rows",
          extended.prompt_tokens == options.context - 16 && extended.cached_tokens == retry.prompt_tokens &&
              extended.slot == retry.slot, 1);
    r.messages[0]["content"] = " changed" + doc + " Give the number 8.";
    check("prefill: an edit before the saved rows cannot reuse them", engine.chat(r, accept).cached_tokens, 0);
  }
  return errors ? 1 : 0;
}
