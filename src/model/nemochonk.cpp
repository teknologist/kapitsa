#include "model/nemochonk.h"

#include "engine/device_profile.h"
#include "loader/safetensors.h"
#include "model/expert_store.h"
#include "model/kparams.h"
#include "model/kv_grow.h"
#include "model/sampler.h"
#include "util/json_file.h"
#include "util/load_threads.h"
#include "util/log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace ni {
extern const char* const kNemoChonkTensorSource;
namespace {

constexpr std::string_view kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
constexpr int kD = 3072, kVocab = 262144, kContext = 1048576;
constexpr int kGdp = std::count(kPattern.begin(), kPattern.end(), 'M');
constexpr int kMqa = std::count(kPattern.begin(), kPattern.end(), '*');
constexpr size_t kConv = 3 * (3072 + 9216 + 4608) * sizeof(float);
constexpr size_t kRec = 24 * 64 * 128 * sizeof(float);
constexpr size_t kReadout = kD * sizeof(uint16_t);
constexpr size_t kKvRow = 256 * sizeof(uint16_t), kIndexRow = 128 * sizeof(uint16_t);
constexpr size_t kKv = 2 * kKvRow + kIndexRow, kQueryRow = 4 * kIndexRow;

struct Connection {
  Buffer read, norm, write, retention;
};

struct Block {
  Connection att, ffn, shortcut;
  Buffer q, k, v, o;
  Buffer q_conv, k_conv, v_conv, gate, decay, beta, a_log, dt_bias, o_norm;
  Buffer iq, ik, iw, q_norm, q_bias, k_norm, k_bias;
  Buffer w1, w2, router, bias, down, norm, up;
  int experts = -1;
};

void bind(Encoder& e, const char* kernel, std::initializer_list<Buffer> buffers) {
  e.use(Gpu::get().pipeline(kernel));
  int i = 0;
  for (const auto& b : buffers) e.buf(i++, b);
}

void copy(Encoder& e, const Buffer& src, const Buffer& dst, size_t bytes) {
  bind(e, "copy_u32", {src, dst});
  const uint32_t n = uint32_t(bytes / 16);
  e.val(2, n);
  e.dispatch((n + 255) / 256, 1, 1, 256);
}

constexpr uint32_t kExpertRows = 64;

uint32_t max_tiles(uint32_t pairs) { return std::min(pairs, 512u) + pairs / kExpertRows; }

}  // namespace

int NemoChonk::max_chunk() {
  if (__builtin_available(macOS 26.0, *)) {
    if (default_on(Knob::kNemoChonkTensorPf, {})) return 2112;
  }
  return kSmallTile;
}

void NemoChonk::encode_image_rows(Encoder& e, const std::vector<vision::EmbedRun>& runs, int pos, int rows,
                                  const Buffer& streams) {
  for (const auto& r : runs) {
    const int lo = std::max(pos, r.pos), hi = std::min(pos + rows, r.pos + r.n);
    if (lo >= hi) continue;
    const int first = r.row + (lo - r.pos), ld = r.src_ld ? r.src_ld : kD;
    if (first < 0 || ld < kD || (size_t(first + (hi - lo) - 1) * ld + kD) * sizeof(uint16_t) > r.src.size ||
        size_t(hi - pos) * 3 * kD * sizeof(uint16_t) > streams.size)
      throw std::runtime_error("NemoChonk: invalid image embedding range");
    const int p[] = {first, ld};
    e.use(Gpu::get().pipeline("nc_embed_image"));
    e.buf(0, r.src);
    e.buf(1, streams, size_t(lo - pos) * 3 * kD * sizeof(uint16_t));
    e.val(2, p);
    e.dispatch(kD / 256, hi - lo, 1, 256);
  }
}

bool NemoChonk::is_model(const std::string& dir) {
  const auto p = json_file(dir + "/params.json");
  return p->contains("gdp") && p->contains("hybrid_layer_pattern") && p->contains("residual");
}

std::string NemoChonk::refusal(const std::string& dir) {
  const auto p = json_file(dir + "/params.json");
  const auto& j = *p;
  if (!std::ifstream(dir + "/tekken.json")) return dir + ": NemoChonk needs tekken.json";
  if (j.value("hybrid_layer_pattern", "") != kPattern || j.value("n_layers", 0) != int(kPattern.size()) ||
      j.value("dim", 0) != kD || j.value("vocab_size", 0) != kVocab || j.value("n_heads", 0) != 16 ||
      j.value("n_kv_heads", 0) != 1 || j.value("head_dim", 0) != 256 || j.value("nope", "") != "nope" ||
      j.value("hidden_dim", 0) != 12288 || j.value("tied_embeddings", false) || j.value("eos_token_id", 2) != 2 ||
      !j.value("unemb_logits_in_fp32", false) || j.value("ssmax_scaling", false) ||
      j.value("max_position_embeddings", 0) <= 0 || j.value("max_position_embeddings", 0) > kContext ||
      j.value("norm_eps", 0.f) != 1e-5f || j.value("squared_relu_tanh_clamp_scale", 0.f) != 16 ||
      j.value("ffn_type", "") != "squared_relu" || !j.contains("moe") || !j.contains("dsa"))
    return dir + ": expected the Mistral 5 Nano 95B-A7B hybrid text configuration";
  const auto& g = j.at("gdp");
  const auto& m = j.at("moe");
  const auto& a = j.at("dsa");
  const auto& res = j.at("residual");
  if (!res.contains("wide_residual") || res.at("wide_residual").value("num_residuals", 0) != 3 ||
      !res.at("wide_residual").contains("retention") ||
      res.at("wide_residual").at("retention").value("max_forget", 0.f) != .1f ||
      g.value("n_qk_heads", 0) != 24 || g.value("n_v_heads", 0) != 24 || g.value("qk_head_dim", 0) != 128 ||
      g.value("v_head_dim", 0) != 64 || g.value("num_householder", 0) != 3 || g.value("conv_kernel_size", 0) != 4 ||
      g.value("output_gate", "") != "mamba2" || !g.contains("decay") ||
      g.at("decay").value("activation", "") != "softplus" ||
      (g.at("decay").contains("lower_bound") && !g.at("decay").at("lower_bound").is_null()))
    return dir + ": unsupported NemoChonk GDP or wide residual configuration";
  if (m.value("num_experts", 0) != 512 || m.value("num_experts_per_tok", 0) != 10 ||
      m.value("expert_latent_dim", 0) != 768 || m.value("expert_hidden_dim", 0) != 4096 ||
      m.value("routed_scale", 0.f) != 3.16f || m.value("num_shared_experts", 0) != 1 ||
      !m.value("expert_latent_rms_norm", false) || !m.value("shortcut_moe_pos1", false) ||
      !m.value("use_load_balancing_bias", false) || m.value("num_expert_groups", 1) != 1 ||
      m.value("renorm_strategy", "") != "NORMALIZED_SIGMOID" || m.value("router_bias_space", "") != "score" ||
      !j.contains("converted") || !j.at("converted").value("PackMxfp4RoutedExperts", false))
    return dir + ": expected NemoChonk MXFP4 latent experts and normalized sigmoid routing";
  std::string sharing;
  for (char c : kPattern) {
    if (!sharing.empty()) sharing += ',';
    sharing += c == '*' ? "full" : "off";
  }
  if ((a.contains("sharing") && !a["sharing"].is_null() && a["sharing"] != sharing) ||
      a.value("topk", 0) != 2048 || a.value("n_heads", 0) != 4 || a.value("head_dim", 0) != 128 ||
      a.value("rope_head_dim", -1) != 0 || a.value("norm_eps", 0.f) != 1e-6f)
    return dir + ": unsupported NemoChonk sparse attention configuration";
  return "";
}

struct NemoChonk::Weights {
  Buffer embed, output, last_readout, last_streams;
  Connection final;
  std::array<Block, kGdp + kMqa> blocks;
  Buffer streams, x, shortcut, update, q, k, v, gate, decay, beta, att, iq, iw, scores, indices, counts;
  Buffer hidden, router, latent, ids, weights, expansion, routed, logits, candidates, tokens, prob;
  Buffer xrows, yrows, tiles, ntiles;
  std::vector<Buffer> allocated;
  std::unique_ptr<q20::ExpertStore> store;

  ~Weights() {
    store.reset();
    for (auto& b : allocated) Gpu::get().release(b);
  }

  MemPlan layout(const std::string& dir, int rows, const q20::GroupWorld* world) {
    const bool load = world != nullptr;
    if (const auto why = refusal(dir); !why.empty()) throw std::runtime_error(why);
    SafetensorsIndex index(dir, nullptr, [](const auto& file) { return file.starts_with("consolidated"); });
    MemPlan plan;
    plan.layers = int(blocks.size());
    plan.hidden = kD;
    plan.formats = "NemoChonk BF16 + MXFP4 routed experts";
    plan.kv_per_pos = kMqa * kKv;
    // Live state, two turn checkpoints, a thinking-off prompt end and a system prefix.
    plan.slot_state = 5 * (kGdp * (kConv + kRec) + kReadout);
    plan.ffn_ane = false;
    q20::SlotPlanes planes;
    constexpr uint32_t packed = 4096 * 768 / 2;
    for (uint32_t len : {packed, packed / 16, packed, packed / 16}) {
      planes.at[planes.n] = planes.bytes;
      planes.len[planes.n++] = len;
      planes.bytes += len;
    }
    std::vector<q20::LayerSrc> sources;
    std::vector<std::string> files;
    struct Read {
      const SafetensorsIndex::Entry* tensor;
      uint8_t* dst;
      size_t off, len;
    };
    std::vector<Read> jobs;
    auto alloc = [&](size_t bytes, bool scratch) {
      if (scratch) plan.activations += bytes;
      else plan.weights += bytes;
      if (!load) return Buffer{};
      auto b = Gpu::get().alloc(bytes, scratch ? "nc_workspace" : "nc_weight", scratch);
      allocated.push_back(b);
      return b;
    };
    auto entry = [&](const std::string& name, const std::vector<int64_t>& shape, DType type) {
      const auto* t = index.find(name);
      if (!t || t->dtype != type || t->shape != shape || t->len != size_t(t->numel()) * dtype_size(type))
        throw std::runtime_error("NemoChonk: missing or incompatible tensor " + name);
      return t;
    };
    auto tensor = [&](const std::string& name, const std::vector<int64_t>& shape, DType type = DType::BF16) {
      const auto* t = entry(name, shape, type);
      auto b = alloc(t->len, false);
      if (load) {
        constexpr size_t piece = 4 << 20;
        for (size_t off = 0; off < t->len; off += piece)
          jobs.push_back({t, b.as<uint8_t>() + off, off, std::min(piece, t->len - off)});
      }
      return b;
    };
    auto connection = [&](Connection& c, const std::string& prefix) {
      c.norm = tensor(prefix + "_norm.weight", {kD});
      c.read = tensor(prefix + "_connection.reader.read_logit", {3});
      c.write = tensor(prefix + "_connection.writer.write_logit", {3});
      c.retention = tensor(prefix + "_connection.writer.discount.retention_logit", {3});
    };
    embed = tensor("tok_embeddings.weight", {kVocab, kD});
    output = tensor("output.weight", {kVocab, kD});
    final.read = tensor("wide_residual_readout.read_logit", {3});
    final.norm = tensor("norm.weight", {kD});
    if (load) {
      for (const auto& [name, t] : index.all()) {
        if (files.size() <= size_t(t.file)) files.resize(t.file + 1);
        if (files[t.file].empty()) files[t.file] = index.path(t);
      }
    }
    int block = 0;
    for (size_t i = 0; i < kPattern.size(); ++i) {
      if (kPattern[i] != 'M' && kPattern[i] != '*') continue;
      auto& b = blocks[block++];
      const std::string prefix = "layers." + std::to_string(i) + ".", a = prefix + "attention.";
      connection(b.att, prefix + "attention");
      if (kPattern[i] == 'M') {
        b.q = tensor(a + "wq.weight", {3072, kD});
        b.k = tensor(a + "wk.weight", {9216, kD});
        b.v = tensor(a + "wv.weight", {4608, kD});
        b.o = tensor(a + "wo.weight", {kD, 1536});
        b.gate = tensor(a + "wo_gate.weight", {1536, kD});
        b.decay = tensor(a + "w_decay.weight", {24, kD});
        b.beta = tensor(a + "w_beta.weight", {72, kD});
        b.q_conv = tensor(a + "q_conv1d.weight", {3072, 4});
        b.k_conv = tensor(a + "k_conv1d.weight", {9216, 4});
        b.v_conv = tensor(a + "v_conv1d.weight", {4608, 4});
        b.a_log = tensor(a + "decay.A_log", {24});
        b.dt_bias = tensor(a + "decay.dt_bias", {24});
        b.o_norm = tensor(a + "o_norm.weight", {1536});
      } else {
        b.q = tensor(a + "wq.weight", {4096, kD});
        b.k = tensor(a + "wk.weight", {256, kD});
        b.v = tensor(a + "wv.weight", {256, kD});
        b.o = tensor(a + "wo.weight", {kD, 4096});
        b.iq = tensor(a + "indexer.wq_b.weight", {512, kD});
        b.ik = tensor(a + "indexer.wk.weight", {128, kD});
        b.iw = tensor(a + "indexer.weights_proj.weight", {4, kD});
        b.q_norm = tensor(a + "indexer.q_input_norm.weight", {kD});
        b.q_bias = tensor(a + "indexer.q_input_norm.bias", {kD});
        b.k_norm = tensor(a + "indexer.k_norm.weight", {128});
        b.k_bias = tensor(a + "indexer.k_norm.bias", {128});
      }
      if (kPattern[i + 1] == '-') {
        const std::string f = "layers." + std::to_string(i + 1) + ".ffn";
        connection(b.ffn, f);
        b.w1 = tensor(f + ".ffn.w1.weight", {12288, kD});
        b.w2 = tensor(f + ".ffn.w2.weight", {kD, 12288});
      } else if (kPattern[i + 1] == 'E') {
        // Unlike a dense FFN, a shortcut MoE is stored under the mixer's sublayer number.
        connection(b.ffn, prefix + "ffn");
        b.shortcut.read = tensor(prefix + "shortcut_moe_reader.read_logit", {3});
        b.shortcut.norm = tensor(prefix + "shortcut_moe_pre_norm.weight", {kD});
        b.w1 = tensor(prefix + "shared_experts.w1.weight", {4096, kD});
        b.w2 = tensor(prefix + "shared_experts.w2.weight", {kD, 4096});
        b.router = tensor(prefix + "gate.weight", {512, kD});
        b.bias = tensor(prefix + "router_biases", {512}, DType::F32);
        b.down = tensor(prefix + "routed_expert_down_proj.weight", {768, kD});
        b.up = tensor(prefix + "routed_expert_up_proj.weight", {kD, 768});
        b.norm = tensor(prefix + "routed_expert_norm.weight", {768});
        b.experts = int(sources.size());
        auto& src = sources.emplace_back().individual;
        if (load) src.reserve(512 * planes.n);
        for (int id = 0; id < 512; ++id) {
          const std::string w = prefix + "experts." + std::to_string(id);
          for (const auto* t : {entry(w + ".w1.weight", {4096, 384}, DType::U8),
                                entry(w + ".w1.weight_scale", {4096, 24}, DType::U8),
                                entry(w + ".w2.weight", {768, 2048}, DType::U8),
                                entry(w + ".w2.weight_scale", {768, 128}, DType::U8)}) {
            if (load) src.push_back({t->file, t->off, 0, uint32_t(t->len)});
          }
        }
      }
    }
    plan.store_all = plan.streamed = sources.size() * 512 * planes.bytes;
    plan.store_least = size_t(3) * 512 * planes.bytes;
    plan.require_store_minimum = true;
    const size_t dense = plan.weights - size_t(kVocab - 1) * kD * 2;
    plan.decode_bytes = dense + sources.size() * 10 * planes.bytes;
    plan.decode_params = dense / 2 + sources.size() * 10 * 2 * 768 * 4096;
    plan.weights += plan.store_least;
    if (load) {
      std::sort(jobs.begin(), jobs.end(), [](const Read& a, const Read& b) {
        if (a.tensor->file != b.tensor->file) return a.tensor->file < b.tensor->file;
        return a.tensor->off + a.off < b.tensor->off + b.off;
      });
      std::atomic<size_t> next{0};
      LoadThreads readers;
      for (int i = 0; i < 8; ++i) readers.emplace_back([&] {
        for (size_t j = next++; j < jobs.size(); j = next++) {
          const auto& job = jobs[j];
          index.read(*job.tensor, job.off, job.dst, job.len);
        }
      });
      readers.join();
      Gpu::get().make_resident(allocated);
    }
    auto scratch = [&](int width) { return alloc(size_t(rows) * width * 4, true); };
    auto activation = [&](int width) { return alloc(size_t(rows) * width * sizeof(uint16_t), true); };
    streams = activation(kD * 3);
    x = activation(kD);
    shortcut = activation(kD);
    update = activation(kD);
    q = activation(4096);
    k = activation(9216);
    v = activation(4608);
    gate = scratch(1536);
    decay = activation(24);
    beta = activation(72);
    att = activation(4096);
    iq = alloc(rows * kQueryRow, true);
    iw = activation(4);
    indices = scratch(2048);
    counts = scratch(1);
    scores = alloc(size_t(std::min(rows, kSmallTile)) * kContext * sizeof(uint16_t), true);
    hidden = activation(12288);
    router = scratch(512);
    latent = activation(768);
    ids = scratch(10);
    weights = scratch(10);
    if (rows > kSmallTile) {
      xrows = scratch(10);
      yrows = scratch(10);
      tiles = alloc(max_tiles(rows * 10) * 3 * 4, true);
      ntiles = alloc(4, true);
      if (load) Gpu::get().compile_extra("NemoChonk tensor", kNemoChonkTensorSource, true);
    }
    expansion = activation(10 * 4096);
    routed = activation(10 * 768);
    logits = alloc(kVocab * 4, true);
    candidates = alloc(4096 * 4, true);
    tokens = alloc(4096 * 4, true);
    prob = alloc(4, true);
    if (load) {
      auto in = world->in;
      in.avail = q20::available_memory();
      const auto size = world->st.why == q20::AutoStoreWhy::Pinned ? world->st : q20::auto_store_size(in);
      if (size.bytes < plan.store_least) throw std::runtime_error("NemoChonk: expert store needs at least three layers");
      q20::ExpertStore::Options opts;
      opts.bytes = size.bytes;
      if (const char* fill = std::getenv("NI_EXPERT_FILL")) opts.cache.fill = std::strcmp(fill, "0") != 0;
      store = std::make_unique<q20::ExpertStore>(files, sources, 512, planes, opts);
      Gpu::get().make_resident(store->buffers());
    }
    return plan;
  }

  struct Projection {
    const Buffer& weight;
    const Buffer& dst;
    int mode = 0;
  };

  void linear(Encoder& e, const Buffer& input, int cols, int rows, std::initializer_list<Projection> projections) {
    e.group_begin();
    for (const auto& [w, y, mode] : projections) {
      const int width = int(w.size / (2 * cols));
      const int p[] = {cols, width, rows, mode};
      if (rows <= kSmallTile || width % 64) {
        bind(e, "nc_linear", {w, input, y});
        e.val(3, p);
        e.dispatch(width / 4, (rows + 3) / 4, 1, 128);
        continue;
      }
      bind(e, "nc_linear_t", {w, input, y});
      e.val(3, p);
      e.dispatch(width / 64, (rows + 63) / 64, 1, 128);
    }
    e.group_end();
  }

  void gdp(Encoder& e, const Block& b, const Buffer& history, const Buffer& state, int rows) {
    linear(e, x, kD, rows, {{b.q, q}, {b.k, k}, {b.v, v}, {b.gate, gate, 4}, {b.decay, decay}, {b.beta, beta}});
    size_t offset = 0;
    auto conv = [&](const Buffer& data, const Buffer& weight, int n) {
      const int p[] = {n, rows, kSmallTile, 0};
      auto output = expansion.view(offset * rows * sizeof(uint16_t), n * rows * sizeof(uint16_t));
      bind(e, "nc_conv", {data, weight, history.view(offset * 3 * sizeof(float), n * 3 * sizeof(float)), output});
      e.val(4, p);
      e.dispatch(n / 256, (rows + kSmallTile - 1) / kSmallTile, 1, 256);
      offset += n;
      return output;
    };
    e.group_begin();
    auto cq = conv(q, b.q_conv, 3072);
    auto ck = conv(k, b.k_conv, 9216);
    auto cv = conv(v, b.v_conv, 4608);
    e.group_end();
    bind(e, "nc_delta", {cq, ck, cv, decay, beta, b.a_log, b.dt_bias, state, att});
    e.val(9, rows);
    e.dispatch(1536 / 8, 1, 1, 128);
    bind(e, "nc_gate", {att, gate, b.o_norm});
    e.dispatch(rows * 24, 1, 1, 32);
    linear(e, att, 1536, rows, {{b.o, update}});
  }

  void mqa(Encoder& e, const Block& b, Seq& s, int layer, int pos, int rows) {
    const auto& kc = s.kc[layer];
    const auto& vc = s.vc[layer];
    const auto& ik = s.ixk[layer];
    linear(e, x, kD, rows, {{b.q, q}, {b.k, kc.view(pos * kKvRow, rows * kKvRow)},
                            {b.v, vc.view(pos * kKvRow, rows * kKvRow)}, {b.ik, k}});
    bind(e, "nc_layernorm", {k, b.k_norm, b.k_bias, ik.view(pos * kIndexRow, rows * kIndexRow)});
    e.val(4, 128);
    e.dispatch(rows, 1, 1, 128);
    if (pos + rows > 2048) {
      bind(e, "nc_layernorm", {x, b.q_norm, b.q_bias, update});
      e.val(4, kD);
      e.dispatch(rows, 1, 1, 128);
      linear(e, update, kD, rows, {{b.iq, iq}});
      linear(e, x, kD, rows, {{b.iw, iw}});
      const int stride = pos + rows;
      const int capacity = int(scores.size / (sizeof(uint16_t) * stride));
      for (int r = 0; r < rows; r += capacity) {
        const int n = std::min(rows - r, capacity);
        const int dims[] = {pos + r, stride, n, 0};
        const bool tiled = rows > kSmallTile;
        bind(e, tiled ? "nc_score_t" : "nc_score",
             {iq.view(r * kQueryRow, n * kQueryRow), ik, iw.view(r * 8, n * 8), scores});
        e.val(4, dims);
        if (tiled) e.dispatch((pos + r + n + 31) / 32, (n + 15) / 16, 1, 32);
        else e.dispatch((pos + r + n + 3) / 4, n, 1, 128);
        const int select[] = {n, 4, 128, pos + r, 1, 2048, stride, 2048};
        bind(e, "nc_select", {scores, indices.view(r * 8192, n * 8192), counts.view(r * 4, n * 4)});
        e.val(3, select);
        e.dispatch(n, 1, 1, 1024);
      }
    }
    if (rows == 1 && pos >= 2048) {
      static_assert(2048 * kKvRow + 16 * 2049 * sizeof(float) <= kContext * sizeof(uint16_t));
      bind(e, "nc_qk_gather", {q, kc, vc, indices, scores});
      e.dispatch(256, 1, 1, 512);
      bind(e, "nc_attn_norm", {scores});
      e.dispatch(16, 1, 1, 256);
      bind(e, "nc_ordered_v", {scores, att});
      e.dispatch(16, 8, 1, 32);
    } else {
      const bool grouped = rows > kSmallTile;
      bind(e, grouped ? "nc_attention_group" : "nc_attention", {q, kc, vc, indices, att});
      e.val(5, pos);
      if (grouped) e.tgmem(0, 2048 * 4 * sizeof(float));
      e.dispatch(grouped ? 4 : 16, rows, 1, 256);
    }
    linear(e, att, 4096, rows, {{b.o, update}});
  }

  void moe(Encoder& e, const Block& b, int rows) {
    linear(e, shortcut, kD, rows, {{b.router, router, 1}, {b.down, latent}});
    bind(e, "nc_route", {router, b.bias, ids, weights});
    e.dispatch(rows, 1, 1, 512);
    store->begin(e, b.experts, ids, rows * 10, nullptr, 0, -1, false, rows > 1);
    const uint32_t pairs = rows * 10;
    if (rows > kSmallTile) {
      bind(e, "moe_bucket3", {ids, yrows, xrows, tiles, ntiles});
      e.val(5, kp::Bucket2{pairs, 10, 512, kExpertRows, 0});
      e.dispatch(1, 1, 1, 1024);
    }
    store->end(e);
    auto expert = [&](int cols, int width, const Buffer& input, const Buffer& out) {
      if (rows > kSmallTile) {
        bind(e, "nc_expert_t", {store->arena0(), store->arena1(), store->table(b.experts), tiles, ntiles,
                                 cols == 768 ? xrows : yrows, input, out});
        e.val(8, cols);
        e.dispatch(width / 64, max_tiles(pairs), 1, 128);
        return;
      }
      bind(e, "nc_expert", {store->arena0(), store->arena1(), store->table(b.experts), ids, input, out});
      e.val(6, cols);
      e.dispatch(width / 16, rows * 10, 1, 128);
    };
    expert(768, 4096, latent, expansion);
    expert(4096, 768, expansion, routed);
    bind(e, "nc_combine", {routed, weights, b.norm, latent});
    e.dispatch(rows, 1, 1, 256);
    linear(e, latent, 768, rows, {{b.up, update, 3}});
  }

  void forward(Encoder& e, Seq& s, int pos, int rows, bool sample) {
    bind(e, "nc_embed", {s.tok, embed, streams});
    e.val(3, pos);
    e.dispatch(kD / 256, rows, 1, 256);
    if (s.embeds) encode_image_rows(e, *s.embeds, pos, rows, streams);
    auto read = [&](const Connection& c, const Buffer& dst) {
      bind(e, "nc_read", {streams, c.read, c.norm, dst});
      e.dispatch(rows, 1, 1, 256);
    };
    auto write = [&](const Connection& c) {
      bind(e, "nc_write", {streams, c.write, c.retention, update});
      e.dispatch(kD / 256, rows, 1, 256);
    };
    int recurrent = 0, attention = 0;
    for (const auto& b : blocks) {
      e.group_begin();
      read(b.att, x);
      if (b.router) read(b.shortcut, shortcut);
      e.group_end();
      if (b.gate) {
        gdp(e, b, s.conv[0].view(recurrent * kConv, kConv), s.rec[0].view(recurrent * kRec, kRec), rows);
        ++recurrent;
      } else mqa(e, b, s, attention++, pos, rows);
      write(b.att);
      if (!b.w1) continue;
      read(b.ffn, x);
      linear(e, x, kD, rows, {{b.w1, hidden, 2}});
      linear(e, hidden, b.router ? 4096 : 12288, rows, {{b.w2, update}});
      if (b.router) moe(e, b, rows);
      write(b.ffn);
    }
    if (!sample) {
      last_streams = streams.view(size_t(rows - 1) * 3 * kReadout, 3 * kReadout);
      return;
    }
    read(final, x);
    last_readout = x.view(size_t(rows - 1) * kD * sizeof(uint16_t), kD * sizeof(uint16_t));
    linear(e, last_readout, kD, 1, {{output, logits, 1}});
  }
};

MemPlan NemoChonk::plan(const std::string& dir, int chunk) {
  return Weights{}.layout(dir, std::clamp(chunk, 1, max_chunk()), nullptr);
}

NemoChonk::NemoChonk(const std::string& dir, int chunk, const q20::GroupWorld& world)
    : w_(std::make_unique<Weights>()), chunk_(std::clamp(chunk, 1, max_chunk())) {
  const auto p = w_->layout(dir, chunk_, &world);
  logi("NemoChonk: %d blocks, %s, %s", p.layers, p.formats.c_str(), w_->store->describe().c_str());
}

q20::ExpertStore* NemoChonk::expert_store() { return w_->store.get(); }
const float* NemoChonk::logits() const { return w_->logits.as<float>(); }

NemoChonk::~NemoChonk() = default;

size_t NemoChonk::kv_bytes_per_pos() const { return kMqa * kKv; }
size_t NemoChonk::kv_grow_held(const Seq& s) const { return s.cap * kKvRow; }

std::unique_ptr<Seq> NemoChonk::new_seq(int limit, int initial) {
  if (limit < 1 || limit > kContext) throw std::runtime_error("NemoChonk: invalid context");
  auto s = std::make_unique<Seq>();
  s->limit = limit;
  s->tok = Gpu::get().alloc(size_t(limit + 8) * 4, "tokens");
  auto state = new_checkpoint();
  s->conv = std::move(state.conv);
  s->rec = std::move(state.rec);
  reset(*s);
  for (auto* v : {&s->kc, &s->vc, &s->ixk}) v->resize(kMqa);
  if (!reserve(*s, initial < 0 ? limit : std::min(initial, limit)))
    throw std::runtime_error("NemoChonk: insufficient memory for KV cache");
  return s;
}

bool NemoChonk::reserve(Seq& s, int need) {
  if (need <= s.cap) return true;
  if (need > s.limit) return false;
  auto& gpu = Gpu::get();
  const size_t room = budget_ ? budget_ - std::min(budget_, gpu.allocated_bytes()) : SIZE_MAX;
  const int cap = kvgrow::plan(s.cap, need, s.limit, kv_bytes_per_pos(), kKvRow, room).target;
  if (!cap) return false;
  for (auto* buffers : {&s.kc, &s.vc, &s.ixk}) {
    const size_t width = buffers == &s.ixk ? kIndexRow : kKvRow;
    for (auto& b : *buffers) {
      Buffer next = gpu.alloc(cap * width, "nc_kv");
      if (b) {
        std::memcpy(next.ptr(), b.ptr(), b.size);
        gpu.release(b);
      }
      b = next;
    }
  }
  s.cap = cap;
  return true;
}

void NemoChonk::drop_kv(Seq& s) {
  for (auto* v : {&s.kc, &s.vc, &s.ixk})
    for (auto& b : *v) Gpu::get().release(b);
  s.cap = 0;
}

void NemoChonk::reset(Seq& s) {
  for (auto* b : {&s.conv[0], &s.rec[0]}) std::memset(b->ptr(), 0, b->size);
}

Checkpoint NemoChonk::new_checkpoint() {
  Checkpoint c;
  c.conv.push_back(Gpu::get().alloc(kGdp * kConv, "nc_conv"));
  c.rec.push_back(Gpu::get().alloc(kGdp * kRec + kReadout, "nc_state"));
  return c;
}

void NemoChonk::save(Encoder& e, const Seq& s, Checkpoint& c, int pos) {
  copy(e, s.conv[0], c.conv[0], kGdp * kConv);
  copy(e, s.rec[0], c.rec[0], kGdp * kRec);
  c.pos = pos;
  c.readout.clear();  // A reused checkpoint no longer describes the previous prompt.
}

void NemoChonk::restore(Encoder& e, Seq& s, const Checkpoint& c) {
  copy(e, c.conv[0], s.conv[0], kGdp * kConv);
  copy(e, c.rec[0], s.rec[0], kGdp * kRec);
}

bool NemoChonk::copy_prefix(Encoder& e, const Seq& src, Seq& dst, int n) {
  if (n <= 0 || n > std::min(src.cap, dst.cap)) return false;
  for (int i = 0; i < kMqa; ++i) {
    copy(e, src.kc[i], dst.kc[i], n * kKvRow);
    copy(e, src.vc[i], dst.vc[i], n * kKvRow);
    copy(e, src.ixk[i], dst.ixk[i], n * kIndexRow);
  }
  return true;
}

void NemoChonk::encode_step(Encoder& e, Seq& s, int pos, const SamplingParams& sp, uint32_t step, bool sample) {
  encode_prefill(e, s, pos, 1, sp, step, sample);
}

void NemoChonk::encode_prefill(Encoder& e, Seq& s, int pos, int rows, const SamplingParams& sp, uint32_t step,
                              bool sample, Checkpoint* snap, int snap_row) {
  if (pos < 0 || rows < 1 || rows > s.cap - pos) throw std::runtime_error("NemoChonk: context full");
  const int end = pos + rows;
  if (snap) snap_row += pos;
  while (pos < end) {
    int n = std::min(chunk_, end - pos);
    if (snap && snap_row > pos && snap_row < pos + n) n = snap_row - pos;
    w_->forward(e, s, pos, n, sample && pos + n == end);
    pos += n;
    if (snap && pos == snap_row) {
      if (pos < end) save_prefill_boundary(e, s, *snap, pos);
      else save(e, s, *snap, pos);
    }
  }
  if (sample) sample_logits(e, s, end, sp, step);
}

void NemoChonk::save_prefill_boundary(Encoder& e, const Seq& s, Checkpoint& c, int pos) {
  save(e, s, c, pos);
  // Only the last row needs the final normalization. Keep it with the checkpoint: the controls
  // overwrite the shared activation buffers, and a different slot can run between chunks.
  const Buffer row = c.rec[0].view(kGdp * kRec, kReadout);
  bind(e, "nc_read", {w_->last_streams, w_->final.read, w_->final.norm, row});
  e.dispatch(1, 1, 1, 256);
}

void NemoChonk::save_readout(Checkpoint& c, bool before_controls) const {
  const Buffer src = before_controls ? c.rec[0].view(kGdp * kRec, kReadout) : w_->last_readout;
  const auto* row = src.as<uint16_t>();
  c.readout.assign(row, row + kD);
}

void NemoChonk::encode_readout(Encoder& e, Seq& s, const Checkpoint& c, const SamplingParams& sp) {
  if (c.readout.size() != kD || c.pos <= 0 || c.pos > s.cap) throw std::runtime_error("NemoChonk: invalid cached readout");
  const auto row = w_->x.view(0, kD * sizeof(uint16_t));
  std::memcpy(row.ptr(), c.readout.data(), row.size);
  w_->linear(e, row, kD, 1, {{w_->output, w_->logits, 1}});
  sample_logits(e, s, c.pos, sp, 0);
}

void NemoChonk::sample_logits(Encoder& e, Seq& s, int end, const SamplingParams& sp, uint32_t step) {
  enc_logit_mask(e, s, w_->logits, 1, kVocab, kVocab);
  if (full_vocab(sp)) {
    enc_sample_full(e, w_->logits, kVocab, s.tok, end, w_->prob, sp, step);
    return;
  }
  const auto top = topk_k(sp), lists = topk_lists(kVocab, top);
  bind(e, "topk_stage1", {w_->logits, w_->candidates, w_->tokens});
  e.val(3, kp::TopkStage{kVocab, top, topk_chunk(top)});
  e.dispatch(lists, 1, 1, topk_threads(top));
  bind(e, "sample_stage2", {w_->candidates, w_->tokens, s.tok, w_->prob});
  e.val(4, kp::Sample{lists * top, top, sp.temperature, sp.top_p, sp.seed, step, uint32_t(end)});
  e.dispatch(1, 1, 1, 1024);
}

}  // namespace ni
