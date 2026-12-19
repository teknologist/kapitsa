// The Pixtral image encoder (see pixtral_vit.h).
#include "vision/pixtral_vit.h"
#include "loader/safetensors.h"
#include "util/log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace ni::vision {

using json = nlohmann::json;

namespace {
const std::string kTower = "vision_encoder.";
constexpr float kRmsEps = 1e-5f;  // every RMSNorm of the tower and the projector
// mistral-common's DATASET_MEAN and DATASET_STD (RGB)
constexpr double kMean[3] = {0.48145466, 0.4578275, 0.40821073};
constexpr double kStd[3] = {0.26862954, 0.26130258, 0.27577711};
// Rows per GEMM pass: half of kVitRowChunk, since a row of this tower costs about four times a Qwen tower's (the
// SwiGLU pass of 2048 rows is ~155 GFLOP, one command buffer of kVitCmdGflop).
constexpr int kRowChunk = kVitRowChunk / 2;

// rows [y0, y1) in parallel
template <class F>
void parallel_rows(int n, F f) {
  const int nt = std::max(1, std::min<int>(8, int(std::thread::hardware_concurrency())));
  if (n < 64 || nt == 1) {
    f(0, n);
    return;
  }
  std::vector<std::thread> th;
  const int per = (n + nt - 1) / nt;
  for (int t = 0; t < nt; ++t)
    if (t * per < n) th.emplace_back(f, t * per, std::min(n, (t + 1) * per));
  for (auto& t : th) t.join();
}

// OpenCV's cubic resize along one axis (imgproc/resize.cpp): output i reads the 4 inputs from first[i] (clamped to
// the axis) with coefficients k[4 * i ..]. The scale is 1 / (out / in) in double, the source coordinate and the
// coefficients (interpolateCubic, a = -0.75) in float.
struct CubicTaps {
  std::vector<int> first;
  std::vector<float> k;
};
CubicTaps cubic_taps(int in, int out) {
  const double scale = 1.0 / (double(out) / double(in));
  const float A = -0.75f;
  CubicTaps t;
  t.first.resize(size_t(out));
  t.k.resize(size_t(out) * 4);
  for (int d = 0; d < out; ++d) {
    float f = float((d + 0.5) * scale - 0.5);
    const int s = int(std::floor(f));
    f -= float(s);
    float* k = &t.k[size_t(d) * 4];
    k[0] = ((A * (f + 1) - 5 * A) * (f + 1) + 8 * A) * (f + 1) - 4 * A;
    k[1] = ((A + 2) * f - (A + 3)) * f * f + 1;
    k[2] = ((A + 2) * (1 - f) - (A + 3)) * (1 - f) * (1 - f) + 1;
    k[3] = 1.f - k[0] - k[1] - k[2];
    t.first[size_t(d)] = s - 1;
  }
  return t;
}

// The linears `names` (each [n, k], no bias) as one: their rows stacked, [names x n, k]
VitLin stack(VitWeights& w, const std::vector<std::string>& names, uint32_t n, uint32_t k) {
  VitLin L;
  L.N = n * uint32_t(names.size());
  L.K = k;
  L.w = w.alloc(size_t(L.N) * k * 2, "vit_w");
  for (size_t i = 0; i < names.size(); ++i) {
    const Tensor* t = w.find(names[i] + ".weight");
    if (!t || t->shape.size() != 2 || t->shape[0] != int64_t(n) || t->shape[1] != int64_t(k))
      fatal("vision: %s.weight missing or of an unexpected shape", names[i].c_str());
    w.read_bf16(names[i] + ".weight", L.w.as<uint16_t>() + i * size_t(n) * k, n, k, k);
  }
  return L;
}

struct PvitRmsParams {
  uint32_t rows, D, x_ld, y_ld;
  float eps;
};
struct PvitRopeParams {
  uint32_t rows, r0, N, heads, HD, gw;
};
struct PvitSwigluParams {
  uint32_t rows, I, y_ld, out_ld;
};
struct PvitScaleAddParams {
  uint32_t rows, D, y_ld, x_ld;
};
struct PvitMergeParams {
  uint32_t D, gw, t0, rows;
};
struct PvitOutParams {
  uint32_t rows, D, y_ld, t0, cols;
};
}  // namespace

// ---- configuration ----

bool PixtralViT::supports(const std::string& dir, PixtralViTConfig* c) {
  const json root = vit_read_json(dir + "/params.json");
  if (!root.contains("vision_encoder") || !root["vision_encoder"].is_object()) return false;
  const json& v = root["vision_encoder"];
  PixtralViTConfig q;
  bool known = false;
  try {
    q.depth = v.value("num_hidden_layers", q.depth);
    q.hidden = v.value("hidden_size", q.hidden);
    q.inter = v.value("intermediate_size", q.inter);
    q.heads = v.value("num_attention_heads", q.heads);
    q.out_hidden = root.value("dim", 0);
    q.patch = v.value("patch_size", q.patch);
    q.merge = v.value("spatial_merge_size", 1);
    q.max_side = v.value("max_image_size", v.value("image_size", q.max_side));
    q.rope_theta = v.value("rope_theta", q.rope_theta);
    q.gelu_tanh = v.value("projector_gelu_tanh_approximate", false);
    q.image_token = v.value("image_token_id", q.image_token);
    q.break_token = v.value("image_break_token_id", q.break_token);
    q.end_token = v.value("image_end_token_id", q.end_token);
    // the patch merger and the adapter as Mistral 5 Nano has them: a pre-projector RMSNorm, 2x2 patches, no bias
    known = v.value("num_channels", 3) == 3 && v.value("mm_projector_id", std::string()) == "patch_merge" &&
            v.value("add_pre_mm_projector_layer_norm", false) && !v.value("adapter_bias", true);
  } catch (const json::exception&) {
    return false;
  }
  // head dimension 128 (the attention kernel vit_pixtral.metal instantiates) and widths the GEMMs take
  const int hd = q.heads > 0 && q.hidden % q.heads == 0 ? q.hidden / q.heads : 0;
  if (!known || hd != 128 || q.hidden % 64 || q.inter % 64 || q.out_hidden < 64 || q.out_hidden % 64 || q.merge != 2 ||
      q.depth < 1 || q.patch < 1 || q.max_side < q.patch * q.merge || q.image_token < 0 || q.break_token < 0 ||
      q.end_token < 0) {
    logi("vision: %s has a vision tower of a shape Kapitsa does not run (hidden %d, %d heads, out %d): images are off",
         dir.c_str(), q.hidden, q.heads, q.out_hidden);
    return false;
  }
  bool tower = false, merger = false;  // a text-only conversion of the model has neither
  for (const std::string& n : vit_tensor_names(dir)) {
    tower = tower || n == kTower + "patch_conv.weight";
    merger = merger || n == "patch_merger.merging_layer.weight";
  }
  if (!tower || !merger) return false;
  if (c) *c = q;
  return true;
}

PixtralViT::PixtralViT(const std::string& dir, const PixtralViTConfig& c) : dir_(dir), c_(c) {
  patch_ld_ = uint32_t((3 * c_.patch * c_.patch + 63) / 64 * 64);
}

std::string PixtralViT::describe() const {
  return name() + " (" + std::to_string(c_.depth) + " blocks, width " + std::to_string(c_.hidden) + ", " +
         std::to_string(c_.patch) + "-pixel patches; images up to " + std::to_string(c_.max_side) + " pixels a side" +
         (c_.max_pixels > 0 ? " and " + std::to_string(c_.max_pixels) + " pixels" : std::string()) + ")";
}

PixtralViT::~PixtralViT() { unload(); }

// ---- the processor (CPU) ----

std::pair<int, int> pixtral_token_grid(int w, int h, const PixtralViTConfig& c) {
  if (w < 1 || h < 1) throw Error("an image has no pixels");
  // ratio = max(h / max, w / max); above 1: w = round(w / ratio), h = round(h / ratio). Python's round(): halves to
  // even, as nearbyint in the default rounding mode.
  long rw = w, rh = h;
  const double ratio = std::max(double(h) / c.max_side, double(w) / c.max_side);
  if (ratio > 1) {
    rw = long(std::nearbyint(double(w) / ratio));
    rh = long(std::nearbyint(double(h) / ratio));
  }
  if (rw < 1 || rh < 1)
    throw Error("an image is " + std::to_string(w) + " x " + std::to_string(h) +
                ": one side rounds to no pixels at the image encoder's size");
  const long f = long(c.patch) * c.merge;
  long cols = (rw - 1) / f + 1, rows = (rh - 1) / f + 1;
  if (c.max_pixels > 0 && cols * rows * f * f > c.max_pixels) {  // Kapitsa's cap: fewer tokens, the same shape
    const double beta = std::sqrt(double(cols * rows * f * f) / double(c.max_pixels));
    cols = std::max(1L, long(std::floor(double(cols) / beta)));
    rows = std::max(1L, long(std::floor(double(rows) / beta)));
  }
  return {int(cols), int(rows)};
}

std::vector<float> cv_resize_bicubic(const std::vector<uint8_t>& rgb, int w, int h, int ow, int oh) {
  std::vector<float> out(size_t(3) * oh * ow);
  if (ow == w && oh == h) {  // the same size: OpenCV copies
    parallel_rows(h, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y)
        for (int x = 0; x < w; ++x)
          for (int c = 0; c < 3; ++c) out[(size_t(c) * h + y) * w + x] = float(rgb[(size_t(y) * w + x) * 3 + c]);
    });
    return out;
  }
  const CubicTaps tx = cubic_taps(w, ow), ty = cubic_taps(h, oh);
  // the horizontal pass first, over the source rows the vertical pass reads (a large reduction skips the others)
  std::vector<int> slot(size_t(h), -1), rows;
  for (int dy = 0; dy < oh; ++dy)
    for (int j = 0; j < 4; ++j) {
      const int sy = std::clamp(ty.first[size_t(dy)] + j, 0, h - 1);
      if (slot[size_t(sy)] < 0) {
        slot[size_t(sy)] = int(rows.size());
        rows.push_back(sy);
      }
    }
  std::vector<float> tmp(rows.size() * size_t(ow) * 3);
  parallel_rows(int(rows.size()), [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const uint8_t* s = rgb.data() + size_t(rows[size_t(r)]) * w * 3;
      float* d = tmp.data() + size_t(r) * ow * 3;
      for (int dx = 0; dx < ow; ++dx) {
        const float* k = &tx.k[size_t(dx) * 4];
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
        for (int j = 0; j < 4; ++j) {
          const uint8_t* px = s + size_t(std::clamp(tx.first[size_t(dx)] + j, 0, w - 1)) * 3;
          v0 += float(px[0]) * k[j];
          v1 += float(px[1]) * k[j];
          v2 += float(px[2]) * k[j];
        }
        d[dx * 3] = v0, d[dx * 3 + 1] = v1, d[dx * 3 + 2] = v2;
      }
    }
  });
  parallel_rows(oh, [&](int y0, int y1) {
    for (int dy = y0; dy < y1; ++dy) {
      const float* k = &ty.k[size_t(dy) * 4];
      const float* s[4];
      for (int j = 0; j < 4; ++j)
        s[j] = tmp.data() + size_t(slot[size_t(std::clamp(ty.first[size_t(dy)] + j, 0, h - 1))]) * ow * 3;
      for (int c = 0; c < 3; ++c) {
        float* o = out.data() + (size_t(c) * oh + dy) * ow;
        for (int dx = 0; dx < ow; ++dx) {
          const int i = dx * 3 + c;
          o[dx] = s[0][i] * k[0] + s[1][i] * k[1] + s[2][i] * k[2] + s[3][i] * k[3];
        }
      }
    }
  });
  return out;
}

Prepared PixtralViT::prepare(const Image& im) const {
  const auto [cols, rows] = pixtral_token_grid(im.width, im.height, c_);
  const int f = c_.patch * c_.merge, W = cols * f, H = rows * f;
  std::vector<float> px = cv_resize_bicubic(im.rgb, im.width, im.height, W, H);
  // mistral-common's normalize: v / 255 in float32, then (v - mean) / std in double
  for (int c = 0; c < 3; ++c) {
    float* p = px.data() + size_t(c) * H * W;
    for (size_t i = 0; i < size_t(H) * W; ++i) p[i] = float((double(p[i] / 255.0f) - kMean[c]) / kStd[c]);
  }
  Prepared p;
  p.width = W;
  p.height = H;
  p.grid_t = 1;
  p.grid_h = rows;
  p.grid_w = cols + 1;  // a row's tokens and its mark
  p.tokens = p.grid_h * p.grid_w;
  p.pixels.resize(px.size() * 4);
  memcpy(p.pixels.data(), px.data(), p.pixels.size());
  uint8_t key[32 + 8 + 8];
  memcpy(key, im.digest.data(), 32);
  const int32_t dims[2] = {H, W};
  memcpy(key + 32, dims, 8);
  memcpy(key + 40, "pixtral-", 8);
  p.digest = sha256(key, sizeof key);
  return p;
}

std::vector<float> PixtralViT::pixel_values(const Prepared& p) const {
  std::vector<float> out(p.pixels.size() / 4);
  memcpy(out.data(), p.pixels.data(), out.size() * 4);
  return out;
}

// ---- weights ----

size_t PixtralViT::weight_bytes() const {
  const size_t H = size_t(c_.hidden), I = size_t(c_.inter), O = size_t(c_.out_hidden);
  const size_t block = 4 * H * H + 3 * I * H + 2 * H;
  const size_t proj = H + 4 * H * H + O * H + O * O;
  return 2 * (block * c_.depth + H * patch_ld_ + H + proj);
}

void PixtralViT::load() {
  if (loaded_) return;
  w_.open(dir_, "");
  const uint32_t H = uint32_t(c_.hidden), I = uint32_t(c_.inter), O = uint32_t(c_.out_hidden);
  const uint32_t K0 = uint32_t(3 * c_.patch * c_.patch);
  auto norm = [&](const std::string& name) {  // an RMSNorm's weight, [hidden]
    const Tensor* t = w_.find(name);
    if (!t || t->numel() != int64_t(H)) fatal("vision: %s missing or of an unexpected size", name.c_str());
    return w_.vec(name);
  };
  auto lin = [&](const std::string& name, uint32_t n, uint32_t k) {  // a linear without bias (its b: zeros)
    VitLin L = w_.lin(name, 0, 0, /*bias=*/false);
    if (L.N != n || L.K != k) fatal("vision: %s.weight of an unexpected shape", name.c_str());
    return L;
  };
  // patch embedding: Conv2d [hidden, 3, P, P] with stride P and no bias, as a linear over (channel, row, column),
  // its K padded with zero columns to a multiple of 64
  {
    const Tensor* t = w_.find(kTower + "patch_conv.weight");
    if (!t || t->shape.size() != 4 || t->shape[0] != int64_t(H) || t->numel() != int64_t(H) * K0)
      fatal("vision: %spatch_conv.weight missing or of an unexpected shape", kTower.c_str());
    patch_.N = H;
    patch_.K = patch_ld_;
    patch_.w = w_.alloc(size_t(H) * patch_ld_ * 2, "vit_w");
    w_.read_bf16(kTower + "patch_conv.weight", patch_.w.as<uint16_t>(), H, K0, patch_ld_);
    patch_.b = w_.alloc(size_t(H) * 2, "vit_b");
  }
  ln_pre_ = norm(kTower + "ln_pre.weight");
  blocks_.resize(size_t(c_.depth));
  for (int i = 0; i < c_.depth; ++i) {
    Block& B = blocks_[size_t(i)];
    const std::string b = kTower + "transformer.layers." + std::to_string(i) + ".";
    B.n1 = norm(b + "attention_norm.weight");
    B.n2 = norm(b + "ffn_norm.weight");
    B.qkv = stack(w_, {b + "attention.wq", b + "attention.wk", b + "attention.wv"}, H, H);
    B.wo = lin(b + "attention.wo", H, H);
    B.w13 = stack(w_, {b + "feed_forward.w1", b + "feed_forward.w3"}, I, H);
    B.w2 = lin(b + "feed_forward.w2", H, I);
  }
  proj_norm_ = norm("pre_mm_projector_norm.weight");
  merge_ = lin("patch_merger.merging_layer", H, 4 * H);
  win_ = lin("vision_language_adapter.w_in", O, H);
  wout_ = lin("vision_language_adapter.w_out", O, O);
  w_.close();
  // the language model's embeddings of the two marks: rows of tok_embeddings.weight (bf16 [vocabulary, dim])
  {
    const SafetensorsIndex idx(dir_, [](const std::string& n) { return n != "tok_embeddings.weight"; });
    const SafetensorsIndex::Entry* e = idx.find("tok_embeddings.weight");
    if (!e || e->dtype != DType::BF16 || e->shape.size() != 2 || e->shape[1] != int64_t(O) ||
        e->shape[0] <= int64_t(std::max(c_.break_token, c_.end_token)))
      fatal("vision: tok_embeddings.weight missing, not bf16 or of an unexpected shape");
    marks_.resize(size_t(2) * O);
    idx.read(*e, size_t(c_.break_token) * O * 2, marks_.data(), size_t(O) * 2);
    idx.read(*e, size_t(c_.end_token) * O * 2, marks_.data() + O, size_t(O) * 2);
  }
  w_.make_resident();
  loaded_ = true;
}

void PixtralViT::unload() {
  w_.release();
  blocks_.clear();
  marks_.clear();
  loaded_ = false;
}

// ---- the tower on the GPU ----

size_t PixtralViT::work_bytes(const Prepared& p) const {
  const size_t H = size_t(c_.hidden), I = size_t(c_.inter), PW = std::max(H, size_t(c_.out_hidden));
  const size_t N = size_t(p.height / c_.patch) * size_t(p.width / c_.patch);
  const size_t rc = std::min<size_t>(N, kRowChunk), mc = std::max<size_t>(1, rc / 4);
  return N * patch_ld_ * 2 /* patches */ + N * H * 4 /* x */ + N * H * 2 /* xn */ + 3 * N * H * 2 /* q, k, v */ +
         std::max(rc * std::max(3 * H, 2 * I), mc * PW) * 4 /* y */ + std::max(rc * I, mc * PW) * 2 /* h */ +
         64 * 1024 /* tables */;
}

void PixtralViT::encode(const Prepared& p, const Buffer& out) {
  if (!loaded_) load();
  if (p.pixels.size() != size_t(3) * p.height * p.width * 4) fatal("vision: encode without pixels");
  Gpu& g = Gpu::get();
  const int P = c_.patch, gh = p.height / P, gw = p.width / P, N = gh * gw;
  const int rows = gh / 2, cols = gw / 2, M = rows * cols;  // the token grid (without the marks)
  const int H = c_.hidden, NH = c_.heads, HD = H / NH, I = c_.inter, H4 = 4 * H, O = c_.out_hidden;
  const int K0 = 3 * P * P, KL = int(patch_ld_), PW = std::max(H, O);
  const int RC = std::min(N, kRowChunk), MC = std::max(1, RC / 4);
  std::vector<Buffer> scratch;
  auto alloc = [&](size_t bytes, const char* label) {
    scratch.push_back(g.alloc(bytes + 16, label));
    return scratch.back();
  };
  // patch rows (half [N, KL]: (channel, row, column) order, zeros after 3 * P * P) from the processor's channel
  // planes, patches in row-major order
  Buffer pix = alloc(size_t(N) * KL * 2, "pvit_patches");
  {
    const float* src = reinterpret_cast<const float*>(p.pixels.data());
    _Float16* dst = reinterpret_cast<_Float16*>(pix.ptr());
    const int W = p.width, Hh = p.height;
    parallel_rows(N, [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        const int pr = r / gw, pc = r % gw;
        _Float16* d = dst + size_t(r) * KL;
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < P; ++y) {
            const float* s = src + (size_t(c) * Hh + size_t(pr * P + y)) * W + size_t(pc * P);
            for (int x = 0; x < P; ++x) d[(c * P + y) * P + x] = _Float16(s[x]);
          }
        for (int k = K0; k < KL; ++k) d[k] = _Float16(0.0f);
      }
    });
  }
  // 2D RoPE: pair j of a head turns by row * f[2j] for j < HD/4 and by column * f[2 (j - HD/4) + 1] after, with
  // f[i] = 1 / theta^(2i / HD) in float32 (the reference's precompute_freqs_cis_2d)
  Buffer freq = alloc(size_t(HD / 2) * 4, "pvit_freq");
  for (int j = 0; j < HD / 2; ++j) {
    const int i = j < HD / 4 ? 2 * j : 2 * (j - HD / 4) + 1;
    freq.as<float>()[j] = 1.0f / std::pow(c_.rope_theta, float(2 * i) / float(HD));
  }
  Buffer x = alloc(size_t(N) * H * 4, "pvit_x");
  Buffer xn = alloc(size_t(N) * H * 2, "pvit_xn");
  Buffer qkv = alloc(size_t(3) * N * H * 2, "pvit_qkv");
  Buffer y = alloc(std::max(size_t(RC) * std::max(3 * H, 2 * I), size_t(MC) * PW) * 4, "pvit_y");
  Buffer hh = alloc(std::max(size_t(RC) * I, size_t(MC) * PW) * 2, "pvit_h");
  Buffer sc = alloc(size_t(RC) * 4, "pvit_sc");
  const Buffer Qb = qkv.view(0, size_t(N) * H * 2), Kb = qkv.view(size_t(N) * H * 2, size_t(N) * H * 2),
               Vb = qkv.view(size_t(2) * N * H * 2, size_t(N) * H * 2);
  VitCmds cs;
  auto rms = [&](Encoder& e, const Buffer& w) {  // x -> xn
    const PvitRmsParams rp{uint32_t(N), uint32_t(H), uint32_t(H), uint32_t(H), kRmsEps};
    e.use(vit_pipe("pvit_rms"));
    e.buf(0, x);
    e.buf(1, w);
    e.buf(2, xn);
    e.val(3, rp);
    e.dispatch((uint32_t(N) + 7) / 8, 1, 1, 256);
  };
  // patches -> patch embedding -> ln_pre, into x
  {
    Encoder& e = cs.at(2.0 * N * KL * H / 1e9);
    vit_gemm(e, patch_, pix, uint32_t(KL), x, uint32_t(H), N, false);
    const PvitRmsParams rp{uint32_t(N), uint32_t(H), uint32_t(H), 0, kRmsEps};
    e.use(vit_pipe("pvit_rms_f32"));
    e.buf(0, x);
    e.buf(1, ln_pre_);
    e.val(3, rp);
    e.dispatch((uint32_t(N) + 7) / 8, 1, 1, 256);
  }
  const int stop = dbg_stop_ >= 0 ? std::min(dbg_stop_, c_.depth) : c_.depth;
  for (int L = 0; L < stop; ++L) {
    const Block& B = blocks_[size_t(L)];
    rms(cs.at(0.01 * N * H / 1e6), B.n1);
    for (int r0 = 0; r0 < N; r0 += RC) {
      const int rc = std::min(RC, N - r0);
      Encoder& e = cs.at(2.0 * rc * H * 3 * H / 1e9);
      vit_gemm(e, B.qkv, xn.view(size_t(r0) * H * 2, size_t(rc) * H * 2), uint32_t(H), y, uint32_t(3 * H), rc, false);
      const PvitRopeParams rp{uint32_t(rc), uint32_t(r0), uint32_t(N), uint32_t(NH), uint32_t(HD), uint32_t(gw)};
      e.use(vit_pipe("pvit_qkv_rope"));
      e.buf(0, y);
      e.buf(1, freq);
      e.buf(2, Qb);
      e.buf(3, Kb);
      e.buf(4, Vb);
      e.val(5, rp);
      const uint32_t nthreads = uint32_t(rc) * NH * (HD / 2);
      e.dispatch((nthreads + 255) / 256, 1, 1, 256);
    }
    vit_attention(cs, Qb, Kb, Vb, xn, N, H, NH, HD);
    for (int r0 = 0; r0 < N; r0 += RC) {
      const int rc = std::min(RC, N - r0);
      vit_gemm(cs.at(2.0 * rc * H * H / 1e9), B.wo, xn.view(size_t(r0) * H * 2, size_t(rc) * H * 2), uint32_t(H),
               x.view(size_t(r0) * H * 4, size_t(rc) * H * 4), uint32_t(H), rc, true);
    }
    rms(cs.at(0.01 * N * H / 1e6), B.n2);
    for (int r0 = 0; r0 < N; r0 += RC) {
      const int rc = std::min(RC, N - r0);
      Encoder& e = cs.at(6.0 * rc * H * I / 1e9);
      vit_gemm(e, B.w13, xn.view(size_t(r0) * H * 2, size_t(rc) * H * 2), uint32_t(H), y, uint32_t(2 * I), rc, false);
      const PvitSwigluParams sp{uint32_t(rc), uint32_t(I), uint32_t(2 * I), uint32_t(I)};
      e.use(vit_pipe("pvit_swiglu"));
      e.buf(0, y);
      e.buf(1, hh);
      e.buf(2, sc);
      e.val(3, sp);
      e.dispatch(uint32_t(rc), 1, 1, 256);
      vit_gemm(e, B.w2, hh, uint32_t(I), y, uint32_t(H), rc, false);
      const PvitScaleAddParams ap{uint32_t(rc), uint32_t(H), uint32_t(H), uint32_t(H)};
      e.use(vit_pipe("pvit_scale_add"));
      e.buf(0, y);
      e.buf(1, sc);
      e.buf(2, x.view(size_t(r0) * H * 4, size_t(rc) * H * 4));
      e.val(3, ap);
      e.dispatch((uint32_t(H) + 255) / 256, uint32_t(rc), 1, 256);
    }
  }
  if (dbg_stop_ >= 0) {  // tests: the hidden state after `stop` blocks, fp32
    vit_act(cs.at(0.01), "vit_bias_f32", x, uint32_t(H), patch_.b, out, uint32_t(H), N, H, 0);
    cs.finish();
    for (Buffer& b : scratch) g.release(b);
    return;
  }
  // the projector: RMSNorm per patch, 2x2 patches as one row of 4 * hidden, the merger's linear, then the adapter
  // (linear, GELU, linear) -> the tokens' rows of out (bf16)
  rms(cs.at(0.01 * N * H / 1e6), proj_norm_);
  const Buffer mg = qkv.view(0, size_t(MC) * H4 * 2);  // q, k and v are done
  for (int m0 = 0; m0 < M; m0 += MC) {
    const int mc = std::min(MC, M - m0);
    Encoder& e = cs.at(2.0 * mc * (double(H4) * H + double(H) * O + double(O) * O) / 1e9);
    const PvitMergeParams mp{uint32_t(H), uint32_t(gw), uint32_t(m0), uint32_t(mc)};
    e.use(vit_pipe("pvit_merge"));
    e.buf(0, xn);
    e.buf(1, mg);
    e.val(2, mp);
    e.dispatch((uint32_t(H4) + 255) / 256, uint32_t(mc), 1, 256);
    vit_gemm(e, merge_, mg, uint32_t(H4), y, uint32_t(H), mc, false);
    vit_act(e, "vit_bias_act_h", y, uint32_t(H), merge_.b, hh, uint32_t(H), mc, H, 0);
    vit_gemm(e, win_, hh, uint32_t(H), y, uint32_t(O), mc, false);
    vit_act(e, "vit_bias_act_h", y, uint32_t(O), win_.b, hh, uint32_t(O), mc, O, c_.gelu_tanh ? 1u : 2u);
    vit_gemm(e, wout_, hh, uint32_t(O), y, uint32_t(O), mc, false);
    const PvitOutParams op{uint32_t(mc), uint32_t(O), uint32_t(O), uint32_t(m0), uint32_t(cols)};
    e.use(vit_pipe("pvit_out"));
    e.buf(0, y);
    e.buf(1, out);
    e.val(2, op);
    e.dispatch((uint32_t(O) + 255) / 256, uint32_t(mc), 1, 256);
  }
  cs.finish();
  // each row's mark after its tokens: [IMG_BREAK], [IMG_END] on the last row
  for (int r = 0; r < rows; ++r)
    memcpy(out.as<uint16_t>() + (size_t(r) * (cols + 1) + cols) * O, marks_.data() + (r + 1 == rows ? O : 0),
           size_t(O) * 2);
  for (Buffer& b : scratch) g.release(b);
}

}  // namespace ni::vision
