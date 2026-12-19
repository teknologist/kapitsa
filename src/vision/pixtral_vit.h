// The Pixtral image encoder of Mistral's native checkpoints (params.json's "vision_encoder"; Mistral 5 Nano, the model
// NemoChonk runs): mistral-common's image processor (the longer side at most max_image_size, whole tokens of
// patch x merge pixels, OpenCV's bicubic resize of float pixels, normalize, 14x14 patches) and the ViT (blocks of
// RMSNorm + attention with 2D RoPE + SwiGLU, no position table, no bias anywhere), then the projector (RMSNorm, the
// 2x2 patch merger, a two-layer adapter to the language model's width). Mistral 5 Nano: 30 blocks of width 2048 and
// head dimension 128. Weights bf16, run on the prefill GEMMs; the small kernels in vit_pixtral.metal.
//
// The prompt: mistral-common lays an image of h x w tokens out as h rows of w [IMG] tokens, each followed by
// [IMG_BREAK], the last by [IMG_END]. Here those h * (w + 1) rows are the image's rows (Prepared: grid_h = h,
// grid_w = w + 1): the marks' rows are the language model's own embeddings of the two mark tokens, read from its
// embedding table. So the chat template writes one placeholder ([IMG]) per image, as for every other encoder, and the
// language model sees at every position the embedding the reference gives it.
#pragma once
#include "vision/encoder.h"
#include "vision/vit_common.h"

#include <string>
#include <utility>
#include <vector>

namespace ni::vision {

struct PixtralViTConfig {
  int depth = 30, hidden = 2048, inter = 6144, heads = 16, out_hidden = 3072;
  int patch = 14, merge = 2;
  int max_side = 1540;     // the processor's cap on an image's longer side (pixels)
  float rope_theta = 10000.0f;
  bool gelu_tanh = false;  // the adapter's GELU: the tanh approximation (projector_gelu_tanh_approximate), else erf
  int image_token = 10, break_token = 12, end_token = 13;  // [IMG], [IMG_BREAK], [IMG_END]
  long max_pixels = 0;     // Kapitsa's cap on the pixels an image keeps (0: only the processor's own limit)
};

// The processor's token grid for a w x h image, {columns, rows} (mistral-common's ImageEncoder._image_to_num_tokens,
// Python's rounding): the image is then resized to columns x rows tokens of patch x merge pixels, whatever its aspect
// ratio. With c.max_pixels > 0 the grid shrinks further until its pixels fit. Throws Error for an image that rounds to
// no pixels on a side.
std::pair<int, int> pixtral_token_grid(int w, int h, const PixtralViTConfig& c);
// OpenCV's resize(..., INTER_CUBIC) of 8-bit RGB rows taken as float32, as mistral-common calls it: 4 taps per axis
// (a = -0.75), no antialiasing, edges repeated, values not clipped. Returns float32 channel planes [3][oh][ow].
std::vector<float> cv_resize_bicubic(const std::vector<uint8_t>& rgb, int w, int h, int ow, int oh);

class PixtralViT : public ImageEncoder {
 public:
  PixtralViT(const std::string& dir, const PixtralViTConfig& c);
  ~PixtralViT() override;
  static bool supports(const std::string& dir, PixtralViTConfig* c);  // a Pixtral tower Kapitsa runs in dir's files

  std::string name() const override { return "Pixtral ViT"; }
  std::string describe() const override;
  int placeholder() const override { return c_.image_token; }
  int out_dim() const override { return c_.out_hidden; }
  Prepared prepare(const Image& im) const override;
  size_t weight_bytes() const override;
  size_t work_bytes(const Prepared& p) const override;
  bool loaded() const override { return loaded_; }
  void load() override;
  void unload() override;
  void encode(const Prepared& p, const Buffer& out) override;

  const PixtralViTConfig& config() const { return c_; }
  // The processor's output as mistral-common returns it ([3, H, W], float32): for checks against it.
  std::vector<float> pixel_values(const Prepared& p) const override;
  // Tests: the hidden state after `layers` blocks (fp32 [patches, hidden], patches in row-major order; 0: after
  // ln_pre) instead of the embeddings, when set before encode() (then out must hold patches x hidden floats).
  void set_debug_stop(int layers) override { dbg_stop_ = layers; }
  int debug_rows(const Prepared& p) const override { return (p.height / c_.patch) * (p.width / c_.patch); }
  int debug_width() const override { return c_.hidden; }

 private:
  struct Block {
    Buffer n1, n2;     // attention_norm, ffn_norm
    VitLin qkv, wo;    // wq, wk and wv stacked: [3 * hidden, hidden]
    VitLin w13, w2;    // w1 and w3 stacked: [2 * inter, hidden]
  };

  std::string dir_;
  PixtralViTConfig c_;
  VitWeights w_;  // the vision tensors: headers while loading, then our own buffers
  bool loaded_ = false;
  uint32_t patch_ld_ = 0;  // a patch row's 3 * P * P values padded to a multiple of 64 (588 -> 640)
  VitLin patch_;           // [hidden, patch_ld_] in (channel, row, column) order
  Buffer ln_pre_, proj_norm_;
  std::vector<Block> blocks_;
  VitLin merge_, win_, wout_;
  std::vector<uint16_t> marks_;  // bf16 [2, out_hidden]: the language model's embeddings of [IMG_BREAK], [IMG_END]
  int dbg_stop_ = -1;
};

}  // namespace ni::vision
