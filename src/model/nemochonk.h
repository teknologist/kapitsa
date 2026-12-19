#pragma once

#include "model/model.h"

namespace ni {

namespace q20 {
struct GroupWorld;
class ExpertStore;
}

// Native Mistral 5 Nano 95B-A7B checkpoint (params.json and consolidated shards).
class NemoChonk final : public Model {
 public:
  static constexpr int kSmallTile = 32;
  static int max_chunk();
  // Replace the placeholder rows of this chunk in all three BF16 residual streams, before the first block.
  static void encode_image_rows(Encoder& e, const std::vector<vision::EmbedRun>& runs, int pos, int rows,
                                const Buffer& streams);
  static bool is_model(const std::string& dir);
  static std::string refusal(const std::string& dir);
  static MemPlan plan(const std::string& dir, int chunk);
  NemoChonk(const std::string& dir, int chunk, const q20::GroupWorld& world);
  q20::ExpertStore* expert_store();
  const float* logits() const;
  // After an unsampled pass. A turn ending before [THINK][/THINK] can be a complete prompt.
  void save_prefill_boundary(Encoder& e, const Seq& s, Checkpoint& c, int pos);
  // With the GPU turn held, after the prompt's last pass completes and before the next pass.
  void save_readout(Checkpoint& c, bool before_controls = false) const;
  void encode_readout(Encoder& e, Seq& s, const Checkpoint& c, const SamplingParams& sp);
  ~NemoChonk() override;
  int vocab() const override { return 262144; }
  const std::vector<int>& eos_ids() const override { return eos_; }
  int prefill_chunk() const override { return chunk_; }
  bool can_snapshot() const override { return true; }
  bool grouped_passes() const override { return true; }
  void set_mem_budget(size_t bytes) override { budget_ = bytes; }
  size_t kv_bytes_per_pos() const override;
  size_t kv_grow_held(const Seq& s) const override;
  std::unique_ptr<Seq> new_seq(int limit, int initial = -1) override;
  bool reserve(Seq& s, int need) override;
  void drop_kv(Seq& s) override;
  void reset(Seq& s) override;
  Checkpoint new_checkpoint() override;
  void save(Encoder& e, const Seq& s, Checkpoint& c, int pos) override;
  void restore(Encoder& e, Seq& s, const Checkpoint& c) override;
  bool copy_prefix(Encoder& e, const Seq& src, Seq& dst, int n) override;
  void encode_step(Encoder& e, Seq& s, int pos, const SamplingParams& sp, uint32_t step, bool sample = true) override;
  void encode_prefill(Encoder& e, Seq& s, int pos, int rows, const SamplingParams& sp, uint32_t step, bool sample,
                      Checkpoint* snap = nullptr, int snap_row = 0) override;

 private:
  void sample_logits(Encoder& e, Seq& s, int end, const SamplingParams& sp, uint32_t step);
  struct Weights;
  std::unique_ptr<Weights> w_;
  std::vector<int> eos_{2};
  int chunk_;
  size_t budget_ = 0;
};

}  // namespace ni
