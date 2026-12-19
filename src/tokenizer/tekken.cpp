#include "tokenizer/tokenizer.h"
#include "api/common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace ni {

void Tokenizer::load_tekken(const std::string& path) {
  std::ifstream input(path);
  const auto j = nlohmann::json::parse(input, nullptr, false);
  const auto bad = [&] { throw std::runtime_error(path + ": invalid Tekken v15 vocabulary"); };
  if (!j.is_object() || !j.contains("config") || !j.contains("special_tokens") || !j.contains("vocab")) bad();
  const auto& c = j.at("config");
  const auto& special = j.at("special_tokens");
  const auto& vocab = j.at("vocab");
  constexpr const char* pattern =
      R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|)"
      R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|)"
      R"(\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  if (c.contains("pattern") && c.at("pattern") != pattern) bad();
  const int base = c.value("default_num_special_tokens", 0), size = c.value("default_vocab_size", 0);
  if (c.value("version", "") != "v15" || base <= 0 || size <= base || !special.is_array() || !vocab.is_array() ||
      special.size() != size_t(base) || vocab.size() != size_t(size - base)) bad();
  split_ = Split::TekkenV15;
  id_to_bytes_.resize(size);
  added_id_.resize(size);
  special_.resize(size);
  for (const auto& entry : special) {
    const int id = entry.at("rank");
    const std::string text = entry.at("token_str");
    if (id < 0 || id >= base || text.empty() || added_id_[id]) bad();
    added_id_[id] = true;
    special_[id] = entry.value("is_control", true);
    id_to_bytes_[id] = text;
    added_.emplace_back(text, id);
  }
  index_added();
  vocab_.reserve(vocab.size());
  for (const auto& entry : vocab) {
    const int rank = entry.at("rank");
    if (rank < 0 || rank >= size - base) bad();
    std::string& raw = id_to_bytes_[base + rank];
    if (!raw.empty() || !api::base64_decode(entry.at("token_bytes"), &raw) || raw.empty() ||
        !vocab_.emplace(raw, base + rank).second) bad();
  }
  for (int b = 0; b < 256; ++b) {
    auto it = vocab_.find(std::string(1, char(b)));
    if (it == vocab_.end()) bad();
    byte_id_[b] = it->second;
  }
  // The byte rank of the concatenation is the merge priority. No Unicode normalization or byte remapping.
  merges_.reserve(vocab.size());
  for (const auto& [bytes, id] : vocab_) {
    for (size_t split = 1; split < bytes.size(); ++split) {
      const auto a = vocab_.find(bytes.substr(0, split));
      if (a == vocab_.end() || a->second >= id) continue;
      const auto b = vocab_.find(bytes.substr(split));
      if (b != vocab_.end() && b->second < id)
        merges_[(uint64_t(a->second) << 32) | uint32_t(b->second)] = {id, id};
    }
  }
}

}  // namespace ni
