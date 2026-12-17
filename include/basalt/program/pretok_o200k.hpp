// include/basalt/program/pretok_o200k.hpp - the o200k pre-tokenizer (OpenAI's o200k split): the text cut into the pieces BPE
// merges, each piece's end offset into `ends`.
#pragma once

#include <cstddef>
#include <vector>

namespace basalt::program::tokenizer {

void pretok_o200k(const char* text, size_t size, std::vector<size_t>& ends);
/// The same split without the contraction suffix, one number a piece (Mistral's Tekken, Mistral 5 Nano).
void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::program::tokenizer
