// src/program/tokenizer/pretok_o200k.cpp - the o200k and Tekken pre-tokenizers (Inkling 2, GigaChat4, Mistral 5).
// Delegates to the shared cased split (program/tokenizer/pretok_cased.hpp).
#include "basalt/program/pretok_o200k.hpp"

#include "pretok_cased.hpp"

namespace basalt::program::tokenizer {

void pretok_o200k(const char* text, size_t size, std::vector<size_t>& ends) {
    pretok_cased(text, size, ends, {true, false});
}

/// The Tekken split: the o200k expression without the contraction suffix and with numbers in groups of three counted from the end.
void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends) {
    pretok_cased(text, size, ends, {false, true});
}

}  // namespace basalt::program::tokenizer
