// amperite/tests/program/tokenizer_seg_lru_test.cpp - verify D1 segment-level LRU cache bit-identity and speedup.
#include "basalt/program/tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace {

void split_whitespace(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    size_t i = 0;
    while (i < size) {
        size_t j = i + 1;
        while (j < size && text[j] != ' ' && text[j] != '\n') ++j;
        ends.push_back(j);
        i = j;
    }
}

void build_byte_vocab(std::string& vocab_json, std::string& merges_txt, std::string& types_json) {
    vocab_json = "{";
    types_json = "[";
    for (int b = 33; b <= 126; ++b) {
        if (b > 33) { vocab_json += ","; types_json += ","; }
        std::string s(1, (char) b);
        if (b == '"' || b == '\\') s = std::string("\\") + s;
        vocab_json += "\"" + s + "\":" + std::to_string(b - 33);
        types_json += "1";
    }
    // space (0x20 -> U+0120 = C4 A0) and newline (0x0A -> U+010A = C4 8A)
    vocab_json += ",\"\xC4\xA0\":94,\"\xC4\x8A\":95,\"<|im_start|>\":96,\"<|im_end|>\":97,\"ab\":98,\"cd\":99}";
    types_json += ",1,1,3,3,1,1]";
    merges_txt = "a b\nc d";
}

}  // namespace

int main() {
    std::string vocab, merges, types, err;
    build_byte_vocab(vocab, merges, types);

    basalt::program::Tokenizer tok_a, tok_b;
    tok_a.set_pretokenize(split_whitespace);
    tok_b.set_pretokenize(split_whitespace);
    if (!tok_a.load(vocab, merges, types, err) || !tok_b.load(vocab, merges, types, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }

    // Build a multi-turn 20-turn prompt with >20 KB of repeated segments
    std::string prompt;
    for (int t = 0; t < 20; ++t) {
        prompt += "<|im_start|>user\n";
        for (int k = 0; k < 20; ++k) prompt += "abcd efgh ijkl mnop qrst uvwx yz01 2345 6789 turn=" + std::to_string(t) + " ";
        prompt += "<|im_end|>\n";
    }

    std::vector<int32_t> cold_ids, warm_ids, fresh_ids;
    const auto t0 = std::chrono::steady_clock::now();
    if (!tok_a.encode(prompt, true, {}, {}, cold_ids, err)) { std::fprintf(stderr, "cold encode failed: %s\n", err.c_str()); return 1; }
    const auto t1 = std::chrono::steady_clock::now();
    if (!tok_a.encode(prompt, true, {}, {}, warm_ids, err)) { std::fprintf(stderr, "warm encode failed: %s\n", err.c_str()); return 1; }
    const auto t2 = std::chrono::steady_clock::now();
    // Fresh instance encodes without hitting tok_a's cache
    if (!tok_b.encode(prompt, true, {}, {}, fresh_ids, err)) { std::fprintf(stderr, "fresh encode failed: %s\n", err.c_str()); return 1; }

    if (cold_ids != warm_ids || cold_ids != fresh_ids || cold_ids.empty()) {
        std::fprintf(stderr, "mismatch: cold=%zu warm=%zu fresh=%zu\n", cold_ids.size(), warm_ids.size(), fresh_ids.size());
        return 1;
    }

    // Also test cuts + plain spans parity
    std::vector<basalt::program::Tokenizer::Span> plain = {{0, 100}};
    std::vector<size_t> cuts = {150, 400, 900};
    std::vector<int32_t> c1, c2;
    if (!tok_a.encode(prompt, true, plain, cuts, c1, err) || !tok_a.encode(prompt, true, plain, cuts, c2, err)) {
        std::fprintf(stderr, "cuts encode failed: %s\n", err.c_str());
        return 1;
    }
    if (c1 != c2) { std::fprintf(stderr, "cuts mismatch\n"); return 1; }

    const double cold_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double warm_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    std::printf("tokenizer_seg_lru_test: PASS tokens=%zu cold=%.1f us warm=%.1f us (%.1fx)\n",
                cold_ids.size(), cold_us, warm_us, cold_us / std::max(warm_us, 0.1));
    return 0;
}
