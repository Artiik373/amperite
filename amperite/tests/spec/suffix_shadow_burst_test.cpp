// amperite/tests/spec/suffix_shadow_burst_test.cpp - A1: verify shadow views (JSON/diff) and BurstEdit AIMD cursor.
#include "basalt/spec/suffix_drafter.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    using basalt::spec::SuffixDrafter;

    // 1. JSON & diff shadow text builders
    const std::string code = "if (x == \"hi\") {\n    return 1;\n}";
    const std::string j = SuffixDrafter::build_json_shadow_text(code);
    if (j.find("\\\"hi\\\"") == std::string::npos || j.find("\\n") == std::string::npos) {
        std::fprintf(stderr, "json shadow failed: %s\n", j.c_str());
        return 1;
    }
    const std::string d = SuffixDrafter::build_diff_shadow_text(code, '+');
    if (d.rfind("+if", 0) != 0 || d.find("\n+    return") == std::string::npos) {
        std::fprintf(stderr, "diff shadow failed: %s\n", d.c_str());
        return 1;
    }

    // 2. Shadow-view proposal when primary history has no match
    SuffixDrafter sd(3, 32, 1024);
    const std::vector<int32_t> prompt = {10, 11, 12, 13, 14};
    const std::vector<int32_t> json_shadow = {100, 101, 102, 200, 201, 202, 203};
    sd.sync(prompt.data(), prompt.size());
    sd.add_shadow_view(json_shadow.data(), json_shadow.size());
    // Model starts generating JSON-escaped tokens 100, 101, 102
    const std::vector<int32_t> gen = {100, 101, 102};
    sd.append(gen.data(), gen.size());
    int32_t out[8] = {};
    const int k = sd.propose(4, out);
    if (k != 4 || out[0] != 200 || out[1] != 201 || out[2] != 202 || out[3] != 203) {
        std::fprintf(stderr, "shadow propose failed: k=%d out=%d,%d,%d,%d\n", k, out[0], out[1], out[2], out[3]);
        return 1;
    }

    // 3. BurstEdit predicted-output cursor + AIMD sizing
    SuffixDrafter bd(3, 32, 1024);
    std::vector<int32_t> pred;
    for (int i = 0; i < 40; ++i) pred.push_back(500 + i);
    bd.set_prediction(pred.data(), pred.size());
    const std::vector<int32_t> seed = {500, 501, 502};
    bd.sync(seed.data(), seed.size());
    int32_t pout[64] = {};
    const int k1 = bd.propose(32, pout);
    if (k1 != 8 || pout[0] != 503 || pout[7] != 510) {
        std::fprintf(stderr, "burst initial failed: k1=%d first=%d last=%d\n", k1, pout[0], pout[7]);
        return 1;
    }
    bd.feedback_prediction(8, 8);
    if (bd.prediction_burst_cap() != 12) { std::fprintf(stderr, "AIMD inc failed\n"); return 1; }
    bd.feedback_prediction(3, 12);
    if (bd.prediction_burst_cap() != 6) { std::fprintf(stderr, "AIMD dec failed\n"); return 1; }

    std::printf("suffix_shadow_burst_test: PASS\n");
    return 0;
}
