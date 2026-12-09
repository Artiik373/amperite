// A small synthetic F8_E4M3 PLE table (one E4M3 code per value, one FP32 scale beside it) through PleTable: every
// element against an independent decode of the code's fields times the scale.  The first rows hold all 256 codes
// (NaN codes included); later rows are random.  Single reads, issue/collect and the Direct reader read the same file.
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;

constexpr uint32_t kTypeF8 = 44;    // the type id this reader names "F8_E4M3"
constexpr uint32_t kTypeF32 = 0;
constexpr uint32_t kRows = 4096;
constexpr float kScale = 0.005126953125f;   // a scale that is not a power of two

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

void put_name(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

uint8_t code(uint32_t row, int i) {
    if (row < 2) return (uint8_t) (row * k::PLE_HEAD_DIM + i);   // 320 values: every code at least once
    std::mt19937 rng(row * 2654435761u + 5u);
    return (uint8_t) rng();
}

// sign, exponent and mantissa read out by hand
float e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 0xF, m = c & 0x7;
    const double sign = (c & 0x80) ? -1.0 : 1.0;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    const double mag = e == 0 ? m / 8.0 * std::pow(2.0, -6) : (1.0 + m / 8.0) * std::pow(2.0, e - 7);
    return (float) (sign * mag * (double) kScale);   // exact: a 4-bit significand times an 8-bit one
}

bool same(float got, float want) { return std::isnan(want) ? std::isnan(got) : got == want; }

bool write_gguf(const std::string& path) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 2);             // tensors
    put<uint64_t>(b, 0);             // metadata
    put_name(b, "per_layer_token_embd.scale");
    put<uint32_t>(b, 1);
    put<uint64_t>(b, 1);
    put<uint32_t>(b, kTypeF32);
    put<uint64_t>(b, 0);
    put_name(b, "per_layer_token_embd.weight");
    put<uint32_t>(b, 2);
    put<uint64_t>(b, k::PLE_HEAD_DIM);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, kTypeF8);
    put<uint64_t>(b, 32);            // after the scale, at the next 32-byte boundary
    b.resize((b.size() + 31) / 32 * 32);
    put<float>(b, kScale);
    b.resize(b.size() + 28);
    for (uint32_t r = 0; r < kRows; ++r)
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) b.push_back(code(r, i));
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

void check_rows(const k::PleTable& table, const char* what, const std::vector<uint32_t>& rows, long long& checked,
                int& bad) {
    for (uint32_t r : rows) {
        float got[k::PLE_HEAD_DIM];
        table.read_row(r, got);
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            ++checked;
            if (!same(got[i], e4m3_value(code(r, i)))) {
                if (bad < 8)
                    std::fprintf(stderr, "%s row %u element %d: got %g, want %g\n", what, r, i, (double) got[i],
                                 (double) e4m3_value(code(r, i)));
                ++bad;
            }
        }
    }
}

}  // namespace

int main() {
    const std::string path = (std::filesystem::temp_directory_path() / "ple_f8_parity.gguf").string();
    if (!write_gguf(path)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    long long checked = 0;
    int bad = 0;
    std::vector<uint32_t> probes = {0, 1, kRows - 1};
    std::mt19937 rng(7);
    for (int i = 0; i < 64; ++i) probes.push_back(rng() % kRows);

    std::string err;
    k::PleTable table;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    if (!table.open(path, err, mo)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    if (std::strcmp(table.format(), "F8_E4M3") != 0 || table.rows() != kRows) {
        std::fprintf(stderr, "open gave %s x %llu, expected F8_E4M3 x %u\n", table.format(),
                     (unsigned long long) table.rows(), kRows);
        return 1;
    }
    k::PleHostView v;
    if (!table.host_view(v) || v.fmt != 3 || v.f8_scale != kScale || v.row_bytes != (uint32_t) k::PLE_HEAD_DIM) {
        std::fprintf(stderr, "host_view does not describe the F8 table\n");
        return 1;
    }
    check_rows(table, "mapped", probes, checked, bad);

    uint32_t batch[k::PLE_N_HEADS];
    for (int h = 0; h < k::PLE_N_HEADS; ++h) batch[h] = probes[(h * 5) % probes.size()];
    std::vector<float> out(k::PLE_N_HEADS * k::PLE_HEAD_DIM);
    if (!table.issue(batch) || !table.collect(out.data(), err)) {
        std::fprintf(stderr, "issue/collect: %s\n", err.c_str());
        return 1;
    }
    for (int h = 0; h < k::PLE_N_HEADS; ++h)
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            ++checked;
            if (!same(out[h * k::PLE_HEAD_DIM + i], e4m3_value(code(batch[h], i)))) {
                if (bad < 8) std::fprintf(stderr, "batch row %u element %d differs\n", batch[h], i);
                ++bad;
            }
        }
    table.close();

    k::PleTable direct;
    k::PleIoOptions dopt;
    dopt.mode = k::PleIo::Direct;
    dopt.cache_rows = 1u << 16;
    if (!direct.open(path, err, dopt)) {
        std::fprintf(stderr, "direct open: %s\n", err.c_str());
        return 1;
    }
    check_rows(direct, "direct", probes, checked, bad);
    direct.close();

    std::filesystem::remove(path);
    std::printf("F8_E4M3 PLE parity: %u-row synthetic table, %lld elements checked, %s\n", kRows, checked,
                bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
