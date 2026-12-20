// amperite/tests/kernels/q4u_expert_parity.cpp - Q4_U (type 50) grouped expert kernels, CPU rows and prompt dequant.
// Parity against exact double dequantized weights, plus a decode microbench at Qwen4's 2048 x 512 expert geometry.
#include "basalt/kernels/q4u_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::kernels;

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        cudaError_t e__ = (x);                                                                                     \
        if (e__ != cudaSuccess) {                                                                                  \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__));           \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

struct Matrix {
    std::vector<uint8_t> packed;
    std::vector<double> ref;  // exact dequantized weights [rows * K]
};

Matrix make_matrix(int rows, int K, uint32_t seed) {
    Matrix m;
    const int nu = K / 256, tiles = rows / 16;
    const size_t size = (size_t) tiles * nu * 16;
    m.packed.assign((size_t) (size * q4u::kBlockBytes), 0);
    m.ref.assign((size_t) rows * K, 0.0);
    uint32_t* xq = reinterpret_cast<uint32_t*>(m.packed.data());
    uint32_t* xd = reinterpret_cast<uint32_t*>(m.packed.data() + size * 128);
    uint8_t* xm = m.packed.data() + size * 132;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(0.002f, 0.025f);
    std::uniform_real_distribution<float> dm_dist(0.0005f, 0.005f);
    std::uniform_int_distribution<int> ms_dist(0, 63);
    std::uniform_int_distribution<int> q_dist(0, 15);
    for (int row = 0; row < rows; ++row) {
        const int ig = row / 16, r = row & 15, r_hi = r >> 3, r_lo = r & 7;
        for (int u = 0; u < nu; ++u) {
            const half dh = __float2half(d_dist(rng));
            const half dmh = __float2half(dm_dist(rng));
            const uint8_t msc = (uint8_t) ms_dist(rng);
            half2 h2 = __halves2half2(dh, dmh);
            uint32_t bits;
            std::memcpy(&bits, &h2, 4);
            xd[(ig * nu + u) * 16 + r] = bits;
            xm[(ig * nu + u) * 16 + r] = msc;
            const double d = (double) __half2float(dh);
            const double mn = (double) __half2float(dmh) * (double) msc;
            for (int idx = 0; idx < 256; ++idx) {
                const int q = q_dist(rng);
                m.ref[(size_t) (row * K + u * 256 + idx)] = d * (double) q - mn;
                const int j = idx >> 6, off = idx & 63, hi = off >> 5, rem = off & 31;
                const int word = rem >> 4, t = (rem & 15) >> 2, b = rem & 3;
                const uint32_t enc = (uint32_t) (q ^ 8);
                const size_t w = ((size_t) (ig * nu + u) * 128 + j * 32 + r_lo * 4 + t) * 4 + word * 2 + r_hi;
                xq[w] |= enc << (b * 8 + hi * 4);
            }
        }
    }
    return m;
}

struct Expert {
    std::vector<uint8_t> blob;
    Matrix gate, up, down;
};

Expert make_expert(int H, int FF, uint32_t seed) {
    Expert e;
    e.gate = make_matrix(FF, H, seed);
    e.up = make_matrix(FF, H, seed + 1);
    e.down = make_matrix(H, FF, seed + 2);
    e.blob.reserve(e.gate.packed.size() + e.up.packed.size() + e.down.packed.size());
    e.blob.insert(e.blob.end(), e.gate.packed.begin(), e.gate.packed.end());
    e.blob.insert(e.blob.end(), e.up.packed.begin(), e.up.packed.end());
    e.blob.insert(e.blob.end(), e.down.packed.begin(), e.down.packed.end());
    return e;
}

double dot_row(const std::vector<double>& W, const std::vector<double>& x, int row, int K) {
    double s = 0.0;
    const double* w = W.data() + (size_t) row * K;
    for (int k = 0; k < K; ++k) s += w[k] * x[(size_t) k];
    return s;
}

double rel_rms(const std::vector<float>& got, const std::vector<double>& ref) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = (double) got[i] - ref[i];
        se += e * e;
        sr += ref[i] * ref[i];
    }
    return sr > 0.0 ? std::sqrt(se / sr) : 0.0;
}

bool test_grouped(int H, int FF) {
    const int n_groups = 3;
    const int counts[n_groups] = {9, 1, 6};
    const int total = 16, T = 4, cap = total;
    std::vector<Expert> experts;
    for (int g = 0; g < n_groups; ++g) experts.push_back(make_expert(H, FF, 400u + (uint32_t) g * 17u));

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t) T * H);
    std::vector<double> xd(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = nd(rng);
        xd[i] = (double) x[i];
    }
    std::vector<int32_t> start(n_groups + 1, 0);
    for (int g = 0; g < n_groups; ++g) start[(size_t) g + 1] = start[(size_t) g] + counts[g];
    std::vector<int32_t> dst(total), tok(total);
    for (int e = 0; e < total; ++e) {
        dst[(size_t) e] = (e * 5 + 3) % total;
        tok[(size_t) e] = (e * 3) % T;
    }

    std::vector<double> ref((size_t) total * H, 0.0);
    std::vector<double> h(std::max(H, FF));
    for (int e = 0; e < total; ++e) {
        int g = 0;
        while (g + 1 < n_groups && e >= start[(size_t) g + 1]) ++g;
        std::vector<double> xrow((size_t) H);
        for (int k = 0; k < H; ++k) xrow[(size_t) k] = xd[(size_t) tok[(size_t) e] * H + k];
        for (int r = 0; r < FF; ++r) {
            const double gv = dot_row(experts[(size_t) g].gate.ref, xrow, r, H);
            const double uv = dot_row(experts[(size_t) g].up.ref, xrow, r, H);
            h[(size_t) r] = (gv / (1.0 + std::exp(-gv))) * uv;
        }
        std::vector<double> hrow(h.begin(), h.begin() + FF);
        for (int r = 0; r < H; ++r) ref[(size_t) dst[(size_t) e] * H + r] = dot_row(experts[(size_t) g].down.ref, hrow, r, FF);
    }

    const int64_t blob_bytes = q4u::expert_blob_bytes(H, FF);
    bool ok = true;
    // CPU scalar rows and the native format/layout wiring
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(50, 50, H, FF, f, err, 0.0f, 50)) {
        std::printf("  native_fmt failed: %s\n", err.c_str());
        return false;
    }
    const NativeExpertLayout L = native_expert_layout(50, 50, H, FF, 0.0f, 50);
    if (f.bytes != (size_t) blob_bytes || L.bytes != (size_t) blob_bytes || !native_expert_supported(50, 50, H, FF, 50) ||
        native_expert_act_bytes(f) != (size_t) H * 4) {
        std::printf("  layout/format mismatch: f=%zu L=%zu blob=%lld\n", f.bytes, L.bytes, (long long) blob_bytes);
        return false;
    }
    std::vector<float> out_cpu((size_t) total * H, 0.0f);
    std::vector<float> h_cpu((size_t) FF);
    for (int e = 0; e < total; ++e) {
        int g = 0;
        while (g + 1 < n_groups && e >= start[(size_t) g + 1]) ++g;
        const void* act[1] = {x.data() + (size_t) tok[(size_t) e] * H};
        float* ffp[1] = {h_cpu.data()};
        cpu::native_gu_rows(f, experts[(size_t) g].blob.data(), act, 1, ffp, 0, FF);
        const void* hp[1] = {h_cpu.data()};
        float* outp[1] = {out_cpu.data() + (size_t) dst[(size_t) e] * H};
        cpu::native_down_rows(f, experts[(size_t) g].blob.data(), hp, 1, outp, 0, H);
    }
    const double cpu_rel = rel_rms(out_cpu, ref);
    std::printf("  CPU rows H=%d FF=%d : rms_rel=%.6f %s\n", H, FF, cpu_rel, cpu_rel <= 2e-4 ? "OK" : "FAIL");
    if (cpu_rel > 2e-4) ok = false;

    // GPU grouped experts through native_expert_grouped
    std::vector<uint8_t*> d_blob(n_groups);
    std::vector<unsigned long long> h_ptr(n_groups);
    for (int g = 0; g < n_groups; ++g) {
        CK(cudaMalloc(&d_blob[(size_t) g], experts[(size_t) g].blob.size()));
        CK(cudaMemcpy(d_blob[(size_t) g], experts[(size_t) g].blob.data(), experts[(size_t) g].blob.size(),
                      cudaMemcpyHostToDevice));
        h_ptr[(size_t) g] = (unsigned long long) d_blob[(size_t) g];
    }
    unsigned long long* d_ptr = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    uint8_t* d_scr = nullptr;
    int32_t *d_start = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_ng = nullptr;
    CK(cudaMalloc(&d_ptr, h_ptr.size() * sizeof(unsigned long long)));
    CK(cudaMemcpy(d_ptr, h_ptr.data(), h_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_x, x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out, out_cpu.size() * sizeof(float)));
    CK(cudaMemset(d_out, 0xCD, out_cpu.size() * sizeof(float)));
    const size_t scr_bytes = native_expert_scratch_bytes(L, cap);
    CK(cudaMalloc(&d_scr, scr_bytes));
    CK(cudaMalloc(&d_start, start.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_start, start.data(), start.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dst, dst.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_dst, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tok, tok.size() * sizeof(int32_t)));
    CK(cudaMemcpy(d_tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ng, sizeof(int32_t)));
    CK(cudaMemcpy(d_ng, &n_groups, sizeof(int32_t), cudaMemcpyHostToDevice));
    native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, n_groups, cap, d_x, d_scr, d_out, nullptr, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> out_gpu(out_cpu.size());
    CK(cudaMemcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const double gpu_rel = rel_rms(out_gpu, ref);
    std::printf("  GPU grouped H=%d FF=%d : rms_rel=%.6f %s\n", H, FF, gpu_rel, gpu_rel <= 0.01 ? "OK" : "FAIL");
    if (gpu_rel > 0.01) ok = false;
    const double cpu_gpu = rel_rms(out_gpu, std::vector<double>(out_cpu.begin(), out_cpu.end()));
    std::printf("  GPU vs CPU rows : rms_rel=%.6f\n", cpu_gpu);

    // prompt dequant: gate/up interleaved f16 and down f16 against the exact weights
    const int FFH = FF * H;
    std::vector<uint16_t> d16((size_t) 2 * FFH);
    uint16_t* d16_dev = nullptr;
    CK(cudaMalloc(&d16_dev, d16.size() * sizeof(uint16_t)));
    iq_dequant_gu_f16(50, d_blob[0], d_blob[0] + experts[0].gate.packed.size(), FF, H, d16_dev, nullptr, nullptr, 50);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(d16.data(), d16_dev, d16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    double dq_se = 0.0, dq_sr = 0.0, dq_max = 0.0;
    for (int r = 0; r < FF; ++r) {
        for (int k = 0; k < H; ++k) {
            const double g = (double) __half2float(__ushort_as_half(d16[(size_t) (2 * r) * H + k]));
            const double u = (double) __half2float(__ushort_as_half(d16[(size_t) (2 * r + 1) * H + k]));
            const double rg = experts[0].gate.ref[(size_t) r * H + k];
            const double ru = experts[0].up.ref[(size_t) r * H + k];
            dq_se += (g - rg) * (g - rg) + (u - ru) * (u - ru);
            dq_sr += rg * rg + ru * ru;
            dq_max = std::max({dq_max, std::fabs(g - rg), std::fabs(u - ru)});
        }
    }
    const double dq_rel = std::sqrt(dq_se / dq_sr);
    std::printf("  dequant gate/up f16 : rms_rel=%.6f max_abs=%.6f %s\n", dq_rel, dq_max, dq_rel <= 1e-3 ? "OK" : "FAIL");
    if (dq_rel > 1e-3) ok = false;

    std::vector<uint16_t> d16d((size_t) H * FF);
    CK(cudaMemcpy(d16_dev, d16d.data(), 0, cudaMemcpyHostToDevice));
    q4u::dequant_f16(d_blob[0] + experts[0].gate.packed.size() + experts[0].up.packed.size(), H, FF, d16_dev, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(d16d.data(), d16_dev, d16d.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    double dd_se = 0.0, dd_sr = 0.0;
    for (int r = 0; r < H; ++r) {
        for (int k = 0; k < FF; ++k) {
            const double got = (double) __half2float(__ushort_as_half(d16d[(size_t) r * FF + k]));
            const double rv = experts[0].down.ref[(size_t) r * FF + k];
            dd_se += (got - rv) * (got - rv);
            dd_sr += rv * rv;
        }
    }
    const double dd_rel = std::sqrt(dd_se / dd_sr);
    std::printf("  dequant down f16 : rms_rel=%.6f %s\n", dd_rel, dd_rel <= 1e-3 ? "OK" : "FAIL");
    if (dd_rel > 1e-3) ok = false;

    // prompt path: 16 FP16 rows in expert-block order, gate/up + SwiGLU + down straight from the blobs
    std::vector<uint16_t> x16((size_t) total * H);
    for (int e = 0; e < total; ++e)
        for (int k = 0; k < H; ++k)
            x16[(size_t) e * H + k] = __half_as_ushort(__float2half_rn(x[(size_t) tok[(size_t) e] * H + k]));
    uint16_t* d_x16 = nullptr;
    float* d_out2 = nullptr;
    CK(cudaMalloc(&d_x16, x16.size() * sizeof(uint16_t)));
    CK(cudaMemcpy(d_x16, x16.data(), x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out2, out_cpu.size() * sizeof(float)));
    CK(cudaMemset(d_out2, 0, out_cpu.size() * sizeof(float)));
    const void* const* blob_ptrs = reinterpret_cast<const void* const*>(d_blob.data());
    if (!q4u::expert_rows(blob_ptrs, counts, n_groups, H, FF, d_x16, d_out2, nullptr)) {
        std::printf("  prompt expert_rows returned false\n");
        ok = false;
    } else {
        CK(cudaDeviceSynchronize());
        std::vector<float> out_p(out_cpu.size());
        CK(cudaMemcpy(out_p.data(), d_out2, out_p.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<double> p_ref(ref.size());
        for (int e = 0; e < total; ++e)
            std::memcpy(&p_ref[(size_t) e * H], &ref[(size_t) dst[(size_t) e] * H], (size_t) H * sizeof(double));
        const double p_rel = rel_rms(out_p, p_ref);
        std::printf("  prompt expert_rows H=%d FF=%d : rms_rel=%.6f %s\n", H, FF, p_rel, p_rel <= 0.01 ? "OK" : "FAIL");
        if (p_rel > 0.01) ok = false;
    }

    for (void* p : std::vector<void*>{d_ptr, d_x, d_out, d_scr, d_start, d_dst, d_tok, d_ng, d16_dev, d_x16, d_out2})
        cudaFree(p);
    for (uint8_t* p : d_blob) cudaFree(p);
    return ok;
}

bool bench_grouped() {
    const int H = 2048, FF = 512, G = 8, T = 1, cap = G;
    Expert ex = make_expert(H, FF, 900u);
    const size_t blob_b = ex.blob.size();
    uint8_t* blob = nullptr;
    CK(cudaMalloc(&blob, blob_b));
    CK(cudaMemcpy(blob, ex.blob.data(), blob_b, cudaMemcpyHostToDevice));
    std::vector<unsigned long long> h_ptr(G, (unsigned long long) blob);
    std::vector<int32_t> start(G + 1, 0), dst(G), tok(G, 0);
    for (int g = 0; g < G; ++g) {
        start[(size_t) g + 1] = g + 1;
        dst[(size_t) g] = g;
    }
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_ng = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    uint8_t* d_scr = nullptr;
    CK(cudaMalloc(&d_ptr, G * sizeof(unsigned long long)));
    CK(cudaMemcpy(d_ptr, h_ptr.data(), G * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_start, (G + 1) * sizeof(int32_t)));
    CK(cudaMemcpy(d_start, start.data(), (G + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dst, G * sizeof(int32_t)));
    CK(cudaMemcpy(d_dst, dst.data(), G * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_tok, G * sizeof(int32_t)));
    CK(cudaMemcpy(d_tok, tok.data(), G * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ng, sizeof(int32_t)));
    CK(cudaMemcpy(d_ng, &G, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_x, (size_t) T * H * sizeof(float)));
    CK(cudaMemset(d_x, 0, (size_t) T * H * sizeof(float)));
    CK(cudaMalloc(&d_out, (size_t) G * H * sizeof(float)));
    const NativeExpertLayout L = native_expert_layout(50, 50, H, FF, 0.0f, 50);
    const size_t scr = native_expert_scratch_bytes(L, cap);
    CK(cudaMalloc(&d_scr, scr));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, G, cap, d_x, d_scr, d_out, nullptr, 0);
    CK(cudaDeviceSynchronize());
    const int iters = 30;
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i)
        native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, G, cap, d_x, d_scr, d_out, nullptr, 0);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    const double us = ms * 1000.0 / iters;
    const double gbps = (double) G * (double) blob_b / (us * 1e-6) / 1e9;
    std::printf("  microbench grouped H=%d FF=%d entries=%d : %.1f us/window, %.0f GB/s weight read (scratch %.1f MiB)\n",
                H, FF, G, us, gbps, (double) scr / 1048576.0);

    // prompt batch: 8 experts of 16 rows each (128 FP16 rows), one call
    const int PB = 8, PROWS = 16, PBT = PB * PROWS;
    std::vector<uint16_t> x16((size_t) PBT * H, 0);
    uint16_t* d_x16 = nullptr;
    float* d_po = nullptr;
    CK(cudaMalloc(&d_x16, x16.size() * sizeof(uint16_t)));
    CK(cudaMemset(d_x16, 0, x16.size() * sizeof(uint16_t)));
    CK(cudaMalloc(&d_po, (size_t) PBT * H * sizeof(float)));
    std::vector<const void*> pb(PB, blob);
    std::vector<int> prows(PB, PROWS);
    for (int i = 0; i < 3; ++i) q4u::expert_rows(pb.data(), prows.data(), PB, H, FF, d_x16, d_po, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a));
    for (int i = 0; i < 20; ++i) q4u::expert_rows(pb.data(), prows.data(), PB, H, FF, d_x16, d_po, nullptr);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float pms = 0.0f;
    CK(cudaEventElapsedTime(&pms, a, b));
    const double pus = pms * 1000.0 / 20.0;
    const double sets = (double) PB * ((PROWS + 7) / 8);
    std::printf("  microbench prompt rows H=%d FF=%d experts=%d rows=%d : %.1f us/batch, %.0f GB/s weight read\n",
                H, FF, PB, PBT, pus, sets * (double) blob_b / (pus * 1e-6) / 1e9);

    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    for (void* p : std::vector<void*>{blob, d_ptr, d_start, d_dst, d_tok, d_ng, d_x, d_out, d_scr, d_x16, d_po})
        cudaFree(p);
    return true;
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::fprintf(stderr, "no CUDA device\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major != 8 || prop.minor != 6) {
        std::fprintf(stderr, "q4u_expert_parity: needs an sm_86 device\n");
        return 77;
    }
    bool ok = true;
    if (!test_grouped(2048, 512)) ok = false;
    if (!bench_grouped()) ok = false;
    std::printf("q4u_expert_parity: %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
