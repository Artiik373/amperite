// tests/models/museglimmer/q4u_prompt_parity.cpp - the Q4_U prompt products (per-256-block 4-bit activation
// quantization, m16n8k64 s4 MMA, asymmetric block-min correction, fused SwiGLU) against a CPU double reference over
// the same quantized codes, plus microbench lines at Muse Glimmer's gate and down shapes. Exits 77 without a GPU.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace basalt::models::museglimmer {
int64_t q4u_prompt_act_bytes(int64_t rows, int64_t K);
void q4u_prompt_rms_inv(const float* x, float eps, int64_t rows, int64_t K, float* inv, void* stream);
void q4u_prompt_quantize_norm(const float* x, const float* w, const float* inv, int64_t rows, int64_t K, void* act,
                              void* stream);
void q4u_prompt_rms_quant_norm(const float* x, const float* w, float eps, int64_t rows, int64_t K, void* act,
                               void* stream);
void q4u_prompt_quantize_bf16(const uint16_t* x, int64_t rows, int64_t K, void* act, void* stream);
void q4u_prompt_gemm(const void* w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, const void* act,
                     int tokens, int ld_y, float* y, void* stream);
void q4u_prompt_gemm_swiglu(const void* w, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, const void* act,
                            int tokens, const float* gate, int ld_gate, uint16_t* y16, int ld_y16, void* stream);
}  // namespace basalt::models::museglimmer

namespace {

using namespace basalt::models::museglimmer;
int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct HostWeight {
    int rows = 0, K = 0;
    std::vector<uint8_t> buf;
    int64_t size() const { return (int64_t) (rows / 16) * (K / 256) * 16; }
    uint32_t xd(int tile, int u, int r) const {
        uint32_t v;
        std::memcpy(&v, buf.data() + size() * 128 + ((int64_t) (tile * (K / 256) + u) * 16 + r) * 4, 4);
        return v;
    }
    float scale(int tile, int u, int r) const {
        const uint16_t h = (uint16_t) (xd(tile, u, r) & 0xffff);
        __half v;
        std::memcpy(&v, &h, 2);
        return __half2float(v);
    }
    float dmin(int tile, int u, int r) const {
        const uint16_t h = (uint16_t) (xd(tile, u, r) >> 16);
        __half v;
        std::memcpy(&v, &h, 2);
        return __half2float(v) * (float) buf[(size_t) (size() * 132 + (int64_t) (tile * (K / 256) + u) * 16 + r)];
    }
    int q_orig(int row, int k) const {
        const int tile = row / 16, r = row % 16, r_hi = r >> 3, r_lo = r & 7;
        const int u = k / 256, kk = k % 256;
        const int j = kk / 64, rem = kk % 64, hi = rem / 32, rem2 = rem % 32;
        const int wd = rem2 / 16, rem3 = rem2 % 16, t = rem3 / 4, b = rem3 % 4;
        const uint32_t word = reinterpret_cast<const uint32_t*>(buf.data())[
            (int64_t) (tile * (K / 256) + u) * 512 + j * 128 + r_lo * 16 + t * 4 + wd * 2 + r_hi];
        return (int) (((word ^ 0x88888888u) >> (b * 8 + hi * 4)) & 0xFu);
    }
};

HostWeight make_weight(int rows, int K, std::mt19937& rng) {
    HostWeight w{rows, K, {}};
    const int tiles = rows / 16, nu = K / 256;
    const int64_t sz = (int64_t) tiles * nu * 16;
    w.buf.assign((size_t) (sz * 133), 0);
    uint32_t* xd = reinterpret_cast<uint32_t*>(w.buf.data() + sz * 128);
    uint8_t* xm = w.buf.data() + sz * 132;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> hb(0, 63);
    for (int64_t i = 0; i < sz; ++i) {
        const __half d = __float2half_rn(std::fabs(nd(rng)) * 0.05f + 0.001f);
        const __half dm = __float2half_rn(std::fabs(nd(rng)) * 0.05f);
        uint16_t dh, dmh;
        std::memcpy(&dh, &d, 2);
        std::memcpy(&dmh, &dm, 2);
        xd[i] = (uint32_t) dh | ((uint32_t) dmh << 16);
        xm[i] = (uint8_t) hb(rng);
    }
    std::vector<uint32_t> raw((size_t) tiles * nu * 512, 0);
    std::uniform_int_distribution<int> qv(0, 15);
    for (int row = 0; row < rows; ++row) {
        const int tile = row / 16, r = row % 16, r_hi = r >> 3, r_lo = r & 7;
        for (int k = 0; k < K; ++k) {
            const int u = k / 256, kk = k % 256;
            const int j = kk / 64, rem = kk % 64, hi = rem / 32, rem2 = rem % 32;
            const int wd = rem2 / 16, rem3 = rem2 % 16, t = rem3 / 4, b = rem3 % 4;
            const int64_t idx = (int64_t) (tile * nu + u) * 512 + j * 128 + r_lo * 16 + t * 4 + wd * 2 + r_hi;
            raw[(size_t) idx] |= (uint32_t) qv(rng) << (b * 8 + hi * 4);
        }
    }
    for (size_t i = 0; i < raw.size(); ++i) reinterpret_cast<uint32_t*>(w.buf.data())[i] = raw[i] ^ 0x88888888u;
    return w;
}

void ref_quant(const std::vector<float>& x, int T, int K, int t, int u, std::vector<int>& qa, float& s) {
    float amax = 0.f;
    for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(x[(size_t) t * K + u * 256 + i]));
    s = amax / 7.0f;
    const float is = amax > 0 ? 7.0f / amax : 0.0f;
    qa.assign(256, 0);
    for (int i = 0; i < 256; ++i) qa[i] = (int) std::nearbyint(x[(size_t) t * K + u * 256 + i] * is);
}

void ref_gemm(const HostWeight& w, const std::vector<float>& x, int T, int row0, int n_rows, int ld,
              std::vector<double>& y) {
    const int nu = w.K / 256;
    std::vector<std::vector<int>> qas((size_t) T * nu);
    std::vector<float> sas((size_t) T * nu);
    for (int t = 0; t < T; ++t)
        for (int u = 0; u < nu; ++u) ref_quant(x, T, w.K, t, u, qas[(size_t) t * nu + u], sas[(size_t) t * nu + u]);
    y.assign((size_t) T * ld, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int rl = 0; rl < n_rows; ++rl) {
            const int r = row0 + rl, tile = r / 16, rr = r % 16;
            double acc = 0.0;
            for (int u = 0; u < nu; ++u) {
                const auto& qa = qas[(size_t) t * nu + u];
                double dot = 0.0, sum = 0.0;
                for (int i = 0; i < 256; ++i) {
                    dot += (double) w.q_orig(r, u * 256 + i) * qa[i];
                    sum += qa[i];
                }
                acc += (double) sas[(size_t) t * nu + u] * (w.scale(tile, u, rr) * dot - w.dmin(tile, u, rr) * sum);
            }
            y[(size_t) t * ld + rl] = acc;
        }
    }
}

double rel_rms(const std::vector<float>& got, const std::vector<double>& ref, double& maxabs) {
    double e2 = 0.0, r2 = 0.0;
    maxabs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = (double) got[i] - ref[i];
        maxabs = std::max(maxabs, std::fabs(e));
        e2 += e * e;
        r2 += ref[i] * ref[i];
    }
    return std::sqrt(e2 / std::max(r2, 1e-30));
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    const int rows = 256, K = 512, T = 17;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const HostWeight w = make_weight(rows, K, rng);
    void* dw;
    ck(cudaMalloc(&dw, w.buf.size()), "w");
    ck(cudaMemcpy(dw, w.buf.data(), w.buf.size(), cudaMemcpyHostToDevice), "w copy");
    const int n_rows = 128, row0 = 128;
    const size_t ab = (size_t) q4u_prompt_act_bytes(T, K);
    void* dact;
    float* dy;
    ck(cudaMalloc(&dact, ab), "act");
    ck(cudaMalloc(&dy, (size_t) T * n_rows * 4), "y");

    std::vector<float> x((size_t) T * K);
    std::vector<uint16_t> x16((size_t) T * K);
    for (size_t i = 0; i < x.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(nd(rng) * 1.5f);
        x16[i] = __bfloat16_as_ushort(b);
        x[i] = __bfloat162float(b);
    }
    uint16_t* dx16;
    ck(cudaMalloc(&dx16, x16.size() * 2), "x16");
    ck(cudaMemcpy(dx16, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice), "x16 copy");
    q4u_prompt_quantize_bf16(dx16, T, K, dact, nullptr);
    q4u_prompt_gemm(dw, rows, K, row0, n_rows, dact, T, n_rows, dy, nullptr);
    std::vector<float> got((size_t) T * n_rows), again(got.size());
    ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "y copy");
    q4u_prompt_gemm(dw, rows, K, row0, n_rows, dact, T, n_rows, dy, nullptr);
    ck(cudaMemcpy(again.data(), dy, again.size() * 4, cudaMemcpyDeviceToHost), "y2 copy");
    std::vector<double> ref;
    ref_gemm(w, x, T, row0, n_rows, n_rows, ref);
    double mx = 0.0;
    const double rel = rel_rms(got, ref, mx);
    std::printf("bf16 quant + gemm (row0 128, 17 tokens): rel %.3g, max abs %.3g\n", rel, mx);
    check(rel < 1e-4 && mx < 1e-3, "bf16 gemm vs double reference");
    check(got == again, "the same bits on a second call");

    std::vector<float> xf((size_t) T * K), wn(K), xnorm((size_t) T * K), inv(T);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = nd(rng) * 1.5f;
    for (int k = 0; k < K; ++k) wn[k] = 1.0f + nd(rng) * 0.1f;
    const float eps = 1e-5f;
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int k = 0; k < K; ++k) ss += (double) xf[(size_t) t * K + k] * xf[(size_t) t * K + k];
        inv[t] = (float) (1.0 / std::sqrt(ss / K + eps));
        for (int k = 0; k < K; ++k) xnorm[(size_t) t * K + k] = xf[(size_t) t * K + k] * inv[t] * wn[k];
    }
    float *dxf, *dwn, *dinv;
    ck(cudaMalloc(&dxf, xf.size() * 4), "xf");
    ck(cudaMalloc(&dwn, wn.size() * 4), "wn");
    ck(cudaMalloc(&dinv, T * 4), "inv");
    ck(cudaMemcpy(dxf, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice), "xf copy");
    ck(cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "wn copy");
    q4u_prompt_rms_inv(dxf, eps, T, K, dinv, nullptr);
    std::vector<float> invg(T);
    ck(cudaMemcpy(invg.data(), dinv, T * 4, cudaMemcpyDeviceToHost), "inv copy");
    double imx = 0.0;
    for (int t = 0; t < T; ++t) imx = std::max(imx, (double) std::fabs(invg[t] - inv[t]));
    std::printf("rms inverse: max abs %.3g\n", imx);
    check(imx < 1e-5, "rms inverse vs double reference");
    q4u_prompt_quantize_norm(dxf, dwn, dinv, T, K, dact, nullptr);
    q4u_prompt_gemm(dw, rows, K, 0, n_rows, dact, T, n_rows, dy, nullptr);
    ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "y copy");
    ref_gemm(w, xnorm, T, 0, n_rows, n_rows, ref);
    const double reln = rel_rms(got, ref, mx);
    std::printf("normed quant + gemm: rel %.3g, max abs %.3g\n", reln, mx);
    check(reln < 1e-4 && mx < 1e-3, "normed gemm vs double reference");

    std::vector<uint8_t> act_ref((size_t) ab), act_fused((size_t) ab);
    ck(cudaMemcpy(act_ref.data(), dact, ab, cudaMemcpyDeviceToHost), "act ref copy");
    void* dact2;
    ck(cudaMalloc(&dact2, ab), "act2");
    q4u_prompt_rms_quant_norm(dxf, dwn, eps, T, K, dact2, nullptr);
    ck(cudaMemcpy(act_fused.data(), dact2, ab, cudaMemcpyDeviceToHost), "act fused copy");
    check(act_ref == act_fused, "fused rms quant norm bits");
    cudaFree(dact2);

    std::vector<float> gate((size_t) T * n_rows);
    for (float& v : gate) v = nd(rng) * 2.0f;
    float* dg;
    uint16_t* dy16;
    ck(cudaMalloc(&dg, gate.size() * 4), "gate");
    ck(cudaMalloc(&dy16, gate.size() * 2), "y16");
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "gate copy");
    q4u_prompt_quantize_bf16(dx16, T, K, dact, nullptr);
    q4u_prompt_gemm_swiglu(dw, rows, K, 0, n_rows, dact, T, dg, n_rows, dy16, n_rows, nullptr);
    std::vector<uint16_t> y16((size_t) T * n_rows);
    ck(cudaMemcpy(y16.data(), dy16, y16.size() * 2, cudaMemcpyDeviceToHost), "y16 copy");
    ref_gemm(w, x, T, 0, n_rows, n_rows, ref);
    std::vector<float> sw((size_t) T * n_rows);
    for (size_t i = 0; i < sw.size(); ++i) {
        const double gv = gate[i];
        sw[i] = (float) ((gv / (1.0 + std::exp(-gv))) * ref[i]);
    }
    std::vector<float> got16(sw.size());
    for (size_t i = 0; i < sw.size(); ++i) {
        const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&y16[i]);
        got16[i] = __bfloat162float(b);
    }
    const double rels = rel_rms(got16, std::vector<double>(sw.begin(), sw.end()), mx);
    std::printf("swiglu gemm: rel %.3g, max abs %.3g\n", rels, mx);
    check(rels < 1e-2, "swiglu gemm vs double reference");
    cudaFree(dg);
    cudaFree(dy16);
    cudaFree(dxf);
    cudaFree(dwn);
    cudaFree(dinv);
    cudaFree(dx16);
    cudaFree(dy);
    cudaFree(dact);
    cudaFree(dw);

    const int64_t mb_rows[] = {19968, 6656};
    const int64_t mb_k[] = {6656, 19968};
    for (int i = 0; i < 2; ++i) {
        HostWeight mw{(int) mb_rows[i], (int) mb_k[i], {}};
        mw.buf.assign((size_t) mw.size() * 133, 0);
        void* dweights;
        ck(cudaMalloc(&dweights, mw.buf.size()), "bench weights");
        ck(cudaMemcpy(dweights, mw.buf.data(), mw.buf.size(), cudaMemcpyHostToDevice), "bench weights copy");
        const int Tb = 2048;
        void* act;
        float* out;
        ck(cudaMalloc(&act, (size_t) q4u_prompt_act_bytes(Tb, mw.K)), "bench act");
        ck(cudaMalloc(&out, (size_t) Tb * mw.rows * 4), "bench out");
        ck(cudaMemset(act, 0, (size_t) q4u_prompt_act_bytes(Tb, mw.K)), "bench act clear");
        for (int r = 0; r < 2; ++r)
            q4u_prompt_gemm(dweights, mw.rows, mw.K, 0, mw.rows, act, Tb, mw.rows, out, nullptr);
        ck(cudaDeviceSynchronize(), "bench warm");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int r = 0; r < 8; ++r)
            q4u_prompt_gemm(dweights, mw.rows, mw.K, 0, mw.rows, act, Tb, mw.rows, out, nullptr);
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "bench sync");
        float ms = 0.f;
        cudaEventElapsedTime(&ms, e0, e1);
        ms /= 8;
        std::printf("microbench q4u_prompt_gemm %lldx%lldx%d: %.3f ms, %.1f TOP/s\n", (long long) mw.rows,
                    (long long) mw.K, Tb, ms, 2.0 * mw.rows * mw.K * Tb / (ms * 1e-3) / 1e12);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dweights);
        cudaFree(act);
        cudaFree(out);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
