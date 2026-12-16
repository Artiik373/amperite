// src/models/inkling2/kernels/prompt_parity_experts.cpp - the prompt parity test's expert-path checks: the
// router's scores, the experts' sort, the softcapped SwiGLU, and the routed experts as MMQ products.
#include "prompt_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>


using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

}  // namespace

namespace inkling2_prompt_parity_detail {

// ---- router ----------------------------------------------------------------------------------------------------------------

void test_router() {
    const int R = 512, NE = 128, K = 8;
    const std::vector<float> x = randn((size_t) R * E, 1.0f), gate = randn((size_t) NE * E, 0.02f), bias = randn(NE, 0.05f);
    float *dx = dev(x), *dg = dev(gate), *db = dev(bias);
    float *lg_a = zeros<float>((size_t) R * NE), *lg_b = zeros<float>((size_t) R * NE), *wa = zeros<float>((size_t) R * K), *wb = zeros<float>((size_t) R * K);
    int32_t *ia = zeros<int32_t>((size_t) R * K), *ib = zeros<int32_t>((size_t) R * K);
    bk::RouterArgs ra;
    ra.n_expert = NE;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = 8.f;
    ra.gate = bk::RouterGate::Sigmoid;
    bk::router(dx, dg, db, R, ra, lg_a, ia, wa, S);
    bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S);
    bk::router_select(lg_b, db, R, ra, ib, wb, S);
    cudaDeviceSynchronize();
    const std::vector<float> la = host(lg_a, (size_t) R * NE), lb = host(lg_b, (size_t) R * NE);
    std::vector<double> ref((size_t) R * NE);
    for (int r = 0; r < R; ++r)
        for (int e = 0; e < NE; ++e) {
            double s = 0;
            for (int c = 0; c < E; ++c) s += (double) x[(size_t) r * E + c] * gate[(size_t) e * E + c];
            ref[(size_t) r * NE + e] = s;
        }
    report("f32_rows_dot (router scores) vs CPU", lb, ref, 1e-5);
    report("  router's own scores vs CPU", la, ref, 1e-5);
    const std::vector<int32_t> ha = host(ia, (size_t) R * K), hb = host(ib, (size_t) R * K);
    int differ = 0;
    for (int r = 0; r < R; ++r) differ += std::memcmp(&ha[(size_t) r * K], &hb[(size_t) r * K], K * 4) != 0;
    std::printf("%-44s %d of %d rows choose other experts%s\n", "  f32_rows_dot + router_select vs router", differ, R, differ ? "" : " (none)");
    failures += differ > R / 100;
    const double us = time_us([&] { bk::f32_rows_dot(dx, dg, lg_b, R, NE, E, S); });
    std::printf("  f32_rows_dot %d x %d x %d: %.1f us (%.1f TFLOP/s)\n", R, NE, E, us, 2.0 * R * NE * E / us / 1e6);
}

// ---- the experts' sort -----------------------------------------------------------------------------------------------------

void test_sort() {
    const int R = 2048, NE = 128, K = 8, P = R * K;
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {   // distinct experts a row, skewed toward the low ones
        std::shuffle(perm.begin(), perm.end(), rng);
        std::partial_sort(perm.begin(), perm.begin() + K, perm.end(), [&](int a, int b) { return (a % 37) < (b % 37); });
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    int32_t* dids = dev(ids);
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *ex = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(P, NE));
    bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S);
    std::vector<int32_t> rb(NE + 1, 0), rt, rd, re;
    for (int e = 0; e < NE; ++e) {
        rb[e] = (int32_t) rt.size();
        for (int i = 0; i < P; ++i)
            if (ids[(size_t) i] == e) {
                rt.push_back(i / K);
                rd.push_back(i);
                re.push_back(e);
            }
    }
    rb[NE] = P;
    const bool ok = host(bounds, NE + 1) == rb && host(tok, P) == rt && host(dst, P) == rd && host(ex, P) == re;
    std::printf("%-44s %s\n", "moe_sort vs CPU stable sort (2,048 rows)", ok ? "exact" : "FAIL");
    failures += !ok;
    const double us = time_us([&] { bk::moe_sort(dids, R, K, NE, scr, bounds, tok, dst, ex, S); });
    std::printf("  moe_sort 2,048 rows x 8: %.1f us\n", us);

    // pairs another card computes (id -1) are left out; bounds[NE] counts the rest
    std::vector<int32_t> part = ids;
    for (size_t i = 0; i < part.size(); ++i)
        if (part[i] % 3 == 0) part[i] = -1;
    bk::moe_sort(dev(part), R, K, NE, scr, bounds, tok, dst, ex, S);
    std::vector<int32_t> pb(NE + 1, 0), pt, pd, pe;
    for (int e = 0; e < NE; ++e) {
        pb[e] = (int32_t) pt.size();
        for (int i = 0; i < P; ++i)
            if (part[(size_t) i] == e) {
                pt.push_back(i / K);
                pd.push_back(i);
                pe.push_back(e);
            }
    }
    pb[NE] = (int32_t) pt.size();
    const std::vector<int32_t> gt = host(tok, P), gd = host(dst, P), ge = host(ex, P);
    const bool ok2 = host(bounds, NE + 1) == pb && std::equal(pt.begin(), pt.end(), gt.begin()) &&
                     std::equal(pd.begin(), pd.end(), gd.begin()) && std::equal(pe.begin(), pe.end(), ge.begin());
    std::printf("%-44s %s\n", "moe_sort leaving pairs out (id -1)", ok2 ? "exact" : "FAIL");
    failures += !ok2;
}

// ---- the softcapped SwiGLU of the MMQ path ---------------------------------------------------------------------------------

void test_swiglu() {
    const int P = 4096, F = 1152, NE = 128;
    const std::vector<float> gu = randn((size_t) P * 2 * F, 3.0f);
    std::vector<float> tails((size_t) NE * 4);
    for (int e = 0; e < NE; ++e) {
        tails[(size_t) e * 4] = 0.5f + 0.01f * e;
        tails[(size_t) e * 4 + 1] = 1.5f - 0.005f * e;
        tails[(size_t) e * 4 + 2] = 0.8f + 0.002f * e;
    }
    std::vector<int32_t> rexp((size_t) P);
    for (int i = 0; i < P; ++i) rexp[(size_t) i] = (int32_t) (rng() % NE);
    float *dgu = dev(gu), *dt = dev(tails), *h = zeros<float>((size_t) P * F);
    int32_t* dre = dev(rexp);
    mmq::SwigluForm form;
    form.gate_softcap = 4.f;
    form.up_softcap = 25.f;
    form.row_expert = dre;
    mmq::swiglu(dgu, h, P, F, false, S, dt, nullptr, 0, form);
    const std::vector<float> got = host(h, (size_t) P * F);
    std::vector<double> ref((size_t) P * F);
    for (int i = 0; i < P; ++i) {
        const float* t = &tails[(size_t) rexp[(size_t) i] * 4];
        for (int f = 0; f < F; ++f) {
            const double g = (double) gu[(size_t) i * 2 * F + f] * t[0], u = (double) gu[(size_t) i * 2 * F + F + f] * t[1];
            ref[(size_t) i * F + f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0) * t[2];
        }
    }
    report("mmq::swiglu softcapped, tail by row", got, ref, 5e-5);   // the mmq library builds with -use_fast_math
}


}  // namespace inkling2_prompt_parity_detail

namespace {

// ---- the routed experts ------------------------------------------------------------------------------------------------------

// n_expert blobs of `type` (NVFP4 with a random scale tail, or Q8_0) at `stride` bytes, and their dequantized weights.
struct Experts {
    bk::NativeExpertLayout L;
    size_t stride = 0;
    std::vector<uint8_t> blobs;
    std::vector<std::vector<float>> wg, wu, wd;
    std::vector<float> tail;   // [n][4]
    void make(int type, int n, int F) {
        const auto* tr = ggml_get_type_traits((ggml_type) type);
        L = bk::native_expert_layout(type, type, E, F);
        L.gate_softcap = 4.f;
        L.up_softcap = 25.f;
        const size_t unit = type == 40 ? 144 : 272;
        stride = (L.bytes + unit - 1) / unit * unit;
        blobs.assign((size_t) n * stride, 0);
        wg.resize(n);
        wu.resize(n);
        wd.resize(n);
        tail.assign((size_t) n * 4, 1.f);
        for (int e = 0; e < n; ++e) {
            uint8_t* b = blobs.data() + (size_t) e * stride;
            auto put = [&](std::vector<float>& deq, int rows, int k, size_t row_bytes, uint8_t* dst) {
                const std::vector<float> w = randn((size_t) rows * k, 0.05f);
                deq.resize((size_t) rows * k);
                for (int r = 0; r < rows; ++r) {
                    tr->from_float_ref(&w[(size_t) r * k], dst + (size_t) r * row_bytes, k);
                    tr->to_float(dst + (size_t) r * row_bytes, &deq[(size_t) r * k], k);
                }
            };
            put(wg[e], F, E, L.gu_row, b);
            put(wu[e], F, E, L.up_row, b + L.up_off);
            put(wd[e], E, F, L.d_row, b + L.down_off);
            if (type == 40) {
                float* t = &tail[(size_t) e * 4];
                t[0] = 0.7f + 0.004f * e;
                t[1] = 1.3f - 0.003f * e;
                t[2] = 0.9f + 0.001f * e;
                t[3] = 0.f;
                std::memcpy(b + L.bytes - 16, t, 16);
            }
        }
    }
};


}  // namespace

namespace inkling2_prompt_parity_detail {

void test_experts(int type) {
    const int NE = 128, K = 8, F = 1152, R = 256, P = R * K;
    Experts ex;
    ex.make(type, NE, F);
    std::vector<int32_t> ids((size_t) P);
    std::vector<int> perm(NE);
    std::iota(perm.begin(), perm.end(), 0);
    for (int r = 0; r < R; ++r) {
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int s = 0; s < K; ++s) ids[(size_t) r * K + s] = perm[s];
    }
    const std::vector<float> w = randn((size_t) P, 0.5f, 1.f), x = randn((size_t) R * E, 1.0f);
    uint8_t* blobs = dev(ex.blobs);
    int32_t* dids = dev(ids);
    float *dw = dev(w), *dx = dev(x);
    // the prompt path: sort, q8_1 rows by expert, gate/up, softcapped SwiGLU, q8_1 H, down, the weighted sum
    int32_t *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P), *dst = zeros<int32_t>(P), *rexp = zeros<int32_t>(P), *ident = zeros<int32_t>(P);
    void* scr = zeros<uint8_t>(bk::moe_sort_scratch(P, NE));
    void* xq = zeros<uint8_t>(mmq::q8_bytes(P, E));
    float *gu = zeros<float>((size_t) P * 2 * F), *h = zeros<float>((size_t) P * F), *y = zeros<float>((size_t) R * E);
    mmq::iota(ident, P, S);
    mmq::load(type, 2 * F);
    mmq::load(type, E);
    mmq::Context ctx;
    const auto prompt = [&](int rows, const int32_t* ids_r, const float* x_r, const float* w_r, float* y_r) {
        const int pairs = rows * K;
        bk::moe_sort(ids_r, rows, K, NE, scr, bounds, tok, dst, rexp, S);
        mmq::quantize(x_r, tok, xq, type, E, E, pairs, S);
        mmq::Product p;
        p.w = blobs;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = pairs;
        p.max_rows = rows;
        p.opt_rows = (pairs + NE - 1) / NE;
        p.dst = gu;
        p.ld_dst = 2 * F;
        ctx.run(p, S);
        mmq::SwigluForm form;
        form.gate_softcap = 4.f;
        form.up_softcap = 25.f;
        form.row_expert = rexp;
        form.tail_stride = ex.stride;   // the tails read in the blobs, as the engine reads them
        mmq::swiglu(gu, h, pairs, F, false, S, type == 40 ? (const float*) (blobs + ex.L.bytes - 16) : nullptr, nullptr, 0, form);
        mmq::quantize(h, nullptr, xq, type, F, F, pairs, S);
        mmq::Product d = p;
        d.w = blobs + ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = dst;
        d.dst = gu;
        d.ld_dst = E;
        ctx.run(d, S);
        moe_combine(gu, w_r, rows, K, y_r, S);
    };
    prompt(R, dids, dx, dw, y);
    const std::vector<float> got = host(y, (size_t) R * E);
    // the decode path, 8 rows a window: moe_plan, native_expert_grouped, moe_combine
    std::vector<float> dec;
    {
        const int W = 8, WP = W * K;
        int32_t *start = zeros<int32_t>(WP + 2), *ng = zeros<int32_t>(4), *ddst = zeros<int32_t>(WP), *dtok = zeros<int32_t>(WP);
        unsigned long long* ptr = zeros<unsigned long long>(WP);
        std::vector<unsigned long long> table((size_t) NE);
        for (int e = 0; e < NE; ++e) table[(size_t) e] = (unsigned long long) (blobs + (size_t) e * ex.stride);
        unsigned long long* dtable = dev(table);
        void* dxq = zeros<uint8_t>(bk::native_q8_1_bytes(E, W));
        void* dscr = zeros<uint8_t>(bk::native_expert_scratch_bytes(WP, F));
        float *rows = zeros<float>((size_t) WP * E), *yd = zeros<float>((size_t) R * E);
        for (int r0 = 0; r0 < R; r0 += W) {
            basalt::kernels::moe_plan(dids + (size_t) r0 * K, W, K, NE, dtable, ptr, start, ng, ddst, dtok, S);
            bk::native_quantize_q8_1(dx + (size_t) r0 * E, dxq, E, W, S);
            bk::native_expert_grouped(ex.L, ptr, start, ng, ddst, dtok, std::min(WP, NE), WP, dxq, dscr, rows, S);
            moe_combine(rows, dw + (size_t) r0 * K, W, K, yd + (size_t) r0 * E, S);
        }
        dec = host(yd, (size_t) R * E);
        cudaFree(start);
        cudaFree(ng);
        cudaFree(ddst);
        cudaFree(dtok);
        cudaFree(ptr);
        cudaFree(dtable);
        cudaFree(dxq);
        cudaFree(dscr);
        cudaFree(rows);
        cudaFree(yd);
    }
    // the CPU reference on the first 8 rows (exact weights, fp32 activations)
    std::vector<double> ref((size_t) 8 * E, 0.0);
    for (int r = 0; r < 8; ++r)
        for (int s = 0; s < K; ++s) {
            const int e = ids[(size_t) r * K + s];
            const float* t = &ex.tail[(size_t) e * 4];
            std::vector<double> hh(F);
            for (int f = 0; f < F; ++f) {
                double g = 0, u = 0;
                for (int c = 0; c < E; ++c) {
                    g += (double) ex.wg[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                    u += (double) ex.wu[e][(size_t) f * E + c] * x[(size_t) r * E + c];
                }
                g *= t[0];
                u *= t[1];
                hh[f] = 4.0 * std::tanh(g / 4.0) * sig(g) * 25.0 * std::tanh(u / 25.0);
            }
            for (int c = 0; c < E; ++c) {
                double o = 0;
                for (int f = 0; f < F; ++f) o += (double) ex.wd[e][(size_t) c * F + f] * hh[f];
                ref[(size_t) r * E + c] += (double) w[(size_t) r * K + s] * o * t[2];
            }
        }
    char name[96];
    std::snprintf(name, sizeof name, "experts by MMQ (%s) vs CPU, 8 rows", type == 40 ? "NVFP4" : "Q8_0");
    report(name, std::vector<float>(got.begin(), got.begin() + 8 * E), ref, 2e-2);
    report("  vs the decode path's native_expert_grouped", got, dec, 5e-3);   // two q8_1 roundings of x and H
    std::vector<double> dref(ref);
    report("  (decode path vs CPU, 8 rows)", std::vector<float>(dec.begin(), dec.begin() + 8 * E), dref, 2e-2);
    // the first 100 rows as a chunk of their own
    float* y2 = zeros<float>((size_t) 100 * E);
    prompt(100, dids, dx, dw, y2);
    const std::vector<float> g2 = host(y2, (size_t) 100 * E);
    const bool same = std::memcmp(g2.data(), got.data(), g2.size() * 4) == 0;
    std::printf("%-44s %s\n", "  rows 0..99 as a chunk of their own", same ? "bitwise" : "differ (MMQ's split of K follows the chunk)");
    if (!same) report("    the difference", g2, std::vector<float>(got.begin(), got.begin() + 100 * E), 1e-5);
    // timing at a 2,048-row chunk's shape: 16,384 pairs over the 128 experts
    {
        const int RR = 2048, PP = RR * K;
        std::vector<int32_t> big((size_t) PP);
        for (int r = 0; r < RR; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int s = 0; s < K; ++s) big[(size_t) r * K + s] = perm[s];
        }
        int32_t *bids = dev(big), *bb = zeros<int32_t>(NE + 1), *bt = zeros<int32_t>(PP), *bd = zeros<int32_t>(PP), *be = zeros<int32_t>(PP), *bi = zeros<int32_t>(PP);
        void* bscr = zeros<uint8_t>(bk::moe_sort_scratch(PP, NE));
        void* bxq = zeros<uint8_t>(mmq::q8_bytes(PP, E));
        float *bgu = zeros<float>((size_t) PP * 2 * F), *bh = zeros<float>((size_t) PP * F), *bx = dev(randn((size_t) RR * E, 1.f));
        mmq::iota(bi, PP, S);
        bk::moe_sort(bids, RR, K, NE, bscr, bb, bt, bd, be, S);
        mmq::quantize(bx, bt, bxq, type, E, E, PP, S);
        mmq::Product p;
        p.w = blobs;
        p.type = type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = ex.stride;
        p.n = NE;
        p.xq = bxq;
        p.bounds = bb;
        p.ids = bi;
        p.total_rows = PP;
        p.max_rows = RR;
        p.opt_rows = PP / NE;
        p.dst = bgu;
        p.ld_dst = 2 * F;
        const double us_gu = time_us([&] { ctx.run(p, S); }, 10);
        mmq::Product d = p;
        d.w = blobs + ex.L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = bd;
        d.dst = bgu;
        d.ld_dst = E;
        mmq::quantize(bh, nullptr, bxq, type, F, F, PP, S);
        const double us_d = time_us([&] { ctx.run(d, S); }, 10);
        const double fl = 2.0 * PP * 2 * F * E, fd = 2.0 * PP * F * E;
        std::printf("  MMQ %s experts, 2,048 rows: gate/up %.0f us (%.0f TOP/s), down %.0f us (%.0f TOP/s)\n", type == 40 ? "NVFP4" : "Q8_0",
                    us_gu, fl / us_gu / 1e6, us_d, fd / us_d / 1e6);
        cudaFree(bids);
        cudaFree(bb);
        cudaFree(bt);
        cudaFree(bd);
        cudaFree(be);
        cudaFree(bi);
        cudaFree(bscr);
        cudaFree(bxq);
        cudaFree(bgu);
        cudaFree(bh);
        cudaFree(bx);
    }
    cudaFree(blobs);
    cudaFree(dids);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(bounds);
    cudaFree(tok);
    cudaFree(dst);
    cudaFree(rexp);
    cudaFree(ident);
    cudaFree(scr);
    cudaFree(xq);
    cudaFree(gu);
    cudaFree(h);
    cudaFree(y);
    cudaFree(y2);
}


}  // namespace inkling2_prompt_parity_detail
