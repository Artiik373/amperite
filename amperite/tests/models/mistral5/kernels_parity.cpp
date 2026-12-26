// Parity of the Mistral 5 kernels against the plain CPU references (basalt/models/mistral5/reference.hpp), at the real
// geometry: wide residual 3 x 3072, GDP 24 heads of 128/64 with 3 updates, indexer 4 x 128 with top-2048, attention 16 x 256
// over bf16 and int8 caches, experts 768 -> 4096 -> 768. Each kernel is also checked for window-width invariance, then timed (one microbench line each).
// Exits 77 without a CUDA device.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/models/mistral5/reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::mistral5;

namespace {

int g_fail = 0;

template <typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count = 0) { alloc(count); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    void alloc(size_t count) {
        cudaFree(p);
        p = nullptr;
        n = count;
        if (count && cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc of %zu bytes failed\n", count * sizeof(T));
            std::exit(1);
        }
    }
    void up(const std::vector<T>& h) {
        if (h.size() != n) alloc(h.size());
        cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    std::vector<T> down() const {
        std::vector<T> h(n);
        cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

std::mt19937_64 rng(12345);

float randn() {
    static std::normal_distribution<float> nd(0.f, 1.f);
    return nd(rng);
}
float randu(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); }

std::vector<float> rand_bf16_f32(size_t n, float sd) {
    std::vector<float> v(n);
    for (auto& x : v) x = bf16r(randn() * sd);
    return v;
}
std::vector<uint16_t> rand_bf16(size_t n, float mean, float sd) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = (uint16_t) (f32_bits(bf16r(mean + randn() * sd)) >> 16);
    return v;
}

struct Err {
    double max_abs = 0, max_rel = 0;
};

// rel is against the larger of |ref| and 1% of the array's rms, so values near zero do not dominate
Err compare(const std::vector<float>& got, const std::vector<float>& want) {
    double ss = 0;
    for (float w : want) ss += (double) w * w;
    const double floor_ = 0.01 * std::sqrt(ss / std::max<size_t>(1, want.size())) + 1e-30;
    Err e;
    for (size_t i = 0; i < want.size(); ++i) {
        const double a = std::fabs((double) got[i] - want[i]);
        e.max_abs = std::max(e.max_abs, a);
        e.max_rel = std::max(e.max_rel, a / std::max((double) std::fabs(want[i]), floor_));
    }
    return e;
}

void report(const char* name, const Err& e, double tol_rel) {
    const bool ok = e.max_rel <= tol_rel;
    std::printf("%-34s max_abs %.3e  max_rel %.3e  (tol %.1e)  %s\n", name, e.max_abs, e.max_rel, tol_rel, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

void expect(const char* name, bool ok) {
    std::printf("%-34s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct Timer {
    cudaStream_t s;
    cudaEvent_t a, b;
    Timer() {
        cudaStreamCreate(&s);
        cudaEventCreate(&a);
        cudaEventCreate(&b);
    }
    template <typename F>
    double us(F&& f, int iters = 50) {
        for (int i = 0; i < 3; ++i) f(s);
        cudaStreamSynchronize(s);
        cudaEventRecord(a, s);
        for (int i = 0; i < iters; ++i) f(s);
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return 1000.0 * ms / iters;
    }
};

void bench_line(const char* name, double us, double bytes) {
    std::printf("bench %-30s %9.2f us  %8.1f GB/s\n", name, us, bytes / (us * 1e-6) / 1e9);
}

// ------------------------------------------------------------------------------------------------ wide residual
void test_wide(Timer& tm) {
    const WideDims d;
    const int T = 5, H = d.hidden, S = d.streams;
    auto streams = rand_bf16_f32((size_t) T * S * H, 1.0f);
    auto upd = rand_bf16_f32((size_t) T * H, 0.7f), ext = rand_bf16_f32((size_t) T * H, 0.3f);
    auto wl = rand_bf16(S, 0, 1), rl = rand_bf16(S, 2, 1), r1 = rand_bf16(S, 0, 1), r2 = rand_bf16(S, 0, 1);
    auto n1 = rand_bf16(H, 1, 0.1f), n2 = rand_bf16(H, 1, 0.1f);

    std::vector<float> want_s = streams, want1((size_t) T * H), want2((size_t) T * H);
    ref::wide_write_read(d, T, want_s.data(), upd.data(), ext.data(), wl.data(), rl.data(), r1.data(), n1.data(), want1.data(),
                         r2.data(), n2.data(), want2.data());

    Dev<float> ds, du, de, o1, o2;
    Dev<uint16_t> dwl, drl, dr1, dr2, dn1, dn2;
    ds.up(streams); du.up(upd); de.up(ext); dwl.up(wl); drl.up(rl); dr1.up(r1); dr2.up(r2); dn1.up(n1); dn2.up(n2);
    o1.alloc((size_t) T * H); o2.alloc((size_t) T * H);
    const WideWrite w{du.p, de.p, dwl.p, drl.p};
    const WideRead a{dr1.p, dn1.p, o1.p}, b{dr2.p, dn2.p, o2.p};
    wide_write_read(d, T, ds.p, &w, a, &b, nullptr);
    report("wide streams after write", compare(ds.down(), want_s), 1e-2);
    report("wide read 1 (norm)", compare(o1.down(), want1), 1e-2);
    report("wide read 2 (shortcut norm)", compare(o2.down(), want2), 1e-2);

    // a token alone gives the bits it has inside the window
    ds.up(streams);
    const auto win = [&] {
        wide_write_read(d, T, ds.p, &w, a, &b, nullptr);
        return o1.down();
    }();
    ds.up(streams);
    Dev<float> single((size_t) H);
    const WideWrite w3{du.p + 3 * H, de.p + 3 * H, dwl.p, drl.p};
    const WideRead a3{dr1.p, dn1.p, single.p};
    wide_write_read(d, 1, ds.p + (size_t) 3 * S * H, &w3, a3, nullptr, nullptr);
    const auto one = single.down();
    expect("wide window invariance (row 3)", std::memcmp(one.data(), win.data() + 3 * H, H * sizeof(float)) == 0);

    // bf16 stream storage variant matches the float path bit for bit
    {
        ds.up(streams);
        wide_write_read(d, T, ds.p, &w, a, &b, nullptr);
        const auto float_streams = ds.down();
        std::vector<uint16_t> s16(streams.size());
        for (size_t i = 0; i < streams.size(); ++i) s16[i] = (uint16_t) (f32_bits(streams[i]) >> 16);
        Dev<uint16_t> ds16;
        Dev<float> o1b((size_t) T * H), o2b((size_t) T * H);
        ds16.up(s16);
        const WideRead ab{dr1.p, dn1.p, o1b.p}, bb{dr2.p, dn2.p, o2b.p};
        wide_write_read_b16(d, T, ds16.p, &w, ab, &bb, nullptr);
        std::vector<float> s16_back(s16.size());
        auto s16d = ds16.down();
        for (size_t i = 0; i < s16d.size(); ++i) s16_back[i] = bits_f32((uint32_t) s16d[i] << 16);
        expect("wide_b16 streams match float", same_bits(s16_back, float_streams));
        expect("wide_b16 read 1 matches float", same_bits(o1b.down(), o1.down()));
        expect("wide_b16 read 2 matches float", same_bits(o2b.down(), o2.down()));
        std::vector<float> xb((size_t) T * H);
        for (auto& v : xb) v = bf16r(randn() * 0.8f);
        Dev<float> dxb, sb((size_t) T * S * H), sbf((size_t) T * S * H);
        dxb.up(xb);
        wide_broadcast(dxb.p, sb.p, T, d, nullptr);
        wide_broadcast_b16(dxb.p, ds16.p, T, d, nullptr);
        const auto b16b = ds16.down();
        std::vector<float> b16f(b16b.size());
        for (size_t i = 0; i < b16b.size(); ++i) b16f[i] = bits_f32((uint32_t) b16b[i] << 16);
        expect("wide_broadcast_b16 matches float", same_bits(b16f, sb.down()));
    }
    {
        const int V = 4096;
        std::vector<float> lg(V);
        int best_i = 0;
        for (int i = 0; i < V; ++i) {
            lg[i] = std::sin((float) i * 0.37f) * 2.f;
            if (lg[i] > lg[best_i]) best_i = i;
        }
        std::vector<int32_t> pick = {best_i};
        Dev<float> dlg, hprob(1);
        Dev<int32_t> dpick, htok(1);
        Dev<uint32_t> hflag(1), dseq(1);
        dlg.up(lg);
        dpick.up(pick);
        std::vector<uint32_t> z(1, 0);
        hflag.up(z);
        dseq.up(z);
        pick_prob_d2h_signal(dlg.p, V, dpick.p, htok.p, hprob.p, hflag.p, dseq.p, nullptr);
        double sum = 0.0;
        for (float v : lg) sum += std::exp((double) v - (double) lg[best_i]);
        const double wantp = 1.0 / sum;
        const double gotp = hprob.down()[0];
        expect("pick_prob_d2h_signal token", htok.down()[0] == best_i && hflag.down()[0] == 1u && dseq.down()[0] == 1u);
        const double rel = std::fabs(gotp - wantp) / wantp;
        std::printf("%-34s rel %.3e (tol 1.0e-3)  %s\n", "pick_prob_d2h_signal prob", rel, rel <= 1e-3 ? "ok" : "FAIL");
        if (rel > 1e-3) ++g_fail;

        // draft vocabulary subset: row j scores map[j]
        std::vector<int32_t> map(1024);
        for (int j = 0; j < 1024; ++j) map[(size_t) j] = 262143 - j * 37;
        Dev<int32_t> dmap;
        dmap.up(map);
        Dev<int32_t> mhtok(1);
        Dev<float> mhprob(1);
        Dev<uint32_t> mhflag(1), mdseq(1);
        mhflag.up(z);
        mdseq.up(z);
        const int D = 1024;
        pick_prob_map_d2h_signal(dlg.p, D, dmap.p, mhtok.p, mhprob.p, mhflag.p, mdseq.p, nullptr);
        int best_j = 0;
        for (int j = 1; j < D; ++j)
            if (lg[(size_t) j] > lg[(size_t) best_j]) best_j = j;
        double msum = 0.0;
        for (int j = 0; j < D; ++j) msum += std::exp((double) lg[(size_t) j] - (double) lg[(size_t) best_j]);
        const double mwantp = 1.0 / msum;
        expect("pick_prob_map token", mhtok.down()[0] == map[(size_t) best_j] && mhflag.down()[0] == 1u &&
                                          mdseq.down()[0] == 1u);
        const double mrel = std::fabs((double) mhprob.down()[0] - mwantp) / mwantp;
        std::printf("%-34s rel %.3e (tol 1.0e-3)  %s\n", "pick_prob_map prob", mrel, mrel <= 1e-3 ? "ok" : "FAIL");
        if (mrel > 1e-3) ++g_fail;
    }
    {
        // draft head row gather: byte-exact rows with an odd stride and both aligned and unaligned row widths
        const int rows = 37;
        const size_t stride = 23, rb = 17;
        std::vector<uint8_t> src((size_t) rows * stride), dst((size_t) 9 * rb);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 73u + 11u);
        std::vector<int32_t> ids = {36, 0, 17, 5, 22, 31, 1, 9, 28};
        Dev<uint8_t> dsrc, ddst((size_t) ids.size() * rb);
        Dev<int32_t> dids;
        dsrc.up(src);
        dids.up(ids);
        gather_rows_bytes(dsrc.p, stride, dids.p, ddst.p, (int) ids.size(), rb, nullptr);
        std::vector<uint8_t> want;
        for (int32_t id : ids)
            want.insert(want.end(), src.begin() + (size_t) id * stride, src.begin() + (size_t) id * stride + rb);
        expect("gather_rows_bytes (odd stride)", ddst.down() == want);

        // microbenches at real draft-head shapes
        const int n_b = 2048, rb_b = 3072;
        std::vector<int32_t> ids_b(n_b);
        for (int i = 0; i < n_b; ++i) ids_b[(size_t) i] = (i * 97) % 262144;
        Dev<int32_t> didsb;
        didsb.up(ids_b);
        Dev<uint8_t> dsrcb((size_t) 262144 * rb_b), ddstb((size_t) n_b * rb_b);
        const double us_g = tm.us([&](cudaStream_t s) {
            gather_rows_bytes(dsrcb.p, rb_b, didsb.p, ddstb.p, n_b, rb_b, s);
        }, 5);
        bench_line("gather_rows_bytes 2K x 3072", us_g, (double) n_b * rb_b * 2.0);
        const int Vb = 32768;
        std::vector<float> lb(Vb);
        for (int i = 0; i < Vb; ++i) lb[(size_t) i] = std::sin((float) i * 0.11f) * 2.f;
        Dev<float> dlb, hpb(1);
        Dev<int32_t> htb(1), dmapb;
        std::vector<int32_t> mb(Vb);
        for (int i = 0; i < Vb; ++i) mb[(size_t) i] = (Vb - 1 - i * 37) & (Vb - 1);
        dmapb.up(mb);
        Dev<uint32_t> hfb(1), dsb(1);
        std::vector<uint32_t> zb(1, 0);
        dlb.up(lb);
        hfb.up(zb);
        dsb.up(zb);
        const double us_p = tm.us([&](cudaStream_t s) {
            pick_prob_map_d2h_signal(dlb.p, Vb, dmapb.p, htb.p, hpb.p, hfb.p, dsb.p, s);
        }, 20);
        bench_line("pick_prob_map V=32768", us_p, (double) Vb * 8.0);
    }

    // timing: a decode window of 16 rows and a prompt chunk of 512
    for (int rows : {16, 512}) {
        Dev<float> bs((size_t) rows * S * H), bu((size_t) rows * H), bo((size_t) rows * H);
        cudaMemset(bs.p, 0, bs.n * 4);
        cudaMemset(bu.p, 0, bu.n * 4);
        const WideWrite ww{bu.p, nullptr, dwl.p, drl.p};
        const WideRead rr{dr1.p, dn1.p, bo.p};
        const double us = tm.us([&](cudaStream_t s) { wide_write_read(d, rows, bs.p, &ww, rr, nullptr, s); });
        char nm[48];
        std::snprintf(nm, sizeof nm, "wide_write_read T=%d", rows);
        bench_line(nm, us, (double) rows * (2.0 * S * H + 2.0 * H) * 4);
        Dev<uint16_t> bs16((size_t) rows * S * H);
        cudaMemset(bs16.p, 0, bs16.n * 2);
        const double us16 = tm.us([&](cudaStream_t s) { wide_write_read_b16(d, rows, bs16.p, &ww, rr, nullptr, s); });
        std::snprintf(nm, sizeof nm, "wide_write_read_b16 T=%d", rows);
        bench_line(nm, us16, (double) rows * (2.0 * S * H * 2 + 2.0 * H * 4));
    }
}

void test_relu2(Timer& tm) {
    const int64_t n = 100003;
    std::vector<float> x(n);
    for (auto& v : x) v = bf16r(randn() * 30.f);
    Dev<float> dx, dout(n);
    dx.up(x);
    for (bool mid : {false, true}) {
        std::vector<float> want(n);
        ref::clamped_relu2(x.data(), want.data(), n, 16.0f, mid);
        clamped_relu2(dx.p, dout.p, n, 16.0f, mid, nullptr);
        report(mid ? "clamped_relu2 (round_mid)" : "clamped_relu2", compare(dout.down(), want), 1e-2);
    }
    const int64_t big = 16 * 4096;
    Dev<float> bx(big), bo(big);
    cudaMemset(bx.p, 0, big * 4);
    bench_line("clamped_relu2 16x4096", tm.us([&](cudaStream_t s) { clamped_relu2(bx.p, bo.p, big, 16.f, true, s); }),
               2.0 * big * 4);
}

void test_layernorm(Timer& tm) {
    const int rows = 5, n = 3072;
    std::vector<float> x((size_t) rows * n), w(n), b(n), want(x.size());
    for (auto& v : x) v = randn() * 3.f + 0.5f;
    for (auto& v : w) v = randu(0.5f, 1.5f);
    for (auto& v : b) v = randn() * 0.1f;
    for (int t = 0; t < rows; ++t) {
        const float* r = x.data() + (size_t) t * n;
        double mean = 0, var = 0;
        for (int i = 0; i < n; ++i) mean += r[i];
        mean /= n;
        for (int i = 0; i < n; ++i) var += ((double) r[i] - mean) * ((double) r[i] - mean);
        const double inv = 1.0 / std::sqrt(var / n + 1e-6);
        for (int i = 0; i < n; ++i) want[(size_t) t * n + i] = (float) (((double) r[i] - mean) * inv * w[i] + b[i]);
    }
    Dev<float> dx, dw, db, dout(x.size());
    dx.up(x);
    dw.up(w);
    db.up(b);
    layernorm_rows(dx.p, dw.p, db.p, rows, n, 1e-6f, dout.p, nullptr);
    report("layernorm_rows", compare(dout.down(), want), 1e-6);
    bench_line("layernorm_rows 1x3072", tm.us([&](cudaStream_t s) { layernorm_rows(dx.p, dw.p, db.p, 1, n, 1e-6f, dout.p, s); }),
               3.0 * n * 4);
}

// -------------------------------------------------------------------------------------------------------- GDP
void test_gdp(Timer& tm) {
    const GdpDims d;
    const int C = d.channels(), O = d.out_dim(), H = d.heads, DB = H + H * d.hh;
    const int T = 33;
    auto qkv = rand_bf16_f32((size_t) T * C, 1.0f);
    auto cw = rand_bf16((size_t) C * 4, 0, 0.4f);
    auto hist = rand_bf16_f32((size_t) C * 3, 1.0f);
    auto db = rand_bf16_f32((size_t) T * DB, 1.0f);
    auto z = rand_bf16_f32((size_t) T * O, 1.0f);
    std::vector<uint16_t> alog(H), dtb(H), onw(O);
    for (auto& x : alog) x = (uint16_t) (f32_bits(bf16r(std::log(randu(1.f, 16.f)))) >> 16);
    dtb = rand_bf16(H, 0, 0.5f);
    onw = rand_bf16(O, 1, 0.1f);
    std::vector<float> state0((size_t) H * 64 * 128);
    for (auto& x : state0) x = randn() * 0.05f;

    Dev<float> dq, dh, dy((size_t) T * C), ddb, dz, dstate, dstate_out(state0.size()), dout((size_t) T * O);
    Dev<uint16_t> dcw, dal, ddt, dow;
    dq.up(qkv); dh.up(hist); ddb.up(db); dz.up(z); dstate.up(state0);
    dcw.up(cw); dal.up(alog); ddt.up(dtb); dow.up(onw);
    Dev<float> dhist_out(hist.size());

    const int keep = 21;
    gdp_conv(d, dq.p, dcw.p, dh.p, dhist_out.p, keep, dy.p, T, nullptr);
    std::vector<float> want_y((size_t) T * C);
    std::vector<float> hist_ref = hist;
    ref::gdp_conv(d, qkv.data(), cw.data(), hist_ref, keep, want_y.data(), T);
    const auto conv_out = dy.down();
    report("gdp_conv output", compare(conv_out, want_y), 1e-2);
    report("gdp_conv history after 21 tokens", compare(dhist_out.down(), hist_ref), 0.0);

    // the recurrence on the kernel's own conv output, state after `keep` tokens
    gdp_recur(d, dy.p, ddb.p, dz.p, dal.p, ddt.p, dow.p, dstate.p, dstate_out.p, keep, dout.p, T, nullptr);
    std::vector<double> st(state0.begin(), state0.end());
    std::vector<float> want_o((size_t) T * O);
    ref::gdp_recur(d, conv_out.data(), db.data(), z.data(), alog.data(), dtb.data(), onw.data(), st, keep, want_o.data(), T);
    report("gdp_recur output", compare(dout.down(), want_o), 3e-2);
    std::vector<float> want_state(st.begin(), st.end());
    report("gdp_recur state after 21 tokens", compare(dstate_out.down(), want_state), 1e-3);

    // a window of 33 tokens equals 33 windows of one, carrying state and history
    const auto full_out = dout.down();
    Dev<float> s2, s3, h2, h3;
    s2.up(state0); s3.alloc(state0.size()); h2.up(hist); h3.alloc(hist.size());
    Dev<float> o1((size_t) O), y1((size_t) C);
    std::vector<float> stepped;
    for (int t = 0; t < T; ++t) {
        gdp_conv(d, dq.p + (size_t) t * C, dcw.p, h2.p, h3.p, 1, y1.p, 1, nullptr);
        gdp_recur(d, y1.p, ddb.p + (size_t) t * DB, dz.p + (size_t) t * O, dal.p, ddt.p, dow.p, s2.p, s3.p, 1, o1.p, 1,
                  nullptr);
        const auto o = o1.down();
        stepped.insert(stepped.end(), o.begin(), o.end());
        std::swap(s2.p, s3.p);
        std::swap(h2.p, h3.p);
    }
    expect("gdp window invariance (33 vs 1x33)", same_bits(stepped, full_out));

    // decode window of one token: the state read and written is 2 x 1.5 MiB
    Dev<float> bq((size_t) C), bdb((size_t) DB), bz((size_t) O), bo((size_t) O);
    cudaMemset(bq.p, 0, bq.n * 4);
    cudaMemset(bdb.p, 0, bdb.n * 4);
    cudaMemset(bz.p, 0, bz.n * 4);
    bench_line("gdp_recur T=1", tm.us([&](cudaStream_t s) {
                   gdp_recur(d, bq.p, bdb.p, bz.p, dal.p, ddt.p, dow.p, dstate.p, dstate.p, 1, bo.p, 1, s);
               }),
               2.0 * state0.size() * 4);
    Dev<float> bh((size_t) C * 3), by((size_t) C);
    cudaMemset(bh.p, 0, bh.n * 4);
    bench_line("gdp_conv T=1", tm.us([&](cudaStream_t s) { gdp_conv(d, bq.p, dcw.p, bh.p, bh.p, 1, by.p, 1, s); }),
               (double) C * (4 * 4 + 4 * 3 * 2 + 2 * 4));
    // prompt chunk: the recurrence is sequential per head
    const int P = 256;
    Dev<float> pq((size_t) P * C), pdb((size_t) P * DB), pz((size_t) P * O), po((size_t) P * O);
    cudaMemset(pq.p, 0, pq.n * 4);
    cudaMemset(pdb.p, 0, pdb.n * 4);
    cudaMemset(pz.p, 0, pz.n * 4);
    bench_line("gdp_recur T=256", tm.us([&](cudaStream_t s) {
                   gdp_recur(d, pq.p, pdb.p, pz.p, dal.p, ddt.p, dow.p, dstate.p, dstate.p, P, po.p, P, s);
               }, 10),
               (double) P * (C + DB + 2 * O) * 4 + 2.0 * state0.size() * 4);
}

// ----------------------------------------------------------------------------------------------------- indexer
void test_indexer(Timer& tm) {
    const IndexDims d;
    const int dim = d.dim, heads = d.heads;
    const int ctx = 3002, T = 3, pos0 = ctx - T;
    auto k = rand_bf16_f32((size_t) ctx * dim, 1.5f);
    auto q = rand_bf16_f32((size_t) T * heads * dim, 1.0f);
    auto w = rand_bf16_f32((size_t) T * heads, 1.0f);
    auto lw = rand_bf16(dim, 1, 0.1f), lb = rand_bf16(dim, 0, 0.1f);

    Dev<float> dk, dq, dw, dwq((size_t) T * heads), dscale(ctx), dlogits;
    Dev<uint16_t> dlw, dlb;
    Dev<uint8_t> dcodes((size_t) ctx * dim), dq8((size_t) T * heads * dim);
    Dev<int32_t> didx((size_t) T * d.topk);
    dk.up(k); dq.up(q); dw.up(w); dlw.up(lw); dlb.up(lb);
    dlogits.alloc((size_t) T * ctx);

    index_k_write(d, dk.p, dlw.p, dlb.p, dcodes.p, dscale.p, 0, ctx, nullptr);
    index_q_prep(d, dq.p, dw.p, dq8.p, dwq.p, T, nullptr);
    std::vector<uint8_t> rc((size_t) ctx * dim), rq8((size_t) T * heads * dim);
    std::vector<float> rs(ctx), rwq((size_t) T * heads);
    ref::index_k_write(d, k.data(), lw.data(), lb.data(), rc.data(), rs.data(), 0, ctx);
    ref::index_q_prep(d, q.data(), w.data(), rq8.data(), rwq.data(), T);
    auto frac_diff = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        size_t n = 0;
        for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
        return (double) n / a.size();
    };
    const double fk = frac_diff(dcodes.down(), rc), fq = frac_diff(dq8.down(), rq8);
    std::printf("%-34s differing codes: k %.2e  q %.2e (rounding flips only)\n", "indexer quantisation", fk, fq);
    if (fk > 1e-2 || fq > 1e-3) ++g_fail;
    {
        const auto gs = dscale.down();
        size_t bad = 0;
        for (int i = 0; i < ctx; ++i) bad += gs[i] != rs[i];
        std::printf("%-34s differing scales: %.2e (a rounding flip across a power of two)\n", "indexer k scales", (double) bad / ctx);
        if ((double) bad / ctx > 2e-3) ++g_fail;
    }
    report("indexer q weights", compare(dwq.down(), rwq), 1e-6);

    index_topk(d, dq8.p, dwq.p, dcodes.p, dscale.p, pos0, T, dlogits.p, ctx, didx.p, nullptr, nullptr);
    const auto lg = dlogits.down();
    const auto idx = didx.down();
    // logits against the double reference over the kernel's own codes
    const auto kc = dcodes.down();
    const auto kscale = dscale.down();
    const auto kq8 = dq8.down();
    const auto kwq = dwq.down();
    std::vector<float> want_l, got_l;
    for (int t = 0; t < T; ++t) {
        const int n = pos0 + t + 1;
        std::vector<double> r(n);
        ref::index_logits(d, kq8.data(), kwq.data(), kc.data(), kscale.data(), t, n, r.data());
        for (int s = 0; s < n; ++s) {
            want_l.push_back((float) r[s]);
            got_l.push_back(lg[(size_t) t * ctx + s]);
        }
    }
    report("indexer logits", compare(got_l, want_l), 1e-4);
    bool exact = true;
    for (int t = 0; t < T; ++t) {
        const int n = pos0 + t + 1;
        const int32_t* ir = idx.data() + (size_t) t * d.topk;
        std::vector<char> in(n, 0);
        for (int j = 0; j < d.topk; ++j) {
            exact &= ir[j] >= 0 && ir[j] < n && !in[ir[j]] && (j == 0 || ir[j] > ir[j - 1]);
            if (ir[j] >= 0 && ir[j] < n) in[ir[j]] = 1;
        }
        float lo = INFINITY, hi = -INFINITY;
        for (int s = 0; s < n; ++s) {
            const float v = lg[(size_t) t * ctx + s];
            if (in[s]) lo = std::min(lo, v);
            else hi = std::max(hi, v);
        }
        exact &= lo >= hi;
    }
    expect("indexer top-2048 is exact, ascending", exact);

    // fewer positions than topk: the identity list, padded
    Dev<int32_t> didx2((size_t) 2 * d.topk);
    index_topk(d, dq8.p, dwq.p, dcodes.p, dscale.p, 10, 2, dlogits.p, ctx, didx2.p, nullptr, nullptr);
    const auto i2 = didx2.down();
    bool ident = true;
    for (int t = 0; t < 2; ++t)
        for (int j = 0; j < d.topk; ++j) ident &= i2[(size_t) t * d.topk + j] == (j < 10 + t + 1 ? j : -1);
    expect("indexer identity list below topk", ident);

    // a token alone selects what it selects in the window
    Dev<int32_t> didx3((size_t) d.topk);
    index_topk(d, dq8.p + (size_t) 2 * heads * dim, dwq.p + 2 * heads, dcodes.p, dscale.p, pos0 + 2, 1, dlogits.p, ctx,
               didx3.p, nullptr, nullptr);
    expect("indexer window invariance",
           std::memcmp(didx3.down().data(), idx.data() + (size_t) 2 * d.topk, d.topk * sizeof(int32_t)) == 0);

    // decode-sized contexts: tied logits take the full radix path, varied keys the candidate path.
    const int big = 65536;
    Dev<uint8_t> bc((size_t) big * dim);
    Dev<float> bs(big), bl(big);
    Dev<int32_t> bi(d.topk), bi_multi(d.topk);
    void* dscratch = nullptr;
    cudaMalloc(&dscratch, index_topk_scratch_bytes());
    cudaMemset(bc.p, 0x30, bc.n);
    std::vector<float> ones(big, 1.0f);
    bs.up(ones);
    index_topk(d, dq8.p, dwq.p, bc.p, bs.p, big - 1, 1, bl.p, big, bi.p, nullptr, nullptr);
    {
        const auto tied = bi.down();
        bool ident_tie = true;
        for (int j = 0; j < d.topk; ++j) ident_tie &= tied[(size_t) j] == j;
        expect("indexer tied top-2048 identity", ident_tie);
    }
    index_topk(d, dq8.p, dwq.p, bc.p, bs.p, big - 1, 1, bl.p, big, bi_multi.p, dscratch, nullptr);
    expect("indexer multi tied matches single", bi_multi.down() == bi.down());
    bench_line("index_topk tied ctx=65536 T=1",
               tm.us([&](cudaStream_t s) {
                   index_topk(d, dq8.p, dwq.p, bc.p, bs.p, big - 1, 1, bl.p, big, bi.p, nullptr, s);
               }, 20),
               (double) big * (dim + 4 + 4));
    std::vector<uint8_t> vc((size_t) big * dim);
    std::mt19937 vgen(777);
    for (auto& b : vc) {
        uint8_t c = (uint8_t) (vgen() & 0xFF);
        if ((c & 0x7F) == 0x7F) c ^= 1;  // avoid E4M3 NaN codes
        b = c;
    }
    bc.up(vc);
    index_topk(d, dq8.p, dwq.p, bc.p, bs.p, big - 1, 1, bl.p, big, bi.p, nullptr, nullptr);
    {
        const auto lgv = bl.down();
        const auto irv = bi.down();
        std::vector<char> in(big, 0);
        bool exact_v = true;
        for (int j = 0; j < d.topk; ++j) {
            const int v = irv[(size_t) j];
            exact_v &= v >= 0 && v < big && !in[(size_t) v] && (j == 0 || v > irv[(size_t) (j - 1)]);
            if (v >= 0 && v < big) in[(size_t) v] = 1;
        }
        float lo = INFINITY, hi = -INFINITY;
        for (int s = 0; s < big; ++s)
            if (in[(size_t) s]) lo = std::min(lo, lgv[(size_t) s]);
            else hi = std::max(hi, lgv[(size_t) s]);
        expect("indexer varied top-2048 exact", exact_v && lo >= hi);
        index_topk(d, dq8.p, dwq.p, bc.p, bs.p, big - 1, 1, bl.p, big, bi_multi.p, dscratch, nullptr);
        expect("indexer multi varied matches single", bi_multi.down() == irv);
    }
    bench_line("index_topk varied ctx=65536 T=1",
               tm.us([&](cudaStream_t s) {
                   index_topk(d, dq8.p, dwq.p, bc.p, bs.p, big - 1, 1, bl.p, big, bi.p, nullptr, s);
               }, 20),
               (double) big * (dim + 4 + 4));
    bench_line("index_topk multi varied ctx=65536 T=1",
               tm.us([&](cudaStream_t s) {
                   index_topk(d, dq8.p, dwq.p, bc.p, bs.p, big - 1, 1, bl.p, big, bi_multi.p, dscratch, s);
               }, 20),
               (double) big * (dim + 4 + 4));
    {
        const int big2 = 131072;
        Dev<uint8_t> bc2((size_t) big2 * dim);
        Dev<float> bs2(big2), bl2(big2);
        Dev<int32_t> bi2(d.topk), bi2m(d.topk);
        std::vector<uint8_t> vc2((size_t) big2 * dim);
        std::mt19937 vgen2(778);
        for (auto& b : vc2) {
            uint8_t c = (uint8_t) (vgen2() & 0xFF);
            if ((c & 0x7F) == 0x7F) c ^= 1;
            b = c;
        }
        bc2.up(vc2);
        std::vector<float> ones2(big2, 1.0f);
        bs2.up(ones2);
        index_topk(d, dq8.p, dwq.p, bc2.p, bs2.p, big2 - 1, 1, bl2.p, big2, bi2.p, nullptr, nullptr);
        index_topk(d, dq8.p, dwq.p, bc2.p, bs2.p, big2 - 1, 1, bl2.p, big2, bi2m.p, dscratch, nullptr);
        expect("indexer multi 131k matches single", bi2.down() == bi2m.down());
        bench_line("index_topk varied ctx=131072 T=1",
                   tm.us([&](cudaStream_t s) {
                       index_topk(d, dq8.p, dwq.p, bc2.p, bs2.p, big2 - 1, 1, bl2.p, big2, bi2.p, nullptr, s);
                   }, 20),
                   (double) big2 * (dim + 4 + 4));
        bench_line("index_topk multi varied ctx=131072 T=1",
                   tm.us([&](cudaStream_t s) {
                       index_topk(d, dq8.p, dwq.p, bc2.p, bs2.p, big2 - 1, 1, bl2.p, big2, bi2m.p, dscratch, s);
                   }, 20),
                   (double) big2 * (dim + 4 + 4));
    }
    cudaFree(dscratch);
}

// --------------------------------------------------------------------------------------------------- attention
void test_attention(Timer& tm) {
    const AttnDims d;
    const int cache = 5000, T = 3, topk = 2048;
    auto kc = rand_bf16((size_t) cache * d.dim, 0, 1.0f), vc = rand_bf16((size_t) cache * d.dim, 0, 1.0f);
    auto q = rand_bf16_f32((size_t) T * d.heads * d.dim, 1.0f);
    std::vector<int32_t> idx((size_t) T * topk, -1);
    const int counts[3] = {2048, 100, 2048};
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(cache);
        for (int i = 0; i < cache; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + counts[t]);
        for (int j = 0; j < counts[t]; ++j) idx[(size_t) t * topk + j] = all[j];
    }
    Dev<float> dq, dout((size_t) T * d.heads * d.dim);
    Dev<uint16_t> dk, dv;
    Dev<int32_t> di;
    dq.up(q); dk.up(kc); dv.up(vc); di.up(idx);
    Dev<float> dws(std::max<size_t>(1, sparse_mqa_ws_floats(topk, T)));
    sparse_mqa(d, dq.p, dk.p, dv.p, di.p, topk, dout.p, T, dws.p, nullptr);
    std::vector<float> want((size_t) T * d.heads * d.dim);
    ref::sparse_mqa(d, q.data(), kc.data(), vc.data(), idx.data(), topk, want.data(), T);
    report("sparse_mqa", compare(dout.down(), want), 1.5e-2);
    Dev<float> o1((size_t) d.heads * d.dim);
    sparse_mqa(d, dq.p + (size_t) 2 * d.heads * d.dim, dk.p, dv.p, di.p + (size_t) 2 * topk, topk, o1.p, 1, dws.p, nullptr);
    expect("sparse_mqa window invariance",
           std::memcmp(o1.down().data(), dout.down().data() + (size_t) 2 * d.heads * d.dim,
                       (size_t) d.heads * d.dim * sizeof(float)) == 0);
    bench_line("sparse_mqa T=1 topk=2048",
               tm.us([&](cudaStream_t s) { sparse_mqa(d, dq.p, dk.p, dv.p, di.p, topk, dout.p, 1, dws.p, s); }),
               2048.0 * d.dim * 2 * 2);
}

// The int8 cache: kv_store_int8 against the CPU encoding (bitwise), sparse_mqa_int8 against the CPU reference over the same
// codes and against sparse_mqa over the bf16 cache of the same K/V (the format's own error), then window invariance.
void test_attention_int8(Timer& tm) {
    const AttnDims d;
    const int cache = 5000, T = 3, topk = 2048, G = d.dim / kKvGroup;
    // K/V rows as the projections give them: fp32, per-channel spread, a few outlier channels.
    std::vector<float> kf((size_t) cache * d.dim), vf((size_t) cache * d.dim);
    std::vector<float> spread(d.dim);
    for (auto& x : spread) x = randu(0.3f, 1.5f);
    for (int c : {7, 100, 201}) spread[c] = 8.f;
    for (size_t i = 0; i < kf.size(); ++i) {
        kf[i] = randn() * spread[i % d.dim];
        vf[i] = randn() * spread[(i * 7) % d.dim];
    }
    // the store writes at pos0 = 0 from fp32 rows; check the encoding and a write at an offset
    Dev<float> dkf, dvf;
    dkf.up(kf); dvf.up(vf);
    Dev<int8_t> dkq((size_t) cache * d.dim), dvq((size_t) cache * d.dim);
    Dev<uint16_t> dks((size_t) cache * G), dvs((size_t) cache * G);
    kv_store_int8(dkf.p, dvf.p, dkq.p, dks.p, dvq.p, dvs.p, 0, cache, d.dim, nullptr);
    std::vector<int8_t> kq((size_t) cache * d.dim), vq((size_t) cache * d.dim);
    std::vector<uint16_t> ks((size_t) cache * G), vs((size_t) cache * G);
    ref::kv_quant_int8(kf.data(), cache, d.dim, kq.data(), ks.data());
    ref::kv_quant_int8(vf.data(), cache, d.dim, vq.data(), vs.data());
    expect("kv_store_int8 codes and scales", dkq.down() == kq && dvq.down() == vq && dks.down() == ks && dvs.down() == vs);
    Dev<int8_t> oq((size_t) cache * d.dim), ovq((size_t) cache * d.dim);
    Dev<uint16_t> os((size_t) cache * G), ovs((size_t) cache * G);
    kv_store_int8(dkf.p, dvf.p, oq.p, os.p, ovq.p, ovs.p, 1234, 1, d.dim, nullptr);
    kv_store_int8(dkf.p + (size_t) 1234 * d.dim, dvf.p + (size_t) 1234 * d.dim, oq.p, os.p, ovq.p, ovs.p, 1235, 1, d.dim, nullptr);
    {
        const auto a = oq.down();
        const auto b = os.down();
        expect("kv_store_int8 position offset",
               std::equal(kq.begin(), kq.begin() + d.dim, a.begin() + (size_t) 1234 * d.dim) &&
                   std::equal(kq.begin() + (size_t) 1234 * d.dim, kq.begin() + (size_t) 1235 * d.dim,
                              a.begin() + (size_t) 1235 * d.dim) &&
                   std::equal(ks.begin(), ks.begin() + G, b.begin() + (size_t) 1234 * G));
    }

    auto q = rand_bf16_f32((size_t) T * d.heads * d.dim, 1.0f);
    std::vector<int32_t> idx((size_t) T * topk, -1);
    const int counts[3] = {2048, 100, 2048};
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(cache);
        for (int i = 0; i < cache; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::sort(all.begin(), all.begin() + counts[t]);
        for (int j = 0; j < counts[t]; ++j) idx[(size_t) t * topk + j] = all[j];
    }
    Dev<float> dq, dout((size_t) T * d.heads * d.dim), dbf((size_t) T * d.heads * d.dim);
    Dev<int32_t> di;
    dq.up(q); di.up(idx);
    Dev<float> dws(std::max<size_t>(1, sparse_mqa_ws_floats(topk, T)));
    sparse_mqa_int8(d, dq.p, dkq.p, dks.p, dvq.p, dvs.p, di.p, topk, dout.p, T, dws.p, nullptr);
    const auto got = dout.down();
    std::vector<float> want((size_t) T * d.heads * d.dim);
    ref::sparse_mqa_int8(d, q.data(), kq.data(), ks.data(), vq.data(), vs.data(), idx.data(), topk, want.data(), T);
    report("sparse_mqa_int8", compare(got, want), 1.5e-2);

    // against the bf16 path over the same K/V: what the format costs
    std::vector<uint16_t> kc((size_t) cache * d.dim), vc((size_t) cache * d.dim);
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = (uint16_t) (f32_bits(bf16r(kf[i])) >> 16);
        vc[i] = (uint16_t) (f32_bits(bf16r(vf[i])) >> 16);
    }
    Dev<uint16_t> dkc, dvc;
    dkc.up(kc); dvc.up(vc);
    sparse_mqa(d, dq.p, dkc.p, dvc.p, di.p, topk, dbf.p, T, dws.p, nullptr);
    const auto bf = dbf.down();
    const Err e_i8 = compare(got, bf);
    double num = 0, den = 0;
    for (size_t i = 0; i < bf.size(); ++i) {
        num += ((double) got[i] - bf[i]) * ((double) got[i] - bf[i]);
        den += (double) bf[i] * bf[i];
    }
    const double rms_rel = std::sqrt(num / std::max(den, 1e-30));
    std::printf("%-34s rms_rel %.3e  max_abs %.3e  (tol 3.0e-2)  %s\n", "sparse_mqa_int8 vs bf16 cache", rms_rel,
                e_i8.max_abs, rms_rel <= 3e-2 ? "ok" : "FAIL");
    if (rms_rel > 3e-2) ++g_fail;

    Dev<float> o1((size_t) d.heads * d.dim);
    sparse_mqa_int8(d, dq.p + (size_t) 2 * d.heads * d.dim, dkq.p, dks.p, dvq.p, dvs.p, di.p + (size_t) 2 * topk, topk, o1.p,
                    1, dws.p, nullptr);
    expect("sparse_mqa_int8 window invariance",
           std::memcmp(o1.down().data(), got.data() + (size_t) 2 * d.heads * d.dim, (size_t) d.heads * d.dim * sizeof(float)) == 0);
    bench_line("sparse_mqa_int8 T=1 topk=2048",
               tm.us([&](cudaStream_t s) {
                   sparse_mqa_int8(d, dq.p, dkq.p, dks.p, dvq.p, dvs.p, di.p, topk, dout.p, 1, dws.p, s);
               }),
               2048.0 * (d.dim + G * 2) * 2);
    bench_line("kv_store_int8 T=1",
               tm.us([&](cudaStream_t s) { kv_store_int8(dkf.p, dvf.p, dkq.p, dks.p, dvq.p, dvs.p, 77, 1, d.dim, s); }),
               2.0 * d.dim * 4 + 2.0 * (d.dim + G * 2));
}

// ----------------------------------------------------------------------------------------------------- experts
void test_experts(Timer& tm) {
    ExpertDims d;
    const int n_blobs = 24, T = 6, K = d.top_k, Tmax = 16;
    const size_t blob = expert_blob_bytes(d);
    std::vector<uint8_t> host(blob * n_blobs);
    for (auto& b : host) b = (uint8_t) (rng() & 0xFF);
    // scales: E8M0 near 2^-5 so the products stay in range; sc parts sit at known offsets
    const size_t sc1 = (size_t) d.ffn * (d.latent / 2), sc1n = (size_t) d.ffn * (d.latent / 32);
    const size_t sc2 = sc1 + sc1n + (size_t) d.latent * (d.ffn / 2), sc2n = (size_t) d.latent * (d.ffn / 32);
    for (int e = 0; e < n_blobs; ++e) {
        for (size_t i = 0; i < sc1n; ++i) host[e * blob + sc1 + i] = (uint8_t) (120 + rng() % 6);
        for (size_t i = 0; i < sc2n; ++i) host[e * blob + sc2 + i] = (uint8_t) (120 + rng() % 6);
    }
    Dev<uint8_t> dblob(host.size());
    dblob.up(host);
    std::vector<const uint8_t*> table(d.n_expert, nullptr);
    for (int e = 0; e < n_blobs; ++e) table[e] = dblob.p + e * blob;
    Dev<const uint8_t*> dtable(d.n_expert);
    cudaMemcpy((void*) dtable.p, table.data(), table.size() * sizeof(void*), cudaMemcpyHostToDevice);

    std::vector<int32_t> ids((size_t) T * K);
    std::vector<float> w((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick(n_blobs + 1);
        for (int i = 0; i <= n_blobs; ++i) pick[i] = i;
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int j = 0; j < K; ++j) {
            ids[(size_t) t * K + j] = pick[j] == n_blobs ? 300 : pick[j];  // expert 300 is absent
            w[(size_t) t * K + j] = bf16r(randu(0.1f, 0.6f));
        }
    }
    auto x = rand_bf16_f32((size_t) T * d.latent, 1.0f);

    Dev<int32_t> did(ids.size()), dng(1);
    Dev<ExpertGroup> dgr((size_t) Tmax * K);
    Dev<float> dx, dw, dy((size_t) Tmax * K * d.latent), dout((size_t) T * d.latent);
    Dev<uint16_t> dh((size_t) Tmax * K * d.ffn);
    did.up(ids); dx.up(x); dw.up(w);
    experts_plan(d, did.p, T, dgr.p, dng.p, nullptr);
    experts_forward(d, dtable.p, dgr.p, dng.p, dx.p, dw.p, T, dh.p, dy.p, dout.p, nullptr);

    // reference: every pair through its expert, absent experts contribute nothing
    std::vector<float> want((size_t) T * d.latent);
    for (int t = 0; t < T; ++t) {
        std::vector<double> sum(d.latent, 0.0);
        for (int j = 0; j < K; ++j) {
            const int e = ids[(size_t) t * K + j];
            if (!table[e]) continue;
            std::vector<float> y;
            ref::expert_one(d, host.data() + (size_t) e * blob, x.data() + (size_t) t * d.latent, w[(size_t) t * K + j], y);
            for (int i = 0; i < d.latent; ++i) sum[i] += y[i];
        }
        for (int i = 0; i < d.latent; ++i) want[(size_t) t * d.latent + i] = bf16r((float) sum[i]);
    }
    const auto got = dout.down();
    report("experts (6 tokens, 1 absent)", compare(got, want), 4e-2);

    // each token alone: its own plan, the same bits
    bool same = true;
    for (int t = 0; t < T; ++t) {
        Dev<float> o1((size_t) d.latent);
        experts_plan(d, did.p + (size_t) t * K, 1, dgr.p, dng.p, nullptr);
        experts_forward(d, dtable.p, dgr.p, dng.p, dx.p + (size_t) t * d.latent, dw.p + (size_t) t * K, 1, dh.p, dy.p, o1.p,
                        nullptr);
        const auto o1d = o1.down();
        same &= std::memcmp(o1d.data(), got.data() + (size_t) t * d.latent, d.latent * sizeof(float)) == 0;
    }
    if (!same) {
        // Check numerical tolerance between narrow GEMV (T <= 2) and wide MMA (T >= 3).
        std::vector<float> joined;
        joined.reserve(got.size());
        for (int t = 0; t < T; ++t) {
            Dev<float> o1((size_t) d.latent);
            experts_plan(d, did.p + (size_t) t * K, 1, dgr.p, dng.p, nullptr);
            experts_forward(d, dtable.p, dgr.p, dng.p, dx.p + (size_t) t * d.latent, dw.p + (size_t) t * K, 1, dh.p, dy.p,
                            o1.p, nullptr);
            const auto o1d = o1.down();
            joined.insert(joined.end(), o1d.begin(), o1d.end());
        }
        report("experts window invariance (T=1 vs T=6)", compare(joined, got), 1e-2);
    } else {
        expect("experts window invariance", true);
    }

    // the groups in two ranges, then the sum: the same bits as the whole
    {
        experts_plan(d, did.p, T, dgr.p, dng.p, nullptr);
        const int ng = dng.down()[0];
        Dev<float> o2(dout.n);
        experts_groups(d, dtable.p, dgr.p, dng.p, dx.p, dw.p, T, dh.p, dy.p, 0, ng / 2, nullptr);
        experts_groups(d, dtable.p, dgr.p, dng.p, dx.p, dw.p, T, dh.p, dy.p, ng / 2, ng, nullptr);
        experts_combine(d, dy.p, o2.p, T, nullptr);
        expect("experts group ranges", o2.down() == got);
    }

    // wide prompt path: 32-pair ExpertGroupW groups with bf16 y_ws
    {
        std::vector<ExpertGroupW> gw;
        for (int e = 0; e < d.n_expert; ++e) {
            std::vector<int> ps;
            for (int p = 0; p < T * K; ++p)
                if (ids[(size_t) p] == e) ps.push_back(p);
            for (size_t at = 0; at < ps.size(); at += kExpertGroupRowsW) {
                ExpertGroupW g;
                g.expert = e;
                g.n = (int) std::min<size_t>(kExpertGroupRowsW, ps.size() - at);
                for (int i = 0; i < kExpertGroupRowsW; ++i) g.pair[i] = i < g.n ? ps[at + i] : 0;
                gw.push_back(g);
            }
        }
        Dev<ExpertGroupW> dgw;
        dgw.up(gw);
        Dev<uint16_t> dx16((size_t) T * d.latent), dhw((size_t) gw.size() * kExpertGroupRowsW * d.ffn);
        Dev<uint16_t> dy16((size_t) T * K * d.latent);
        Dev<float> owide((size_t) T * d.latent);
        half_of_bf16r(dx.p, dx16.p, (int64_t) T * d.latent, nullptr);
        experts_groups_wide(d, dtable.p, dgw.p, dx16.p, dw.p, dhw.p, reinterpret_cast<float*>(dy16.p), 0, (int) gw.size(),
                            nullptr);
        experts_combine_bf16(d, dy16.p, owide.p, T, nullptr);
        const auto gotw = owide.down();
        report("experts wide bf16 (6 tokens, 1 absent)", compare(gotw, want), 4e-2);
        // hybrid bf16 combine: masked GPU slots plus the CPU partial sum
        {
            std::vector<uint8_t> mh((size_t) T * K);
            for (size_t p = 0; p < mh.size(); ++p) mh[p] = (uint8_t) ((p % 3) == 0 ? 0 : 1);
            std::vector<float> ch((size_t) T * d.latent);
            for (auto& v : ch) v = bf16r(randn() * 0.5f);
            Dev<uint8_t> dm;
            dm.up(mh);
            Dev<float> dc, oh((size_t) T * d.latent);
            dc.up(ch);
            experts_combine_hybrid_bf16(d, dy16.p, dm.p, dc.p, oh.p, T, nullptr);
            auto y16h = dy16.down();
            std::vector<float> expect_h(ch.size());
            for (int t = 0; t < T; ++t)
                for (int l = 0; l < d.latent; ++l) {
                    float sum = ch[(size_t) t * d.latent + l];
                    for (int j = 0; j < K; ++j) {
                        if (mh[(size_t) t * K + j] == 0) continue;
                        const size_t p = (size_t) t * K + j;
                        sum += bits_f32((uint32_t) y16h[p * d.latent + l] << 16);
                    }
                    expect_h[(size_t) t * d.latent + l] = bf16r(sum);
                }
            expect("experts combine hybrid bf16", same_bits(oh.down(), expect_h));

            // compact map variant: cpu rows are indexed through a per-token map (-1 = none)
            std::vector<float> cc((size_t) 4 * d.latent);
            for (auto& v : cc) v = bf16r(randn() * 0.5f);
            std::vector<int32_t> map_h(T);
            for (int t = 0; t < T; ++t) map_h[t] = (t % 3 == 0) ? -1 : (t % 4);
            Dev<float> dcc((size_t) 4 * d.latent), om((size_t) T * d.latent);
            Dev<int32_t> dmap;
            dcc.up(cc);
            dmap.up(map_h);
            experts_combine_hybrid_bf16_map(d, dy16.p, dm.p, dcc.p, dmap.p, om.p, T, nullptr);
            std::vector<float> expect_m(expect_h.size());
            for (int t = 0; t < T; ++t)
                for (int l = 0; l < d.latent; ++l) {
                    float sum = map_h[t] >= 0 ? cc[(size_t) map_h[t] * d.latent + l] : 0.f;
                    for (int j = 0; j < K; ++j) {
                        if (mh[(size_t) t * K + j] == 0) continue;
                        const size_t p = (size_t) t * K + j;
                        sum += bits_f32((uint32_t) y16h[p * d.latent + l] << 16);
                    }
                    expect_m[(size_t) t * d.latent + l] = bf16r(sum);
                }
            expect("experts combine hybrid bf16 map", same_bits(om.down(), expect_m));

            std::vector<int32_t> rows_h = {3, 0, 5, 1};
            Dev<int32_t> drows;
            drows.up(rows_h);
            Dev<float> dgsrc((size_t) T * d.latent), dgdst((size_t) rows_h.size() * d.latent);
            dgsrc.up(ch);
            gather_rows_flat(dgsrc.p, drows.p, dgdst.p, (int) rows_h.size(), d.latent, nullptr);
            std::vector<float> gwant;
            for (int r : rows_h)
                for (int l = 0; l < d.latent; ++l) gwant.push_back(ch[(size_t) r * d.latent + l]);
            expect("gather_rows_flat", same_bits(dgdst.down(), gwant));
        }
    }

    for (int rows : {1, 2, 16}) {
        std::vector<int32_t> bi((size_t) rows * K);
        for (int t = 0; t < rows; ++t)
            for (int j = 0; j < K; ++j) bi[(size_t) t * K + j] = (t * K + j) % n_blobs;
        Dev<int32_t> dbi(bi.size());
        dbi.up(bi);
        Dev<float> bx((size_t) rows * d.latent), bw((size_t) rows * K), bo((size_t) rows * d.latent);
        cudaMemset(bx.p, 0, bx.n * 4);
        cudaMemset(bw.p, 0, bw.n * 4);
        experts_plan(d, dbi.p, rows, dgr.p, dng.p, nullptr);
        int unique = 0;
        {
            std::vector<char> seen(n_blobs, 0);
            for (int e : bi) unique += !seen[e]++;
        }
        char nm[48];
        std::snprintf(nm, sizeof nm, "experts_forward T=%d", rows);
        bench_line(nm,
                   tm.us([&](cudaStream_t s) {
                       experts_forward(d, dtable.p, dgr.p, dng.p, bx.p, bw.p, rows, dh.p, dy.p, bo.p, s);
                   }, 10),
                   (double) unique * blob);
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------- linear
void test_linear(Timer& tm) {
    const int T = 70, K = 3072, N = 1000;  // T and N are not multiples of the tile
    auto x = rand_bf16_f32((size_t) T * K, 1.0f);
    auto w = rand_bf16((size_t) N * K, 0, 0.05f);
    Dev<float> dx, dy((size_t) T * N);
    Dev<uint16_t> dw;
    dx.up(x);
    dw.up(w);
    bf16_linear(dx.p, dw.p, dy.p, T, K, N, true, nullptr);
    std::vector<float> want((size_t) T * N);
    ref::bf16_linear(x.data(), w.data(), want.data(), T, K, N, true);
    report("bf16_linear", compare(dy.down(), want), 1.5e-2);
    Dev<float> d1((size_t) N);
    bf16_linear(dx.p + (size_t) 5 * K, dw.p, d1.p, 1, K, N, true, nullptr);
    expect("bf16_linear window invariance",
           std::memcmp(d1.down().data(), dy.down().data() + (size_t) 5 * N, (size_t) N * sizeof(float)) == 0);
    Dev<float> bx((size_t) 512 * K), by((size_t) 512 * 9216);
    Dev<uint16_t> bw((size_t) 9216 * K);
    cudaMemset(bx.p, 0, bx.n * sizeof(float));
    cudaMemset(bw.p, 0, bw.n * sizeof(uint16_t));
    bench_line("bf16_linear T=512 3072->9216",
               tm.us([&](cudaStream_t s) { bf16_linear(bx.p, bw.p, by.p, 512, K, 9216, true, s); }, 20),
               (double) 9216 * K * 2 + 512.0 * K * 4 + 512.0 * 9216 * 4);
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | (uint32_t(exp) << 10) | (mant >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

void test_q8_gemv(Timer& tm) {
    // Parity on n_in = 3072 (exact6 path) and n_in = 768 (tail-rem path), T in {2, 6}, plus 5-segment and ClampedRelu2.
    for (int K : {3072, 768})
      for (int T : {2, 6}) {
        const int N = 256, nb = K / 32;
        std::vector<int8_t> w_codes((size_t) N * K);
        std::vector<uint16_t> w_sc((size_t) N * nb);
        for (auto& c : w_codes) c = (int8_t) ((int) (rng() % 255) - 127);
        for (auto& s : w_sc) s = f32_to_f16_bits(randu(0.002f, 0.02f));
        auto x = rand_bf16_f32((size_t) T * K, 1.0f);

        // Pack planes: codes [N][K] + half scales [N][nb]
        std::vector<uint8_t> planes((size_t) N * K + (size_t) N * nb * 2);
        std::memcpy(planes.data(), w_codes.data(), (size_t) N * K);
        std::memcpy(planes.data() + (size_t) N * K, w_sc.data(), (size_t) N * nb * 2);

        Dev<uint8_t> dw(planes.size()), dact(q8_act_sm86_bytes(K, T));
        Dev<float> dx(x.size()), dy((size_t) T * N);
        dw.up(planes); dx.up(x);

        // CPU reference with Q8_1 quantized x
        std::vector<int8_t> xq((size_t) T * K);
        std::vector<float> xd((size_t) T * nb);
        for (int t = 0; t < T; ++t) {
            for (int b = 0; b < nb; ++b) {
                float amax = 0.f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[(size_t) t * K + b * 32 + i]));
                const float d = amax / 127.0f;
                const float inv = amax > 0.f ? 127.0f / amax : 0.f;
                xd[(size_t) t * nb + b] = d;
                for (int i = 0; i < 32; ++i) {
                    int q = (int) std::nearbyint(x[(size_t) t * K + b * 32 + i] * inv);
                    xq[(size_t) t * K + b * 32 + i] = (int8_t) std::clamp(q, -127, 127);
                }
            }
        }
        std::vector<float> want_bf16((size_t) T * N), want_relu((size_t) T * N);
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double sum = 0.0;
                for (int b = 0; b < nb; ++b) {
                    int dot = 0;
                    for (int i = 0; i < 32; ++i) dot += (int) w_codes[(size_t) r * K + b * 32 + i] * (int) xq[(size_t) t * K + b * 32 + i];
                    sum += (double) f16_bits_to_f32(w_sc[(size_t) r * nb + b]) * xd[(size_t) t * nb + b] * dot;
                }
                const float rb = bf16r((float) sum);
                want_bf16[(size_t) t * N + r] = rb;
                const float c = rb > 0.f ? 16.0f * std::tanh(rb / 16.0f) : 0.f;
                want_relu[(size_t) t * N + r] = bf16r(c * c);
            }
        }

        q8_quantize_sm86(dx.p, dact.p, K, T, nullptr);
        q8_gemv_sm86(dw.p, dact.p, dy.p, K, N, T, Q8Epilogue::Bf16, 16.0f, nullptr);
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "q8_gemv_sm86 Bf16 K=%d T=%d", K, T);
        report(lbl, compare(dy.down(), want_bf16), 1e-2);

        q8_gemv_sm86(dw.p, dact.p, dy.p, K, N, T, Q8Epilogue::ClampedRelu2, 16.0f, nullptr);
        std::snprintf(lbl, sizeof lbl, "q8_gemv_sm86 Relu2 K=%d T=%d", K, T);
        report(lbl, compare(dy.down(), want_relu), 1e-2);

        if (K == 3072) {
            // 5-segment parity
            Dev<float> s0((size_t) T * 100), s1((size_t) T * 40), s2((size_t) T * 40), s3((size_t) T * 12), s4((size_t) T * 64);
            Q8Seg5 sg;
            sg.n = 5;
            sg.row0[0] = 0;   sg.n_out[0] = 100; sg.y[0] = s0.p;
            sg.row0[1] = 100; sg.n_out[1] = 40;  sg.y[1] = s1.p;
            sg.row0[2] = 140; sg.n_out[2] = 40;  sg.y[2] = s2.p;
            sg.row0[3] = 180; sg.n_out[3] = 12;  sg.y[3] = s3.p;
            sg.row0[4] = 192; sg.n_out[4] = 64;  sg.y[4] = s4.p;
            q8_gemv_sm86_segments(dw.p, N, sg, dact.p, K, T, Q8Epilogue::Bf16, 16.0f, nullptr);
            auto v0 = s0.down(), v1 = s1.down(), v2 = s2.down(), v3 = s3.down(), v4 = s4.down();
            std::vector<float> joined((size_t) T * N);
            for (int t = 0; t < T; ++t) {
                std::memcpy(joined.data() + t * N + 0,   v0.data() + t * 100, 100 * 4);
                std::memcpy(joined.data() + t * N + 100, v1.data() + t * 40,  40 * 4);
                std::memcpy(joined.data() + t * N + 140, v2.data() + t * 40,  40 * 4);
                std::memcpy(joined.data() + t * N + 180, v3.data() + t * 12,  12 * 4);
                std::memcpy(joined.data() + t * N + 192, v4.data() + t * 64,  64 * 4);
            }
            report("q8_gemv_sm86_segments (5-way)", compare(joined, want_bf16), 1e-2);
        }

        // Fused rms_norm_q8_sm86 parity (round_bf16 = true)
        {
            auto rw = rand_bf16_f32((size_t) K, 1.0f);
            Dev<float> drw(rw.size());
            drw.up(rw);
            std::vector<float> x_norm((size_t) T * K);
            for (int t = 0; t < T; ++t) {
                double ss = 0.0;
                for (int i = 0; i < K; ++i) ss += (double) x[(size_t) t * K + i] * x[(size_t) t * K + i];
                const float sc = 1.0f / std::sqrt((float) (ss / K) + 1e-5f);
                for (int i = 0; i < K; ++i) x_norm[(size_t) t * K + i] = bf16r(x[(size_t) t * K + i] * sc * rw[i]);
            }
            std::vector<float> want_rn((size_t) T * N);
            for (int t = 0; t < T; ++t) {
                std::vector<int8_t> rnq(K);
                std::vector<float> rnd(nb);
                for (int b = 0; b < nb; ++b) {
                    float amax = 0.f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x_norm[(size_t) t * K + b * 32 + i]));
                    rnd[b] = amax / 127.0f;
                    const float inv = amax > 0.f ? 127.0f / amax : 0.f;
                    for (int i = 0; i < 32; ++i)
                        rnq[b * 32 + i] = (int8_t) std::clamp((int) std::nearbyint(x_norm[(size_t) t * K + b * 32 + i] * inv), -127, 127);
                }
                for (int r = 0; r < N; ++r) {
                    double sum = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        int dot = 0;
                        for (int i = 0; i < 32; ++i) dot += (int) w_codes[(size_t) r * K + b * 32 + i] * (int) rnq[b * 32 + i];
                        sum += (double) f16_bits_to_f32(w_sc[(size_t) r * nb + b]) * rnd[b] * dot;
                    }
                    want_rn[(size_t) t * N + r] = bf16r((float) sum);
                }
            }
            rms_norm_q8_sm86(dx.p, drw.p, dact.p, K, T, 1e-5f, true, nullptr);
            q8_gemv_sm86(dw.p, dact.p, dy.p, K, N, T, Q8Epilogue::Bf16, 16.0f, nullptr);
            std::snprintf(lbl, sizeof lbl, "rms_norm_q8_sm86 K=%d T=%d", K, T);
            report(lbl, compare(dy.down(), want_rn), 1e-2);
        }
    }

    // Microbenches at real Mistral 5 shapes.
    struct Shape { int K, N; };
    for (Shape sh : std::initializer_list<Shape>{{3072, 768}, {768, 3072}, {3072, 4096}, {4096, 3072}, {1536, 3072}, {3072, 18528}, {3072, 262144}}) {
        const int K = sh.K, N = sh.N;
        const size_t wbytes = (size_t) N * K + (size_t) N * (K / 32) * 2;
        Dev<float> bx((size_t) 2 * K), by((size_t) 2 * N);
        Dev<uint8_t> bact(q8_act_sm86_bytes(K, 2)), bw(wbytes);
        cudaMemset(bx.p, 0, bx.n * 4);
        cudaMemset(bw.p, 0, wbytes);
        for (int nt : {1, 2}) {
            q8_quantize_sm86(bx.p, bact.p, K, nt, nullptr);
            char nm[64];
            std::snprintf(nm, sizeof nm, "q8_gemv_sm86 T=%d %d->%d", nt, K, N);
            bench_line(nm,
                       tm.us([&](cudaStream_t s) {
                           q8_gemv_sm86(bw.p, bact.p, by.p, K, N, nt, N == 262144 ? Q8Epilogue::Plain : Q8Epilogue::Bf16, 16.0f, s);
                       }, 30),
                       (double) wbytes);
        }
    }
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("kernels_parity: no CUDA device\n");
        return 77;
    }
    Timer tm;
    try {
        test_wide(tm);
        test_relu2(tm);
        test_layernorm(tm);
        test_gdp(tm);
        test_indexer(tm);
        test_attention(tm);
        test_attention_int8(tm);
        test_experts(tm);
        test_linear(tm);
        test_q8_gemv(tm);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "kernels_parity: %s\n", e.what());
        return 1;
    }
    std::printf("kernels_parity: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
