// basalt/models/mistral5/reference.hpp - plain CPU references of the Mistral 5 kernels: the same rounding points, sums in
// double, no device code. The parity test compares the kernels against these.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/models/mistral5/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5::ref {

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) { return x * sigmoid(x); }

/// streams [T][S*H] updated in place by `write` (null: read only); out1/out2 [T][H] (out2 may be null).
inline void wide_write_read(const WideDims& d, int T, float* streams, const float* update, const float* extra,
                            const uint16_t* write_logit, const uint16_t* retention_logit, const uint16_t* read1,
                            const uint16_t* norm1, float* out1, const uint16_t* read2, const uint16_t* norm2, float* out2) {
    const int H = d.hidden, S = d.streams;
    for (int t = 0; t < T; ++t) {
        float* row = streams + (size_t) t * S * H;
        std::vector<double> mix1(H, 0.0), mix2(H, 0.0);
        for (int i = 0; i < H; ++i) {
            double u = 0;
            if (update) u = (double) update[(size_t) t * H + i] + (extra ? (double) extra[(size_t) t * H + i] : 0.0);
            for (int s = 0; s < S; ++s) {
                float x = row[(size_t) s * H + i];
                if (update) {
                    const double w = 2.0 * sigmoid(bf16_to_f32(write_logit[s]));
                    const double r = 1.0 - (double) d.max_forget * sigmoid(-(double) bf16_to_f32(retention_logit[s]));
                    x = bf16r((float) (u * w + (double) x * r));
                    row[(size_t) s * H + i] = x;
                }
                mix1[i] += (double) bf16r((float) sigmoid(bf16_to_f32(read1[s]))) * x;
                if (read2) mix2[i] += (double) bf16r((float) sigmoid(bf16_to_f32(read2[s]))) * x;
            }
        }
        auto norm = [&](const std::vector<double>& mix, const uint16_t* w, float* out) {
            std::vector<double> m(H);
            double ss = 0;
            for (int i = 0; i < H; ++i) {
                m[i] = bf16r((float) mix[i]);
                ss += m[i] * m[i];
            }
            const double inv = 1.0 / std::sqrt(ss / H + d.eps);
            for (int i = 0; i < H; ++i) out[(size_t) t * H + i] = bf16r((float) (m[i] * inv * bf16_to_f32(w[i])));
        };
        norm(mix1, norm1, out1);
        if (read2) norm(mix2, norm2, out2);
    }
}

inline void bf16_linear(const float* x, const uint16_t* w, float* y, int T, int n_in, int n_out, bool round_out) {
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < n_out; ++n) {
            double s = 0;
            for (int k = 0; k < n_in; ++k) s += (double) bf16r(x[(size_t) t * n_in + k]) * bf16_to_f32(w[(size_t) n * n_in + k]);
            y[(size_t) t * n_out + n] = round_out ? bf16r((float) s) : (float) s;
        }
}

inline void clamped_relu2(const float* x, float* out, int64_t n, float scale, bool round_mid) {
    for (int64_t i = 0; i < n; ++i) {
        float c = (float) (scale * std::tanh((double) x[i] / scale));
        if (round_mid) c = bf16r(c);
        c = std::max(c, 0.0f);
        out[i] = bf16r((float) ((double) c * c));
    }
}

/// hist [C][3] updated to the state after the first n_keep tokens.
inline void gdp_conv(const GdpDims& d, const float* qkv, const uint16_t* w, std::vector<float>& hist, int n_keep, float* y,
                     int T) {
    const int C = d.channels();
    std::vector<float> nh(hist.size());
    for (int c = 0; c < C; ++c) {
        auto u = [&](int t) { return t < 0 ? hist[(size_t) c * 3 + 3 + t] : qkv[(size_t) t * C + c]; };
        for (int t = 0; t < T; ++t) {
            double s = 0;
            for (int j = 0; j < 4; ++j) s += (double) bf16_to_f32(w[(size_t) c * 4 + j]) * u(t - 3 + j);
            y[(size_t) t * C + c] = bf16r((float) silu(s));
        }
        for (int j = 0; j < 3; ++j) nh[(size_t) c * 3 + j] = n_keep > 0 ? u(n_keep - 3 + j) : hist[(size_t) c * 3 + j];
    }
    hist = nh;
}

/// state [heads][64][128] updated to the state after the first n_keep tokens (double inside).
inline void gdp_recur(const GdpDims& d, const float* qkv, const float* db, const float* z, const uint16_t* a_log,
                      const uint16_t* dt_bias, const uint16_t* onw, std::vector<double>& state, int n_keep, float* y, int T) {
    const int H = d.heads, K = d.k_dim, V = d.v_dim, C = d.channels(), O = d.out_dim(), DB = H + H * d.hh;
    const size_t k_off = (size_t) H * K, v_off = k_off + (size_t) H * d.hh * K;
    std::vector<double> state_keep = state;
    if (n_keep == 0) state_keep = state;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            double* S = state.data() + (size_t) h * V * K;
            auto l2 = [&](const float* src, double* dst, double extra) {
                double ss = 0;
                for (int i = 0; i < K; ++i) ss += (double) src[i] * src[i];
                const double r = 1.0 / std::sqrt(ss + 1e-6) * extra;
                for (int i = 0; i < K; ++i) dst[i] = src[i] * r;
            };
            std::vector<double> q(K);
            std::vector<std::vector<double>> k(d.hh, std::vector<double>(K));
            const float* row = qkv + (size_t) t * C;
            l2(row + (size_t) h * K, q.data(), 1.0 / std::sqrt((double) K));
            for (int j = 0; j < d.hh; ++j) l2(row + k_off + ((size_t) h * d.hh + j) * K, k[j].data(), 1.0);
            const double a = std::exp((double) bf16_to_f32(a_log[h]));
            const double x = (double) db[(size_t) t * DB + h] + bf16_to_f32(dt_bias[h]);
            const double g = -a * (x <= 20.0 ? std::log1p(std::exp(x)) : x);
            for (int i = 0; i < V * K; ++i) S[i] *= std::exp(g);
            for (int j = 0; j < d.hh; ++j) {
                const double beta = sigmoid(db[(size_t) t * DB + H + h * d.hh + j]);
                const float* v = row + v_off + ((size_t) h * d.hh + j) * V;
                for (int r = 0; r < V; ++r) {
                    double sk = 0;
                    for (int i = 0; i < K; ++i) sk += S[(size_t) r * K + i] * k[j][i];
                    const double delta = beta * (v[r] - sk);
                    for (int i = 0; i < K; ++i) S[(size_t) r * K + i] += delta * k[j][i];
                }
            }
            std::vector<double> gz(V);
            double ss = 0;
            for (int r = 0; r < V; ++r) {
                double o = 0;
                for (int i = 0; i < K; ++i) o += S[(size_t) r * K + i] * q[i];
                gz[r] = (double) bf16r((float) o) * silu(z[(size_t) t * O + h * V + r]);
                ss += gz[r] * gz[r];
            }
            const double inv = 1.0 / std::sqrt(ss / V + d.eps);
            for (int r = 0; r < V; ++r)
                y[(size_t) t * O + h * V + r] = bf16r((float) (gz[r] * inv * bf16_to_f32(onw[h * V + r])));
        }
        if (t + 1 == n_keep) state_keep = state;
    }
    state = state_keep;
}

/// q [T][heads][dim] -> q8, wq.
inline void index_q_prep(const IndexDims& d, const float* q, const float* w, uint8_t* q8, float* wq, int T) {
    const float ws = (float) (1.0 / std::sqrt((double) d.dim) / std::sqrt((double) d.heads));
    for (int v = 0; v < T * d.heads; ++v) {
        float amax = 0;
        for (int i = 0; i < d.dim; ++i) amax = std::max(amax, std::fabs(q[(size_t) v * d.dim + i]));
        const float sc = ue8m0_scale(amax);
        for (int i = 0; i < d.dim; ++i)
            q8[(size_t) v * d.dim + i] = e4m3_encode(std::min(std::max(q[(size_t) v * d.dim + i] * (1.0f / sc), -448.0f), 448.0f));
        wq[v] = w[v] * sc * ws;
    }
}

inline void index_k_write(const IndexDims& d, const float* k, const uint16_t* lw, const uint16_t* lb, uint8_t* codes,
                          float* scales, int pos0, int T) {
    for (int t = 0; t < T; ++t) {
        double mean = 0, var = 0;
        for (int i = 0; i < d.dim; ++i) mean += k[(size_t) t * d.dim + i];
        mean /= d.dim;
        for (int i = 0; i < d.dim; ++i) var += (k[(size_t) t * d.dim + i] - mean) * (k[(size_t) t * d.dim + i] - mean);
        var /= d.dim;
        std::vector<float> n(d.dim);
        float amax = 0;
        for (int i = 0; i < d.dim; ++i) {
            n[i] = bf16r((float) ((k[(size_t) t * d.dim + i] - mean) / std::sqrt(var + d.eps) * bf16_to_f32(lw[i]) +
                                  bf16_to_f32(lb[i])));
            amax = std::max(amax, std::fabs(n[i]));
        }
        const float sc = ue8m0_scale(amax);
        for (int i = 0; i < d.dim; ++i)
            codes[(size_t) (pos0 + t) * d.dim + i] = e4m3_encode(std::min(std::max(n[i] * (1.0f / sc), -448.0f), 448.0f));
        scales[pos0 + t] = sc;
    }
}

/// The logit of token t (at most position pos0 + t) over positions 0 .. n - 1.
inline void index_logits(const IndexDims& d, const uint8_t* q8, const float* wq, const uint8_t* codes, const float* scales,
                         int t, int n, double* out) {
    for (int s = 0; s < n; ++s) {
        double logit = 0;
        for (int h = 0; h < d.heads; ++h) {
            double dot = 0;
            for (int i = 0; i < d.dim; ++i)
                dot += (double) e4m3_decode(q8[((size_t) t * d.heads + h) * d.dim + i]) *
                       e4m3_decode(codes[(size_t) s * d.dim + i]);
            logit += (double) wq[(size_t) t * d.heads + h] * std::max(dot, 0.0);
        }
        out[s] = logit * scales[s];
    }
}

/// sparse_mqa over caches read through kv(p, i) and vv(p, i): the value of channel i at position p.
template <typename K, typename V>
inline void sparse_mqa_by(const AttnDims& d, const float* q, K kv, V vv, const int32_t* idx, int topk, float* out, int T) {
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < d.heads; ++h) {
            std::vector<double> sc;
            std::vector<int> pos;
            for (int j = 0; j < topk && idx[(size_t) t * topk + j] >= 0; ++j) {
                const int p = idx[(size_t) t * topk + j];
                double s = 0;
                for (int i = 0; i < d.dim; ++i) s += (double) q[((size_t) t * d.heads + h) * d.dim + i] * kv(p, i);
                sc.push_back(s * d.scale);
                pos.push_back(p);
            }
            double m = -1e300, l = 0;
            for (double s : sc) m = std::max(m, s);
            std::vector<double> acc(d.dim, 0.0);
            for (size_t j = 0; j < sc.size(); ++j) {
                const double p = std::exp(sc[j] - m);
                l += p;
                for (int i = 0; i < d.dim; ++i) acc[i] += p * vv(pos[j], i);
            }
            for (int i = 0; i < d.dim; ++i)
                out[((size_t) t * d.heads + h) * d.dim + i] = bf16r(l > 0 ? (float) (acc[i] / l) : 0.f);
        }
}

inline void sparse_mqa(const AttnDims& d, const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* idx,
                       int topk, float* out, int T) {
    const auto k = [&](int p, int i) { return (double) bf16_to_f32(kc[(size_t) p * d.dim + i]); };
    const auto v = [&](int p, int i) { return (double) bf16_to_f32(vc[(size_t) p * d.dim + i]); };
    sparse_mqa_by(d, q, k, v, idx, topk, out, T);
}

/// IEEE half bits nearest to x (ties to even).
inline uint16_t f16_bits(float x) {
    uint32_t u = f32_bits(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    u &= 0x7FFFFFFFu;
    if (u >= 0x7F800000u) return (uint16_t) (sign | (u > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (u >= 0x477FF000u) return (uint16_t) (sign | 0x7C00u);   // rounds to infinity
    if (u < 0x38800000u) return (uint16_t) (sign | (uint32_t) std::nearbyint(bits_f32(u) * 16777216.0f));   // subnormal
    const uint32_t mant = u & 0x7FFFFFu, rem = mant & 0x1FFFu;
    uint32_t h = ((((u >> 23) - 127u + 15u)) << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0) return (sign ? -1.f : 1.f) * (float) m * (1.f / 16777216.f);
    if (e == 31) return bits_f32(sign | 0x7F800000u | (m << 13));
    return bits_f32(sign | ((e + 112u) << 23) | (m << 13));
}

/// kv_store_int8's encoding of T rows of `dim` values: codes [T][dim], fp16 scales [T][dim / kKvGroup].
inline void kv_quant_int8(const float* x, int T, int dim, int8_t* q, uint16_t* sc) {
    for (int t = 0; t < T; ++t)
        for (int g0 = 0; g0 < dim; g0 += kKvGroup) {
            const float* r = x + (size_t) t * dim + g0;
            float m = 0.f;
            for (int i = 0; i < kKvGroup; ++i) m = std::max(m, std::fabs(bf16r(r[i])));
            const uint16_t h = f16_bits(m / 127.f);
            const float s = f16_to_f32(h);
            sc[(size_t) t * (dim / kKvGroup) + g0 / kKvGroup] = h;
            for (int i = 0; i < kKvGroup; ++i) {
                const float c = s > 0.f ? std::nearbyint(bf16r(r[i]) / s) : 0.f;
                q[(size_t) t * dim + g0 + i] = (int8_t) std::max(-127.f, std::min(127.f, c));
            }
        }
}

/// sparse_mqa over the int8 caches, each value code * scale exactly.
inline void sparse_mqa_int8(const AttnDims& d, const float* q, const int8_t* kq, const uint16_t* ks, const int8_t* vq,
                            const uint16_t* vs, const int32_t* idx, int topk, float* out, int T) {
    const int G = d.dim / kKvGroup;
    const auto k = [&](int p, int i) {
        return (double) kq[(size_t) p * d.dim + i] * f16_to_f32(ks[(size_t) p * G + i / kKvGroup]);
    };
    const auto v = [&](int p, int i) {
        return (double) vq[(size_t) p * d.dim + i] * f16_to_f32(vs[(size_t) p * G + i / kKvGroup]);
    };
    sparse_mqa_by(d, q, k, v, idx, topk, out, T);
}

/// One expert: w2(act(w1 x)) for an x of d.latent values; the blob as expert_blob_bytes lays it out.
inline void expert_one(const ExpertDims& d, const uint8_t* blob, const float* x, double weight, std::vector<float>& y) {
    const uint8_t* qs1 = blob;
    const uint8_t* sc1 = qs1 + (size_t) d.ffn * (d.latent / 2);
    const uint8_t* qs2 = sc1 + (size_t) d.ffn * (d.latent / 32);
    const uint8_t* sc2 = qs2 + (size_t) d.latent * (d.ffn / 2);
    auto w = [](const uint8_t* qs, const uint8_t* sc, int cols, int r, int c) {
        const uint8_t b = qs[(size_t) r * (cols / 2) + c / 2];
        const uint32_t nib = (c & 1) ? (b >> 4) : (b & 15u);
        return (double) e2m1_decode(nib) * e8m0_decode(sc[(size_t) r * (cols / 32) + c / 32]);
    };
    std::vector<float> h(d.ffn);
    for (int r = 0; r < d.ffn; ++r) {
        double a = 0;
        for (int c = 0; c < d.latent; ++c) a += w(qs1, sc1, d.latent, r, c) * x[c];
        float cl = bf16r((float) (d.clamp * std::tanh((double) bf16r((float) a) / d.clamp)));
        cl = std::max(cl, 0.0f);
        h[r] = bf16r(cl * cl);
    }
    y.assign(d.latent, 0.f);
    for (int r = 0; r < d.latent; ++r) {
        double a = 0;
        for (int c = 0; c < d.ffn; ++c) a += w(qs2, sc2, d.ffn, r, c) * h[c];
        y[r] = bf16r((float) (a * weight));
    }
}

}  // namespace basalt::models::mistral5::ref
