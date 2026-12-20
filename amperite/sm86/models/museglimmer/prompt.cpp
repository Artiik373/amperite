// amperite/sm86/models/museglimmer/prompt.cpp - sm_86 twin of src/models/museglimmer/prompt.cpp.
// Runs prompt chunks W4A16 on Ampere BF16 Tensor Cores (cuBLAS, fp32 accumulation) by unpacking each NVFP4 matrix to
// exact BF16 values via nvfp4p::to_bf16 instead of Blackwell native FP4 block-scaled MMA.
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;

void nvfp4_to_bf16_slice(const void* planes, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, uint16_t* out,
                         void* stream);
void swiglu_bf16_slice(const float* gate, const float* up, uint16_t* out, int64_t rows, int64_t cols, int64_t ld_out,
                       void* stream);

struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd,
                 QG = 2 * qd + 2 * kd, F = (size_t) g.n_ff;
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E);
    qg_ = c.take<float>(C * QG), qp_ = c.take<float>(C * qd), att_ = c.take<float>(C * qd);
    const size_t a4_bytes = std::max(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)), C * std::max(E, qd) * 2);
    const size_t a4d_bytes = std::max(fp4d::act_bytes((int64_t) C, (int64_t) F), C * F * 2);
    a4_ = c.take<uint8_t>(a4_bytes), a4d_ = c.take<uint8_t>(a4d_bytes);
    gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    const size_t wb_elems = std::max({E * E, QG * E, E * qd, F * E});
    wb_ = c.take<uint16_t>(wb_elems);
    blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
    zero_ = c.take<float>(1);
    if (g.draft.layers > 0) dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
}

uint64_t PromptPath::bytes(const Geometry& g) {
    PromptPath p;
    Carve c;
    p.layout(c, g);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (m.geo().draft.layers > 0 && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    int dev = 0;
    cudaGetDevice(&dev);
    if (m.cut().split() && dev != m.device()) {
        main_bits_ = std::make_unique<MainCardBlas>();
        if (!main_bits_->init(m.device(), err)) return false;
        if (m.has_drafter()) {
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
    }
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaDeviceSynchronize();
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    Carve c;
    layout(c, m_->geo());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo());
    cudaMemset(zero_, 0, sizeof(float));
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

static void product_slice(const Mat& w, int64_t row0, int64_t n_rows, float* y, int64_t ld, const void* act, int rows,
                          uint16_t* wb, void* blas, void* blas_ws, size_t ws_bytes, float* zero,
                          MainCardBlas* main_bits, cudaStream_t st) {
    nvfp4_to_bf16_slice(w.w, w.rows, w.K, row0, n_rows, wb, st);
    const cublasHandle_t h = (cublasHandle_t) blas;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws, ws_bytes);
    if (main_bits) {
        if (!main_bits->gemm(n_rows, rows, w.K, w.scale, wb, act, zero, y, ld, blas_ws, ws_bytes, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    product_slice(w, 0, w.rows, y, ld, act, rows, wb_, blas_, blas_ws_, kBlasWorkspace, zero_, main_bits_.get(), st);
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    const auto attn_input = [&](int l) {
        wg::norm_pack(x_, m.layer(l).attn_norm, g.rms_eps, E, rows, a4_, nullptr, st);
    };
    const int64_t f_tile = std::max<int64_t>(128, (((QG / 2) / 128) * 128));
    if (l0 == 0) attn_input(0);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        product(w.qgkv, qg_, QG, a4_, rows, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        bk::to_bf16(att_, static_cast<uint16_t*>(a4_), (int64_t) rows * qd, st);
        product(w.o, tmp_, E, a4_, rows, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        wg::norm_pack(x_, w.ffn_norm, g.rms_eps, E, rows, a4_, nullptr, st);
        const uint16_t* a_bf16 = static_cast<const uint16_t*>(a4_);
        uint16_t* d_bf16 = static_cast<uint16_t*>(a4d_);
        for (int64_t f0 = 0; f0 < F; f0 += f_tile) {
            const int64_t fc = std::min<int64_t>(f_tile, F - f0);
            float* gbuf = qg_;
            float* ubuf = qg_ + (size_t) rows * fc;
            product_slice(w.gate, f0, fc, gbuf, fc, a_bf16, rows, wb_, blas_, blas_ws_, kBlasWorkspace, zero_, main_bits_.get(), st);
            product_slice(w.up, f0, fc, ubuf, fc, a_bf16, rows, wb_, blas_, blas_ws_, kBlasWorkspace, zero_, main_bits_.get(), st);
            swiglu_bf16_slice(gbuf, ubuf, d_bf16 + f0, rows, fc, F, st);
        }
        product(w.down, mlp_, E, d_bf16, rows, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
