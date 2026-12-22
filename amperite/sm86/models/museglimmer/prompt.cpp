// amperite/sm86/models/museglimmer/prompt.cpp - sm_86 twin of src/models/museglimmer/prompt.cpp.
// Runs prompt chunks W4A16 on Ampere BF16 Tensor Cores (cuBLAS, fp32 accumulation) by unpacking each NVFP4 matrix to
// exact BF16 values via nvfp4p::to_bf16 instead of Blackwell native FP4 block-scaled MMA.
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/q4u_sm86.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace i8 = basalt::prefill::i8;

void nvfp4_to_bf16_slice(const void* planes, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows, uint16_t* out,
                         void* stream);
void nvfp4_to_f16_slice(const void* planes, const float* gs, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows,
                        uint16_t* out, void* stream);
void nvfp4_to_i8_slice(const void* planes, const float* gs, int64_t total_rows, int64_t K, int64_t row0, int64_t n_rows,
                       int8_t* dst_codes, float* dst_scales, void* stream);
void swiglu_bf16_in_out_slice(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t rows, int64_t cols,
                              int64_t ld_out, void* stream);
void rms_norm_i8(const float* x, const float* w, float eps, int64_t rows, int64_t K,
                 int8_t* dst_codes, float* dst_scales, void* stream);
void i32_to_f32_scaled(const int32_t* src, const float* wsc, const float* asc, int64_t rows, int64_t N,
                       float* dst, void* stream);
void i32_to_f32_scaled_add_norm(const int32_t* src, const float* wsc, const float* asc, int64_t rows, int64_t N,
                                float* x, const float* w, float eps, void* stream);
void swiglu_i32_bf16_slice_amax(const int32_t* gate, const int32_t* up, const float* wsc_g, const float* wsc_u,
                                const float* asc, uint16_t* out, unsigned* amax_u32, int64_t rows, int64_t cols,
                                int64_t ld_out, void* stream);
void quantize_bf16_with_amax(const uint16_t* src, const unsigned* amax_u32, int64_t rows, int64_t K,
                             int8_t* dst_codes, float* dst_scales, void* stream);
void rms_norm_f16(const float* x, const float* w, float eps, int64_t rows, int64_t K, uint16_t* out, void* stream);
void f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream);
void f16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream);
void swiglu_f16_slice(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t rows, int64_t cols, int64_t ld_out,
                      void* stream);
void swiglu_bf16_slice(const float* gate, const float* up, uint16_t* out, int64_t rows, int64_t cols, int64_t ld_out,
                       void* stream);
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
    if (em.q4u) bk::q4u::embed_rows(em.w, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, true, st);
    else embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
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

static void product_f16_slice(const Mat& w, int64_t row0, int64_t n_rows, uint16_t* y16, int64_t ld, const void* act,
                              int rows, uint16_t* wb, void* blas, void* blas_ws, size_t ws_bytes, cudaStream_t st) {
    nvfp4_to_f16_slice(w.w, w.scale, w.rows, w.K, row0, n_rows, wb, st);
    const cublasHandle_t h = (cublasHandle_t) blas;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws, ws_bytes);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    const __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_rows, rows, (int) w.K, &alpha, wb, CUDA_R_16F,
                                          (int) w.K, act, CUDA_R_16F, (int) w.K, &beta, y16, CUDA_R_16F, (int) ld,
                                          CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt f16: cuBLAS status " + std::to_string((int) e));
}

static void cublas_i8_gemm(void* blas, void* blas_ws, size_t ws_bytes, int64_t n_rows, int rows, int64_t K,
                           const int8_t* wcodes, const int8_t* acodes, int32_t* dst_i32, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws, ws_bytes);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
    const int32_t alpha = 1, beta = 0;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_rows, rows, (int) K,
                                          &alpha, wcodes, CUDA_R_8I, (int) K, acodes, CUDA_R_8I, (int) K,
                                          &beta, dst_i32, CUDA_R_32I, (int) n_rows,
                                          CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt i8: cuBLAS status " + std::to_string((int) e));
}

static void unpack_i8_slice(const Mat& w, int64_t row0, int64_t n_rows, int8_t* dst_codes, float* dst_scales, cudaStream_t st) {
    if (w.q4u) bk::q4u::to_i8_slice(w.w, w.rows, w.K, row0, n_rows, dst_codes, dst_scales, st);
    else nvfp4_to_i8_slice(w.w, w.scale, w.rows, w.K, row0, n_rows, dst_codes, dst_scales, st);
}

static bool mg_prefill_i8_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_MG_PREFILL_F16");
        return !(v && v[0] == '1');
    }();
    return on;
}

void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    if (!m_->cut().split() && mg_prefill_i8_enabled() && w.rows % 128 == 0 && w.K % 128 == 0 && ld == w.rows &&
        i8::plane_bytes(w.rows, w.K) <= (size_t) (134u << 20)) {
        uint8_t* const wb_bytes = reinterpret_cast<uint8_t*>(wb_);
        int8_t* const wcodes = reinterpret_cast<int8_t*>(wb_bytes);
        float* const wsc = i8::plane_scales(wcodes, w.rows, w.K);
        int8_t* const acodes = reinterpret_cast<int8_t*>(wb_bytes + (size_t) (134u << 20));
        const size_t act_b = i8::plane_bytes(rows, w.K);
        const size_t out_b = (size_t) rows * (size_t) w.rows * 4;
        if (act_b + out_b <= (size_t) (118u << 20)) {
            float* const asc = i8::plane_scales(acodes, rows, w.K);
            int32_t* const ci = reinterpret_cast<int32_t*>(wb_bytes + (size_t) (134u << 20) + ((act_b + 255) & ~(size_t) 255));
            i8::quantize_into(act, i8::In::BF16, rows, w.K, w.K, acodes, asc, st);
            if (w.q4u) bk::q4u::to_i8_slice(w.w, w.rows, w.K, 0, w.rows, wcodes, wsc, st);
            else nvfp4_to_i8_slice(w.w, w.scale, w.rows, w.K, 0, w.rows, wcodes, wsc, st);
            cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, w.rows, rows, w.K, wcodes, acodes, ci, st);
            i32_to_f32_scaled(ci, wsc, asc, rows, w.rows, y, st);
            return;
        }
    }
    product_slice(w, 0, w.rows, y, ld, act, rows, wb_, blas_, blas_ws_, kBlasWorkspace, zero_, main_bits_.get(), st);
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    // split cards hand a4_ on as BF16, so only one card takes the INT8 or FP16 paths
    const bool use_i8 = !m.cut().split() && mg_prefill_i8_enabled();
    const bool use_f16 = !m.cut().split() && !use_i8;
    int8_t* const a4_codes = static_cast<int8_t*>(a4_);
    float* const a4_sc_e = i8::plane_scales(a4_, rows, E);
    float* const a4_sc_q = i8::plane_scales(a4_, rows, qd);
    const auto attn_input = [&](int l) {
        if (use_i8) {
            rms_norm_i8(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_codes, a4_sc_e, st);
        } else if (use_f16) {
            rms_norm_f16(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, static_cast<uint16_t*>(a4_), st);
        } else {
            wg::norm_pack(x_, m.layer(l).attn_norm, g.rms_eps, E, rows, a4_, nullptr, st);
        }
    };
    const int64_t f_tile = std::max<int64_t>(128, (((QG / 2) / 128) * 128));
    // With FP16/INT8 prompt GEMMs, reuse a4d_ as staging (strictly larger than QG * 2).
    const int64_t f_tile_f16 = std::max<int64_t>(128, ((QG / 128) * 128));
    uint8_t* const wb_bytes = reinterpret_cast<uint8_t*>(wb_);
    int8_t* const wb_g = reinterpret_cast<int8_t*>(wb_bytes);
    int8_t* const wb_u = reinterpret_cast<int8_t*>(wb_bytes + (size_t) (64u << 20));
    uint16_t* const d_bf16_i8 = reinterpret_cast<uint16_t*>(wb_bytes + (size_t) (134u << 20));
    int32_t* const ci_hi = reinterpret_cast<int32_t*>(wb_bytes + (size_t) (134u << 20));
    constexpr int kSlice = 4;
    const bool overlap_all = use_i8 && !paced && beside_ && st != beside_;
    static thread_local cudaEvent_t ev_o_go = nullptr, ev_o_done = nullptr, ev_d_go = nullptr, ev_d_done = nullptr;
    static thread_local cudaEvent_t ev_qg_go = nullptr, ev_qg_done = nullptr;
    if (overlap_all && !ev_o_go) {
        cudaEventCreateWithFlags(&ev_o_go, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_o_done, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_d_go, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_d_done, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_qg_go, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_qg_done, cudaEventDisableTiming);
    }
    bool qg_prefetched = false;
    // a layer's attention input is made at the end of the layer before; the first layer's is made here
    if (l0 == 0) attn_input(0);
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        bool o_normed = false;
        if (use_i8) {
            float* wsc = i8::plane_scales(wb_g, w.qgkv.rows, w.qgkv.K);
            if (qg_prefetched) {
                cudaStreamWaitEvent(st, ev_qg_done, 0);
                qg_prefetched = false;
            } else {
                unpack_i8_slice(w.qgkv, 0, w.qgkv.rows, wb_g, wsc, st);
            }
            cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, w.qgkv.rows, rows, w.qgkv.K, wb_g, a4_codes, ci_hi, st);
            i32_to_f32_scaled(ci_hi, wsc, a4_sc_e, rows, QG, qg_, st);
        } else if (use_f16) {
            uint16_t* stg = static_cast<uint16_t*>(a4d_);
            product_f16_slice(w.qgkv, 0, w.qgkv.rows, stg, QG, a4_, rows, wb_, blas_, blas_ws_, kBlasWorkspace, st);
            f16_to_f32(stg, qg_, (int64_t) rows * QG, st);
        } else {
            product(w.qgkv, qg_, QG, a4_, rows, st);
        }
        const bool overlap_o = overlap_all;
        if (overlap_o) {
            // Unpack w.o into wb_g on beside_ behind attn_prep + attn_prompt (wb_g is idle until w.o GEMM).
            cudaEventRecord(ev_o_go, st);
            cudaStreamWaitEvent(beside_, ev_o_go, 0);
            float* wsc_o = i8::plane_scales(wb_g, w.o.rows, w.o.K);
            unpack_i8_slice(w.o, 0, w.o.rows, wb_g, wsc_o, beside_);
            cudaEventRecord(ev_o_done, beside_);
        }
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
        if (use_i8) {
            i8::quantize_into(att_, i8::In::F32, rows, qd, qd, a4_codes, a4_sc_q, st);
            float* wsc = i8::plane_scales(wb_g, w.o.rows, w.o.K);
            if (overlap_o) {
                cudaStreamWaitEvent(st, ev_o_done, 0);
            } else {
                unpack_i8_slice(w.o, 0, w.o.rows, wb_g, wsc, st);
            }
            int32_t* ci_o = reinterpret_cast<int32_t*>(qg_);
            cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, w.o.rows, rows, w.o.K, wb_g, a4_codes, ci_o, st);
            i32_to_f32_scaled_add_norm(ci_o, wsc, a4_sc_q, rows, E, x_, w.post_attn, g.post_eps, st);
            o_normed = true;
        } else if (use_f16) {
            uint16_t* stg = static_cast<uint16_t*>(a4d_);
            f32_to_f16(att_, static_cast<uint16_t*>(a4_), (int64_t) rows * qd, st);
            product_f16_slice(w.o, 0, w.o.rows, stg, E, a4_, rows, wb_, blas_, blas_ws_, kBlasWorkspace, st);
            f16_to_f32(stg, tmp_, (int64_t) rows * E, st);
        } else {
            bk::to_bf16(att_, static_cast<uint16_t*>(a4_), (int64_t) rows * qd, st);
            product(w.o, tmp_, E, a4_, rows, st);
        }
        if (!o_normed) add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        const bool q4u_mlp = use_i8 && w.gate.q4u && w.up.q4u && w.down.q4u &&
            w.gate.rows % 128 == 0 && w.up.rows % 128 == 0 && w.down.rows % 128 == 0 &&
            w.gate.K % 256 == 0 && w.up.K % 256 == 0 && w.down.K % 256 == 0 &&
            f_tile_f16 % 128 == 0 && F % 128 == 0 && E % 128 == 0;
        if (q4u_mlp) {
            q4u_prompt_rms_quant_norm(x_, w.ffn_norm, g.rms_eps, rows, E, a4_, st);
            for (int64_t f0 = 0; f0 < F; f0 += f_tile_f16) {
                const int64_t fc = std::min<int64_t>(f_tile_f16, F - f0);
                q4u_prompt_gemm(w.gate.w, w.gate.rows, w.gate.K, f0, fc, a4_, rows, (int) fc, qg_, st);
                q4u_prompt_gemm_swiglu(w.up.w, w.up.rows, w.up.K, f0, fc, a4_, rows, qg_, (int) fc, d_bf16_i8 + f0,
                                       (int) F, st);
            }
            q4u_prompt_quantize_bf16(d_bf16_i8, rows, F, a4d_, st);
            q4u_prompt_gemm(w.down.w, w.down.rows, w.down.K, 0, E, a4d_, rows, (int) E, mlp_, st);
            bool is_tap = false;
            if (m.has_drafter()) {
                for (int j = 0; j < kTaps; ++j)
                    if (kTapLayers[j] == l) is_tap = true;
            }
            if (overlap_all && l + 1 < l1 && !is_tap) {
                const LayerWeights& wn = m.layer(l + 1);
                cudaEventRecord(ev_qg_go, st);
                cudaStreamWaitEvent(beside_, ev_qg_go, 0);
                float* wsc_qg = i8::plane_scales(wb_g, wn.qgkv.rows, wn.qgkv.K);
                unpack_i8_slice(wn.qgkv, 0, wn.qgkv.rows, wb_g, wsc_qg, beside_);
                cudaEventRecord(ev_qg_done, beside_);
                qg_prefetched = true;
            }
        } else if (use_i8) {
            rms_norm_i8(x_, w.ffn_norm, g.rms_eps, rows, E, a4_codes, a4_sc_e, st);
            int32_t* const gbuf = reinterpret_cast<int32_t*>(qg_);
            int32_t* const ubuf = static_cast<int32_t*>(a4d_);
            // Overlap gate/up nvfp4_to_i8 unpack on beside_ stream behind cublas_i8_gemm when non-paced.
            const bool overlap = overlap_all;
            static thread_local cudaEvent_t ev_u = nullptr, ev_g = nullptr;
            if (overlap && !ev_u) {
                cudaEventCreateWithFlags(&ev_u, cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_g, cudaEventDisableTiming);
            }
            unsigned* const amax_u32 = reinterpret_cast<unsigned*>(gsd_);
            cudaMemsetAsync(amax_u32, 0, (size_t) rows * sizeof(unsigned), st);
            for (int64_t f0 = 0; f0 < F; f0 += f_tile_f16) {
                const int64_t fc = std::min<int64_t>(f_tile_f16, F - f0);
                float* wsc_g = i8::plane_scales(wb_g, fc, w.gate.K);
                float* wsc_u = i8::plane_scales(wb_u, fc, w.up.K);
                if (overlap) {
                    // Ensure previous slice's GEMMs finished reading wb_g / wb_u before overwriting.
                    cudaEventRecord(ev_g, st);
                    cudaStreamWaitEvent(beside_, ev_g, 0);
                    unpack_i8_slice(w.gate, f0, fc, wb_g, wsc_g, st);
                    unpack_i8_slice(w.up, f0, fc, wb_u, wsc_u, beside_);
                    cudaEventRecord(ev_u, beside_);
                    cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, fc, rows, w.gate.K, wb_g, a4_codes, gbuf, st);
                    cudaStreamWaitEvent(st, ev_u, 0);
                    cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, fc, rows, w.up.K, wb_u, a4_codes, ubuf, st);
                } else {
                    unpack_i8_slice(w.gate, f0, fc, wb_g, wsc_g, st);
                    unpack_i8_slice(w.up, f0, fc, wb_u, wsc_u, st);
                    cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, fc, rows, w.gate.K, wb_g, a4_codes, gbuf, st);
                    cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, fc, rows, w.up.K, wb_u, a4_codes, ubuf, st);
                }
                const bool last_slice = (f0 + f_tile_f16 >= F);
                swiglu_i32_bf16_slice_amax(gbuf, ubuf, wsc_g, wsc_u, a4_sc_e, d_bf16_i8 + f0, amax_u32, rows, fc, F, st);
                if (overlap_all && last_slice) {
                    // wb_g is idle after swiglu finishes reading wsc_g: unpack w.down on beside_ behind dq.
                    cudaEventRecord(ev_d_go, st);
                    cudaStreamWaitEvent(beside_, ev_d_go, 0);
                    float* wsc_d_bg = i8::plane_scales(wb_g, w.down.rows, w.down.K);
                    unpack_i8_slice(w.down, 0, w.down.rows, wb_g, wsc_d_bg, beside_);
                    cudaEventRecord(ev_d_done, beside_);
                }
            }
            int8_t* const a4d_codes = static_cast<int8_t*>(a4d_);
            float* const a4d_sc = i8::plane_scales(a4d_, rows, F);
            quantize_bf16_with_amax(d_bf16_i8, amax_u32, rows, F, a4d_codes, a4d_sc, st);
            float* wsc_d = i8::plane_scales(wb_g, w.down.rows, w.down.K);
            if (overlap_all) {
                cudaStreamWaitEvent(st, ev_d_done, 0);
            } else {
                unpack_i8_slice(w.down, 0, w.down.rows, wb_g, wsc_d, st);
            }
            int32_t* const ci_d = reinterpret_cast<int32_t*>(qg_);
            cublas_i8_gemm(blas_, blas_ws_, kBlasWorkspace, w.down.rows, rows, w.down.K, wb_g, a4d_codes, ci_d, st);
            i32_to_f32_scaled(ci_d, wsc_d, a4d_sc, rows, E, mlp_, st);
            bool is_tap = false;
            if (m.has_drafter()) {
                for (int j = 0; j < kTaps; ++j)
                    if (kTapLayers[j] == l) is_tap = true;
            }
            if (overlap_all && l + 1 < l1 && !is_tap) {
                // wb_g is idle after d_sc finishes reading wsc_d: prefetch next layer's w.qgkv behind ffn_end + attn_input.
                const LayerWeights& wn = m.layer(l + 1);
                cudaEventRecord(ev_qg_go, st);
                cudaStreamWaitEvent(beside_, ev_qg_go, 0);
                float* wsc_qg = i8::plane_scales(wb_g, wn.qgkv.rows, wn.qgkv.K);
                unpack_i8_slice(wn.qgkv, 0, wn.qgkv.rows, wb_g, wsc_qg, beside_);
                cudaEventRecord(ev_qg_done, beside_);
                qg_prefetched = true;
            }
        } else if (use_f16) {
            rms_norm_f16(x_, w.ffn_norm, g.rms_eps, rows, E, static_cast<uint16_t*>(a4_), st);
            const uint16_t* a_f16 = static_cast<const uint16_t*>(a4_);
            uint16_t* d_f16 = static_cast<uint16_t*>(a4d_);
            uint16_t* qg16 = reinterpret_cast<uint16_t*>(qg_);
            for (int64_t f0 = 0; f0 < F; f0 += f_tile_f16) {
                const int64_t fc = std::min<int64_t>(f_tile_f16, F - f0);
                uint16_t* gbuf = qg16;
                uint16_t* ubuf = qg16 + (size_t) rows * fc;
                product_f16_slice(w.gate, f0, fc, gbuf, fc, a_f16, rows, wb_, blas_, blas_ws_, kBlasWorkspace, st);
                product_f16_slice(w.up, f0, fc, ubuf, fc, a_f16, rows, wb_, blas_, blas_ws_, kBlasWorkspace, st);
                swiglu_f16_slice(gbuf, ubuf, d_f16 + f0, rows, fc, F, st);
            }
            uint16_t* stg = reinterpret_cast<uint16_t*>(qg_);
            product_f16_slice(w.down, 0, w.down.rows, stg, E, d_f16, rows, wb_, blas_, blas_ws_, kBlasWorkspace, st);
            f16_to_f32(stg, mlp_, (int64_t) rows * E, st);
        } else {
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
        }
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
