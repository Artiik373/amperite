// src/kernels/cuda/ms_experts.cu - MS (1MAD trellis) routed experts on the GPU: native_expert_grouped's MS path.
// A blob is three MS payloads [gate | up | down] (kernels/cpu/native_expert.hpp, ms_k).  Per layer, three launches:
//   1. gate and up rows: each block rotates its group's inputs, H(signs * x), into shared memory as int8 per Hadamard
//      block, then a warp runs 4 rows on them, each weight row read and decoded once per 2 entries
//   2. h = SwiGLU(gate, up) of every entry, rotated by the down's signs and rounded to int8 the same way, into scratch
//   3. down rows on h as 1.
// A row is summed in int32: dp4a of the 1MAD hash bytes with the broadcast int8 input is input times the byte sum, and
// the decode's -510 is taken off once per block from the block's code sum.
#include "basalt/kernels/ms_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "../ms_1mad_cuda.cuh"

#include <cstdlib>
#include <type_traits>

namespace basalt::kernels {
namespace {

namespace mc = adamant::kernels::ms_cuda;

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kEc = 2;   // entries staged in shared memory at a time

// mc::ms_hadamard_block as a constant: the kernels' loops and grids are built per geometry.
__host__ __device__ constexpr int had_block(int n) {
    int b = 1;
    while (b < 512 && n % (2 * b) == 0) b *= 2;
    return b;
}

// The gate payload's bytes (gate and up are the same size) of an H-wide, FF-row expert: the up payload's offset.
template <int H, int FF>
__device__ __forceinline__ size_t gu_bytes_k(int k) { return (size_t) FF * mc::ms_row_bytes(H, k) + H; }

template <int K, int H, int FF>
__device__ __forceinline__ size_t gu_bytes() { return gu_bytes_k<H, FF>(K); }

// A mixed layer's blob: projection proj's K and payload.
template <int H, int FF>
__device__ __forceinline__ const uint8_t* mixed_proj(unsigned long long ptr, int proj, int& k) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(ptr);
    const int kg = __ldg(b);
    const int ku = __ldg(b + 1) ? (int) __ldg(b + 1) : kg;
    const int kd = __ldg(b + 2) ? (int) __ldg(b + 2) : kg;
    k = proj == 0 ? kg : proj == 1 ? ku : kd;
    const size_t off = proj == 0 ? 0 : proj == 1 ? gu_bytes_k<H, FF>(kg) : gu_bytes_k<H, FF>(kg) + gu_bytes_k<H, FF>(ku);
    return b + basalt::kernels::cpu::kMsMixHead + off;
}

// Projection proj's payload and K of a group's blob (K = 0: a mixed layer's, from its head).
template <int K, int H, int FF>
__device__ __forceinline__ const uint8_t* proj_payload(unsigned long long ptr, int proj, int& k) {
    if constexpr (K > 0) {
        k = K;
        return reinterpret_cast<const uint8_t*>(ptr) + (size_t) proj * gu_bytes<K, H, FF>();
    } else {
        return mixed_proj<H, FF>(ptr, proj, k);
    }
}

// One Hadamard block [first, first + hb) of an entry, rotated by one warp (mc::ms_rotate_block_warp) into s_f, then
// rounded in place to int8 (amax / 127) and stored broadcast to all four bytes; the block's scale and code sum go to
// s_sc[b] and s_sm[b].
template <typename Load>
__device__ __forceinline__ void rotate_block_i8(float* s_f, float* s_sc, int* s_sm, Load load, int first, int hb) {
    mc::ms_rotate_block_warp(s_f, load, first, hb);
    const int lane = threadIdx.x & 31, v = hb >> 5;
    float am = 0.0f;
    for (int i = 0; i < v; ++i) am = fmaxf(am, fabsf(s_f[first + lane + 32 * i]));   // the lane's own stores
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    int sum = 0;
    uint32_t* s_q = reinterpret_cast<uint32_t*>(s_f);
    for (int i = 0; i < v; ++i) {
        const int q = __float2int_rn(s_f[first + lane + 32 * i] * inv);
        sum += q;
        s_q[first + lane + 32 * i] = (uint32_t) (q & 0xFF) * 0x01010101u;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (lane == 0) {
        s_sc[first / hb] = am / 127.0f;
        s_sm[first / hb] = sum;
    }
}

__device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// The int8 input of one entry in shared memory: codes (broadcast, as uint4 per 4 columns), block scales, block sums.
struct EntryI8 {
    const uint4* q;
    const float* sc;
    const int* sm;
};

// 4 rows from r of one payload against NE (1 or 2) entries; o[e][i] receives row r + i's sum.  GL: the entries'
// input is in global memory (read through the read-only cache), else in shared memory.
template <int K, int N_IN, int NE, bool GL>
__device__ __forceinline__ void rows4_i8(const uint8_t* __restrict__ p, int r, int lane, float rs, const EntryI8* en,
                                         float* const* o) {
    constexpr int STEPS = N_IN / 128, HB = had_block(N_IN), SPB = HB / 128;
    static_assert(HB >= 128, "a step's 128 columns lie in one Hadamard block");
    const int stride_words = (int) (mc::ms_row_bytes(N_IN, K) >> 2);
    const int lane_bit = 4 * lane * K + 18, w_lane = lane_bit >> 5, b_lane = lane_bit & 31;
    const uint32_t* g32[4];
    uint32_t hdr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        g32[i] = reinterpret_cast<const uint32_t*>(p) + (size_t) (r + i) * stride_words;
        hdr[i] = __ldg(g32[i]);
    }
    float accf[NE][4];
    int acci[NE][4];
    #pragma unroll
    for (int e = 0; e < NE; ++e)
        #pragma unroll
        for (int i = 0; i < 4; ++i) accf[e][i] = 0.0f, acci[e][i] = 0;

    constexpr int CHUNK = (STEPS % 4 == 0) ? 4 : STEPS;
    for (int st0 = 0; st0 < STEPS; st0 += CHUNK) {
        uint32_t wa[4][CHUNK], wb[4][CHUNK];
        #pragma unroll
        for (int c = 0; c < CHUNK; ++c) {
            const int wi = w_lane + 4 * K * (st0 + c);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wa[i][c] = __ldg(g32[i] + wi);
                wb[i][c] = wi + 1 < stride_words ? __ldg(g32[i] + wi + 1) : 0u;
            }
        }
        #pragma unroll
        for (int c = 0; c < CHUNK; ++c) {
            const int st = st0 + c;
            const int wi = w_lane + 4 * K * st;
            uint4 qv[NE];
            #pragma unroll
            for (int e = 0; e < NE; ++e) qv[e] = GL ? __ldg(en[e].q + lane + 32 * st) : en[e].q[lane + 32 * st];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a = wi == 0 ? (hdr[i] >> 16) & mc::kStateMask : __byte_perm(wa[i][c], 0, 0x0123);
                const uint32_t v = __funnelshift_l(__byte_perm(wb[i][c], 0, 0x0123), a, b_lane);
                const uint32_t x0 = ((v >> 18) & mc::kStateMask) * mc::kMadMul + mc::kMadAdd;
                const uint32_t x1 = ((v >> (18 - K)) & mc::kStateMask) * mc::kMadMul + mc::kMadAdd;
                const uint32_t x2 = ((v >> (18 - 2 * K)) & mc::kStateMask) * mc::kMadMul + mc::kMadAdd;
                const uint32_t x3 = ((v >> (18 - 3 * K)) & mc::kStateMask) * mc::kMadMul + mc::kMadAdd;
                #pragma unroll
                for (int e = 0; e < NE; ++e)
                    acci[e][i] = dp4a_us(x3, qv[e].w, dp4a_us(x2, qv[e].z, dp4a_us(x1, qv[e].y,
                                 dp4a_us(x0, qv[e].x, acci[e][i]))));
            }
            if ((st + 1) % SPB == 0) {   // the Hadamard block ends: scale its sums into the float total
                const int b = st / SPB;
                #pragma unroll
                for (int e = 0; e < NE; ++e) {
                    const float sc = GL ? __ldg(en[e].sc + b) : en[e].sc[b];
                    const int bias = 510 * (GL ? __ldg(en[e].sm + b) : en[e].sm[b]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        accf[e][i] = fmaf((float) (acci[e][i] - (lane == 0 ? bias : 0)), sc, accf[e][i]);
                        acci[e][i] = 0;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1)
        #pragma unroll
        for (int e = 0; e < NE; ++e)
            #pragma unroll
            for (int i = 0; i < 4; ++i) accf[e][i] += __shfl_down_sync(0xFFFFFFFFu, accf[e][i], o2);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float d = __half2float(__ushort_as_half((unsigned short) (hdr[i] & 0xFFFFu))) * rs;
            #pragma unroll
            for (int e = 0; e < NE; ++e) o[e][i] = accf[e][i] * d;
        }
    }
}

// Entries [eb, e1), four at a time when MAY_PAIR is true (halves hot-expert weight reads/decodes on 4-8 token
// verify/batch windows while keeping each entry's accumulation order bitwise identical), then pairs, then singles.
template <int K, int N_IN, bool GL, bool MAY_PAIR, typename Entry, typename OutRow>
__device__ __forceinline__ void rows4_entries(const uint8_t* p, int r, int lane, float rs, int eb, int e1, Entry entry,
                                              OutRow out_row) {
    int e = eb;
    if constexpr (MAY_PAIR) {
        for (; e + 3 < e1; e += 4) {
            const EntryI8 en[4] = {entry(e), entry(e + 1), entry(e + 2), entry(e + 3)};
            float* const o[4] = {out_row(e), out_row(e + 1), out_row(e + 2), out_row(e + 3)};
            rows4_i8<K, N_IN, 4, GL>(p, r, lane, rs, en, o);
        }
        for (; e + 1 < e1; e += 2) {
            const EntryI8 en[2] = {entry(e), entry(e + 1)};
            float* const o[2] = {out_row(e), out_row(e + 1)};
            rows4_i8<K, N_IN, 2, GL>(p, r, lane, rs, en, o);
        }
    }
    for (; e < e1; ++e) {
        const EntryI8 en[1] = {entry(e)};
        float* const o[1] = {out_row(e)};
        rows4_i8<K, N_IN, 1, GL>(p, r, lane, rs, en, o);
    }
}

// K 0: a mixed layer's group, k read from its head.
template <int K, int N_IN, bool GL, bool MAY_PAIR, typename Entry, typename OutRow>
__device__ __forceinline__ void rows4_entries_k(int k, const uint8_t* p, int r, int lane, float rs, int eb, int e1,
                                                Entry entry, OutRow out_row) {
    if constexpr (K > 0) {
        rows4_entries<K, N_IN, GL, MAY_PAIR>(p, r, lane, rs, eb, e1, entry, out_row);
    } else {
        switch (k) {
        case 2: rows4_entries<2, N_IN, GL, MAY_PAIR>(p, r, lane, rs, eb, e1, entry, out_row); break;
        case 3: rows4_entries<3, N_IN, GL, MAY_PAIR>(p, r, lane, rs, eb, e1, entry, out_row); break;
        case 4: rows4_entries<4, N_IN, GL, MAY_PAIR>(p, r, lane, rs, eb, e1, entry, out_row); break;
        case 5: rows4_entries<5, N_IN, GL, MAY_PAIR>(p, r, lane, rs, eb, e1, entry, out_row); break;
        default: rows4_entries<6, N_IN, GL, MAY_PAIR>(p, r, lane, rs, eb, e1, entry, out_row); break;
        }
    }
}

// Gate (blockIdx.z 0) and up (1) rows of each group's entries into gate/up[e][row], 8 warps of 4 rows a block.  The
// block rotates its chunk's inputs, H(signs * x), into shared int8 first.
template <int K, int H, int FF, bool MAY_PAIR>
__global__ void __launch_bounds__(kThreads, 3) ms_gu_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const mc::MsQ81* __restrict__ x,
    float* __restrict__ gate, float* __restrict__ up) {
    constexpr int HB = had_block(H), NB = H / HB;
    // Stage 4 entries when H <= 2048 (32 KB smem, fits 3 blocks/SM in 99 KB); keep 2 entries for wider H (20 KB).
    constexpr int EC = MAY_PAIR ? (H <= 2048 ? 4 : kEc) : 1;
    __shared__ uint4 s_q4[EC * H / 4];
    __shared__ float s_sc[EC * NB];
    __shared__ int s_sm[EC * NB];
    float* s_f = reinterpret_cast<float*>(s_q4);
    const uint32_t* s_q = reinterpret_cast<const uint32_t*>(s_q4);
    const int ng = *n_groups;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int r = 4 * (blockIdx.x * kWarps + w);   // the grid covers FF exactly (FF % 32 == 0)
    float* __restrict__ out = blockIdx.z ? up : gate;
    const float rs = rsqrtf((float) HB);
    const int proj = blockIdx.z;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        int k;
        const uint8_t* p = proj_payload<K, H, FF>(grp_ptr[g], proj, k);
        const int8_t* sg = reinterpret_cast<const int8_t*>(p + (size_t) FF * mc::ms_row_bytes(H, k));
        for (int ec = e0; ec < e1; ec += EC) {
            const int ne = min(EC, e1 - ec);
            __syncthreads();   // the previous chunk's rows are done with the shared input
            for (int j = w; j < ne * NB; j += kWarps) {
                const mc::MsQ81* xq = x + (size_t) ent_tok[ec + j / NB] * (H / 32);
                rotate_block_i8(s_f + (j / NB) * H, s_sc + (j / NB) * NB, s_sm + (j / NB) * NB, [&](int i) {
                    const mc::MsQ81& b = xq[i >> 5];
                    return __half2float(b.d) * (float) b.qs[i & 31] * (float) __ldg(sg + i);
                }, (j % NB) * HB, HB);
            }
            __syncthreads();
            rows4_entries_k<K, H, false, MAY_PAIR>(k, p, r, lane, rs, ec, ec + ne,
                [&](int e) { return EntryI8{reinterpret_cast<const uint4*>(s_q + (size_t) (e - ec) * H),
                                            s_sc + (e - ec) * NB, s_sm + (e - ec) * NB}; },
                [&](int e) { return out + (size_t) e * FF + r; });
        }

    }
}

// The down input of the entries in scratch: h = H(signs_down * SwiGLU(gate, up)) as broadcast int8 codes per column,
// a scale and a code sum per Hadamard block.
struct DownIn {
    uint32_t* q;   // cap x FF
    float* sc;     // cap x NB
    int* sm;       // cap x NB
};

// DownIn of every entry (gate capped at `limit`, up clamped to +-limit, when limit > 0): a warp per Hadamard block of
// an entry, kWarps of them a block, a group per blockIdx.y.
template <int K, int H, int FF>
__global__ void __launch_bounds__(FF == 512 ? 32 : kThreads) ms_swiglu_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const float* __restrict__ gate, const float* __restrict__ up, DownIn din,
    float limit) {
    constexpr int HB = had_block(FF), NB = FF / HB, SW = (FF == 512 ? 1 : kWarps);
    __shared__ float s_f[SW * HB];
    const int ng = *n_groups;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float* s_w = s_f + w * HB;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        int k;
        const uint8_t* p = proj_payload<K, H, FF>(grp_ptr[g], 2, k);
        const int8_t* sd = reinterpret_cast<const int8_t*>(p + (size_t) H * mc::ms_row_bytes(FF, k));
        for (int j = blockIdx.x * SW + w; j < (e1 - e0) * NB; j += gridDim.x * SW) {
            const int e = e0 + j / NB, b = j % NB;
            const float* ge = gate + (size_t) e * FF + b * HB;
            const float* ue = up + (size_t) e * FF + b * HB;
            const int8_t* sb = sd + b * HB;
            float sc;
            int sm;
            rotate_block_i8(s_w, &sc, &sm, [&](int i) {
                float a = ge[i], c = ue[i];
                if (limit > 0.0f) {
                    a = fminf(a, limit);
                    c = fmaxf(fminf(c, limit), -limit);
                }
                return __fdividef(a, 1.0f + __expf(-a)) * c * (float) __ldg(sb + i);   // fast divide: int8 next
            }, 0, HB);
            const uint32_t* s_q = reinterpret_cast<const uint32_t*>(s_w);
            for (int i = lane; i < HB; i += 32) din.q[(size_t) e * FF + b * HB + i] = s_q[i];   // the lane's own stores
            if (lane == 0) {
                din.sc[(size_t) e * NB + b] = sc;
                din.sm[(size_t) e * NB + b] = sm;
            }
            __syncwarp();
        }
    }
}

// Down rows of each group's entries from their DownIn into out[ent_dst[e]][row], 8 warps of 4 rows a block.
template <int K, int H, int FF, bool MAY_PAIR>
__global__ void __launch_bounds__(kThreads, 3) ms_down_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, DownIn din, float* __restrict__ out) {
    constexpr int NB = FF / had_block(FF);
    const int ng = *n_groups;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int r = 4 * (blockIdx.x * kWarps + w);   // the grid covers H exactly
    const float rs = rsqrtf((float) had_block(FF));
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        int k;
        const uint8_t* p = proj_payload<K, H, FF>(grp_ptr[g], 2, k);
        rows4_entries_k<K, FF, true, MAY_PAIR>(k, p, r, lane, rs, e0, e1,
            [&](int e) { return EntryI8{reinterpret_cast<const uint4*>(din.q + (size_t) e * FF), din.sc + e * NB,
                                        din.sm + e * NB}; },
            [&](int e) { return out + (size_t) ent_dst[e] * H + r; });
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int K, int NE, int NF>   // K 0: a mixed layer
void grouped_k(float limit, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
               const int32_t* ent_dst, const int32_t* ent_tok, unsigned gy, bool may_pair, const void* x_q8_1,
               float* gate, float* up, DownIn din, float* out, cudaStream_t s) {
    if (may_pair) {
        static const bool carve = (cudaFuncSetAttribute(ms_gu_kernel<K, NE, NF, true>,
                                                        cudaFuncAttributePreferredSharedMemoryCarveout,
                                                        cudaSharedmemCarveoutMaxShared), true);
        (void) carve;
        ms_gu_kernel<K, NE, NF, true><<<dim3(NF / (4 * kWarps), gy, 2), kThreads, 0, s>>>(
            grp_ptr, grp_start, n_groups, ent_tok, static_cast<const mc::MsQ81*>(x_q8_1), gate, up);
    } else {
        ms_gu_kernel<K, NE, NF, false><<<dim3(NF / (4 * kWarps), gy, 2), kThreads, 0, s>>>(
            grp_ptr, grp_start, n_groups, ent_tok, static_cast<const mc::MsQ81*>(x_q8_1), gate, up);
    }
    check("ms_expert_grouped/gu");
    ms_swiglu_kernel<K, NE, NF><<<dim3((NF == 512 && may_pair) ? 2 : 1, gy), NF == 512 ? 32 : kThreads, 0, s>>>(
        grp_ptr, grp_start, n_groups, gate, up, din, limit);
    check("ms_expert_grouped/swiglu");
    if (may_pair) {
        ms_down_kernel<K, NE, NF, true><<<dim3(NE / (4 * kWarps), gy, 1), kThreads, 0, s>>>(
            grp_ptr, grp_start, n_groups, ent_dst, din, out);
    } else {
        ms_down_kernel<K, NE, NF, false><<<dim3(NE / (4 * kWarps), gy, 1), kThreads, 0, s>>>(
            grp_ptr, grp_start, n_groups, ent_dst, din, out);
    }
    check("ms_expert_grouped/down");
}

template <int NE, int NF>
void grouped_ks(int k, float limit, const unsigned long long* grp_ptr, const int32_t* grp_start,
                const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, unsigned gy, bool may_pair,
                const void* x_q8_1, float* gate, float* up, DownIn din, float* out, cudaStream_t s) {
    switch (k) {
    case 0: grouped_k<0, NE, NF>(limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s); break;
    case 2: grouped_k<2, NE, NF>(limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s); break;
    case 3: grouped_k<3, NE, NF>(limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s); break;
    case 4: grouped_k<4, NE, NF>(limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s); break;
    case 5: grouped_k<5, NE, NF>(limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s); break;
    default: grouped_k<6, NE, NF>(limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s); break;
    }
}

}  // namespace

bool ms_expert_supported(int type, int64_t n_embd, int64_t n_ff) noexcept {
    // grouped_k's geometries: the two expert shapes the MS pack format is instantiated for
    return basalt::ms_expert_type((uint32_t) type) &&
           ((n_embd == 2560 && n_ff == 640) || (n_embd == 2048 && n_ff == 512));
}

void ms_expert_grouped(const NativeExpertLayout& L, float limit, const unsigned long long* grp_ptr,
                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                       const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                       void* scratch, float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!ms_expert_supported(L.gu_type, L.n_embd, L.n_ff) || L.d_type != L.gu_type || L.up_type != L.gu_type) {
        basalt::log::error("basalt", "ms_expert_grouped: types %d/%d/%d, %lld x %lld", L.gu_type, L.up_type, L.d_type,
                           (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    // native_expert_scratch_bytes: three regions of cap x n_ff words (gate, up, the down codes), then the down
    // scales and sums, cap x NB words each
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    const size_t nb = (size_t) cap_entries * (size_t) (L.n_ff / had_block((int) L.n_ff));
    uint8_t* sb = (uint8_t*) scratch;
    float* gate = (float*) sb;
    float* up = (float*) (sb + fa);
    const DownIn din{(uint32_t*) (sb + 2 * fa), (float*) (sb + 3 * fa), (int*) (sb + 3 * fa) + nb};
    const unsigned gy = (unsigned) ((grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups);
    cudaStream_t s = (cudaStream_t) stream;
    const bool may_pair = cap_entries > 8;
    const int k = basalt::ms_mix_type((uint32_t) L.gu_type) ? 0 : basalt::ms_bits((uint32_t) L.gu_type);
    if (L.n_embd == 2048)
        grouped_ks<2048, 512>(k, limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s);
    else
        grouped_ks<2560, 640>(k, limit, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, gy, may_pair, x_q8_1, gate, up, din, out, s);
}

}  // namespace basalt::kernels
