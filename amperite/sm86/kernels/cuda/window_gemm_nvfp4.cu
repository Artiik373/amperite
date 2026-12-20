// amperite/sm86/kernels/cuda/window_gemm_nvfp4.cu - sm_86 twin of src/kernels/cuda/window_gemm_nvfp4.cu.
// Uses cp.async staging (TM = false) with software E2M1 -> BF16 decode and m16n8k16 tensor cores on Ampere.
#include "window_gemm_kernels.hpp"
#include "w4a8_nvfp4_sm86.cuh"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 2, MW = 1;
}

const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST, 1, MW>();
    return k;
}

// Keep block tiles aligned with the planning kernels and ST = 2 so sm_86 fits multiple blocks per SM.
constexpr int RS_W = 64, MW_W = 1, RS_WG = 32;
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, false>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_WG, 2, CH, ST, 4, MW_W, 2, false>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
