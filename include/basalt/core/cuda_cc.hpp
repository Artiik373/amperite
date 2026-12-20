// include/basalt/core/cuda_cc.hpp - the compute capability this build's kernels are compiled for, by name.
//
// include/basalt/cuda_target.hpp decides which capability that is; every "is this card ours" check reads these names,
// so no other file spells the number.
#pragma once

#include <string>

#include "basalt/cuda_target.hpp"

namespace basalt::core {

inline constexpr int kCudaCCMajor = 8;
inline constexpr int kCudaCCMinor = 6;
inline constexpr int kCudaCC = kCudaCCMajor * 10 + kCudaCCMinor;
static_assert(basalt::cuda_target::supports(kCudaCCMajor, kCudaCCMinor));

/// Whether a card of compute capability major.minor runs this build's kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return basalt::cuda_target::supports(major, minor); }

/// Whether this build carries peer cubins for a card of compute capability major.minor.
inline constexpr bool cuda_cc_peer_compiled(int major, int minor) { return cuda_cc_is_ours(major, minor); }

/// "sm_86", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "8.6", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

/// For a card of the project's other Blackwell (12.1 under a 12.0 build, 12.0 under a 12.1 build): what the card is, what the
/// build is for and which release package runs the card, as the rest of "<card> is ...". Empty for any other card.
/// build_cc is kCudaCC; the tests pass both.
inline std::string cuda_cc_package_hint(int major, int minor, int build_cc) {
    const int cc = major * 10 + minor;
    if (build_cc == 120 && cc == 121)
        return "sm_121, an integrated Blackwell: this build is for sm_120 (discrete cards); use the arm64 package "
               "(basalt-vX.Y.Z-linux-arm64 or -windows-arm64)";
    if (build_cc == 121 && cc == 120)
        return "sm_120, a discrete Blackwell: this build is for sm_121 (integrated Blackwell); use the x64 package "
               "(basalt-vX.Y.Z-linux-x64 or -windows-x64)";
    return {};
}

}  // namespace basalt::core
