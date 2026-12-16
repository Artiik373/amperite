#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::hc(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "fp8") return (const uint16_t*) t.dev;
    return bf16(name);
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.type >= 0) return dense_ + t.off;
    return nullptr;
}
int MtpDrafter::wtype(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name) return t.type;
    return -1;
}
uint64_t MtpDrafter::wbytes(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.type >= 0) return t.bytes;
    return 0;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, ExpertFormat& ex, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {   // `#experts exl3|ms|gguf GU_TYPE D_TYPE BLOB_BYTES` (gguf: ggml types, checked at load)
            std::istringstream hs(line);
            std::string tag, fmt;
            hs >> tag >> fmt;
            if (tag == "#experts") {
                const bool read = (fmt == "exl3" || fmt == "ms" || fmt == "gguf") && (hs >> ex.gu_type >> ex.d_type >> ex.blob) &&
                                  ex.blob != 0;
                const bool typed = fmt == "exl3" ? basalt::kernels::cpu::exl3_supported(ex.gu_type) && basalt::kernels::cpu::exl3_supported(ex.d_type)
                                 : fmt == "ms"   ? ms_tensor_type((uint32_t) ex.gu_type) && ex.d_type == ex.gu_type
                                                 : ex.gu_type >= 0 && ex.gu_type < 64 && ex.d_type >= 0 && ex.d_type < 64;
                if (!read || !typed) {
                    err = "mtp: malformed experts line: " + line;
                    return false;
                }
                ex.native = true;
            }
            continue;
        }
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        if (t.kind == "q8_0") t.type = 8;   // GGML_TYPE_Q8_0
        else if (t.kind == "bf16" && t.rows > 1 && t.cols > 1) t.type = 30;   // a projection read as stored (BF16)
        else if (t.kind == "ms") {   // rows of ms_row_bytes(cols, K), then int8 signs[cols]: K is implied
            for (int k = 2; k <= 6 && t.type < 0; ++k)
                if ((uint64_t) t.rows * ms_row_bytes((uint64_t) t.cols, k) + (uint64_t) t.cols == t.bytes) t.type = 120 + k;
            if (t.type < 0) { err = "mtp: bad MS tensor in the dense index: " + line; return false; }
        }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t dense = files.dense.size();
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the blob holds no down or up matrix; their FP8 rows beside it
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) == 0)
                dense += (((uint64_t) c.rows * c.cols + 255) & ~255ull) + (((uint64_t) c.rows * 2 + 255) & ~255ull);
    } else if (basalt::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        std::vector<Tensor> tensors;
        ExpertFormat ex;
        if (!parse_index(files.index, tensors, ex, err)) return false;
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t)) continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    ExpertFormat ex;
    {
        std::vector<Tensor> tensors;
        if (!parse_index(files.index, tensors, ex, err)) return false;
    }
    out = dense + (uint64_t) g.n_expert * (ex.native ? ex.blob : basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff));
    return true;
}

ModelGeometry MtpDrafter::draft_geometry(const MtpFiles& files, const ModelGeometry& g) {
    ModelGeometry d = g;
    uint64_t blob = basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff);
    {   // a native experts line in the index gives the real blob size
        std::vector<Tensor> tensors;
        ExpertFormat ex;
        std::string err;
        if (parse_index(files.index, tensors, ex, err) && ex.native) blob = ex.blob;
    }
    if (blob > 0 && files.experts.size() >= blob) d.n_expert = (int64_t) (files.experts.size() / blob);
    return d;
}

}
