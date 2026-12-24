// basalt::m5image::Encoder over Basalt's ImageEncoder (see the header).
#include "basalt/models/mistral5/image.hpp"

#include "basalt/platform/file.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

namespace basalt::m5image {

namespace up = basalt::models::mistral5;   // Basalt's, under the target's renaming

struct Encoder::Impl {
    up::ImageEncoder enc;
};

Encoder::Encoder() : d_(new Impl) {}
Encoder::~Encoder() = default;

bool Encoder::stage(const std::string& pack, const Shape& s, const std::vector<Tensor>& tensors, std::string& err) {
    up::Pack p;
    up::Geometry& g = p.geo;
    g.vision = true;
    g.v_layers = s.layers;
    g.v_width = s.width;
    g.v_ff = s.ff;
    g.v_heads = s.heads;
    g.v_patch = s.patch;
    g.v_image = s.image;
    g.v_merge = s.merge;
    g.v_theta = s.theta;
    g.n_embd = s.text_width;
    g.rms_eps = s.text_eps;
    for (const Tensor& t : tensors) {
        up::TensorRef r;
        r.name = t.name;
        r.type = t.dtype == "F32" ? 0 : t.dtype == "BF16" ? 30 : t.dtype == "Q8_0" ? 8 : -1;
        r.offset = t.offset;
        r.bytes = t.bytes;
        p.tensors.emplace(t.name, std::move(r));
    }
    const int fd = platform::open_fd_utf8(pack);
    if (fd < 0) {
        err = pack + ": cannot open";
        return false;
    }
    const bool staged = d_->enc.stage(p, fd, err);
    platform::close_fd(fd);
    return staged;
}

uint64_t Encoder::region_bytes() const { return d_->enc.region_bytes(); }
uint64_t Encoder::weights_bytes() const { return d_->enc.weights_bytes(); }

bool Encoder::encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, std::vector<float>& rows,
                     int& n_rows, std::string& err) {
    int w = 0, h = 0;
    return d_->enc.encode(data, bytes, brk, end, rows, n_rows, w, h, err);
}

}  // namespace basalt::m5image
