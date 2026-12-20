// basalt/models/mistral5/image.hpp - the image encoder as the Amperite engine sees it. The encoder and its preprocessing
// are Basalt's (src/models/mistral5/vision.cpp), built in a namespace of their own (mistral5_vision.cmake): Basalt's and
// Amperite's mistral5 types share names and differ.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::m5image {

/// One `v.*` tensor of the pack's vision section.
struct Tensor {
    std::string name, dtype;   ///< BF16, F32 or Q8_0
    uint64_t offset = 0;       ///< absolute file offset
    uint64_t bytes = 0;
};

struct Shape {
    int layers = 0, width = 0, ff = 0, heads = 0, patch = 0, image = 0, merge = 0;
    int text_width = 0;
    float theta = 0.0f, text_eps = 0.0f;
};

class Encoder {
public:
    Encoder();
    ~Encoder();
    /// Stages the weights in page-locked RAM.
    bool stage(const std::string& pack, const Shape& shape, const std::vector<Tensor>& tensors, std::string& err);
    /// The device bytes an encode of the largest picture takes, and the staged weights' bytes.
    uint64_t region_bytes() const;
    uint64_t weights_bytes() const;
    /// A picture file's prompt block rows [n_rows][text_width]; `brk` and `end` are the rows of [IMG_BREAK] and [IMG_END].
    bool encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, std::vector<float>& rows, int& n_rows,
                std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

}  // namespace basalt::m5image
