#pragma once
#include "model.h"

namespace lw::rec {
enum class Format { BGR, RGB, Gray };
struct Crop {
    const uint8_t* data;
    size_t bytes, stride;
    int h, w;
    Format format;
};
struct Batch {
    int h, w;
    std::vector<size_t> indices;
};
std::vector<Batch> plan(const std::vector<Crop>& crops, size_t limit = 32);
std::vector<float> preprocess(const Crop&);
std::vector<float> stem(const Weights&, const std::vector<float>& input, int h, int w);
}
