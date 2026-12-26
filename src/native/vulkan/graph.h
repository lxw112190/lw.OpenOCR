#pragma once
#include "device.h"
#include "encoder.h"
namespace lw::gpu {
class Graph {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Graph(int device,uint64_t workspace,const Weights* det,const Weights* rec);
    ~Graph();
    const Device& device() const;
    V detect(const V& input,U h,U w);
    V detectPacked(const std::vector<U>& input,U h,U w,const rec::Crop& img);
    bool canPair(U h,U w) const;
    // If non-null, ar points to one generation per input line.
    V recognize(const V& chw,U height,U width,rec::Encoder::Generation* ar,const V* second);
};
}
