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
    std::array<V,3> detect(const V& input);
    V recognize(const V& chw,U height,U width,rec::Encoder::Generation* ar);
};
}
