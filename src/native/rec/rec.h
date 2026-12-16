#pragma once
#include "model.h"
#include "../core/cpu_policy.h"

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
struct PreparedStem {
    struct Layer {
        std::vector<float> kernel,scale,mean,bias;
        int ic,oc;
        bool packed;
        Layer(const Weights&,int stage,int inputs,int outputs,CpuPolicy);
        std::vector<float> run(const std::vector<float>&,int h,int w) const;
    };
    Layer first,second;
    PreparedStem(const Weights& w,CpuPolicy p):first(w,0,3,64,p),second(w,1,64,128,p){}
    std::vector<float> run(const std::vector<float>&,int h,int w) const;
};
std::vector<float> stem(const Weights&, const std::vector<float>& input, int h, int w, CpuPolicy cpu={});
}
