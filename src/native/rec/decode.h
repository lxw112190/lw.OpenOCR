#pragma once
#include "encoder.h"
namespace lw::gpu {class Graph;}
#include "lw_openocr.h"
namespace lw::rec {
struct Result {
    std::string text;
    float score = 0;
};
Result decode(const Vec& logits,const std::vector<std::string>& dictionary);
class Recognizer {
    Model model;
    std::unique_ptr<Encoder> encoder;
    int workers;
    bool ar;
public:
    explicit Recognizer(const Path& dir,bool tiled=false,int threads=1,bool use_ar=false,bool vulkan=false):
        model(dir,use_ar),encoder(vulkan?nullptr:std::make_unique<Encoder>(model.weights,tiled || use_ar)),workers(vulkan?1:threads),ar(use_ar) {}
    const Weights& weights() const{return model.weights;}
    gpu::Graph* graph=nullptr;
    std::vector<Result> run(const std::vector<Crop>& images,size_t batch=32,lwocr_timing* timing=nullptr) const;
};
}
