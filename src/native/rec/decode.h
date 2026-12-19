#pragma once
#include "encoder.h"
#include <optional>
namespace lw::gpu {class Graph;}
#include "lw_openocr.h"
namespace lw::rec {
struct Result {
    std::string text;
    float score = 0;
};
// One state per line. Keep both the previous class and the ordered
// probability sum across projection strips.
class CtcDecoder {
    const std::vector<std::string>& chars;
    size_t prev=0;
    std::vector<size_t> ids;
    double sum=0;
public:
    explicit CtcDecoder(const std::vector<std::string>& dictionary):chars(dictionary){}
    void append(const float* data,size_t size);
    Result finish() &&;
};
Result decode(const Vec& logits,const std::vector<std::string>& dictionary);
class Recognizer {
    std::vector<std::string> characters;
    std::optional<Weights> gpu_weights;
    std::shared_ptr<CpuPool> pool;
    std::unique_ptr<PreparedStem> stem;
    std::unique_ptr<Encoder> encoder;
    bool ar;
    bool pairs=false;
public:
    Recognizer(const Path& dir,CpuPolicy cpu,std::shared_ptr<CpuPool> scheduler,
               bool use_ar=false,bool vulkan=false,[[maybe_unused]] int micro=1):
        pool(std::move(scheduler)),ar(use_ar) {
#ifdef LWOCR_REC_PAIR
        pairs=!ar && !vulkan && cpu.avx2() && micro>=2;
#endif
        if(vulkan)pairs=!ar && micro>=2;
        Model model(dir,use_ar);
        characters=std::move(model.characters);
        if(vulkan)gpu_weights.emplace(std::move(model.weights));
        else{
            stem=std::make_unique<PreparedStem>(model.weights,cpu);
            encoder=std::make_unique<Encoder>(model.weights,cpu,pool.get());
        }
    }
    // Queue up to four logical batches to avoid barriers on dense CPU pages.
    // plan() still limits each shape group to the configured batch size.
    size_t page_window(size_t batch) const {
        return !graph && !ar && !pairs && pool->size()>1 && batch>=32 && batch<128
            ? 128 : batch;
    }
    const Weights& weights() const{return gpu_weights.value();}
    gpu::Graph* graph=nullptr;
    std::vector<Result> run(const std::vector<Crop>& images,size_t batch=32,lwocr_timing* timing=nullptr) const;
};
}
