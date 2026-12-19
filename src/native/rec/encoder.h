#pragma once
#include "rec.h"
#include "../core/cpu_pool.h"
#include <functional>
#include <chrono>
#include <unordered_map>
namespace lw::rec {
using Vec = std::vector<float>;
using Trace = std::function<void(const std::string&, const Vec&)>;
class Encoder {
    const CpuPolicy cpu;
    CpuPool* pool;
    std::unordered_map<std::string,Vec> params;
    Vec project(const Vec&,const std::string&,int,int,const float*,Vec) const;
    const Vec& param(const std::string& key) const { return params.at("model."+key); }
    Vec linear(const Vec&,const std::string&,int,int,bool=true,Vec={}) const;
    void norm(Vec&, const std::string&,int,bool=false) const;
    struct WorkerScratch {Vec z,qkv,gate,value,output;};
#if defined(LWOCR_STREAM_FFN) && (defined(_M_X64) || defined(__x86_64__))
    void feed_forward(Vec&,const Vec&,const std::string&,int,int,bool) const;
#endif
    void local(Vec&, const std::string&,int,int,int,WorkerScratch&) const;
    void global(Vec&, const std::string&,int,int,int,WorkerScratch&) const;
    Vec down(const Vec&,const std::string&,int,int,int,int,Vec&) const;
public:
    struct Generation { std::vector<size_t> ids; Vec probabilities; };
    Generation generate(const Vec& memory) const;
    explicit Encoder(const Weights&,CpuPolicy policy={},CpuPool* scheduler=nullptr);
    // A caller supplying CTC scratch gets the compact 256-channel features
    // and projects them in pieces. Reference callers still get all logits.
    Vec forward(const Vec& stem_nchw,int h,int w,const Trace& trace={},
                std::chrono::steady_clock::time_point* head_start=nullptr,
                bool visual=false,int batch=1,Vec* ctc_scratch=nullptr) const;
    bool stream_ctc() const {return cpu.avx2() && (!pool || !pool->available());}
    void ctc_rows(const Vec& features,int first,int rows,Vec& scratch) const;
};
}
