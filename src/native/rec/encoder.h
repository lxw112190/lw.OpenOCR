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
    Vec project(const Vec&,const std::string&,int,int,const float*) const;
    const Vec& param(const std::string& key) const { return params.at("model."+key); }
    Vec linear(const Vec&,const std::string&,int,int,bool=true) const;
    void norm(Vec&, const std::string&,int,bool=false) const;
    void local(Vec&, const std::string&,int,int,int) const;
    void global(Vec&, const std::string&,int,int,int) const;
    Vec down(const Vec&,const std::string&,int,int,int,int) const;
public:
    struct Generation { std::vector<size_t> ids; Vec probabilities; };
    Generation generate(const Vec& memory) const;
    explicit Encoder(const Weights&,CpuPolicy policy={},CpuPool* scheduler=nullptr);
    Vec forward(const Vec& stem_nchw,int h,int w,const Trace& trace={},std::chrono::steady_clock::time_point* head_start=nullptr,bool visual=false) const;
};
}
