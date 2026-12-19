#pragma once
#include "decode.h"
#include <array>
namespace lw::det {
using P=lwocr_point;
using Quad=std::array<P,4>;
struct Region { std::array<P,14> polygon; Quad quad; float score; };
struct Detector {
    std::optional<Weights> gpu_weights;
    std::shared_ptr<CpuPool> pool;
    struct Filter {
        int oc,ic,k;
        std::vector<float> values;
        bool sparse=false;
    };
    std::unordered_map<std::string,Filter> filters;
    std::unordered_map<std::string,std::vector<float>> params;
    std::vector<float> basis;
    const CpuPolicy cpu;
    gpu::Graph* graph=nullptr;
    explicit Detector(const Path& dir,std::shared_ptr<CpuPool> scheduler,CpuPolicy policy);
    std::vector<Region> detect(const rec::Crop&) const;
};
struct Patch {
    int w,h;
    std::vector<uint8_t> pixels;
    rec::Crop view() const {return {pixels.data(),pixels.size(),size_t(w)*3,h,w,rec::Format::RGB};}
};
Patch crop(const rec::Crop&,const Quad&);
std::vector<Patch> crop_batch(const rec::Crop&,const Region*,size_t count,CpuPool&,
                              size_t budget=32*1024*1024);
bool corners(Region&,int w,int h);
inline int channel(const rec::Crop& a,int x,int y,int c) {
    auto p=a.data+y*a.stride;
    if(a.format==rec::Format::Gray) return p[x];
    return p[x*3+(a.format==rec::Format::BGR?2-c:c)];
}
}
