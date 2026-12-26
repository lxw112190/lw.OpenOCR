#include "rec.h"
#include <algorithm>
#include <cmath>
#include <map>

namespace lw::rec {
namespace {
using Shape = std::pair<int,int>;
Shape shape(const Crop& c) {
    const int channels = c.format == Format::Gray ? 1 : 3;
    if (!c.data || c.w<1 || c.h<1 || c.w>1048576 || c.h>1048576 ||
        (c.format!=Format::Gray && c.format!=Format::BGR && c.format!=Format::RGB))
        throw std::invalid_argument("invalid crop");
    size_t row = size_t(c.w)*channels;
    if (c.stride<row || c.bytes<row || size_t(c.h-1)>(c.bytes-row)/c.stride)
        throw std::invalid_argument("invalid crop bounds");
    if (std::min(c.w,c.h)<2) return {64,64};
    // Python round uses ties to even, independent of the host rounding mode.
    int r = c.w/c.h, twice = 2*(c.w%c.h);
    if (twice>c.h || (twice==c.h && (r&1))) ++r;
    constexpr Shape ladder[] = {{64,64},{48,96},{40,112},{32,128}};
    return r<=4 ? ladder[std::max(1,r)-1] : Shape{32,32*std::min(r,20)};
}

struct Filter {
    int start;
    std::vector<int> coeff;
    template<class Read> uint8_t sample(Read read) const {
        int64_t sum = 1<<21;
        for (size_t k=0; k<coeff.size(); ++k)
            sum += int64_t(coeff[k])*read(start+int(k));
        return uint8_t(std::clamp<int64_t>(sum/(1<<22),0,255));
    }
};

// Pillow 12.3 BICUBIC: Keys a=-0.5, widen for downsampling, renormalize at edges.
std::vector<Filter> filters(int src, int dst) {
    const double scale = double(src)/dst, radius = 2*std::max(1.,scale), inv=2/radius;
    std::vector<Filter> result(dst);
    std::vector<double> weights;
    for (int i=0; i<dst; ++i) {
        auto& f=result[i];
        const double center=(i+0.5)*scale;
        f.start=std::max(0,int(center-radius+0.5));
        int end=std::min(src,int(center+radius+0.5));
        weights.clear();
        f.coeff.reserve(end-f.start);
        double total=0;
        for (int j=f.start; j<end; ++j) {
            double x=std::abs((j-center+0.5)*inv);
            double a=x<1 ? (1.5*x-2.5)*x*x+1 :
                     x<2 ? -0.5*(((x-5)*x+8)*x-4) : 0;
            weights.push_back(a);
            total+=a;
        }
        for (double a : weights) f.coeff.push_back(int(std::round(a/total*(1<<22))));
    }
    return result;
}
}

std::vector<Batch> plan(const std::vector<Crop>& crops, size_t limit) {
    if (!limit) throw std::invalid_argument("zero logical batch");
    std::map<Shape,std::vector<size_t>> groups;
    for (size_t i=0; i<crops.size(); ++i) groups[shape(crops[i])].push_back(i);
    std::vector<Batch> batches;
    for (auto& [hw,ids] : groups) {
        for (size_t i=0; i<ids.size();) {
            size_t end=i+std::min(limit,ids.size()-i);
            batches.push_back({hw.first,hw.second,{ids.begin()+i,ids.begin()+end}});
            i=end;
        }
    }
    return batches;
}

std::vector<float> preprocess(const Crop& c) {
    auto hw=shape(c);
    int h=hw.first,w=hw.second;
    std::vector<float> out(3*h*w,1.f);
    if (std::min(c.w,c.h)<2) return out;
    auto horizontal=filters(c.w,w), vertical=filters(c.h,h);
    // For ordinary RGB crops compute all channels together and walk the
    // vertical filter in contiguous rows. Keep large scratch bounded below.
    if(c.format!=Format::Gray && size_t(c.h)*w<=1024*1024){
        auto clampByte=[](int64_t sum){return uint8_t(std::clamp<int64_t>(sum/(1<<22),0,255));};
        const int pitch=3*w;
        std::vector<uint8_t> rgb(size_t(c.h)*pitch);
        for(int y=0;y<c.h;y++){
            auto src=c.data+c.stride*y;
            auto dst=rgb.data()+y*pitch;
            for(const auto& f:horizontal){
                auto pixel=src+3*f.start;
                int64_t r=1<<21,g=r,b=r;
                for(int64_t a:f.coeff){
                    r+=a*pixel[0];g+=a*pixel[1];b+=a*pixel[2];
                    pixel+=3;
                }
                if(c.format==Format::BGR)std::swap(r,b);
                *dst++=clampByte(r);*dst++=clampByte(g);*dst++=clampByte(b);
            }
        }
        std::vector<int64_t> row(pitch);
        for(int y=0;y<h;y++){
            std::fill(row.begin(),row.end(),1<<21);
            auto src=rgb.data()+vertical[y].start*pitch;
            for(int64_t a:vertical[y].coeff){
                for(int j=0;j<pitch;j++)row[j]+=src[j]*a;
                src+=pitch;
            }
            for(int j=0;j<3;j++)for(int x=0;x<w;x++)
                out[(j*h+y)*w+x]=(clampByte(row[3*x+j])/255.f-0.5f)/0.5f;
        }
        return out;
    }
    // A tall crop uses a narrow output. The 1 Mi dimension cap bounds this plane.
    std::vector<uint8_t> tmp(size_t(c.h)*w);
    for (int ch=0; ch<3; ++ch) {
        for (int y=0; y<c.h; ++y) {
            auto row=c.data+c.stride*y;
            for (int x=0; x<w; ++x)
                tmp[y*w+x]=horizontal[x].sample([&](int i){
                    return c.format==Format::Gray ? row[i] : row[3*i+(c.format==Format::RGB?ch:2-ch)];
                });
        }
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
            auto u=vertical[y].sample([&](int i){return tmp[i*w+x];});
            out[(ch*h+y)*w+x]=(u/255.f-0.5f)/0.5f;
        }
    }
    return out;
}
}
