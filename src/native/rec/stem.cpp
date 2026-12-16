#include "tile.h"
#include <algorithm>
#include "rec.h"
#include <cmath>

namespace lw::rec {
PreparedStem::Layer::Layer(const Weights& weights,int stage,int inputs,int outputs,CpuPolicy cpu)
    :ic(inputs),oc(outputs),packed(cpu.avx2() && oc%16==0) {
    auto get=[&](const char* suffix, size_t count) {
        auto data=weights.require("model.encoder.pope."+std::to_string(stage)+"."+suffix).copy_f32();
        if (data.size()!=count) throw std::invalid_argument("unexpected stem weight size");
        return data;
    };
    kernel=get("conv.weight",9*oc*ic);
    scale=get("norm.weight",oc);
    bias=get("norm.bias",oc);
    mean=get("norm.running_mean",oc);
    auto var=get("norm.running_var",oc);
    for(int o=0;o<oc;o++)scale[o]/=std::sqrt(var[o]+1e-5f);
    if(packed){
        // REC patches flatten IC/KY/KX, unlike the detector's KY/KX/IC.
        const int depth=ic*9;
        std::vector<float> tiles(kernel.size());
        for(int o=0;o<oc;o++)for(int k=0;k<depth;k++)
            tiles[(o/8*depth+k)*8+o%8]=kernel[o*depth+k];
        kernel.swap(tiles);
    }
}

std::vector<float> PreparedStem::Layer::run(const std::vector<float>& x,int h,int w) const {
    const int oh=h/2, ow=w/2;
    std::vector<float> out(oc*oh*ow);
#if defined(_M_X64) || defined(__x86_64__)
    if(packed){
        const int depth=ic*9, pixels=oh*ow;
        // Keep the scalar IC/KY/KX reduction order, including at the top and left borders.
        std::vector<float> patch(6*depth),tile(6*oc);
        for(int base=0;base<pixels;base+=6){
            int count=std::min(6,pixels-base);
            for(int r=0;r<count;r++){
                int y=(base+r)/ow*2, j=(base+r)%ow*2;
                float* dst=patch.data()+r*depth;
                for(int i=0;i<ic;i++)for(int dy=-1;dy<=1;dy++,dst+=3){
                    if(y+dy<0){std::fill_n(dst,3,0.f);continue;}
                    auto src=x.data()+(i*h+y+dy)*w+j;
                    dst[0]=j?src[-1]:0.f;
                    dst[1]=src[0];
                    dst[2]=src[1];
                }
            }
            avx_sixteen(patch.data(),kernel.data(),tile.data(),depth,oc);
            for(int r=0;r<count;r++)for(int o=0;o<oc;o++){
                float z=(tile[r*oc+o]-mean[o])*scale[o]+bias[o];
                out[o*pixels+base+r]=0.5f*z*(1.f+std::erf(z*0.7071067811865475f));
            }
        }
        return out;
    }
#endif
    for (int o=0; o<oc; ++o) {
        for (int y=0; y<oh; ++y) for (int j=0; j<ow; ++j) {
            float sum=0;
            for (int i=0; i<ic; ++i) for (int ky=0; ky<3; ++ky) {
                int iy=2*y+ky-1;
                if (iy<0) continue;
                for (int kx=0; kx<3; ++kx) {
                    int ix=2*j+kx-1;
                    if (ix>=0) sum+=x[(i*h+iy)*w+ix]*kernel[((o*ic+i)*3+ky)*3+kx];
                }
            }
            float z=(sum-mean[o])*scale[o]+bias[o];
            out[(o*oh+y)*ow+j]=0.5f*z*(1.f+std::erf(z*0.7071067811865475f));
        }
    }
    return out;
}

std::vector<float> PreparedStem::run(const std::vector<float>& x,int h,int w) const {
    if (h<4 || h>64 || w<4 || w>640 || h%4 || w%4 || x.size()!=size_t(3*h*w))
        throw std::invalid_argument("invalid stem input");
    return second.run(first.run(x,h,w),h/2,w/2);
}

std::vector<float> stem(const Weights& weights,const std::vector<float>& x,int h,int w,CpuPolicy cpu) {
    return PreparedStem(weights,cpu).run(x,h,w);
}
}
