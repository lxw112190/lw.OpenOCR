// Standalone experiments only. Never linked into the production DLL.
#include "tile.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace lw::rec;
using V=std::vector<float>;

// Reuse the production QK kernel. Merge local unnormalized value sums
// with an online max, rescaling both the numerator and the denominator.
void online(const float* q,const float* k,const float* v,float* out,int n){
    constexpr int block=64;
    float scores[block*8],peak[8];
    double total[8]{};
    std::fill_n(out,256,0.f);
    std::fill_n(peak,8,-INFINITY);
    for(int first=0;first<n;first+=block){
        int length=std::min(block,n-first);
        avx_qk8(q,32,k+32*first,scores,length);
        float high[8];
        std::copy_n(peak,8,high);
        for(int j=0;j<length;j++)for(int r=0;r<8;r++){
            float& s=scores[j*8+r];
            s/=std::sqrt(32.f);
            high[r]=std::max(high[r],s);
        }
        for(int r=0;r<8;r++){
            float multiplier=std::exp(peak[r]-high[r]);
            peak[r]=high[r];
            total[r]*=multiplier;
            for(int d=0;d<32;d++)out[r*32+d]*=multiplier;
        }
        for(int i=0;i<length*8;i++)scores[i]-=high[i%8];
        avx_exp(scores,length*8,0.f);
        for(int j=0;j<length;j++)for(int r=0;r<8;r++){
            float weight=scores[j*8+r];
            total[r]+=weight;
            for(int d=0;d<32;d++)out[r*32+d]+=weight*v[(first+j)*32+d];
        }
    }
    for(int i=0;i<256;i++)out[i]=float(out[i]/total[i/32]);
}

float gelu(float x){return .5f*x*(1.f+std::erf(x*.7071067811865475f));}
float lookup(float x){
    static const auto table=[]{
        std::array<float,24577> t{};
        for(int i=0;i<=24576;i++)t[i]=std::erf((i/4096.f)*.7071067811865475f);
        return t;
    }();
    float a=std::abs(x)*4096;
    if(!(a<24576))return gelu(x);
    int i=int(a);
    float y=table[i]+(a-i)*(table[i+1]-table[i]);
    return .5f*x*(1.f+std::copysign(y,x));
}

volatile float consume;
template<class F> double measure(F f,int count){
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    for(int i=0;i<count;i++)consume=f(i);
    return std::chrono::duration<double,std::micro>(Clock::now()-start).count()/count;
}

template<class A,class B> void bench(A a,B b,int count){
    std::vector<double> ratios;
    for(int i=0;i<7;i++){
        double left,right;
        if(i%2){right=measure(b,count);left=measure(a,count);}
        else{left=measure(a,count);right=measure(b,count);}
        ratios.push_back(left/right);
    }
    std::sort(ratios.begin(),ratios.end());
    std::cout<<" median baseline/candidate="<<ratios[3]<<"\n";
}
}

int main(){
    if(!lw::auto_cpu().avx2())return 77;
    std::mt19937 rng(918);
    std::normal_distribution<float> sample;
    V x(65536);
    float worst=0;
    for(auto& t:x){
        t=sample(rng);
        worst=std::max(worst,std::abs(gelu(t)-lookup(t)));
    }
    std::cout<<"GELU LUT max_abs="<<worst;
    bench([&](int){float s=0;for(float t:x)s+=gelu(t);return s;},
          [&](int){float s=0;for(float t:x)s+=lookup(t);return s;},32);
    for(int n:{128,280,640,1280}){
        V q(256),k(32*n),v(32*n),dots(n*8),a(256),b(256);
        for(auto* data:{&q,&k,&v})for(float& t:*data)t=sample(rng);
        auto original=[&](int i){
            avx_qk8(q.data(),32,k.data(),dots.data(),n);
            avx_attention8(dots.data(),v.data(),a.data(),n,32);
            return a[i%256];
        };
        auto streamed=[&](int i){
            online(q.data(),k.data(),v.data(),b.data(),n);
            return b[i%256];
        };
        original(0);streamed(0);
        worst=0;
        for(int i=0;i<256;i++){
            if(!std::isfinite(b[i]))return 2;
            worst=std::max(worst,std::abs(a[i]-b[i]));
        }
        std::cout<<"online n="<<n<<" max_abs="<<worst;
        bench(original,streamed,30000/n);
    }
}
