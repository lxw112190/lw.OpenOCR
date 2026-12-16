#pragma once
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif
namespace lw::rec {
#if defined(_M_X64) || defined(__x86_64__)
void avx_depthwise(const float*,const float*,float*,int,int,int,int,int,int,int);
void avx_local(const float*,const float*,const float*,float*,int,int,int);
void avx_values(const float*,const float*,float*,int);
void avx_head6(const float* const* rows,const float* weights,float* dst);
void avx_sixteen(const float*,const float*,float*,int,int);
void avx_token(const float*,const float*,float*,int,int);
void avx_rows(const float*,const float*,float*,int,int,int);
inline bool has_avx2(){
#ifdef _MSC_VER
    int r[4];
    __cpuid(r,1);
    if((r[2]&0x18000000)!=0x18000000 || (_xgetbv(0)&6)!=6)return false;
    __cpuidex(r,7,0);
    return (r[1]&32)!=0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}
#else
inline bool has_avx2(){return false;}
#endif
// Pack channel-major filters by output tile. Each patch is already contiguous in NHWC order.
inline void dot4(const float* p,const float* w,float* out,int k,int n){
#if !defined(_M_X64) && !defined(__x86_64__)
    for(int j=0;j<n;j++)for(int r=0;r<4;r++){
        float sum=0;
        for(int i=0;i<k;i++)sum+=p[r*k+i]*w[j/8*8*k+i*8+j%8];
        out[r*n+j]=sum;
    }
#else
    static const bool fast=has_avx2();
    if(fast)return avx_rows(p,w,out,k,n,4);
    for(int j=0;j<n;j+=8){
        __m128 a[4]{},b[4]{};
        auto f=w+j*k;
        for(int i=0;i<k;i++,f+=8){
            auto lo=_mm_loadu_ps(f),hi=_mm_loadu_ps(f+4);
            for(int r=0;r<4;r++){
                auto v=_mm_set1_ps(p[r*k+i]);
                a[r]=_mm_add_ps(a[r],_mm_mul_ps(lo,v));
                b[r]=_mm_add_ps(b[r],_mm_mul_ps(hi,v));
            }
        }
        for(int r=0;r<4;r++){
            _mm_storeu_ps(out+r*n+j,a[r]);
            _mm_storeu_ps(out+r*n+j+4,b[r]);
        }
    }
#endif
}
}
