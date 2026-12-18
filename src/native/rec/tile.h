#pragma once
#include "../core/cpu_policy.h"
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif
namespace lw::rec {
#if defined(_M_X64) || defined(__x86_64__)
void avx_depthwise(const float*,const float*,float*,int,int,int,int,int,int,int);
void avx_local(const float*,const float*,const float*,float*,int,int,int);
void avx_exp(float*,int,float);
void avx_swiglu(float*,const float*,int);
// Eight queries, n real keys. Shared scratch layout is [n,8].
void avx_qk8(const float*,int,const float*,float*,int);
void avx_attention8(float*,const float*,float*,int,int);
void avx_pool2_row(float* row,const float* below,int width);
void avx_sample(const float* top,const float* bottom,float* dst,int pitch,int count,
                float u,float v,float mask);
void avx_bn(float*,const float*,const float*,const float*,int,int,bool);
void avx_head6(const float* const* rows,const float* weights,float* dst);
// Add an ordered slice of input channels to a packed 1x1 projection.
// The first slice initializes dst. n is a multiple of 16.
#ifdef LWOCR_DET_BLOCKED
// Call with pre-offset weight and output pointers. n is the full output
// pitch, columns is the (16-aligned) width owned by this lane.
void avx_project_panel(const float* x,const float* weights,float* dst,
                       int rows,int channels,int full_k,int offset,int n,int columns);
#endif
// Ordered DET projection for finite weights, channels divisible by 8,
// n divisible by 16. Retain previous FP32 sums when offset is nonzero.
void avx_det_project(const float* x,const float* weights,float* dst,
                     int rows,int channels,int full_k,int offset,int n);
void avx_project_slice(const float* x,const float* weights,float* dst,
                       int rows,int channels,int full_k,int offset,int n);
void avx_sixteen_bn(const float*,const float*,float*,int,int,const float*,const float*,const float*,bool);
void avx_sixteen(const float*,const float*,float*,int,int);
void avx_token(const float*,const float*,float*,int,int);
void avx_rows(const float*,const float*,float*,int,int,int);
#endif
// DET uses Kx8 weights even with the reference kernel.
inline void dot4(CpuPolicy cpu,const float* p,const float* w,float* out,int k,int n){
#if defined(_M_X64) || defined(__x86_64__)
    if(cpu.avx2())return avx_rows(p,w,out,k,n,4);
    if(cpu.packed()){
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
        return;
    }
#else
    (void)cpu;
#endif
    for(int j=0;j<n;j++)for(int r=0;r<4;r++){
        float sum=0;
        for(int i=0;i<k;i++)sum+=p[r*k+i]*w[j/8*8*k+i*8+j%8];
        out[r*n+j]=sum;
    }
}
}
