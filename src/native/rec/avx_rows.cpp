#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#include <cstring>
#include "../core/profile.h"
#include <cmath>
#include <algorithm>
#include <vector>
namespace lw::rec {
static inline __m256 accumulate8(__m256 sum,__m256 x,__m256 y){
#ifdef LWOCR_FAST_FP32
    return _mm256_fmadd_ps(x,y,sum);
#else
    return _mm256_add_ps(sum,_mm256_mul_ps(x,y));
#endif
}
void avx_depthwise(const float* x,const float* taps,float* out,int size,int side,
                   int c,int k,int stride,int begin,int end){
    int pad=(k-1)/2;
    for(int y=begin;y<end;y++)for(int j=0;j<side;j++){
        for(int ch=0;ch<c;ch+=32){
            __m256 sums[4]{};
            for(int dy=0;dy<k;dy++)for(int dx=0;dx<k;dx++){
                int iy=y*stride+dy-pad,ix=j*stride+dx-pad;
                if(unsigned(iy)>=unsigned(size)||unsigned(ix)>=unsigned(size))continue;
                auto input=x+(iy*size+ix)*c+ch;
                auto w=taps+(dy*k+dx)*c+ch;
                for(int r=0;r<4;r++)
                    sums[r]=accumulate8(sums[r],
                        _mm256_loadu_ps(input+8*r),_mm256_loadu_ps(w+8*r));
            }
            for(int r=0;r<4;r++)_mm256_storeu_ps(out+(y*side+j)*c+ch+8*r,sums[r]);
        }
    }
}
// Tap-major 7x7 weights, contiguous channels. Skip padding as in scalar.
void avx_local(const float* x,const float* w,const float* b,float* z,int h,int width,int c){
    for(int y=0;y<h;y++)for(int j=0;j<width;j++){
        int y0=y<3?-y:-3,y1=y+3<h?3:h-y-1;
        int x0=j<3?-j:-3,x1=j+3<width?3:width-j-1;
        for(int k=0;k<c;k+=32){
            __m256 sums[4]{};
            for(int dy=y0;dy<=y1;dy++)for(int dx=x0;dx<=x1;dx++){
                auto input=x+((y+dy)*width+j+dx)*c+k;
                auto tap=w+((dy+3)*7+dx+3)*c+k;
                for(int r=0;r<4;r++)
                    sums[r]=accumulate8(sums[r],
                        _mm256_loadu_ps(input+8*r),_mm256_loadu_ps(tap+8*r));
            }
            for(int r=0;r<4;r++)
                _mm256_storeu_ps(z+(y*width+j)*c+k+8*r,
                    _mm256_add_ps(sums[r],_mm256_loadu_ps(b+k+8*r)));
        }
    }
}
// Evaluate exp in double precision, then round once to float. Inputs near
// a float midpoint use the CRT: expf and float(exp(double(x))) can differ.
// Limit this path to the validated Windows x64 static CRT.
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_DLL) && !defined(__clang__)
#define LWOCR_AVX_CRT_EXP 1
static inline __m256d exp_reduced(__m256d x){
    // For |x| <= 80 under round-to-nearest the shifted value has
    // unit spacing. Its low bits also encode the signed integer k.
    const auto magic=_mm256_set1_pd(6755399441055744.0);
    const auto shifted=_mm256_add_pd(magic,_mm256_mul_pd(x,_mm256_set1_pd(1.4426950408889634)));
    const auto k=_mm256_sub_pd(shifted,magic);
    const auto r=_mm256_sub_pd(x,_mm256_mul_pd(k,_mm256_set1_pd(0.6931471805599453)));
    const auto r2=_mm256_mul_pd(r,r);
    const auto r4=_mm256_mul_pd(r2,r2);
    // Degree ten Taylor on [-log(2)/2,log(2)/2], grouped by powers of r².
    auto pair=[&](double a,double b){
        return _mm256_add_pd(_mm256_set1_pd(a),_mm256_mul_pd(r,_mm256_set1_pd(b)));
    };
    auto low=_mm256_add_pd(pair(1.,1.),_mm256_mul_pd(r2,pair(.5,1./6)));
    auto mid=_mm256_add_pd(pair(1./24,1./120),_mm256_mul_pd(r2,pair(1./720,1./5040)));
    auto high=_mm256_add_pd(pair(1./40320,1./362880),_mm256_mul_pd(r2,_mm256_set1_pd(1./3628800)));
    auto poly=_mm256_add_pd(low,_mm256_mul_pd(r4,_mm256_add_pd(mid,_mm256_mul_pd(r4,high))));
    auto exponent=_mm256_add_epi64(_mm256_castpd_si256(shifted),_mm256_set1_epi64x(1023));
    return _mm256_mul_pd(poly,_mm256_castsi256_pd(_mm256_slli_epi64(exponent,52)));
}

static inline __m128 exp4(__m128 input){
    const auto bits=_mm_castps_si128(input);
    const auto magnitude=_mm_and_si128(bits,_mm_set1_epi32(0x7fffffff));
    // Restrict reduction to |x| <= 80. Reject nonfinite lanes before conversion.
    if(!_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(magnitude,_mm_set1_epi32(0x42a00000))))){
        const auto y=exp_reduced(_mm256_cvtps_pd(input));
        // 52 - 23 = 29 discarded bits. Guard ±1/512 ulp about the midpoint.
        auto fraction=_mm256_and_si256(_mm256_castpd_si256(y),_mm256_set1_epi64x((1<<29)-1));
        auto delta=_mm256_abs_epi32(_mm256_sub_epi32(fraction,_mm256_set1_epi32(1<<28)));
        auto close=_mm256_cmpgt_epi32(_mm256_set1_epi32(1<<20),delta);
        if(_mm256_movemask_epi8(close)==0)return _mm256_cvtpd_ps(y);
    }
    float lane[4];
    _mm_storeu_ps(lane,input);
    for(float& x:lane)x=std::exp(x);
    return _mm_loadu_ps(lane);
}
#endif

void avx_exp(float* data,int count,float shift){
    int i=0;
#ifdef LWOCR_AVX_CRT_EXP
    if(_MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST){
        const auto bias=_mm_set1_ps(shift);
        for(;i+4<=count;i+=4){
            auto x=_mm_sub_ps(_mm_loadu_ps(data+i),bias);
            _mm_storeu_ps(data+i,exp4(x));
        }
    }
#endif
    for(;i<count;i++)data[i]=std::exp(data[i]-shift);
}

#ifdef LWOCR_FAST_GELU
// Chebyshev interpolation of 0.5 * erfc((t + center) / sqrt(2)) on
// [-1.5,1.5], 13 first-kind nodes, converted to ascending powers of t.
// The two centers are 1.5 and 4.5. Evaluating the small tail directly
// avoids subtracting nearly equal floats for negative activations.
void avx_gelu(float* data,int count){
    static constexpr float coeff[13][2]={
        {0.066807203f, 3.39767303e-06f},
        {-0.129517555f, -1.59841238e-05f},
        {0.0971382186f, 3.59631558e-05f},
        {-0.0269833207f, -5.12762999e-05f},
        {-0.00607141666f, 5.17006665e-05f},
        {0.00587054715f, -3.88537337e-05f},
        {-0.000656706223f, 2.22222025e-05f},
        {-0.000560568529f, -9.63933962e-06f},
        {0.000173496068f, 3.07410346e-06f},
        {2.73398346e-05f, -6.14620603e-07f},
        {-1.8141558e-05f, -1.90061122e-08f},
        {-3.7767532e-07f, 6.30762287e-08f},
        {9.49679986e-07f, -1.47566768e-08f}
    };
    const auto sign=_mm256_set1_ps(-0.f);
    const auto one=_mm256_set1_ps(1.f);
    const auto six=_mm256_set1_ps(6.f);
    for(int i=0;i<count;i+=8){
        const auto x=_mm256_loadu_ps(data+i);
        const auto ax=_mm256_andnot_ps(sign,x);
        const auto outer=_mm256_cmp_ps(ax,_mm256_set1_ps(3.f),_CMP_GE_OQ);
        const auto center=_mm256_blendv_ps(_mm256_set1_ps(1.5f),_mm256_set1_ps(4.5f),outer);
        const auto t=_mm256_sub_ps(_mm256_min_ps(ax,six),center);
        const auto square=_mm256_mul_ps(t,t);
        auto coefficient=[&](int k){
            return _mm256_blendv_ps(_mm256_set1_ps(coeff[k][0]),_mm256_set1_ps(coeff[k][1]),outer);
        };
        auto even=coefficient(12),odd=coefficient(11);
        for(int k=10;k>0;k-=2){
            even=accumulate8(coefficient(k),even,square);
            odd=accumulate8(coefficient(k-1),odd,square);
        }
        even=accumulate8(coefficient(0),even,square);
        auto tail=accumulate8(even,odd,t);
        tail=_mm256_and_ps(tail,_mm256_cmp_ps(ax,six,_CMP_LT_OQ));
        const auto cdf=_mm256_blendv_ps(_mm256_sub_ps(one,tail),tail,x);
        _mm256_storeu_ps(data+i,_mm256_mul_ps(x,cdf));
    }
}
#endif

void avx_swiglu(float* gate,const float* value,int count){
    int i=0;
#ifdef LWOCR_AVX_CRT_EXP
    if(_MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST){
        for(;i+4<=count;i+=4){
            auto x=_mm_loadu_ps(gate+i);
            auto denom=_mm_add_ps(_mm_set1_ps(1.f),exp4(_mm_xor_ps(x,_mm_set1_ps(-0.f))));
            _mm_storeu_ps(gate+i,_mm_mul_ps(_mm_div_ps(x,denom),_mm_loadu_ps(value+i)));
        }
    }
#endif
    for(;i<count;i++)gate[i]=gate[i]/(1.f+std::exp(-gate[i]))*value[i];
}

// The same two axial rotations apply to every Q and K head. Each pair
// is [u,v], so alternating subtract/add keeps the scalar operation order.
void avx_rope(float* qkv,int tokens,int width,int height,int c,const float* rotations){
    for(int i=0;i<tokens;i++){
        const float* y=rotations+(i/width%height)*16;
        const float* x=rotations+(i%width)*16;
        const __m256 angle[]={_mm256_loadu_ps(y),_mm256_loadu_ps(y+8),
                              _mm256_loadu_ps(x),_mm256_loadu_ps(x+8)};
        __m256 cs[4],sn[4];
        for(int j=0;j<4;j++){
            cs[j]=_mm256_moveldup_ps(angle[j]);
            sn[j]=_mm256_movehdup_ps(angle[j]);
        }
        for(int h=0;h<2*c;h+=32)for(int j=0;j<4;j++){
            auto p=qkv+i*3*c+h+j*8;
            auto uv=_mm256_loadu_ps(p);
            auto vu=_mm256_permute_ps(uv,0xb1);
            _mm256_storeu_ps(p,_mm256_addsub_ps(_mm256_mul_ps(uv,cs[j]),_mm256_mul_ps(vu,sn[j])));
        }
    }
}

// Two independent 8-query score buffers share the same key broadcasts.
// Keep the 32-term reduction in its original order for every score.
void avx_qk16(const float* queries,int stride,const float* keys,float* dots,int n){
    __m256 q[2][32];
    for(int i=0;i<2;i++)for(int d=0;d<32;d++){
        auto p=queries+(8*i)*stride+d;
        q[i][d]=_mm256_set_ps(p[7*stride],p[6*stride],p[5*stride],p[4*stride],
                              p[3*stride],p[2*stride],p[stride],p[0]);
    }
    // Overlap the last keys instead of padding the softmax domain.
    for(int first=0;first<n;first+=6){
        const int j=std::min(first,n-6);
        __m256 a[6],b[6];
        for(int r=0;r<6;r++)a[r]=b[r]=_mm256_setzero_ps();
        for(int d=0;d<32;d++){
            for(int r=0;r<6;r++){
                auto key=_mm256_broadcast_ss(keys+(j+r)*32+d);
                a[r]=accumulate8(a[r],q[0][d],key);
                b[r]=accumulate8(b[r],q[1][d],key);
            }
        }
        for(int r=0;r<6;r++){
            _mm256_storeu_ps(dots+(j+r)*8,a[r]);
            _mm256_storeu_ps(dots+(n+j+r)*8,b[r]);
        }
    }
}

// K and V are contiguous [key,32]. Each score vector holds eight queries
// for one key, so both reductions can proceed in the original scalar order.
void avx_qk8(const float* queries,int stride,const float* keys,float* dots,int n){
    __m256 q[32];
    for(int d=0;d<32;d++){
        auto p=queries+d;
        q[d]=_mm256_set_ps(p[7*stride],p[6*stride],p[5*stride],p[4*stride],
                           p[3*stride],p[2*stride],p[stride],p[0]);
    }
    int j=0;
    for(;j+8<=n;j+=8){
        __m256 scores[8];
        for(int r=0;r<8;r++)scores[r]=_mm256_setzero_ps();
        for(int d=0;d<32;d++){
            for(int k=0;k<8;k++){
                auto key=_mm256_broadcast_ss(keys+(j+k)*32+d);
                scores[k]=accumulate8(scores[k],q[d],key);
            }
        }
        for(int k=0;k<8;k++)_mm256_storeu_ps(dots+(j+k)*8,scores[k]);
    }
    for(;j<n;j++){
        auto sum=_mm256_setzero_ps();
        for(int d=0;d<32;d++)sum=accumulate8(sum,q[d],_mm256_broadcast_ss(keys+j*32+d));
        _mm256_storeu_ps(dots+j*8,sum);
    }
}

#ifdef LWOCR_FAST_SOFTMAX
// Only for shifted logits. Reduce by a split ln(2) and evaluate the
// degree-eight Taylor series on [-ln(2)/2,ln(2)/2] in eight FP32 lanes.
// Use the same multiply-add policy as projection kernels. This also
// allows a REC-only build without enabling FMA in detection.
static inline __m256 shifted_exp8(__m256 x){
    if(_mm256_movemask_ps(_mm256_cmp_ps(x,_mm256_set1_ps(-80.f),_CMP_GE_OQ))!=255 ||
       _mm256_movemask_ps(_mm256_cmp_ps(x,_mm256_setzero_ps(),_CMP_GT_OQ))){
        float lane[8];
        _mm256_storeu_ps(lane,x);
        for(float& v:lane)v=std::exp(v);
        return _mm256_loadu_ps(lane);
    }
    auto k=_mm256_round_ps(_mm256_mul_ps(x,_mm256_set1_ps(1.4426950408889634f)),
                           _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    auto r=accumulate8(x,k,_mm256_set1_ps(-.693145751953125f));
    r=accumulate8(r,k,_mm256_set1_ps(-1.4286068203094172e-6f));
    auto r2=_mm256_mul_ps(r,r);
    auto r4=_mm256_mul_ps(r2,r2);
    auto pair=[&](float a,float b){
        return accumulate8(_mm256_set1_ps(a),r,_mm256_set1_ps(b));
    };
    auto low=accumulate8(pair(1.f,1.f),r2,pair(.5f,1.f/6));
    auto high=accumulate8(pair(1.f/24,1.f/120),r2,pair(1.f/720,1.f/5040));
    high=accumulate8(high,r4,_mm256_set1_ps(1.f/40320));
    auto bits=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(accumulate8(low,r4,high),_mm256_castsi256_ps(bits));
}
#endif

void avx_attention8(float* dots,const float* values,float* dst,int n,int stride){
    {
        LW_SCOPE("attention.softmax");
        const auto divisor=_mm256_set1_ps(std::sqrt(32.f));
        auto high=_mm256_set1_ps(-INFINITY);
        for(int j=0;j<n;j++){
            auto x=_mm256_div_ps(_mm256_loadu_ps(dots+j*8),divisor);
            _mm256_storeu_ps(dots+j*8,x);
            high=_mm256_max_ps(high,x);
        }
#ifdef LWOCR_FAST_SOFTMAX
        auto lo=_mm256_setzero_pd(),hi=_mm256_setzero_pd();
        for(int j=0;j<n;j++){
            auto p=dots+j*8;
            auto y=shifted_exp8(_mm256_sub_ps(_mm256_loadu_ps(p),high));
            _mm256_storeu_ps(p,y);
            lo=_mm256_add_pd(lo,_mm256_cvtps_pd(_mm256_castps256_ps128(y)));
            hi=_mm256_add_pd(hi,_mm256_cvtps_pd(_mm256_extractf128_ps(y,1)));
        }
        lo=_mm256_div_pd(_mm256_set1_pd(1.),lo);
        hi=_mm256_div_pd(_mm256_set1_pd(1.),hi);
        for(int j=0;j<n;j++){
            auto p=dots+j*8;
            _mm_storeu_ps(p,_mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(p)),lo)));
            _mm_storeu_ps(p+4,_mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(p+4)),hi)));
        }
#else
        auto lo=_mm256_setzero_pd(),hi=_mm256_setzero_pd();
#ifdef LWOCR_AVX_CRT_EXP
        if(_MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST){
            for(int j=0;j<n;j++){
                auto p=dots+j*8;
                auto shifted=_mm256_sub_ps(_mm256_loadu_ps(p),high);
                auto a=exp4(_mm256_castps256_ps128(shifted));
                auto b=exp4(_mm256_extractf128_ps(shifted,1));
                _mm_storeu_ps(p,a);
                _mm_storeu_ps(p+4,b);
                lo=_mm256_add_pd(lo,_mm256_cvtps_pd(a));
                hi=_mm256_add_pd(hi,_mm256_cvtps_pd(b));
            }
        }else
#endif
        {
            for(int j=0;j<n;j++){
                auto p=dots+j*8;
                _mm256_storeu_ps(p,_mm256_sub_ps(_mm256_loadu_ps(p),high));
            }
            avx_exp(dots,n*8,0.f);
            for(int j=0;j<n;j++){
                lo=_mm256_add_pd(lo,_mm256_cvtps_pd(_mm_loadu_ps(dots+j*8)));
                hi=_mm256_add_pd(hi,_mm256_cvtps_pd(_mm_loadu_ps(dots+j*8+4)));
            }
        }
        for(int j=0;j<n;j++){
            auto p=dots+j*8;
            _mm_storeu_ps(p,_mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtps_pd(_mm_loadu_ps(p)),lo)));
            _mm_storeu_ps(p+4,_mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtps_pd(_mm_loadu_ps(p+4)),hi)));
        }
#endif
    }
    LW_SCOPE("attention.pv");
    // Reuse the same value vector for four queries, preserving key order.
    for(int r=0;r<8;r+=4)for(int d=0;d<32;d+=16){
        __m256 a[4]{},b[4]{};
        for(int i=0;i<n;i++){
            auto lo=_mm256_loadu_ps(values+i*32+d);
            auto hi=_mm256_loadu_ps(values+i*32+d+8);
            for(int q=0;q<4;q++){
                auto p=_mm256_broadcast_ss(dots+i*8+r+q);
                a[q]=accumulate8(a[q],p,lo);
                b[q]=accumulate8(b[q],p,hi);
            }
        }
        for(int q=0;q<4;q++){
            _mm256_storeu_ps(dst+(r+q)*stride+d,a[q]);
            _mm256_storeu_ps(dst+(r+q)*stride+d+8,b[q]);
        }
    }
}

// Process left to right. The next input pixel has not been overwritten.
// Reverse operands for maxps so equal values retain the first operand.
void avx_pool2_row(float* row,const float* below,int width){
    const auto zero=_mm256_setzero_ps();
    for(int j=0;j<width;j++)for(int d=0;d<32;d+=8){
        const int i=32*j+d;
        auto a=_mm256_loadu_ps(row+i);
        auto b=below?_mm256_loadu_ps(below+i):zero;
        auto c=j+1<width?_mm256_loadu_ps(row+i+32):zero;
        auto e=below && j+1<width?_mm256_loadu_ps(below+i+32):zero;
        _mm256_storeu_ps(row+i,_mm256_max_ps(_mm256_max_ps(e,c),_mm256_max_ps(b,a)));
    }
}
void avx_sample(const float* top,const float* bottom,float* dst,int pitch,int count,
                float u,float v,float mask){
    auto x0=_mm256_set1_ps(1-u),x1=_mm256_set1_ps(u);
    auto y0=_mm256_set1_ps(1-v),y1=_mm256_set1_ps(v);
    for(int i=0;i<count;i+=8){
        auto a=_mm256_add_ps(_mm256_mul_ps(x0,_mm256_loadu_ps(top+i)),
                             _mm256_mul_ps(x1,_mm256_loadu_ps(top+pitch+i)));
        auto b=_mm256_add_ps(_mm256_mul_ps(x0,_mm256_loadu_ps(bottom+i)),
                             _mm256_mul_ps(x1,_mm256_loadu_ps(bottom+pitch+i)));
        auto t=_mm256_add_ps(_mm256_mul_ps(y0,a),_mm256_mul_ps(y1,b));
        _mm256_storeu_ps(dst+i,_mm256_mul_ps(t,_mm256_set1_ps(mask)));
    }
}
void avx_bn(float* x,const float* mean,const float* scale,const float* bias,
            int pixels,int channels,bool relu){
    for(int i=0;i<pixels;i++,x+=channels)for(int j=0;j<channels;j+=8){
        auto z=_mm256_sub_ps(_mm256_loadu_ps(x+j),_mm256_loadu_ps(mean+j));
        // Match the fused six-row epilogue even when worker partitioning
        // sends this pixel through a four/eight-row tail.
        z=accumulate8(_mm256_loadu_ps(bias+j),z,_mm256_loadu_ps(scale+j));
        if(relu)z=_mm256_max_ps(_mm256_setzero_ps(),z);
        _mm256_storeu_ps(x+j,z);
    }
}
// Six adjacent 3x3 windows, 256 channels. Read the padded rows directly.
void avx_head6(const float* const* rows,const float* weights,float* dst){
    constexpr int k=9*256;
    for(int j=0;j<32;j+=16){
        __m256 lo[6],hi[6];
        for(int r=0;r<6;r++)lo[r]=hi[r]=_mm256_setzero_ps();
        auto a=weights+j*k;
        auto b=a+8*k;
        for(int y=0;y<3;y++){
            auto p=rows[y];
            for(int i=0;i<3*256;i++,a+=8,b+=8){
                auto left=_mm256_loadu_ps(a),right=_mm256_loadu_ps(b);
                for(int r=0;r<6;r++){
                    auto x=_mm256_broadcast_ss(p+r*256+i);
                    lo[r]=accumulate8(lo[r],x,left);
                    hi[r]=accumulate8(hi[r],x,right);
                }
            }
        }
        for(int r=0;r<6;r++){
            _mm256_storeu_ps(dst+r*32+j,lo[r]);
            _mm256_storeu_ps(dst+r*32+j+8,hi[r]);
        }
    }
}
// [tile,channel,6] input and the original [column/8,channel,8]
// weights. Continue partial sums in order, adding bias only at the end.
template<int Rows>
static void rec_tile(const float* x,const float* w,float* dst,int k,int n,const float* bias,
                     int count,bool first){
    __m256 lo[Rows],hi[Rows];
    for(int r=0;r<Rows;r++){
        lo[r]=first?_mm256_setzero_ps():_mm256_loadu_ps(dst+r*n);
        hi[r]=first?_mm256_setzero_ps():_mm256_loadu_ps(dst+r*n+8);
    }
    for(int i=0;i<count;i++,w+=8,x+=Rows){
        auto left=_mm256_loadu_ps(w),right=_mm256_loadu_ps(w+8*k);
        for(int r=0;r<Rows;r++){
            auto v=_mm256_broadcast_ss(x+r);
            lo[r]=accumulate8(lo[r],v,left);
            hi[r]=accumulate8(hi[r],v,right);
        }
    }
    if(bias)for(int r=0;r<Rows;r++){
        lo[r]=_mm256_add_ps(lo[r],_mm256_loadu_ps(bias));
        hi[r]=_mm256_add_ps(hi[r],_mm256_loadu_ps(bias+8));
    }
    for(int r=0;r<Rows;r++){
        _mm256_storeu_ps(dst+r*n,lo[r]);
        _mm256_storeu_ps(dst+r*n+8,hi[r]);
    }
}

template<int Rows>
static void pack_rec(const float* x,float* dst,int k,int count){
    for(int i=0;i<count;i++)for(int r=0;r<Rows;r++)dst[i*Rows+r]=x[r*k+i];
}

// Both projections run synchronously on the same lane. Keep just one
// activation packing buffer per thread, including for the paired kernel.
static float* packed_input(size_t elements){
    thread_local std::vector<float> scratch;
    if(scratch.size()<elements)scratch.resize(elements);
    return scratch.data();
}

template<bool Pair>
static void project_rec_strip(const float* x,const float* w,float* dst,int rows,int k,int n,
                              int columns,const float* bias,const float* other){
    // Keep the strip small enough for the lane's private cache. No
    // interleaving across requests, nor any change to the stored weights.
    constexpr int strip=96;
    const int step=k>=512?256:k;
    auto a=packed_input(static_cast<size_t>(std::min(rows,strip))*step);
    for(int m=0;m<rows;m+=strip){
        int count=std::min(strip,rows-m);
        const int limit=count/6*6;
        for(int offset=0;offset<k;offset+=step){
            const int span=std::min(step,k-offset);
            auto src=x+m*k+offset;
            for(int i=0;i<limit;i+=6)pack_rec<6>(src+i*k,a+i*span,k,span);
            if(count-limit==4)pack_rec<4>(src+limit*k,a+limit*span,k,span);
            if(count-limit==2)pack_rec<2>(src+limit*k,a+limit*span,k,span);
            for(int side=0;side<(Pair?2:1);side++)for(int j=0;j<columns;j+=16){
                auto panel=(side?other:w)+j*k+offset*8;
                auto y=dst+(side*rows+m)*n+j;
                auto b=bias && offset+span==k?bias+j:nullptr;
                for(int i=0;i<limit;i+=6)
                    rec_tile<6>(a+i*span,panel,y+i*n,k,n,b,span,offset==0);
                if(count-limit==4)rec_tile<4>(a+limit*span,panel,y+limit*n,k,n,b,span,offset==0);
                if(count-limit==2)rec_tile<2>(a+limit*span,panel,y+limit*n,k,n,b,span,offset==0);
            }
        }
    }
}

void avx_rec_project(const float* x,const float* w,float* dst,int rows,int k,int n,
                     int columns,const float* bias){
    project_rec_strip<false>(x,w,dst,rows,k,n,columns,bias,nullptr);
}

void avx_rec_pair_project(const float* x,const float* gate,const float* value,
                          float* dst,int rows,int k,int hidden){
    project_rec_strip<true>(x,gate,dst,rows,k,hidden,hidden,nullptr,value);
}

// Packed B is [N/8, full_k, 8]. The channel slices form one reduction,
// so reloading the FP32 partial sum does not change accumulation order.
template<int R>
static void slice_tile(const float* x,const float* w,float* dst,
                       int channels,int pitch,int full_k,int n,bool first){
    __m256 lo[R],hi[R];
    for(int r=0;r<R;++r){
        lo[r]=first?_mm256_setzero_ps():_mm256_loadu_ps(dst+r*n);
        hi[r]=first?_mm256_setzero_ps():_mm256_loadu_ps(dst+r*n+8);
    }
    for(int i=0;i<channels;i++,w+=8){
        auto left=_mm256_loadu_ps(w),right=_mm256_loadu_ps(w+8*full_k);
        for(int r=0;r<R;r++){
            auto v=_mm256_broadcast_ss(x+r*pitch+i);
            lo[r]=accumulate8(lo[r],v,left);
            hi[r]=accumulate8(hi[r],v,right);
        }
    }
    for(int r=0;r<R;r++){
        _mm256_storeu_ps(dst+r*n,lo[r]);
        _mm256_storeu_ps(dst+r*n+8,hi[r]);
    }
}
template<bool Panel>
static void project(const float* x,const float* weights,float* dst,
                       int rows,int channels,int full_k,int offset,int n,int columns){
    for(int m=0;m<rows;m+=48){
        const int end=std::min(m+48,rows);
        // Bound the hot pair of Kx8 panels to 8 KiB for wide projections.
        // Each intermediate store is FP32, preserving the ordered reduction.
        const int step=channels>=512?128:channels;
        for(int k=0;k<channels;k+=step){
            const int count=std::min(step,channels-k);
            for(int j=0;j<columns;j+=16){
                auto w=weights+j*full_k+(offset+k)*8;
                int i=m;
                for(;i+6<=end;i+=6)
                    slice_tile<6>(x+i*channels+k,w,dst+i*n+j,count,channels,full_k,n,offset+k==0);
                if constexpr(Panel){
                    if(i+4<=end){
                        slice_tile<4>(x+i*channels+k,w,dst+i*n+j,count,channels,full_k,n,offset+k==0);
                        i+=4;
                    }
                    if(i+2<=end){
                        slice_tile<2>(x+i*channels+k,w,dst+i*n+j,count,channels,full_k,n,offset+k==0);
                        i+=2;
                    }
                }
                for(;i<end;i++)
                    slice_tile<1>(x+i*channels+k,w,dst+i*n+j,count,channels,full_k,n,offset+k==0);
            }
        }
    }
}
// Six pixels share one ordered list of active input channels. A K panel
// bounds per-call scratch to 21 KiB for six tiles.
// Only DET projections with finite weights opt in.
struct ActiveChannel {
    int index;
    float value[6];
};

static int compact6(const float* x,int pitch,int count,ActiveChannel* active){
    int used=0;
    for(int k=0;k<count;k+=8){
        auto bits=_mm256_loadu_ps(x+k);
        for(int r=1;r<6;r++)bits=_mm256_or_ps(bits,_mm256_loadu_ps(x+r*pitch+k));
        // Ignore the sign bit of both +0 and -0. Keep subnormals even
        // when the caller uses denormals-are-zero.
        auto magnitude=_mm256_slli_epi32(_mm256_castps_si256(bits),1);
        int zero=_mm256_movemask_ps(_mm256_castsi256_ps(
            _mm256_cmpeq_epi32(magnitude,_mm256_setzero_si256())));
        for(int d=0;d<8;d++)if(!(zero&(1<<d))){
            auto& a=active[used++];
            a.index=k+d;
            for(int r=0;r<6;r++)a.value[r]=x[r*pitch+k+d];
        }
    }
    return used;
}

static void sparse6(const ActiveChannel* active,int count,const float* w,
                    float* dst,int full_k,int n,bool first){
    __m256 lo[6],hi[6];
    for(int r=0;r<6;r++){
        lo[r]=first?_mm256_setzero_ps():_mm256_loadu_ps(dst+r*n);
        hi[r]=first?_mm256_setzero_ps():_mm256_loadu_ps(dst+r*n+8);
    }
    for(int i=0;i<count;i++){
        const auto a=w+active[i].index*8;
        auto left=_mm256_loadu_ps(a),right=_mm256_loadu_ps(a+8*full_k);
        for(int r=0;r<6;r++){
            auto v=_mm256_broadcast_ss(active[i].value+r);
            lo[r]=accumulate8(lo[r],v,left);
            hi[r]=accumulate8(hi[r],v,right);
        }
    }
    for(int r=0;r<6;r++){
        _mm256_storeu_ps(dst+r*n,lo[r]);
        _mm256_storeu_ps(dst+r*n+8,hi[r]);
    }
}

void avx_det_project(const float* x,const float* weights,float* dst,
                     int rows,int channels,int full_k,int offset,int n){
    constexpr int step=128,groups=6;
    ActiveChannel active[groups][step];
    int used[groups];
    int m=0;
    while(m+6<=rows){
        const int blocks=std::min(groups,(rows-m)/6);
        for(int k=0;k<channels;k+=step){
            const int width=std::min(step,channels-k);
            for(int g=0;g<blocks;g++)
                used[g]=compact6(x+(m+6*g)*channels+k,channels,width,active[g]);
            // Reuse each pair of Kx8 weight panels across multiple tiles.
            for(int j=0;j<n;j+=16){
                auto w=weights+j*full_k+(offset+k)*8;
                for(int g=0;g<blocks;g++){
                    auto out=dst+(m+6*g)*n+j;
                    const int count=used[g];
                    if(count*4<=width*3){
                        if(count || offset+k==0)sparse6(active[g],count,w,out,full_k,n,offset+k==0);
                    }else{
                        auto src=x+(m+6*g)*channels+k;
                        slice_tile<6>(src,w,out,width,channels,full_k,n,offset+k==0);
                    }
                }
            }
        }
        m+=blocks*6;
    }
    if(m<rows)project<true>(x+m*channels,weights,dst+m*n,rows-m,channels,full_k,offset,n,n);
}

void avx_project_slice(const float* x,const float* weights,float* dst,
                       int rows,int channels,int full_k,int offset,int n){
    project<false>(x,weights,dst,rows,channels,full_k,offset,n,n);
}
#ifdef LWOCR_DET_FLAT_RUNS
// Long constant regions occur in square DET padding. Compare both the
// source and the previous channel slices before writing any partial sums.
void avx_det_slice(const float* x,const float* weights,float* dst,int rows,
                   int channels,int full_k,int offset,int n,bool sparse){
    auto run=sparse?avx_det_project:avx_project_slice;
    auto compute=[&](int first,int count){
        run(x+first*channels,weights,dst+first*n,count,channels,full_k,offset,n);
    };
    auto flat=[&](int i){
        auto src=x+i*channels;
        auto out=dst+i*n;
        return !std::memcmp(src,src+channels,6*channels*sizeof(float)) &&
            (!offset || !std::memcmp(out,out+n,6*n*sizeof(float)));
    };
    int first=0;
    for(int i=0;i+12<rows;){
        if(!flat(i)){i+=6;continue;}
        int end=i+6;
        while(end+6<rows && flat(end))end+=6;
        if(end-i>=12){
            compute(first,i+6-first);
            for(int j=i+6;j<end;j++)
                std::copy_n(dst+i*n,n,dst+j*n);
            first=end;
        }
        i=end;
    }
    if(first<rows)compute(first,rows-first);
}

#endif
#ifdef LWOCR_DET_BLOCKED
void avx_project_panel(const float* x,const float* weights,float* dst,
                       int rows,int channels,int full_k,int offset,int n,int columns){
    project<true>(x,weights,dst,rows,channels,full_k,offset,n,columns);
}
#endif
// Two existing Kx8 panels share each input broadcast across 16 outputs.
template<bool Normalize>
static void six(const float* p,const float* w,float* dst,int k,int n,
                const float* mean,const float* scale,const float* bias,bool relu){
    for(int j=0;j<n;j+=16){
        __m256 lo[6],hi[6];
        for(int r=0;r<6;r++)lo[r]=hi[r]=_mm256_setzero_ps();
        auto a=w+j*k;
        auto b=a+8*k;
        for(int i=0;i<k;i++,a+=8,b+=8){
            auto left=_mm256_loadu_ps(a),right=_mm256_loadu_ps(b);
            for(int r=0;r<6;r++){
                auto x=_mm256_broadcast_ss(p+r*k+i);
                lo[r]=accumulate8(lo[r],x,left);
                hi[r]=accumulate8(hi[r],x,right);
            }
        }
        if constexpr(Normalize){
            auto apply=[&](__m256 v,int index){
                v=_mm256_sub_ps(v,_mm256_loadu_ps(mean+index));
                v=accumulate8(_mm256_loadu_ps(bias+index),v,_mm256_loadu_ps(scale+index));
                return relu?_mm256_max_ps(_mm256_setzero_ps(),v):v;
            };
            for(int r=0;r<6;r++){
                lo[r]=apply(lo[r],j);
                hi[r]=apply(hi[r],j+8);
            }
        }
        for(int r=0;r<6;r++){
            _mm256_storeu_ps(dst+r*n+j,lo[r]);
            _mm256_storeu_ps(dst+r*n+j+8,hi[r]);
        }
    }
}
void avx_sixteen(const float* p,const float* w,float* dst,int k,int n){
    six<false>(p,w,dst,k,n,nullptr,nullptr,nullptr,false);
}
void avx_sixteen_bn(const float* p,const float* w,float* dst,int k,int n,
                    const float* mean,const float* scale,const float* bias,bool relu){
    six<true>(p,w,dst,k,n,mean,scale,bias,relu);
}
// Keep the original input accumulation order. Reuse each weight for eight tokens.
template<int R> static void kernel(const float* p,const float* w,float* dst,int k,int n){
    for(int j=0;j<n;j+=8){
        __m256 sum[R];
        for(int r=0;r<R;r++)sum[r]=_mm256_setzero_ps();
        auto f=w+j*k;
        for(int i=0;i<k;i++,f+=8){
            auto v=_mm256_loadu_ps(f);
            for(int r=0;r<R;r++)
                sum[r]=accumulate8(sum[r],v,_mm256_broadcast_ss(p+r*k+i));
        }
        for(int r=0;r<R;r++)_mm256_storeu_ps(dst+r*n+j,sum[r]);
    }
}
// A single AR step uses the same Kx8 packed weight panels as the visual encoder.
void avx_token(const float* x,const float* w,float* dst,int k,int n){
    int j=0;
    for(;j+32<=n;j+=32){
        __m256 s[4]{};
        for(int i=0;i<k;i++){
            auto v=_mm256_broadcast_ss(x+i);
            for(int a=0;a<4;a++)
                s[a]=accumulate8(s[a],v,_mm256_loadu_ps(w+(j+a*8)*k+i*8));
        }
        for(int a=0;a<4;a++)_mm256_storeu_ps(dst+j+a*8,s[a]);
    }
    if(j<n)kernel<1>(x,w+j*k,dst+j,k,n-j);
}
void avx_rows(const float* p,const float* w,float* dst,int k,int n,int rows){
    if(rows==8)kernel<8>(p,w,dst,k,n);
    else kernel<4>(p,w,dst,k,n);
}
}
#endif
