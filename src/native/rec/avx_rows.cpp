#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#include <cmath>
namespace lw::rec {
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
                    sums[r]=_mm256_add_ps(sums[r],_mm256_mul_ps(
                        _mm256_loadu_ps(input+8*r),_mm256_loadu_ps(w+8*r)));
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
                    sums[r]=_mm256_add_ps(sums[r],_mm256_mul_ps(
                        _mm256_loadu_ps(input+8*r),_mm256_loadu_ps(tap+8*r)));
            }
            for(int r=0;r<4;r++)
                _mm256_storeu_ps(z+(y*width+j)*c+k+8*r,
                    _mm256_add_ps(sums[r],_mm256_loadu_ps(b+k+8*r)));
        }
    }
}
// Eight queries per block. Keep exp and the FP64 sum in the original order.
void avx_attention8(float* dots,const float* values,float* dst,int n,int stride){
    const auto divisor=_mm256_set1_ps(std::sqrt(32.f));
    for(int r=0;r<8;r++){
        float* row=dots+r*n;
        auto high=_mm256_set1_ps(-INFINITY);
        for(int j=0;j<n;j+=8){
            auto x=_mm256_div_ps(_mm256_loadu_ps(row+j),divisor);
            _mm256_storeu_ps(row+j,x);
            high=_mm256_max_ps(high,x);
        }
        float peaks[8];
        _mm256_storeu_ps(peaks,high);
        float peak=peaks[0];
        for(int j=1;j<8;j++)if(peaks[j]>peak)peak=peaks[j];
        double total=0;
        for(int j=0;j<n;j++)total+=(row[j]=std::exp(row[j]-peak));
        const auto scale=_mm256_set1_pd(total);
        for(int j=0;j<n;j+=4){
            auto v=_mm256_cvtps_pd(_mm_loadu_ps(row+j));
            _mm_storeu_ps(row+j,_mm256_cvtpd_ps(_mm256_div_pd(v,scale)));
        }
    }
    // Reuse the same value vector for four queries, preserving key order.
    for(int r=0;r<8;r+=4)for(int d=0;d<32;d+=16){
        __m256 a[4]{},b[4]{};
        for(int i=0;i<n;i++){
            auto lo=_mm256_loadu_ps(values+i*32+d);
            auto hi=_mm256_loadu_ps(values+i*32+d+8);
            for(int q=0;q<4;q++){
                auto p=_mm256_broadcast_ss(dots+(r+q)*n+i);
                a[q]=_mm256_add_ps(a[q],_mm256_mul_ps(p,lo));
                b[q]=_mm256_add_ps(b[q],_mm256_mul_ps(p,hi));
            }
        }
        for(int q=0;q<4;q++){
            _mm256_storeu_ps(dst+(r+q)*stride+d,a[q]);
            _mm256_storeu_ps(dst+(r+q)*stride+d+8,b[q]);
        }
    }
}

void avx_bn(float* x,const float* mean,const float* scale,const float* bias,
            int pixels,int channels,bool relu){
    for(int i=0;i<pixels;i++,x+=channels)for(int j=0;j<channels;j+=8){
        auto z=_mm256_sub_ps(_mm256_loadu_ps(x+j),_mm256_loadu_ps(mean+j));
        z=_mm256_add_ps(_mm256_mul_ps(z,_mm256_loadu_ps(scale+j)),_mm256_loadu_ps(bias+j));
        if(relu)z=_mm256_max_ps(_mm256_setzero_ps(),z);
        _mm256_storeu_ps(x+j,z);
    }
}
// Six adjacent 3x3 windows, 256 channels. Read the padded rows directly.
void avx_head6(const float* const* rows,const float* weights,float* dst){
    constexpr int k=9*256;
    for(int j=0;j<32;j+=16){
        __m256 lo[6]{},hi[6]{};
        auto a=weights+j*k;
        auto b=a+8*k;
        for(int y=0;y<3;y++){
            auto p=rows[y];
            for(int i=0;i<3*256;i++,a+=8,b+=8){
                auto left=_mm256_loadu_ps(a),right=_mm256_loadu_ps(b);
                for(int r=0;r<6;r++){
                    auto x=_mm256_broadcast_ss(p+r*256+i);
                    lo[r]=_mm256_add_ps(lo[r],_mm256_mul_ps(x,left));
                    hi[r]=_mm256_add_ps(hi[r],_mm256_mul_ps(x,right));
                }
            }
        }
        for(int r=0;r<6;r++){
            _mm256_storeu_ps(dst+r*32+j,lo[r]);
            _mm256_storeu_ps(dst+r*32+j+8,hi[r]);
        }
    }
}
// Two existing Kx8 panels share each input broadcast across 16 outputs.
void avx_sixteen(const float* p,const float* w,float* dst,int k,int n){
    for(int j=0;j<n;j+=16){
        __m256 lo[6]{},hi[6]{};
        auto a=w+j*k;
        auto b=a+8*k;
        for(int i=0;i<k;i++,a+=8,b+=8){
            auto left=_mm256_loadu_ps(a),right=_mm256_loadu_ps(b);
            for(int r=0;r<6;r++){
                auto x=_mm256_broadcast_ss(p+r*k+i);
                lo[r]=_mm256_add_ps(lo[r],_mm256_mul_ps(x,left));
                hi[r]=_mm256_add_ps(hi[r],_mm256_mul_ps(x,right));
            }
        }
        for(int r=0;r<6;r++){
            _mm256_storeu_ps(dst+r*n+j,lo[r]);
            _mm256_storeu_ps(dst+r*n+j+8,hi[r]);
        }
    }
}
// Keep the original input accumulation order. Reuse each weight for eight tokens.
template<int R> static void kernel(const float* p,const float* w,float* dst,int k,int n){
    for(int j=0;j<n;j+=8){
        __m256 sum[R]{};
        auto f=w+j*k;
        for(int i=0;i<k;i++,f+=8){
            auto v=_mm256_loadu_ps(f);
            for(int r=0;r<R;r++)
                sum[r]=_mm256_add_ps(sum[r],_mm256_mul_ps(v,_mm256_broadcast_ss(p+r*k+i)));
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
                s[a]=_mm256_add_ps(s[a],_mm256_mul_ps(v,_mm256_loadu_ps(w+(j+a*8)*k+i*8)));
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
