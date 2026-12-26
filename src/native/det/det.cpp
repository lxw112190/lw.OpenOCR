#include "tile.h"
#include "det.h"
#ifdef LWOCR_ENABLE_VULKAN
#include "graph.h"
#endif
#include "det_schema.inc"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <tuple>


namespace lw::det {
Detector::Detector(const Path& dir,std::shared_ptr<CpuPool> scheduler,CpuPolicy policy)
    :pool(std::move(scheduler)),cpu(policy){
    Weights weights(dir/"model.safetensors");
    auto schema=Json::parse(det_schema);
    if(std::filesystem::file_size(dir/"config.json")>65536 ||
       Json::parse(std::ifstream(dir/"config.json"))!=schema.at("config"))
        throw std::runtime_error("unsupported detector config");
    for(auto& [name,t]:schema.at("weights").items()){
        auto v=weights.require(name);
        if(v.shape!=t[1].get<std::vector<size_t>>() || v.f32!=(t[0]=="F32"))
            throw std::runtime_error("wrong detector tensor "+name);
        if(name=="basis"){basis=v.copy_f32();continue;}
        if(!cpu.supported() || !v.f32 || name.compare(0,6,"model.")!=0)continue;
        auto key=name.substr(6);
        auto a=v.copy_f32();
        if(v.shape.size()!=4){
            params.emplace(key,std::move(a));
            continue;
        }
        int oc=int(v.shape[0]),ic=int(v.shape[1]),k=int(v.shape[2]);
        if(v.shape[2]!=v.shape[3])throw std::runtime_error("non-square DET kernel");
        Filter filter{oc,ic,k,{}};
        // Only the measured ReLU-heavy DET blocks justify compacting K.
        // A nonfinite weight must still participate even for zero inputs.
        const bool aggregate=key.find(".aggregation.0.conv.")!=std::string::npos;
        const bool project=k==1 && (aggregate || ic==512 || (ic==1024 && oc==192));
        const bool window=k==3 && ic==96 && oc==96;
        filter.sparse=cpu.avx2() && ic%8==0 && oc%16==0 &&
            ((project && oc>=192) || window) &&
            std::all_of(a.begin(),a.end(),[](float v){return std::isfinite(v);});
        if(ic==1){
            if(cpu.avx2() && oc%32==0){
                filter.values.resize(a.size());
                for(int i=0;i<k*k;i++)for(int ch=0;ch<oc;ch++)
                    filter.values[i*oc+ch]=a[ch*k*k+i];
            }else filter.values.swap(a);
        }else{
            // Pack outputs in groups of eight, reducing KY/KX/IC in NHWC order.
            int m=k*k*ic;
            filter.values.resize(((oc+7)&~7)*m);
            for(int o=0;o<oc;o++)for(int i=0;i<m;i++)
                filter.values[o/8*8*m+i*8+o%8]=a[(o*ic+i%ic)*k*k+i/ic];
        }
        filters.emplace(key,std::move(filter));
    }
    if(!cpu.supported())gpu_weights.emplace(std::move(weights));
    else{
        // The two scalar score heads consume identical 3x3 patches.
        // Pack their weights into adjacent lanes of one output panel.
        auto& dense=filters.at("bbox_head.out_conv_cls_dense.weight");
        const auto& sparse=filters.at("bbox_head.out_conv_cls_sparse.weight");
        if(dense.oc!=1 || sparse.oc!=1 || dense.values.size()!=sparse.values.size())
            throw std::logic_error("DET score head shape");
        for(size_t i=0;i<dense.values.size();i+=8)dense.values[i+1]=sparse.values[i];
        dense.oc=2;
        params.at("bbox_head.out_conv_cls_dense.bias").push_back(
            params.at("bbox_head.out_conv_cls_sparse.bias").at(0));
    }
    for(auto& [key,var]:params){
        const std::string suffix=".running_var";
        if(key.size()<=suffix.size() || key.compare(key.size()-suffix.size(),suffix.size(),suffix))continue;
        auto& scale=params.at(key.substr(0,key.size()-suffix.size())+".weight");
        for(size_t i=0;i<scale.size();i++)scale[i]/=std::sqrt(var.at(i)+1e-5f);
    }
}
namespace {
using V=std::vector<float>;
using S=std::string;
// One detector call owns the slab. Only the caller allocates, before
// publishing a tensor to the pool. Workers write disjoint output ranges.
struct Arena {
    // Simultaneously live stem outputs: 800 x 800 x (32 + 16 + 32).
    static constexpr size_t capacity=800u*800*80;
    std::unique_ptr<float[]> slab;
    struct Span {size_t start,count;};
    std::vector<Span> live;

    struct Return {
        Arena* owner;
        void operator()(float* data) const noexcept {
            if(owner)owner->release(data);
            else delete[] data;
        }
    };
    using Block=std::unique_ptr<float[],Return>;
    Block take(size_t count){
        if(!count)return {nullptr,Return{nullptr}};
        if(!slab)slab.reset(new float[capacity]);
        size_t start=0;
        auto it=live.begin();
        for(;it!=live.end();++it){
            if(count<=it->start-start)break;
            start=it->start+it->count;
        }
        // Reference execution can retain all six layer outputs at once.
        if(count>capacity-start){
            LW_SCOPE("det.overflow","",int(count));
            return {new float[count],Return{nullptr}};
        }
        live.insert(it,{start,count});
        return {slab.get()+start,Return{this}};
    }
    void release(float* data) noexcept {
        auto offset=size_t(data-slab.get());
        auto it=std::find_if(live.begin(),live.end(),[&](Span span){return span.start==offset;});
        if(it==live.end())std::terminate();
        live.erase(it);
    }
};
struct Storage {
    V values;
    size_t count;
    Arena::Block block;
    Storage(size_t size,Arena* pool):values(pool?0:size),count(size),
        block(pool?pool->take(size):Arena::Block{nullptr,Arena::Return{nullptr}}){}
    size_t size() const{return block?count:values.size();}
    float* data(){return block?block.get():values.data();}
    const float* data()const{return block?block.get():values.data();}
    float& operator[](size_t i){return data()[i];}
    const float& operator[](size_t i)const{return data()[i];}
};
struct T {
    int n,c;
    Storage a;
    T(int n,int c,Arena* pool=nullptr):n(n),c(c),a(size_t(n)*n*c,pool){}
    const float* at(int y,int x)const{return &a[(y*n+x)*c];}
    float get(int y,int x,int k)const{return unsigned(y)<unsigned(n)&&unsigned(x)<unsigned(n)?at(y,x)[k]:0;}
};
struct Tap {int start;std::vector<int> w;};
std::vector<Tap> taps(int src,int dst){
    std::vector<Tap> out(dst);
    double step=double(src)/dst, radius=std::max(step,1.);
    for(int i=0;i<dst;i++){
        auto& t=out[i];
        double mid=(i+.5)*step;
        t.start=std::max(0,int(mid-radius+.5));
        int end=std::min(src,int(mid+radius+.5));
        auto weight=[&](int k){return std::max(0.,1-std::abs((k-mid+.5)/radius));};
        double sum=0;
        for(int k=t.start;k<end;k++)sum+=weight(k);
        for(int k=t.start;k<end;k++)t.w.push_back(int(weight(k)/sum*(1<<22)+.5));
    }
    return out;
}
T prepare(const rec::Crop& a,int h,int w){
    LW_SCOPE("det.resize");
    auto xs=taps(a.w,w),ys=taps(a.h,h);
    T t(1600,3);
    // Consecutive output rows reuse horizontally resampled source lines.
    // Round each pass independently, as in the reference image transform.
    std::vector<int64_t> row(3*w);
    std::array<std::vector<int>,2> cache{std::vector<int>(3*w),std::vector<int>(3*w)};
    int cached[2]={-1,-1};
    auto horizontal=[&](int iy) -> const std::vector<int>& {
        auto& dst=cache[iy%2];
        if(cached[iy%2]==iy)return dst;
        const auto* src=a.data+size_t(iy)*a.stride;
        bool gray=a.format==rec::Format::Gray;
        bool bgr=a.format==rec::Format::BGR;
        for(int x=0;x<w;x++){
            auto& filter=xs[x];
            auto* p=src+filter.start*(gray?1:3);
            int64_t r=1<<21,g=r,b=r;
            for(int64_t weight:filter.w){
                r+=p[0]*weight;
                if(!gray){
                    g+=p[1]*weight;
                    b+=p[2]*weight;
                }
                p+=gray?1:3;
            }
            dst[3*x]=int((bgr?b:r)>>22);
            dst[3*x+1]=int((gray?r:g)>>22);
            dst[3*x+2]=int((gray||bgr?r:b)>>22);
        }
        cached[iy%2]=iy;
        return dst;
    };
    for(int y=0;y<h;y++){
        std::fill(row.begin(),row.end(),1<<21);
        int iy=ys[y].start;
        for(int64_t wy:ys[y].w){
            auto& src=horizontal(iy++);
            for(int j=0;j<3*w;j++)row[j]+=src[j]*wy;
        }
        float* dst=t.a.data()+y*4800;
        for(int j=0;j<3*w;j+=3){
            dst[j]=(float(row[j]>>22)-123.675f)/58.395f;
            dst[j+1]=(float(row[j+1]>>22)-116.28f)/57.12f;
            dst[j+2]=(float(row[j+2]>>22)-103.53f)/57.375f;
        }
    }
    return t;
}
#ifdef LWOCR_ENABLE_VULKAN
// The upload contains the exact CPU filter and normalization
// table, followed by tight source rows. Bound both upload and tap count.
gpu::V detect_gpu(gpu::Graph& graph,const rec::Crop& img,int h,int w){
    auto fallback=[&]{return graph.detect(prepare(img,h,w).a.values,h,w);};
    const int channels=img.format==rec::Format::Gray?1:3;
    const size_t stride=size_t(img.w)*channels;
    const size_t pixels=(stride*img.h+3)/4;
    if(pixels>=gpu::Device::stagingWords || img.h>8192 || img.w>8192)return fallback();
    auto xs=taps(img.w,w),ys=taps(img.h,h);
    size_t header=3*(w+h)+3*256;
    for(const auto* axis:{&xs,&ys})for(const auto& t:*axis){
        if(t.w.empty() || t.w.size()>16)return fallback();
        header+=t.w.size();
    }
    if(header+pixels>gpu::Device::stagingWords)return fallback();
    std::vector<uint32_t> data(header);
    size_t cursor=0,weights=3*(w+h)+3*256;
    for(const auto* axis:{&xs,&ys})for(const auto& t:*axis){
        data[cursor++]=uint32_t(t.start);
        data[cursor++]=uint32_t(weights);
        data[cursor++]=uint32_t(t.w.size());
        for(int weight:t.w)data[weights++]=uint32_t(weight);
    }
    for(int i=0;i<256;i++){
        float rgb[]={(i-123.675f)/58.395f,(i-116.28f)/57.12f,(i-103.53f)/57.375f};
        std::memcpy(data.data()+cursor,rgb,sizeof(rgb));
        cursor+=3;
    }
    return graph.detectPacked(data,h,w,img);
}
#endif
float sigmoid(float x){return 1.f/(1.f+std::exp(-x));}
// A deformable group shares one grid location and mask for all its channels.
void sample_group(const T& t,float y,float x,float mask,int start,int count,float* dst,[[maybe_unused]] bool wide){
    if(!(x>-1&&x<t.n&&y>-1&&y<t.n)){
        std::fill_n(dst,count,0.f);
        return;
    }
    int i=int(std::floor(y)),j=int(std::floor(x));
    float u=x-j,v=y-i;
    if(i>=0 && j>=0 && i+1<t.n && j+1<t.n){
        auto a=t.at(i,j)+start,b=t.at(i,j+1)+start;
        auto c=t.at(i+1,j)+start,d=t.at(i+1,j+1)+start;
#if defined(_M_X64) || defined(__x86_64__)
        if(wide && count%8==0)return rec::avx_sample(a,c,dst,t.c,count,u,v,mask);
#endif
        for(int k=0;k<count;k++)
            dst[k]=((1-v)*((1-u)*a[k]+u*b[k])+v*((1-u)*c[k]+u*d[k]))*mask;
    }else{
        for(int k=0;k<count;k++){
            int ch=start+k;
            dst[k]=((1-v)*((1-u)*t.get(i,j,ch)+u*t.get(i,j+1,ch))
                      +v*((1-u)*t.get(i+1,j,ch)+u*t.get(i+1,j+1,ch)))*mask;
        }
    }
}
struct Net {
    const Detector& det;
    CpuPolicy cpu;
    mutable Arena arena{};
    template<class F> void ranges(int count,F fn) const {
        det.pool->run(count,[&](int lane,int lanes){
            fn(count*lane/lanes,count*(lane+1)/lanes);
        });
    }
    const V& get(const S& key)const{return det.params.at(key);}
    struct Normalization {
        const float *mean,*scale,*bias;
        bool relu;
    };
#if defined(LWOCR_STREAM_DET) && (defined(_M_X64) || defined(__x86_64__))
    // Complete a strip before eviction. The residual can alias dst: the
    // projection and normalization are finished in lane-private memory.
    void pointwise(const T& input,T& out,const Detector::Filter& f,
                   const Normalization* norm,const float* residual)const{
        static constexpr int strip=48,panel=128;
        const int rows=input.n*input.n,ic=f.ic,oc=f.oc;
        const int panels=(oc+panel-1)/panel;
        const int jobs=((rows+strip-1)/strip)*panels;
        std::atomic<int> next{0};
        det.pool->run(jobs,[&](int,int){
            alignas(32) float buf[strip*panel];
            for(;;){
                const int job=next.fetch_add(1,std::memory_order_relaxed);
                if(job>=jobs)break;
                const int begin=(job/panels)*strip,col=(job%panels)*panel;
                int count=std::min(strip,rows-begin),width=std::min(panel,oc-col);
                auto src=input.a.data()+begin*ic;
                // Compare complete FP32 rows, never a hash or approximate value.
                const bool flat=count>1 && !std::memcmp(src,src+(count-1)*ic,ic*sizeof(float))
                    && !std::memcmp(src,src+ic,size_t(count-1)*ic*sizeof(float));
                int m=flat?1:count;
                rec::avx_project_panel(src,f.values.data()+col*ic,buf,m,ic,ic,0,width,width);
                if(norm)rec::avx_bn(buf,norm->mean+col,norm->scale+col,norm->bias+col,m,width,norm->relu);
                for(int i=0;i<count;i++){
                    int index=(begin+i)*oc+col;
                    auto dst=out.a.data()+index;
                    auto row=buf+(flat?0:i*width);
                    if(residual){
                        for(int j=0;j<width;j++)dst[j]=row[j]+residual[index+j];
                    }else std::copy_n(row,width,dst);
                }
            }
        });
    }
#endif
    T conv(const T& x,const S& name,int stride=1,const T* offset=nullptr,
           const std::vector<const T*>* sources=nullptr,[[maybe_unused]] const Normalization* norm=nullptr)const{
        LW_SCOPE(offset?"dcn":"conv",name.c_str(),x.n/stride,x.c,stride);
        const auto& filter=det.filters.at(name+".weight");
        int oc=filter.oc,ic=filter.ic,k=filter.k,pad=(k-1)/2;
        const auto& a=filter.values;
        T out(x.n/stride,oc,&arena);
        if(ic==1){
            if(oc!=x.c)throw std::runtime_error("depthwise");
#if defined(_M_X64) || defined(__x86_64__)
            if(oc%32==0 && cpu.avx2()){
                ranges(out.n,[&](int begin,int end){
                    rec::avx_depthwise(x.a.data(),a.data(),out.a.data(),x.n,out.n,
                                       oc,k,stride,begin,end);
                });
                return out;
            }
#endif
            ranges(out.n,[&](int begin,int end){
            for(int y=begin;y<end;y++)for(int j=0;j<out.n;j++)for(int c=0;c<oc;c++){
                float sum=0;
                for(int i=0;i<k*k;i++)sum+=a[c*k*k+i]*x.get(y*stride+i/k-pad,j*stride+i%k-pad,c);
                out.a[(y*out.n+j)*oc+c]=sum;
            }
            });
            return out;
        }
        int input_channels=x.c;
        if(sources){
            input_channels=0;
            for(auto src:*sources){
                if(src->n!=x.n)throw std::logic_error("concat shape");
                input_channels+=src->c;
            }
        }
        if(ic!=input_channels)throw std::runtime_error(name);
        int m=k*k*ic,n=(oc+7)&~7;
        const auto& pack=a;
        const bool wide=cpu.avx2();
        int tile=wide && (out.n*out.n)%8==0?8:4;
#if defined(LWOCR_STREAM_DET) && (defined(_M_X64) || defined(__x86_64__))
        if(wide && !sources && !offset && stride==1 && k==1 && oc%16==0 && ic*oc>=32768){
            pointwise(x,out,filter,norm,nullptr);
            return out;
        }
#endif
        const int tiles=out.n*out.n/tile;
#ifdef LWOCR_DET_BLOCKED
        // Claim whole groups of 24 pixels so the six-row kernel still
        // handles every full group. Keep patch storage private to the lane.
        const int lanes=det.pool->size();
        const bool balance=wide && lanes>1 && tiles>=lanes*48 && k>1 && !sources;
        const int chunk=std::max(12,tiles/(lanes*12*3)*3);
        std::atomic<int> cursor{0};
#endif
        ranges(tiles,[&](int begin,int end){
        const bool direct=k==1 && !sources && stride==1;
#if defined(_M_X64) || defined(__x86_64__)
        if(direct && wide && n==oc && n%16==0 && ic*n>=131072){
            auto dst=out.a.data()+begin*tile*n;
            int count=(end-begin)*tile;
#ifdef LWOCR_DET_FLAT_RUNS
            rec::avx_det_slice(x.a.data()+begin*tile*ic,pack.data(),dst,count,ic,ic,0,n,filter.sparse);
#else
            auto project=filter.sparse
                ?rec::avx_det_project:rec::avx_project_slice;
            project(x.a.data()+begin*tile*ic,pack.data(),dst,count,ic,ic,0,n);
#endif
            if(norm)rec::avx_bn(dst,norm->mean,norm->scale,norm->bias,count,oc,norm->relu);
            return;
        }
#endif
        V patch(direct?0:tile*m),dst(n==oc?0:tile*n);
#ifdef LWOCR_DET_BLOCKED
        for(;;){
            if(balance){
                begin=cursor.fetch_add(chunk,std::memory_order_relaxed);
                if(begin>=tiles)break;
                end=std::min(begin+chunk,tiles);
            }
#endif
        // A 24-row group replaces three 8-row tiles with four 6-row tiles.
#ifdef LWOCR_TRACE
        int checked=0,reused=0;
#endif
        int limit=end*tile;
        int split=begin*tile;
        if(tile==8 && n%16==0)split+=(limit-split)/24*24;
        for(int r=begin*tile;r<limit;){
            int rows=r<split?6:tile;
            // Reuse the preceding normalized output only within this lane.
            // A shift by one stride must match across the entire receptive
            // field of every window. Avoid borders, deformable and concat ops.
#ifndef LWOCR_DISABLE_WINDOW_REUSE
            if(wide && !sources && !offset && k>1 && r>begin*tile){
                int y=r/out.n*stride-pad,left=(r%out.n-1)*stride-pad;
                int span=(rows-1)*stride+k;
                if(left>=0 && left+stride+span<=x.n && y>=0 && y+k<=x.n){
#ifdef LWOCR_TRACE
                    checked+=rows;
#endif
                    int dy=0;
                    for(;dy<k;dy++){
                        auto src=x.at(y+dy,left);
                        if(std::memcmp(src,src+stride*ic,size_t(span)*ic*sizeof(float)))break;
                    }
                    if(dy==k){
#ifdef LWOCR_TRACE
                        reused+=rows;
#endif
                        auto prev=out.a.data()+(r-1)*oc;
                        for(int l=1;l<=rows;l++)std::copy_n(prev,oc,prev+l*oc);
                        r+=rows;
                        continue;
                    }
                }
            }
#endif
            if(!direct)for(int l=0;l<rows;l++){
                int y=(r+l)/out.n,j=(r+l)%out.n;
                // Contiguous NHWC interior windows need one copy per scanline.
                if(!offset && !sources && k>1 && y*stride>=pad && j*stride>=pad &&
                   y*stride-pad+k<=x.n && j*stride-pad+k<=x.n){
                    for(int dy=0;dy<k;dy++)
                        std::copy_n(x.at(y*stride+dy-pad,j*stride-pad),k*ic,
                                    patch.data()+l*m+dy*k*ic);
                    continue;
                }
                for(int t=0;t<k*k;t++){
                    int iy=y*stride+t/k-pad,ix=j*stride+t%k-pad;
                    float* p=&patch[l*m+t*ic];
                    if(offset){
                        auto d=offset->at(y,j);
                        for(int g=0;g<2;g++){
                            int pos=g*9+t;
                            auto grid=[&](float z){return (((z+.5f)*2/x.n-1)+1)*x.n*.5f-.5f;};
                            float sy=grid(iy+d[2*pos]),sx=grid(ix+d[2*pos+1]),mask=sigmoid(d[36+pos]);
                            sample_group(x,sy,sx,mask,g*ic/2,ic/2,p+g*ic/2,wide);
                        }
                    }else if(iy<0||ix<0||iy>=x.n||ix>=x.n)std::fill_n(p,ic,0.f);
                    else if(sources){
                        for(auto src:*sources){
                            std::copy_n(src->at(iy,ix),src->c,p);
                            p+=src->c;
                        }
                    }else std::copy_n(x.at(iy,ix),ic,p);
                }
            }
            const float* input=direct?&x.a[r*ic]:patch.data();
            float* output=n==oc?&out.a[r*oc]:dst.data();
#if defined(_M_X64) || defined(__x86_64__)
#ifdef LWOCR_FAST_FP32
            if(rows==6 && norm && n==oc){
                rec::avx_sixteen_bn(input,pack.data(),output,m,n,norm->mean,norm->scale,norm->bias,norm->relu);
                r+=rows;
                continue;
            }
#endif
            if(rows==6 && k==3 && filter.sparse)rec::avx_det_project(input,pack.data(),output,6,m,m,0,n);
            else if(rows==6)rec::avx_sixteen(input,pack.data(),output,m,n);
            else if(rows==8)rec::avx_rows(input,pack.data(),output,m,n,8);
            else
#endif
            rec::dot4(cpu,input,pack.data(),output,m,n);
            if(n!=oc)for(int l=0;l<rows;l++)std::copy_n(&dst[l*n],oc,&out.a[(r+l)*oc]);
#if defined(_M_X64) || defined(__x86_64__)
            if(norm)rec::avx_bn(output,norm->mean,norm->scale,norm->bias,rows,oc,norm->relu);
#endif
            r+=rows;
        }
#ifdef LWOCR_TRACE
        if(checked){LW_SCOPE("det.windows",name.c_str(),checked,reused,limit-begin*tile);}
#endif
#ifdef LWOCR_DET_BLOCKED
            if(!balance)break;
        }
#endif
        });
        return out;
    }
    T bn(T x,const S& name,bool relu=true)const{
        LW_SCOPE("bn",name.c_str());
        const auto& m=get(name+".running_mean");
        const auto& a=get(name+".weight");
        const auto& b=get(name+".bias");
        ranges(x.n,[&](int begin,int end){
#if defined(_M_X64) || defined(__x86_64__)
          if(cpu.avx2() && x.c%8==0){
              rec::avx_bn(x.a.data()+begin*x.n*x.c,m.data(),a.data(),b.data(),(end-begin)*x.n,x.c,relu);
              return;
          }
#endif
          for(int i=begin*x.n*x.c;i<end*x.n*x.c;i+=x.c)for(int c=0;c<x.c;c++){
            float z=(x.a[i+c]-m[c])*a[c]+b[c];
            x.a[i+c]=relu?std::max(z,0.f):z;
          }
        });
        return x;
    }
    T block(const T& x,const S& name,int stride=1,bool relu=true)const{
#if defined(_M_X64) || defined(__x86_64__)
        if(cpu.avx2()){
            const auto& filter=det.filters.at(name+".conv.weight");
            if(filter.ic!=1 && filter.oc%8==0){
                const Normalization norm{get(name+".bn.running_mean").data(),
                    get(name+".bn.weight").data(),get(name+".bn.bias").data(),relu};
                return conv(x,name+".conv",stride,nullptr,nullptr,&norm);
            }
        }
#endif
        return bn(conv(x,name+".conv",stride),name+".bn",relu);
    }
    T bias(const T& x,const S& name,bool relu=false)const{
        LW_SCOPE("bias",name.c_str());
        auto z=conv(x,name);
        const auto& b=get(name+".bias");
        ranges(z.n,[&](int begin,int end){
            for(int i=begin*z.n*z.c;i<end*z.n*z.c;i+=z.c)for(int c=0;c<z.c;c++){
                float t=z.a[i+c]+b[c];
                z.a[i+c]=relu?std::max(t,0.f):t;
            }
        });
        return z;
    }
    void add(T& x,const T& y)const{
        LW_SCOPE("det.residual");
        auto dst=x.a.data();
        auto src=y.a.data();
        ranges(x.n,[&](int first,int last){
            for(int i=first*x.n*x.c;i<last*x.n*x.c;i++)dst[i]+=src[i];
        });
    }
    void pool2(T& x)const{
        LW_SCOPE("det.pool2");
#if defined(_M_X64) || defined(__x86_64__)
        if(cpu.avx2()){
            // Save only the first row of each adjacent stripe before
            // workers start replacing their own rows in place.
            const int lanes=std::min(x.n,det.pool->size());
            const int pitch=x.n*32;
            V halo((lanes-1)*pitch);
            for(int lane=1;lane<lanes;lane++)
                std::copy_n(x.at(x.n*lane/lanes,0),pitch,halo.data()+(lane-1)*pitch);
            det.pool->run(lanes,[&](int lane,int active){
                const int begin=x.n*lane/active,end=x.n*(lane+1)/active;
                for(int y=begin;y<end;y++){
                    auto row=x.a.data()+y*pitch;
                    auto next=y+1<end?row+pitch:lane+1<active?halo.data()+lane*pitch:nullptr;
                    rec::avx_pool2_row(row,next,x.n);
                }
            });
            return;
        }
#endif
        pool2_scalar(x);
    }
    static void pool2_scalar(T& x){
        // Forward 2x2 max only reads this pixel and its unmodified right/lower neighbors.
        for(int y=0;y<x.n;y++)for(int j=0;j<x.n;j++){
            float* dst=x.a.data()+(y*x.n+j)*32;
            if(y+1<x.n && j+1<x.n){
                auto down=x.at(y+1,j);
                for(int c=0;c<32;c++)
                    dst[c]=std::max(std::max(dst[c],down[c]),std::max(dst[c+32],down[c+32]));
            }else{
                for(int c=0;c<32;c++)
                    dst[c]=std::max({dst[c],x.get(y+1,j,c),x.get(y,j+1,c),x.get(y+1,j+1,c)});
            }
        }
    }
    T stem(T x)const{
        S p="backbone.features.stem.stem";
        x=block(x,p+"1",2);
        auto b=block(block(x,p+"2a"),p+"2b");
        pool2(x);
        std::vector<const T*> sources{&x,&b};
        auto reduced=conv(x,p+"3.conv",2,nullptr,&sources);
        x=T(0,0);
        b=T(0,0);
        return block(bn(std::move(reduced),p+"3.bn"),p+"4");
    }
#if defined(_M_X64) || defined(__x86_64__)
    // Consume each dense-block feature map twice: once here and once as
    // the next layer's input. Never build the full channel concatenation.
    T aggregate(const T& x,const S& q,int s,const Detector::Filter& filter)const{
        const S name=q+".aggregation.0.conv";
        T out(x.n,filter.oc,&arena);
        int offset=0;
        auto append=[&](const T& input){
            LW_SCOPE("det.slice",name.c_str(),input.n*input.n,input.c,out.c);
            if(input.n!=out.n || offset+input.c>filter.ic)throw std::logic_error("aggregation shape");
#ifdef LWOCR_DET_BLOCKED
            // Each lane owns a disjoint output rectangle. All channel
            // slices finish in order before the next feature map is computed.
            if(out.c>=256 && det.pool->size()>1){
                const int rows=input.n*input.n;
                const int panels=out.c/16;
                const int stripes=std::min(det.pool->size(),out.c/64);
                constexpr int strip=192;
                const int jobs=((rows+strip-1)/strip)*stripes;
                std::atomic<int> next{0};
                det.pool->run(jobs,[&](int,int){
                    for(;;){
                        const int job=next.fetch_add(1,std::memory_order_relaxed);
                        if(job>=jobs)break;
                        const int begin=job/stripes*strip;
                        const int stripe=job%stripes;
                        const int col=(panels*stripe/stripes)*16;
                        const int limit=(panels*(stripe+1)/stripes)*16;
                        rec::avx_project_panel(input.a.data()+begin*input.c,
                            filter.values.data()+col*filter.ic,out.a.data()+begin*out.c+col,
                            std::min(strip,rows-begin),input.c,filter.ic,offset,out.c,limit-col);
                    }
                });
            }else
#endif
            ranges(input.n*input.n,[&](int begin,int end){
                // The initial downsampled slice has no ReLU. Later
                // residual blocks start with the activated stage output.
#ifdef LWOCR_DET_FLAT_RUNS
                const bool sparse=filter.sparse && input.c%8==0 && (offset || input.c==1024);
                rec::avx_det_slice(input.a.data()+begin*input.c,filter.values.data(),
                    out.a.data()+begin*out.c,end-begin,input.c,filter.ic,offset,out.c,sparse);
#else
                auto project=filter.sparse && input.c%8==0 && (offset || input.c==1024)
                    ?rec::avx_det_project:rec::avx_project_slice;
                project(input.a.data()+begin*input.c,filter.values.data(),
                    out.a.data()+begin*out.c,end-begin,input.c,filter.ic,offset,out.c);
#endif
            });
            offset+=input.c;
        };
        append(x);
        T prev(0,0);
        for(int l=0;l<6;l++){
            S key=q+".layers."+std::to_string(l);
            const T& src=l?prev:x;
            prev=s==2?block(block(src,key+".conv1",1,false),key+".conv2"):block(src,key);
            append(prev);
        }
        if(offset!=filter.ic)throw std::logic_error("incomplete aggregation");
        return out;
    }
#endif
    T reduce(const T& x,const S& q,int s)const{
#if defined(_M_X64) || defined(__x86_64__)
        const auto& filter=det.filters.at(q+".aggregation.0.conv.weight");
        if(cpu.avx2() && filter.k==1 && filter.oc%16==0)
            return aggregate(x,q,s,filter);
#endif
        std::vector<T> layers;
        layers.reserve(6);
        std::vector<const T*> sources{&x};
        for(int l=0;l<6;l++){
            S key=q+".layers."+std::to_string(l);
            auto& src=*sources.back();
            layers.push_back(s==2?block(block(src,key+".conv1",1,false),key+".conv2"):block(src,key));
            sources.push_back(&layers.back());
        }
        return conv(x,q+".aggregation.0.conv",1,nullptr,&sources);
    }
    void expand_add(T& x,const T& y,const S& prefix)const{
#if defined(_M_X64) || defined(__x86_64__)
        const auto& f=det.filters.at(prefix+"expand.weight");
        if(cpu.avx2() && f.k==1 && y.c==f.ic && x.c==f.oc && f.oc%16==0 && x.n==y.n){
            // Normalize a short strip and consume it before writing the next.
            // Materializing the full expansion would cost up to 78 MiB.
            LW_SCOPE("det.expand",prefix.c_str(),x.n*x.n,y.c,x.c);
            auto mean=get(prefix+"bn3.running_mean").data();
            auto scale=get(prefix+"bn3.weight").data();
            auto bias=get(prefix+"bn3.bias").data();
#ifdef LWOCR_STREAM_DET
            const Normalization norm{mean,scale,bias,false};
            pointwise(y,x,f,&norm,x.a.data());
#else
            ranges(x.n*x.n,[&](int begin,int end){
                constexpr int strip=48;
                V tile(strip*x.c);
                for(int i=begin;i<end;i+=strip){
                    int count=std::min(strip,end-i);
                    rec::avx_project_slice(y.a.data()+i*y.c,f.values.data(),tile.data(),
                                           count,y.c,y.c,0,x.c);
                    rec::avx_bn(tile.data(),mean,scale,bias,count,x.c,false);
                    auto dst=x.a.data()+i*x.c;
                    for(int j=0;j<count*x.c;j++)dst[j]+=tile[j];
                }
            });
#endif
            return;
        }
#endif
        add(x,bn(conv(y,prefix+"expand"),prefix+"bn3",false));
    }
    T stage(T x,int s)const{
        S n="stages_"+std::to_string(s),p="backbone.features."+n;
        if(s)x=block(x,p+".downsample",2,false);
        for(int b=0;b<(s==2?3:1);b++){
            S q=p+".blocks."+std::to_string(b);
            auto reduced=reduce(x,q,s);
            if(!b)x=T(0,0);
            reduced=bn(std::move(reduced),q+".aggregation.0.bn");
#if defined(LWOCR_STREAM_DET) && (defined(_M_X64) || defined(__x86_64__))
            if(b && cpu.avx2()){
                const S op=q+".aggregation.1";
                const auto& f=det.filters.at(op+".conv.weight");
                if(f.k==1 && f.ic==reduced.c && f.oc==x.c && f.oc%16==0 && reduced.n==x.n){
                    LW_SCOPE("det.residual_projection",op.c_str(),x.n*x.n,f.ic,f.oc);
                    const Normalization norm{get(op+".bn.running_mean").data(),
                        get(op+".bn.weight").data(),get(op+".bn.bias").data(),true};
                    pointwise(reduced,x,f,&norm,x.a.data());
                    continue;
                }
            }
#endif
            auto y=block(reduced,q+".aggregation.1");
            if(b)add(y,x);
            x=std::move(y);
        }
        if(s){
            LW_SCOPE("det.adapter");
            S a="backbone.dcn_adapters."+n+".";
            auto y=bn(conv(x,a+"reduce"),a+"bn1");
            auto d=bias(y,a+"dcn.conv_offset");
            y=bn(conv(y,a+"dcn",1,&d),a+"bn2");
            expand_add(x,y,a);
        }
        return x;
    }
    // Fixed by det_schema: 100x100x256 -> bilinear 4x -> 3x3, 32 outputs.
    T stream_head(const T& x,int h,int w)const{
        constexpr int side=400,channels=256,oc=32,k=9*channels;
        constexpr int pitch=(side+2)*channels;
        const S name="bbox_head.cls_convs.0.conv";
        const auto& packed=det.filters.at(name+".weight").values;
        const auto& biases=get(name+".bias");
        if(x.n!=100 || x.c!=channels || packed.size()!=oc*k || biases.size()!=oc)
            throw std::logic_error("unexpected DET head shape");
        T out(side,oc,&arena);
        // The score and regression heads each consume the second 3x3
        // feature map. Keep both one-pixel halos, including real values
        // beyond the visible rectangle. Keep the physical stride unchanged.
        const int height=std::min(side,(h+3)/4+2);
        const int width=std::min(side,((w+3)/4+2+11)/12*12);
        if(height<side)std::fill_n(out.a.data()+height*side*oc,(side-height)*side*oc,0.f);
        ranges(height,[&](int begin,int end){
            // Per-worker halo and three rotating rows, including zero side borders.
            V ring(3*pitch),patch(4*k);
            auto fill=[&](int y,float* row){
                if(y<0 || y>=side){
                    std::fill_n(row,pitch,0.f);
                    return;
                }
                float sy=std::clamp(y*.25f-.375f,0.f,99.f);
                int iy=int(sy),y1=std::min(iy+1,99);
                float v=sy-iy;
                for(int j=0;j<std::min(width+1,side);j++){
                    float sx=std::clamp(j*.25f-.375f,0.f,99.f);
                    int ix=int(sx),x1=std::min(ix+1,99);
                    float u=sx-ix;
                    auto a=x.at(iy,ix),b=x.at(iy,x1),c=x.at(y1,ix),d=x.at(y1,x1);
                    float* dst=row+(j+1)*channels;
                    for(int i=0;i<channels;i++)
                        dst[i]=(1-v)*((1-u)*a[i]+u*b[i])+v*((1-u)*c[i]+u*d[i]);
                }
            };
            float* rows[]={ring.data(),ring.data()+pitch,ring.data()+2*pitch};
            fill(begin-1,rows[0]);
            fill(begin,rows[1]);
            for(int y=begin;y<end;y++){
                fill(y+1,rows[2]);
                auto dst=out.a.data()+y*side*oc;
                int j=0;
#if defined(_M_X64) || defined(__x86_64__)
                const bool wide=cpu.avx2();
                if(wide)for(;j+6<=width;j+=6){
                    const float* inputs[]={rows[0]+j*channels,rows[1]+j*channels,rows[2]+j*channels};
                    rec::avx_head6(inputs,packed.data(),dst+j*oc);
                }
#endif
                for(;j<width;j+=4){
                    for(int r=0;r<4;r++)for(int t=0;t<3;t++)
                        std::copy_n(rows[t]+(j+r)*channels,3*channels,patch.data()+r*k+t*3*channels);
                    rec::dot4(cpu,patch.data(),packed.data(),dst+j*oc,k,oc);
                }
                std::fill(dst+width*oc,dst+side*oc,0.f);
                for(int i=0;i<width*oc;i++)dst[i]=std::max(dst[i]+biases[i%oc],0.f);
                std::rotate(rows,rows+1,rows+3);
            }
        });
        return out;
    }
    // Only the top candidates need polygon coefficients. Preserve the
    // original tap/channel reduction order, including zero border taps.
    template<class Candidates>
    V regress(const T& feature,Candidates& candidates)const{
        LW_SCOPE("det.sparse_regression");
        enum : int { channels=32,k=9*channels };
        const auto& weights=det.filters.at("bbox_head.out_conv_reg_sparse.weight");
        const auto& bias=get("bbox_head.out_conv_reg_sparse.bias");
        if(feature.c!=channels || weights.ic!=channels || weights.oc!=14 || weights.k!=3)
            throw std::logic_error("DET regression shape");
        const int count=int(candidates.size());
        V result(size_t((count+3)/4)*4*16);
        if(!count)return result;
        ranges((count+3)/4,[&](int begin,int end){
            alignas(32) float patch[4*k]{};
            for(int block=begin;block<end;block++){
                int first=block*4,rows=std::min(4,count-first);
                for(int r=0;r<rows;r++){
                    int i=candidates[first+r].pixel;
                    for(int t=0;t<9;t++){
                        int y=i/feature.n+t/3-1,x=i%feature.n+t%3-1;
                        auto dst=patch+r*k+t*channels;
                        if(unsigned(y)>=unsigned(feature.n)||unsigned(x)>=unsigned(feature.n))
                            std::fill_n(dst,channels,0.f);
                        else std::copy_n(feature.at(y,x),channels,dst);
                    }
                }
                auto out=result.data()+first*16;
                rec::dot4(cpu,patch,weights.values.data(),out,k,16);
                for(int r=0;r<rows;r++){
                    for(int j=0;j<14;j++)out[r*16+j]+=bias[j];
                    candidates[first+r].coefficients=out+r*16;
                }
            }
        });
        return result;
    }
    T forward(T x,int h,int w)const{
        {
            LW_SCOPE("det.backbone");
            x=stem(std::move(x));
            for(int s=0;s<3;s++)x=stage(std::move(x),s);
        }
        {
            LW_SCOPE("det.neck");
            x=bias(bias(x,"neck.lateral_convs.0.conv"),"neck.fpn_convs.0.conv");
        }
        LW_SCOPE("det.head");
        auto head=stream_head(x,h,w);
        return bias(head,"bbox_head.cls_convs.1.conv",true);
    }
};
struct Box {
    float x=1e20f,y=1e20f,r=-1e20f,b=-1e20f;
    Region region{};
    float area() const{return (r-x)*(b-y);}
    bool overlaps(const Box& o)const{
        float inter=std::max(0.f,std::min(r,o.r)-std::max(x,o.x))*std::max(0.f,std::min(b,o.b)-std::max(y,o.y));
        return inter>.5f*(area()+o.area()-inter);
    }
};
}
std::vector<Region> Detector::detect(const rec::Crop& img)const{
    LW_SCOPE("det");
    rec::plan({img});
    if(img.h<2||img.w<2)return {};
    double scale=1600./std::max(img.h,img.w);
    int h=std::max(1,int(std::nearbyint(scale*img.h))),w=std::max(1,int(std::nearbyint(scale*img.w)));
    Net net{*this,cpu};
    T feature(0,0);
    struct Candidate {float score; int pixel; const float* coefficients;};
    std::vector<Candidate> candidates;
#ifdef LWOCR_ENABLE_VULKAN
    gpu::V records;
    if(graph){
        records=detect_gpu(*graph,img,h,w);
        for(size_t j=1;j<records.size();j+=17){
            float score=sigmoid(records[j+1])*sigmoid(records[j+2]);
            if(score>.2f)candidates.push_back({score,int(records[j]),records.data()+j+3});
        }
    }else
#endif
    {
        feature=net.forward(prepare(img,h,w),h,w);
        auto scores=net.bias(feature,"bbox_head.out_conv_cls_dense");
        for(int y=0;y*4<h;y++)for(int x=0;x*4<w;x++){
            int i=y*400+x;
            float score=sigmoid(scores.a[2*i])*sigmoid(scores.a[2*i+1]);
            if(score>.2f)candidates.push_back({score,i,nullptr});
        }
    }
    // Atomic GPU append order is arbitrary. Preserve raster order for equal scores.
    std::sort(candidates.begin(),candidates.end(),[](auto u,auto v){
        return u.score==v.score?u.pixel<v.pixel:u.score>v.score;
    });
    if(candidates.size()>2000)candidates.resize(2000);
    V regression;
    if(feature.n)regression=net.regress(feature,candidates);
    LW_SCOPE("det.geometry");
    std::vector<Box> kept;
    std::vector<Region> result;
    for(auto [score,i,weights]:candidates){
        Box box;
        auto& z=box.region;
        z.score=score;
        for(int j=0;j<14;j++){
            float x=0,y=0;
            for(int k=0;k<14;k++){
                x+=weights[k]*basis[k*28+2*j];
                y+=weights[k]*basis[k*28+2*j+1];
            }
            if(!std::isfinite(x)||!std::isfinite(y))throw std::runtime_error("invalid polygon");
            x=(x+i%400)*4;y=(y+i/400)*4;
            box.x=std::min(box.x,x);box.y=std::min(box.y,y);
            box.r=std::max(box.r,x);box.b=std::max(box.b,y);
            z.polygon[j]={std::clamp(x,0.f,float(w-1))/(float(w)/img.w),std::clamp(y,0.f,float(h-1))/(float(h)/img.h)};
        }
        if(std::any_of(kept.begin(),kept.end(),[&](const Box& k){return k.overlaps(box);}))continue;
        kept.push_back(box);
        if(box.r-box.x>=4&&box.b-box.y>=4&&corners(z,img.w,img.h))result.push_back(z);
    }
    std::stable_sort(result.begin(),result.end(),[](const Region& a,const Region& b){
        return std::tie(a.quad[0].y,a.quad[0].x)<std::tie(b.quad[0].y,b.quad[0].x);
    });
    return result;
}
}
