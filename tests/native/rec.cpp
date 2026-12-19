#include "decode.h"
#include "det.h"
#include "tile.h"
#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstring>
#include <thread>
#include <stdexcept>
#include <fstream>
#include <iostream>
using namespace lw::rec;

static void save(std::string name,const std::vector<float>& data) {
    std::ofstream out(name,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(float));
}

static_assert(!lw::select_cpu(LWOCR_ISA_AVX2,{true,false}).supported());
static_assert(lw::select_cpu(LWOCR_ISA_AUTO,{true,false}).isa==LWOCR_ISA_SSE2);
static_assert(!lw::select_cpu(LWOCR_ISA_AUTO,{false,false}).packed());
static_assert(!lw::select_cpu(LWOCR_ISA_SCALAR,{true,true}).packed());
static_assert(lw::select_cpu(LWOCR_ISA_AUTO,{true,true}).avx2());

static float madd(float acc,float a,float b){
#ifdef LWOCR_FAST_FP32
    return std::fma(a,b,acc);
#else
    return acc+a*b;
#endif
}
static bool check_rec_projection(){
#if defined(_M_X64) || defined(__x86_64__)
    if(!lw::auto_cpu().avx2())return true;
    // Exercise strip boundaries, every even tail and a CTC-like output
    // pitch. The caller owns the final five vocabulary entries.
    constexpr int columns=32;
    for(int k:{256,384,640,1024})for(int rows:{2,4,6,24,26,28,96,98,100}){
        Vec weights(columns*k),x(rows*k),bias(columns);
        for(int i=0;i<columns*k;i++)weights[i]=float(i*23%101-50)/13;
        for(int i=0;i<rows*k;i++)x[i]=float(i*13%37-18)/17;
        for(int i=0;i<columns;i++)bias[i]=float(i-12)/19;
        Vec ref(rows*columns);
        avx_project_slice(x.data(),weights.data(),ref.data(),rows,k,k,0,columns);
        Vec other=weights;
        std::reverse(other.begin(),other.end());
        Vec pair(2*rows*columns),right(rows*columns);
        avx_project_slice(x.data(),other.data(),right.data(),rows,k,k,0,columns);
        avx_rec_pair_project(x.data(),weights.data(),other.data(),pair.data(),rows,k,columns);
        if(!std::equal(ref.begin(),ref.end(),pair.begin()) ||
           !std::equal(right.begin(),right.end(),pair.begin()+rows*columns))return false;
        for(int n:{columns,columns+5}){
            Vec y(rows*n,-17.f);
            auto b=n==columns?nullptr:bias.data();
            avx_rec_project(x.data(),weights.data(),y.data(),rows,k,n,columns,b);
            for(int i=0;i<rows;i++)for(int j=0;j<n;j++){
                float expected=j<columns?ref[i*columns+j]+(b?b[j]:0.f):-17.f;
                if(y[i*n+j]!=expected)return false;
            }
        }
    }
#endif
    return true;
}

static bool check_det_runs(){
#if defined(LWOCR_DET_FLAT_RUNS) && (defined(_M_X64) || defined(__x86_64__))
    if(!lw::auto_cpu().avx2())return true;
    constexpr int n=32,c=144,k=c+16;
    Vec weights(n*k);
    for(int j=0;j<n*k;j++)weights[j]=float(j%31-15)/17;
    for(bool sparse:{false,true})for(int offset:{0,16})
    for(int rows:{6,12,13,18,19,35,36,37,97,130}){
        Vec x(rows*c),ref(rows*n,0.125f);
        for(int i=0;i<rows;i++){
            for(int j=0;j<c;j++)if(!sparse || j%4==0)x[i*c+j]=float(j%11)/7;
            if(i==17 || i==rows-1)x[i*c+c-1]=0.75f;
            if(i==52 || i==6)ref[i*n+n-1]=-3.f;
        }
        Vec actual=ref;
        avx_project_slice(x.data(),weights.data(),ref.data(),rows,c,k,offset,n);
        avx_det_slice(x.data(),weights.data(),actual.data(),rows,c,k,offset,n,sparse);
        if(actual!=ref)return false;
    }
#endif
    return true;
}

static bool check_sparse_projection(){
#if defined(_M_X64) || defined(__x86_64__)
    if(!lw::auto_cpu().avx2())return true;
    // One full group and every possible tail. Alternate empty, mixed and
    // dense tiles within a group and cross the 128-channel panel boundary.
    constexpr int n=48,k=96+192+256;
    Vec weights(n*k);
    for(int i=0;i<n*k;i++)weights[i]=float(i*23%101-50)/13;
    for(int rows:{1,6,35,36,37,38,39,40,41,79}){
        Vec dense(rows*n,17.f),sparse=dense;
        int offset=0;
        for(int width:{96,192,256}){
            Vec x(width*rows);
            for(int r=0;r<rows;r++)for(int i=0;i<width;i++){
                const int kind=(r/6+offset/32+i/128)%5;
                const bool keep=kind==4 || (kind==3 && i%4!=0)
                    || (kind==2 && i%4==0) || (kind==1 && r%6==5 && i%8==7);
                x[r*width+i]=keep?float((r*11+i*7)%43-21)/17:((r+i)%2?-0.f:0.f);
            }
            avx_project_slice(x.data(),weights.data(),dense.data(),rows,width,k,offset,n);
            avx_det_project(x.data(),weights.data(),sparse.data(),rows,width,k,offset,n);
            if(sparse!=dense)return false;
            offset+=width;
        }
    }
#endif
    return true;
}

static bool check_avx_blocks(){
#if defined(_M_X64) || defined(__x86_64__)
    if(!lw::auto_cpu().avx2())return true;
    constexpr int n=48;
    for(int middle:{32,512,1024,1031}){
        const int k=35+middle;
        for(int rows:{1,4,6,7,47,48,49,100}){
            Vec weights(n*k),x(rows*k),expected(rows*n),out(rows*n,17.f);
            for(int i=0;i<n*k;i++)weights[i]=float(i*23%101-50)/13;
            for(int i=0;i<rows*k;i++)x[i]=float(i*13%37-18)/17;
            for(int i=0;i<rows;i++)for(int j=0;j<n;j++)
                for(int c=0;c<k;c++)expected[i*n+j]=madd(expected[i*n+j],x[i*k+c],weights[j/8*8*k+c*8+j%8]);
#ifdef LWOCR_DET_BLOCKED
            Vec panels(rows*n,17.f);
#endif
            int offset=0;
            for(int width:{13,middle,22}){
                Vec slice(rows*width);
                for(int i=0;i<rows;i++)
                    std::copy_n(x.data()+i*k+offset,width,slice.data()+i*width);
                avx_project_slice(slice.data(),weights.data(),out.data(),rows,width,k,offset,n);
#ifdef LWOCR_DET_BLOCKED
                // Nonzero column offset first, then the left panel.
                avx_project_panel(slice.data(),weights.data()+16*k,panels.data()+16,
                                  rows,width,k,offset,n,32);
                avx_project_panel(slice.data(),weights.data(),panels.data(),
                                  rows,width,k,offset,n,16);
#endif
                offset+=width;
            }
#ifdef LWOCR_DET_BLOCKED
            if(panels!=expected)return false;
#endif
            if(out!=expected)return false;
        }
    }
    // Check fused normalization, including the last 16-wide output panel.
    {
        constexpr int k=37;
        Vec w(n*k),x(6*k),mean(n),scale(n),bias(n),out(6*n);
        for(int i=0;i<n*k;i++)w[i]=float(i%17-8)/7;
        for(int i=0;i<6*k;i++)x[i]=float(i%23-11)/9;
        for(int j=0;j<n;j++){
            mean[j]=float(j%7-3)/5;
            scale[j]=float(j%5-2)/3;
            bias[j]=float(j%13-6)/11;
        }
        for(bool relu:{false,true}){
            avx_sixteen_bn(x.data(),w.data(),out.data(),k,n,mean.data(),scale.data(),bias.data(),relu);
            for(int i=0;i<6;i++)for(int j=0;j<n;j++){
                float sum=0;
                for(int d=0;d<k;d++)sum=madd(sum,x[i*k+d],w[j/8*8*k+8*d+j%8]);
                float expected=madd(bias[j],sum-mean[j],scale[j]);
                if(out[i*n+j]!=(relu?std::max(expected,0.f):expected))return false;
            }
        }
    }
    constexpr int side=7,pitch=32*side;
    Vec src(side*pitch);
    for(int i=0;i<side*pitch;i++)src[i]=float(i*47%97-60)/13;
    auto out=src;
    for(int i=0;i<side;i++){
        auto row=out.data()+i*pitch;
        avx_pool2_row(row,i+1<side?row+pitch:nullptr,side);
        for(int j=0;j<pitch;j++){
            float best=src[i*pitch+j];
            for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++){
                int x=j+32*dx;
                best=std::max(best,i+dy<side && x<pitch?src[(i+dy)*pitch+x]:0.f);
            }
            if(row[j]!=best)return false;
        }
    }
    const float u=.273f,v=.812f,mask=.777f;
    avx_sample(src.data()+16,src.data()+pitch+16,out.data(),32,16,u,v,mask);
    for(int i=0;i<16;i++){
        auto a=src.data()+16+i;
        float top=(1-u)*a[0]+u*a[32],bottom=(1-u)*a[pitch]+u*a[pitch+32];
        if(out[i]!=((1-v)*top+v*bottom)*mask)return false;
    }
#endif
    return true;
}

static bool check_gelu(){
#if defined(LWOCR_FAST_GELU) && (defined(_M_X64) || defined(__x86_64__))
    if(!lw::auto_cpu().avx2())return true;
    double max_error=0;
    auto verify=[&](const float* input){
        float y[10];
        y[0]=y[9]=-17.f;
        std::copy_n(input,8,y+1);
        avx_gelu(y+1,8);
        if(y[0]!=-17.f || y[9]!=-17.f)return false;
        for(int i=0;i<8;i++){
            const double x=input[i],v=y[1+i];
            const double ref=0.5*x*std::erfc(-x/std::sqrt(2.));
            if(!std::isfinite(v) || std::signbit(v)!=std::signbit(x))return false;
            max_error=std::max(max_error,std::abs(v-ref));
        }
        return true;
    };
    float x[8];
    for(int i=-8*65536;i<8*65536;i+=8){
        for(int j=0;j<8;j++)x[j]=float(i+j)/65536;
        if(!verify(x))return false;
    }
    for(float t:{-6.f,-3.f,0.f,3.f,6.f}){
        const float edge[]={std::nextafter(t,-INFINITY),t,std::nextafter(t,INFINITY),
                            -0.f,0.f,-1000.f,1000.f,8.f};
        if(!verify(edge))return false;
    }
    std::cout<<"AVX2 GELU max absolute error vs double: "<<max_error<<"\n";
    if(max_error>6e-7)return false;
#endif
    return true;
}

static bool check_exp_paths(){
#if defined(_M_X64) || defined(__x86_64__)
    if(!lw::auto_cpu().avx2())return true;
    for(int n:{1,3,4,5,17,32771}){
        Vec input(n),value(n);
        for(int i=0;i<n;i++){
            input[i]=float((i*9137)%33001-16500)/210;
            value[i]=float(i%97-48)/27;
        }
        const float edges[]={0.f,-0.f,-80.f,80.f,-96.f,81.f,-105.f,89.f};
        std::copy_n(edges,std::min(n,8),input.data());
        Vec gate=input;
        avx_swiglu(gate.data(),value.data(),n);
        for(int i=0;i<n;i++){
            float ref=input[i]/(1.f+std::exp(-input[i]))*value[i];
            if(gate[i]!=ref)return false;
        }
        for(float shift:{0.f,1.25f}){
            Vec out=input;
            avx_exp(out.data(),n,shift);
            for(int i=0;i<n;i++)if(out[i]!=std::exp(input[i]-shift))return false;
        }
    }
#endif
    return true;
}

// Use three exact zeros so no adjacent near-midpoint lane can mask a mismatch.
static int exhaustive_exp(){
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_DLL) && !defined(__clang__)
    if(lw::auto_cpu().avx2()){
        std::atomic<unsigned> failures{0};
        std::vector<std::thread> workers;
        for(unsigned lane=0;lane<8;lane++)workers.emplace_back([&,lane]{
            for(unsigned i=lane;i<=0x42a00000u;i+=8)for(unsigned sign:{0u,0x80000000u}){
                unsigned bits=i|sign;
                float x;
                std::memcpy(&x,&bits,sizeof(x));
                float v[]={x,0,0,0};
                avx_exp(v,4,0);
                if(v[0]!=std::exp(x) && failures.fetch_add(1)==0)
                    std::cerr<<"exp mismatch at float bits "<<std::hex<<bits<<"\n";
            }
        });
        for(auto& worker:workers)worker.join();
        std::cout<<"FP32 [-80,80] mismatches: "<<failures.load()<<"\n";
        return failures?1:0;
    }
#endif
    std::cout<<"Skipping Windows x64 static CRT AVX2 test\n";
    return 77;
}

static bool check_rope(){
#if defined(_M_X64) || defined(__x86_64__)
    if(!lw::auto_cpu().avx2())return true;
    Vec angles(160*16);
    for(int i=0;i<160*16;i++)angles[i]=float(i%293-133)/17;
    for(int c:{256,384})for(int width:{16,28,160}){
        const int height=5,tokens=2*height*width;
        Vec x(tokens*3*c);
        for(size_t i=0;i<x.size();i++)x[i]=float(int(i%89)-44)/9;
        auto ref=x;
        for(int i=0;i<tokens;i++)for(int j=0;j<2*c;j+=2){
            int pos=j%32<16?i/width%height:i%width;
            const auto a=angles.data()+pos*16+j%16;
            auto p=ref.data()+i*3*c+j;
            const float u=p[0],v=p[1];
            p[0]=u*a[0]-v*a[1];
            p[1]=u*a[1]+v*a[0];
        }
        avx_rope(x.data(),tokens,width,height,c,angles.data());
        if(x!=ref)return false;
    }
#endif
    return true;
}

static bool check_attention() {
#if defined(_M_X64) || defined(__x86_64__)
    if(!lw::auto_cpu().avx2())return true;
    for(int n:{8,9,15,16,17,24,120,128,140,544,640}){
        constexpr int stride=64;
        Vec dots(8*n),values(n*32),expected(8*stride,0.f),out=expected;
        Vec queries(16*stride),keys(n*32),ref(8*n);
        for(int i=0;i<16*stride;i++)queries[i]=float(i*37%811-400)/91;
        for(int i=0;i<n*32;i++)keys[i]=float(i*23%419-209)/73;
        avx_qk8(queries.data(),stride,keys.data(),dots.data(),n);
        if(n>=16){
            Vec scores(16*n),second(8*n);
            avx_qk16(queries.data(),stride,keys.data(),scores.data(),n);
            avx_qk8(queries.data()+8*stride,stride,keys.data(),second.data(),n);
            if(!std::equal(dots.begin(),dots.end(),scores.begin()) ||
               !std::equal(second.begin(),second.end(),scores.begin()+8*n))return false;
        }
        for(int r=0;r<8;r++)for(int j=0;j<n;j++){
            for(int d=0;d<32;d++)ref[r*n+j]=madd(ref[r*n+j],queries[r*stride+d],keys[j*32+d]);
            if(dots[j*8+r]!=ref[r*n+j])return false;
        }
        for(int i=0;i<n*32;i++)values[i]=float(i*17%127-63)/32;
        for(int r=0;r<8;r++){
            float* row=ref.data()+r*n;
            for(int j=0;j<n;j++)row[j]/=std::sqrt(32.f);
            float peak=*std::max_element(row,row+n);
            double sum=0;
            for(int j=0;j<n;j++)sum+=(row[j]=std::exp(row[j]-peak));
            for(int j=0;j<n;j++){
                row[j]=float(row[j]/sum);
                for(int d=0;d<32;d++)expected[r*stride+d]=madd(expected[r*stride+d],row[j],values[32*j+d]);
            }
        }
        avx_attention8(dots.data(),values.data(),out.data(),n,stride);
#ifdef LWOCR_FAST_SOFTMAX
        // Check each query independently, including zero padding and the
        // output stride. Only the opt-in exponential polynomial is approximate.
        for(int r=0;r<8;r++){
            double sum=0;
            for(int j=0;j<n;j++){
                float p=dots[j*8+r],gold=ref[r*n+j];
                if(!std::isfinite(p) || p<0 || std::abs(p-gold)>4e-7f*gold+2e-44f)return false;
                sum+=p;
            }
            if(std::abs(sum-1.)>1e-7)return false;
            for(int d=0;d<stride;d++){
                int i=r*stride+d;
                if(!std::isfinite(out[i]) || std::abs(out[i]-expected[i])>(d<32?2e-6f:0.f))
                    return false;
            }
        }
#else
        if(out!=expected)return false;
        for(int r=0;r<8;r++)for(int j=0;j<n;j++)
            if(dots[j*8+r]!=ref[r*n+j])return false;
#endif
    }
#endif
    return true;
}

static bool check_crop_batch(){
    using namespace lw::det;
    uint8_t data[32*32*3];
    for(size_t i=0;i<sizeof(data);i++)data[i]=uint8_t(i*37);
    Crop im{data,sizeof(data),32*3,32,32,Format::RGB};
    std::vector<Region> regions(129);
    for(size_t i=0;i<regions.size();i++){
        float x=float(i%15),y=float(i%17);
        float w=i%2?4.f:8.f,h=i%2?8.f:4.f;
        regions[i].quad={P{x,y},P{x+w,y},P{x+w,y+h},P{x,y+h}};
    }
    lw::CpuPool pool(4);
    for(size_t limit:{0u,1u,31u,32u,33u,127u,128u,129u}){
        auto patches=crop_batch(im,regions.data(),limit,pool);
        if(patches.size()!=limit)return false;
        for(size_t i=0;i<limit;i++){
            auto expected=crop(im,regions[i].quad);
            const auto& p=patches[i];
            if(p.w!=expected.w || p.h!=expected.h || p.pixels!=expected.pixels)return false;
        }
    }
    constexpr size_t bytes=8*4*3;
    for(size_t budget:{bytes-1,bytes,2*bytes-1,2*bytes}){
        if(crop_batch(im,regions.data(),3,pool,budget).size()!=std::max(size_t(1),budget/bytes))
            return false;
    }
    auto saved=regions[3].quad;
    regions[3].quad={P{0,0},P{4,4},P{8,8},P{12,12}};
    try {crop_batch(im,regions.data(),4,pool);return false;} catch(const std::runtime_error&){}
    regions[3].quad=saved;
    return crop_batch(im,regions.data(),4,pool).size()==4;
}

static bool check_pool() {
    for(int size:{1,2,4,8}){
        lw::CpuPool pool(size);
        std::atomic<int> calls{0};
        for(int round=0;round<100;round++){
            calls=0;
            int count=round%11;
            pool.run(count,[&](int lane,int lanes){
                if(lanes!=std::min(size,count) || lane>=lanes)throw std::logic_error("lane");
                if(lanes>1)pool.run(8,[&](int,int n){
                    if(n!=1)throw std::logic_error("nested pool");
                });
                ++calls;
            });
            if(calls!=std::min(size,count))return false;
        }
        calls=0;
        try {
            pool.run(size,[&](int lane,int){++calls;if(lane==size-1)throw std::runtime_error("lane");});
            return false;
        }catch(const std::runtime_error&){}
        if(calls!=size)return false;
        pool.run(size,[&](int,int){++calls;});
        if(calls!=2*size)return false;
    }
    return true;
}

int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="--exhaustive-exp")return exhaustive_exp();
    if(argc==1 && (!check_gelu() || !check_exp_paths() || !check_avx_blocks() || !check_det_runs() || !check_sparse_projection() ||
                   !check_rec_projection() || !check_rope() || !check_attention() || !check_crop_batch() || !check_pool()))return 23;
    uint8_t pixels[64]={255,0,0,255,0,0,0,0,255,0,0,255,0,0};
    Crop c{pixels,14,8,2,2,Format::RGB};
    auto rgb=preprocess(c);
    if (rgb[0]!=1 || rgb.back()!=-1) return 1;
    c.format=Format::BGR;
    if (preprocess(c)!=std::vector<float>(rgb.rbegin(),rgb.rend())) return 2;
    c.bytes=13;
    try { preprocess(c); return 3; } catch(const std::invalid_argument&) {}
    c={pixels,64,8,2,5,Format::Gray};
    auto groups=plan(std::vector<Crop>(33,c));
    if(groups.size()!=2 || groups[0].w!=96 || groups[1].indices.at(0)!=32) return 4;
    c.w=7;
    if(plan({c})[0].w!=128) return 5;
    c.h=1;
    if(preprocess(c)!=std::vector<float>(3*64*64,1.f)) return 6;
    std::vector<std::string> chars={"blank","A",u8"\u5b57"};
    if(decode({0,99,0, 0,99,0, 99,0,0, 0,99,0, 0,0,99},chars).text!=u8"AA\u5b57") return 9;
    if(decode({1,1,1},chars).score!=0) return 10;
    if(decode({-1000,1000,1000},chars).text!="A") return 11;
    // Verify that CTC repeat suppression continues across strips, while a
    // blank at the join permits the next occurrence of the same character.
    for(int split:{1,2,3,4}){
        const Vec v={0,5,0, 0,3,0, 7,0,0, 0,6,0, 0,0,9};
        CtcDecoder decoder(chars);
        decoder.append(v.data(),split*3);
        decoder.append(v.data()+split*3,v.size()-split*3);
        auto actual=std::move(decoder).finish();
        auto expected=decode(v,chars);
        if(actual.text!=u8"AA\u5b57" || actual.score!=expected.score)return 24;
    }
    if(argc==1) return 0;
    if(argc==3 && std::string(argv[2])=="--ar"){
        lw::Model ar(lw::Path(argv[1])/"rec_ar",true);
        Encoder enc(ar.weights,lw::auto_cpu());
        int h,w;
        if(!(std::cin>>h>>w) || h<=0 || w<=0 || h>4096 || w>4096)return 12;
        std::vector<uint8_t> bytes(3*h*w);
        if(!std::ifstream("0.raw",std::ios::binary).read(reinterpret_cast<char*>(bytes.data()),bytes.size()))return 13;
        Crop crop{bytes.data(),bytes.size(),size_t(3*w),h,w,Format::BGR};
        auto b=plan({crop}).at(0);
        auto input=stem(ar.weights,preprocess(crop),b.h,b.w);
        auto tokens=enc.generate(enc.forward(input,b.h/4,b.w/4,{},nullptr,true));
        std::cout<<lw::Json{{"ids",tokens.ids},{"probs",tokens.probabilities}};
        return 0;
    }
    lw::Model model(lw::Path(argv[1])/"rec_ctc");
    Encoder encoder(model.weights);
    std::vector<Crop> crops;
    std::vector<std::vector<uint8_t>> storage;
    int h,w;
    while(std::cin>>h>>w) {
        if(h<1 || w<1 || h>4096 || w>4096) return 7;
        auto& bytes=storage.emplace_back(3*h*w);
        std::ifstream file(std::to_string(crops.size())+".raw",std::ios::binary);
        if(!file.read(reinterpret_cast<char*>(bytes.data()),bytes.size())) return 8;
        crops.push_back({bytes.data(),bytes.size(),size_t(w)*3,h,w,Format::BGR});
    }
    for(const auto& b:plan(crops)) for(auto i:b.indices) {
        std::cout<<i<<" "<<b.h<<" "<<b.w<<"\n";
        auto x=preprocess(crops[i]);
        save(std::to_string(i)+".input",x);
        auto feature=stem(model.weights,x,b.h,b.w);
        auto dump=[&](const std::string& key,const Vec& a){save(std::to_string(i)+"."+key,a);};
        dump("stem",feature);
        auto logits=encoder.forward(feature,b.h/4,b.w/4,dump);
        dump("logits",logits);
        auto result=decode(logits,model.characters);
        std::ofstream(std::to_string(i)+".json")<<lw::Json::array({result.text,result.score});
    }
}
