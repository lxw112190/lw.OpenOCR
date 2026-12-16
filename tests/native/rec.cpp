#include "decode.h"
#include "tile.h"
#include <algorithm>
#include <cmath>
#include <atomic>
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

static bool check_attention() {
#if defined(_M_X64) || defined(__x86_64__)
    if(!lw::auto_cpu().avx2())return true;
    for(int n:{8,120,128,640}){
        constexpr int stride=64;
        Vec dots(8*n),values(n*32),expected(8*stride,0.f),out=expected;
        for(int i=0;i<8*n;i++)dots[i]=float(i*37%811-400)/9;
        for(int i=0;i<n*32;i++)values[i]=float(i*17%127-63)/32;
        auto ref=dots;
        for(int r=0;r<8;r++){
            float* row=ref.data()+r*n;
            for(int j=0;j<n;j++)row[j]/=std::sqrt(32.f);
            float peak=*std::max_element(row,row+n);
            double sum=0;
            for(int j=0;j<n;j++)sum+=(row[j]=std::exp(row[j]-peak));
            for(int j=0;j<n;j++){
                row[j]=float(row[j]/sum);
                for(int d=0;d<32;d++)expected[r*stride+d]+=row[j]*values[32*j+d];
            }
        }
        avx_attention8(dots.data(),values.data(),out.data(),n,stride);
        if(dots!=ref || out!=expected)return false;
    }
#endif
    return true;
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
    if(argc==1 && (!check_attention() || !check_pool()))return 23;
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
