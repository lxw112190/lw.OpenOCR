#ifdef LWOCR_ENABLE_VULKAN
#include "graph.h"
#endif
#include "det.h"
#include "decode.h"
#include <charconv>
#include <fstream>
#include <iostream>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <set>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}

struct Image {
    int w, h;
    std::vector<uint8_t> pixels;
    lw::rec::Crop view() const {
        return {pixels.data(),pixels.size(),size_t(w)*3,h,w,lw::rec::Format::RGB};
    }
};

void check_digest(std::ifstream& stream,const std::string& expected) {
#ifdef _WIN32
    stream.seekg(0,std::ios::end);
    auto length=stream.tellg();
    if(length<=0 || length>121000000) throw std::invalid_argument("bad PPM file size");
    stream.seekg(0);
    std::vector<unsigned char> bytes(static_cast<size_t>(length));
    if(!stream.read(reinterpret_cast<char*>(bytes.data()),length)) throw std::runtime_error("PPM read error");
    unsigned char hash[32];
    if(BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,bytes.data(),ULONG(bytes.size()),hash,32)<0)
        throw std::runtime_error("SHA256 failed");
    std::string actual;
    constexpr char hex[]="0123456789abcdef";
    for(auto b:hash) { actual+=hex[b>>4]; actual+=hex[b&15]; }
    if(actual!=expected) throw std::invalid_argument("sample SHA256 mismatch");
    stream.seekg(0);
#else
    (void)stream;
    (void)expected;
    throw std::runtime_error("verified benchmark requires Windows 10 x64");
#endif
}

int number(std::istream& stream) {
    std::string token;
    while(stream>>token) {
        if(token[0]=='#') {
            std::getline(stream,token);
            continue;
        }
        int value=0;
        auto end=token.data()+token.size();
        auto result=std::from_chars(token.data(),end,value);
        if(result.ec==std::errc{} && result.ptr==end && value>0 && value<=1048576)
            return value;
        break;
    }
    throw std::invalid_argument("invalid PPM header");
}

Image read_image(const lw::Path& file,const std::string* digest=nullptr) {
    std::ifstream stream(file,std::ios::binary);
    if(digest) check_digest(stream,*digest);
    if(stream.get()!='P' || stream.get()!='6')
        throw std::invalid_argument("expected a binary P6 PPM image");
    int w=number(stream), h=number(stream);
    if(number(stream)!=255 || size_t(w)*h>40000000)
        throw std::invalid_argument("expected 8-bit PPM up to 40 MP");
    int sep=stream.get();
    if(sep=='\r' && stream.peek()=='\n') stream.get();
    if(!std::isspace(sep)) throw std::invalid_argument("missing PPM separator");
    std::vector<uint8_t> pixels(size_t(w)*h*3);
    if(!stream.read(reinterpret_cast<char*>(pixels.data()),pixels.size()))
        throw std::runtime_error("truncated PPM");
    return {w,h,std::move(pixels)};
}

lw::Json recognize(const lw::Path& dir,const lw::Path& file,bool ar,bool vulkan) {
    auto image=read_image(file);
    lw::rec::Recognizer engine(dir,lw::auto_cpu(),std::make_shared<lw::CpuPool>(1),ar,vulkan);
#ifdef LWOCR_ENABLE_VULKAN
    std::unique_ptr<lw::gpu::Graph> graph;
    if(vulkan){
        graph=std::make_unique<lw::gpu::Graph>(-1,0,nullptr,&engine.weights());
        engine.graph=graph.get();
    }
#endif
    auto result=engine.run({image.view()});
    return {{"text",result[0].text},{"score",result[0].score},{"backend",vulkan?"vulkan-fp32":ar?"cpu-ar":"cpu-auto"}};
}
lw::Json page(const lw::Path& dir,const lw::Path& file,bool full,int workers,bool ar,bool vulkan){
    auto image=read_image(file);
    auto pool=std::make_shared<lw::CpuPool>(vulkan?1:workers);
    lw::det::Detector engine(dir/"det",pool,vulkan?lw::CpuPolicy{LWOCR_ISA_AUTO}:lw::auto_cpu());
    std::unique_ptr<lw::rec::Recognizer> reader;
    if(full)reader=std::make_unique<lw::rec::Recognizer>(dir/(ar?"rec_ar":"rec_ctc"),lw::auto_cpu(),pool,ar,vulkan);
#ifdef LWOCR_ENABLE_VULKAN
    std::unique_ptr<lw::gpu::Graph> graph;
    if(vulkan){
        graph=std::make_unique<lw::gpu::Graph>(-1,0,&engine.gpu_weights.value(),reader?&reader->weights():nullptr);
        engine.graph=graph.get();
        if(reader)reader->graph=graph.get();
    }
#endif
    auto regions=engine.detect(image.view());
    lw::Json items=lw::Json::array();
    auto points=[](const auto& list){
        lw::Json array=lw::Json::array();
        for(auto p:list)array.push_back({p.x,p.y});
        return array;
    };
    for(auto& r:regions)items.push_back({{"det_score",r.score},{"polygon",points(r.polygon)},{"quad",points(r.quad)}});
    if(full){
        for(size_t start=0;start<regions.size();){
            std::vector<lw::det::Patch> patches;
            std::vector<lw::rec::Crop> views;
            size_t bytes=0;
            while(start+views.size()<regions.size() && views.size()<32 && bytes<32*1024*1024){
                patches.push_back(lw::det::crop(image.view(),regions[start+views.size()].quad));
                bytes+=patches.back().pixels.size();
                views.push_back(patches.back().view());
            }
            for(auto& line:reader->run(views)){
                items[start]["text"]=line.text;
                items[start++]["rec_score"]=line.score;
            }
        }
    }
#ifdef LWOCR_ENABLE_VULKAN
    if(graph)return {{"regions",items},{"backend","vulkan-fp32"},{"device",graph->device().adapter.name},
                     {"dispatches",graph->device().dispatches}};
#endif
    return {{"regions",items}};
}
int count_arg(const lw::Path& arg,int min) {
    auto s=arg.u8string();
    int n=0;
    auto end=s.data()+s.size();
    auto result=std::from_chars(s.data(),end,n);
    if(result.ec!=std::errc{} || result.ptr!=end || n<min || n>10000)
        throw std::invalid_argument("invalid iteration count");
    return n;
}

lw::Json stats(std::vector<double> values) {
    std::sort(values.begin(),values.end());
    auto n=values.size();
    return {{"median",(values[(n-1)/2]+values[n/2])/2},
            {"mean",std::accumulate(values.begin(),values.end(),0.)/n},
            {"p95",values[(95*n-1)/100]}};
}

void benchmark(const lw::Path& dir,const lw::Path& manifest,int warmup,int iterations,
               const lw::Path& output) {
    if(std::filesystem::exists(output)) throw std::invalid_argument("output already exists");
    std::ifstream file(manifest,std::ios::binary);
    auto doc=lw::Json::parse(file);
    const auto& samples=doc.at("samples");
    if(doc.at("dataset_version")!=1 || !samples.is_array() || samples.empty() || samples.size()>4096)
        throw std::invalid_argument("invalid dataset");
    std::set<std::string> seen;
    std::vector<Image> images;
    std::vector<lw::rec::Crop> inputs;
    size_t bytes=0;
    auto start=Clock::now();
    for(const auto& sample:samples) {
        auto id=sample.at("id").get<std::string>();
        if(id.empty() || !seen.insert(id).second) throw std::invalid_argument("invalid or duplicate id");
        auto path=std::filesystem::u8path(sample.at("path").get<std::string>());
        auto hash=sample.at("sha256").get<std::string>();
        images.push_back(read_image(manifest.parent_path()/path,&hash));
        bytes+=images.back().pixels.size();
        if(bytes>512ull*1024*1024) throw std::invalid_argument("dataset exceeds 512 MiB decoded");
        inputs.push_back(images.back().view());
    }
    double input_ms=elapsed(start);
    start=Clock::now();
    lw::rec::Recognizer engine(dir,lw::CpuPolicy{},std::make_shared<lw::CpuPool>(1));
    double load_ms=elapsed(start);
    lw::Json first,raw=lw::Json::array();
    std::vector<double> times;
    for(int i=-warmup;i<iterations;++i) {
        lwocr_timing timing{};
        start=Clock::now();
        auto results=engine.run(inputs,32,&timing);
        double ms=elapsed(start);
        if(results.size()!=inputs.size()) throw std::runtime_error("wrong result count");
        auto current=lw::Json::array();
        for(size_t j=0;j<results.size();++j) {
            const auto& r=results[j];
            if(!std::isfinite(r.score)) throw std::runtime_error("nonfinite result");
            if(samples[j].contains("text") && samples[j]["text"]!=r.text)
                throw std::runtime_error("text mismatch for "+samples[j]["id"].get<std::string>());
            current.push_back({{"id",samples[j]["id"]},{"sha256",samples[j]["sha256"]},
                               {"text",r.text},{"score",r.score}});
        }
        if(first.is_null()) first=current;
        else if(first!=current) throw std::runtime_error("unstable predictions");
        if(i<0) continue;
        times.push_back(ms);
        raw.push_back({{"total_ms",ms},{"preprocess_ms",timing.preprocess_ms},
                       {"encoder_ms",timing.rec_encoder_ms},{"head_ms",timing.rec_head_ms},
                       {"decode_ms",timing.decode_ms}});
    }
    lw::Json report={{"schema",1},{"backend","cpu-scalar-fp32"},{"threads",1},{"logical_batch",32},
                     {"micro_batch",1},{"warmup",warmup},{"iterations",iterations},
                     {"input_load_ms",input_ms},{"model_load_ms",load_ms},{"samples",first},
                     {"batch_ms",stats(times)},{"raw",raw}};
    std::ofstream out(output,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<report.dump(2)<<'\n';
    out.close();
    std::cout<<report.dump()<<'\n';
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        if(argc>=4 && lw::Path(argv[2])=="--model") {
            bool vulkan=argc==8 && lw::Path(argv[6])=="--backend" && lw::Path(argv[7])=="vulkan" &&
                lw::Path(argv[4])=="--image";
            if(vulkan){
#ifndef LWOCR_ENABLE_VULKAN
                throw std::runtime_error("Vulkan is disabled in this build");
#endif
                argc-=2;
            }
            bool ar=lw::Path(argv[1])=="rec-ar" || lw::Path(argv[1])=="full-ar";
            auto dir=lw::Path(argv[3])/(ar?"rec_ar":"rec_ctc");
            if((argc==6 || (argc==8 && lw::Path(argv[6])=="--threads")) && (lw::Path(argv[1])=="full" || lw::Path(argv[1])=="full-ar" || lw::Path(argv[1])=="det") && lw::Path(argv[4])=="--image"){
                int workers=argc==6?4:count_arg(argv[7],1);
                if(workers>8)throw std::invalid_argument("threads must be 1-8");
                std::cout<<page(argv[3],argv[5],lw::Path(argv[1])!="det",workers,ar,vulkan).dump()<<'\n';
                return 0;
            }
            if(argc==14 && lw::Path(argv[1])=="benchmark" && lw::Path(argv[4])=="--manifest" &&
               lw::Path(argv[6])=="--threads" && lw::Path(argv[7])=="1" &&
               lw::Path(argv[8])=="--warmup" && lw::Path(argv[10])=="--iterations" &&
               lw::Path(argv[12])=="--output") {
                benchmark(dir,argv[5],count_arg(argv[9],0),count_arg(argv[11],1),argv[13]);
                return 0;
            }
            if(argc==6 && (lw::Path(argv[1])=="rec" || lw::Path(argv[1])=="rec-ar") && lw::Path(argv[4])=="--image") {
                std::cout<<recognize(dir,argv[5],ar,vulkan).dump()<<'\n';
                return 0;
            }
            if(argc==7 && lw::Path(argv[1])=="inspect" && lw::Path(argv[4])=="--component" &&
               lw::Path(argv[5])=="rec_ctc" && lw::Path(argv[6])=="--json") {
                std::cout<<lw::Model(dir).weights.inventory().dump()<<'\n';
                return 0;
            }
        }
        throw std::invalid_argument("inspect --model DIR --component rec_ctc --json\n"
                                    "rec|rec-ar|det|full|full-ar --model DIR --image LINE.ppm [--backend vulkan]\n"
                                    "benchmark --model DIR --manifest FILE --threads 1 --warmup N --iterations N --output NEW.json");
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
