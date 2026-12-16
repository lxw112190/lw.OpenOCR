#include "decode.h"
#ifdef LWOCR_ENABLE_VULKAN
#include "graph.h"
#endif
#include <fstream>
#include <iostream>
int main(int argc,char** argv) {
    bool vulkan=argc==4 && std::string(argv[3])=="--vulkan";
    if(vulkan)--argc;
    if(argc!=2 && argc!=3)return 1;
    bool compare=argc==3;
    bool ar=compare && std::string(argv[2])=="ar";
    if(compare && !ar && std::string(argv[2])!="ctc")return 1;
    lw::rec::Recognizer engine(argv[1],compare?lw::auto_cpu():lw::CpuPolicy{},std::make_shared<lw::CpuPool>(compare && !vulkan?8:1),ar,vulkan);
#ifdef LWOCR_ENABLE_VULKAN
    std::unique_ptr<lw::gpu::Graph> graph;
    if(vulkan){
        graph=std::make_unique<lw::gpu::Graph>(-1,0,nullptr,&engine.weights());
        engine.graph=graph.get();
        std::cerr<<graph->device().adapter.name<<"\n";
    }
#else
    if(vulkan)return 4;
#endif
    std::vector<std::vector<uint8_t>> rows;
    std::vector<lw::rec::Crop> input;
    int w,h;
    std::string path;
    while(std::cin>>path>>w>>h) {
        if(w<1 || w>4096 || h<1 || h>4096 || rows.size()>=128) return 2;
        auto& data=rows.emplace_back(w*h*3);
        if(!std::ifstream(path,std::ios::binary).read(reinterpret_cast<char*>(data.data()),data.size())) return 3;
        input.push_back({data.data(),data.size(),size_t(w)*3,h,w,lw::rec::Format::BGR});
    }
    for(auto& r:engine.run(input))
        std::cout<<lw::Json::array({r.text,r.score}).dump()<<"\n";
}
