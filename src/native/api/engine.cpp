#include "det.h"
#ifdef LWOCR_ENABLE_VULKAN
#include "graph.h"
#endif
#include "lw_openocr.h"
#include "decode.h"
#include <chrono>
#include <mutex>
#include <cstdio>

static bool is_ar(int mode){return mode==LWOCR_REC_AR || mode==LWOCR_FULL_AR;}
static bool is_page(int mode){return mode==LWOCR_DET_ONLY || mode==LWOCR_FULL_AR || mode==LWOCR_FULL_CTC;}
static const char* rec_dir(int mode){return is_ar(mode)?"rec_ar":"rec_ctc";}

struct lwocr_context {
    std::mutex gate;
    std::unique_ptr<lw::rec::Recognizer> rec;
    std::unique_ptr<lw::det::Detector> det;
#ifdef LWOCR_ENABLE_VULKAN
    std::unique_ptr<lw::gpu::Graph> graph;
#endif
    int batch;
    lwocr_context(const lw::Path& dir,int b,int mode,int threads,const lwocr_config& cfg):batch(b) {
        const bool vulkan=cfg.backend==LWOCR_VULKAN;
        if(is_page(mode))det=std::make_unique<lw::det::Detector>(dir/"det",threads);
        if(mode!=LWOCR_DET_ONLY)rec=std::make_unique<lw::rec::Recognizer>(dir/rec_dir(mode),is_page(mode),threads,is_ar(mode),vulkan);
#ifdef LWOCR_ENABLE_VULKAN
        if(vulkan){
            graph=std::make_unique<lw::gpu::Graph>(cfg.device_index,cfg.max_workspace_bytes,
                det?&det->weights:nullptr,rec?&rec->weights():nullptr);
            if(det)det->graph=graph.get();
            if(rec)rec->graph=graph.get();
        }
#endif
    }
};
struct lwocr_result {
    lwocr_timing timing{};
    std::vector<lw::det::Region> regions;
    bool detected=false,recognized=false;
    std::vector<lw::rec::Result> items;
};
namespace {
thread_local char message[1024];
int32_t fail(int32_t code,const char* text) noexcept {
    std::snprintf(message,sizeof message,"%s",text);
    return code;
}
template<class F> int32_t guard(F fn,int32_t code=LWOCR_INTERNAL) noexcept {
    try { return fn(); }
#ifdef LWOCR_ENABLE_VULKAN
    catch(const lw::gpu::Error& e) { return fail(LWOCR_UNSUPPORTED,e.what()); }
#endif
    catch(const std::bad_alloc&) { return fail(LWOCR_OUT_OF_MEMORY,"allocation failed"); }
    catch(const std::filesystem::filesystem_error& e) { return fail(LWOCR_IO_ERROR,e.what()); }
    catch(const std::invalid_argument& e) { return fail(LWOCR_INVALID_ARGUMENT,e.what()); }
    catch(const std::exception& e) { return fail(code,e.what()); }
    catch(...) { return fail(LWOCR_INTERNAL,"unknown error"); }
}
}
extern "C" {
int32_t LWOCR_CALL lwocr_vulkan_devices(lwocr_device* devices,uint32_t capacity,uint32_t* count){
    if(!count || (!devices && capacity))return fail(LWOCR_INVALID_ARGUMENT,"invalid device array");
    *count=0;
#ifdef LWOCR_ENABLE_VULKAN
    return guard([&]()->int32_t{
        auto list=lw::gpu::enumerate();
        *count=uint32_t(list.size());
        for(uint32_t i=0;i<capacity && i<*count;i++){
            devices[i].index=list[i].index;
            std::snprintf(devices[i].name,sizeof devices[i].name,"%s",list[i].name.c_str());
        }
        return LWOCR_OK;
    });
#else
    return LWOCR_OK;
#endif
}
int32_t LWOCR_CALL lwocr_backend_info(lwocr_context* ctx,lwocr_device* device,uint64_t* dispatches){
    if(!ctx || !device || !dispatches)return fail(LWOCR_INVALID_ARGUMENT,"invalid backend query");
    return guard([&]()->int32_t{
        std::unique_lock<std::mutex> lock(ctx->gate,std::try_to_lock);
        if(!lock)return fail(LWOCR_BUSY,"busy");
        *device={-1,"CPU"};
        *dispatches=0;
#ifdef LWOCR_ENABLE_VULKAN
        if(ctx->graph){
            auto& d=ctx->graph->device();
            device->index=d.adapter.index;
            std::snprintf(device->name,sizeof device->name,"%s",d.adapter.name.c_str());
            *dispatches=d.dispatches;
        }
#endif
        return LWOCR_OK;
    });
}
const char* LWOCR_CALL lwocr_last_error(void) { return message; }
int32_t LWOCR_CALL lwocr_config_init(lwocr_config* cfg,uint32_t size) {
    if(!cfg || size<sizeof(*cfg)) return fail(LWOCR_INVALID_ARGUMENT,"config size");
    *cfg={sizeof(*cfg),LWOCR_ABI_VERSION,nullptr,LWOCR_CPU,LWOCR_REC_CTC,LWOCR_FP32,-1,
          1,32,8,LWOCR_ISA_AUTO,0};
    return LWOCR_OK;
}
int32_t LWOCR_CALL lwocr_create(const lwocr_config* cfg,lwocr_context** out) {
    if(!out) return fail(LWOCR_INVALID_ARGUMENT,"null output");
    *out=nullptr;
    if(!cfg || cfg->struct_size<sizeof(*cfg) || cfg->abi_version!=LWOCR_ABI_VERSION ||
       !cfg->model_dir_utf8 || !*cfg->model_dir_utf8 || cfg->logical_batch<1 ||
       cfg->micro_batch<1 || cfg->threads<1) return fail(LWOCR_INVALID_ARGUMENT,"invalid config");
    bool valid=cfg->backend==LWOCR_CPU && cfg->device_index==-1 && !cfg->max_workspace_bytes;
#ifdef LWOCR_ENABLE_VULKAN
    valid|=cfg->backend==LWOCR_VULKAN && cfg->device_index>=-1 && cfg->cpu_isa==LWOCR_ISA_AUTO;
#endif
    if(!valid || (cfg->mode<LWOCR_REC_CTC || cfg->mode>LWOCR_FULL_AR) || cfg->precision!=LWOCR_FP32 ||
       cfg->threads>8 ||
       (cfg->cpu_isa!=LWOCR_ISA_AUTO && cfg->cpu_isa!=LWOCR_ISA_SCALAR))
        return fail(LWOCR_UNSUPPORTED,"unsupported backend or options (requires FP32, 1-8 threads; Vulkan requires a GPU build)");
    return guard([&]() -> int32_t {
        auto dir=lw::Path(std::filesystem::u8path(cfg->model_dir_utf8));
        if(is_page(cfg->mode))
            for(auto name:{"config.json","model.safetensors"})
                if(!std::filesystem::is_regular_file(dir/"det"/name)) return fail(LWOCR_IO_ERROR,name);
        if(cfg->mode!=LWOCR_DET_ONLY)
        for(auto name:{"config.json","characters.json","model.safetensors"})
            if(!std::filesystem::is_regular_file(dir/rec_dir(cfg->mode)/name)) return fail(LWOCR_IO_ERROR,name);
        *out=new lwocr_context(dir,cfg->logical_batch,cfg->mode,cfg->threads,*cfg);
        return LWOCR_OK;
    },LWOCR_BAD_MODEL);
}
void LWOCR_CALL lwocr_destroy(lwocr_context* ctx) { delete ctx; }
int32_t LWOCR_CALL lwocr_recognize_batch(lwocr_context* ctx,const lwocr_image* images,
                                         uint32_t count,lwocr_result** out) {
    if(!out) return fail(LWOCR_INVALID_ARGUMENT,"null output");
    *out=nullptr;
    if(!ctx || !images || !count || count>4096) return fail(LWOCR_INVALID_ARGUMENT,"invalid batch");
    return guard([&]() -> int32_t {
        std::unique_lock<std::mutex> lock(ctx->gate,std::try_to_lock);
        if(!lock) return fail(LWOCR_BUSY,"busy");
        auto start=std::chrono::steady_clock::now();
        std::vector<lw::rec::Crop> inputs;
        for(uint32_t i=0;i<count;++i) {
            const auto& a=images[i];
            if(a.struct_size!=sizeof(a) || a.stride_bytes<=0 || a.pixel_format<1 || a.pixel_format>3)
                return fail(LWOCR_INVALID_ARGUMENT,"invalid image");
            using lw::rec::Format;
            inputs.push_back({a.data,a.data_size,size_t(a.stride_bytes),a.height,a.width,
                 a.pixel_format==1?Format::BGR:a.pixel_format==2?Format::RGB:Format::Gray});
        }
        auto r=std::make_unique<lwocr_result>();
        r->recognized=bool(ctx->rec);
        r->detected=bool(ctx->det);
        if(!ctx->det){
            r->items=ctx->rec->run(inputs,ctx->batch,&r->timing);
        }else{
            if(count!=1)return fail(LWOCR_INVALID_ARGUMENT,"one page per call");
            using Clock=std::chrono::steady_clock;
            using Ms=std::chrono::duration<double,std::milli>;
            r->regions=ctx->det->detect(inputs.front());
            r->timing.det_ms=Ms(Clock::now()-start).count();
            r->items.resize(r->regions.size());
            if(ctx->rec){
                size_t first=0;
                while(first<r->regions.size()){
                    auto t=Clock::now();
                    std::vector<lw::det::Patch> patches;
                    std::vector<lw::rec::Crop> views;
                    size_t bytes=0;
                    while(first+views.size()<r->regions.size() && views.size()<size_t(ctx->batch) && bytes<32*1024*1024){
                        patches.push_back(lw::det::crop(inputs.front(),r->regions[first+views.size()].quad));
                        views.push_back(patches.back().view());
                        bytes+=views.back().bytes;
                    }
                    r->timing.crop_ms+=Ms(Clock::now()-t).count();
                    auto lines=ctx->rec->run(views,ctx->batch,&r->timing);
                    for(auto& line:lines)r->items[first++]=std::move(line);
                }
            }
        }
        r->timing.struct_size=sizeof(lwocr_timing);
        r->timing.total_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        *out=r.release();
        return LWOCR_OK;
    });
}
int32_t LWOCR_CALL lwocr_run(lwocr_context* ctx,const lwocr_image* image,lwocr_result** out) {
    return lwocr_recognize_batch(ctx,image,1,out);
}
uint32_t LWOCR_CALL lwocr_result_count(const lwocr_result* r) { return r?uint32_t(r->items.size()):0; }
int32_t LWOCR_CALL lwocr_result_get(const lwocr_result* r,uint32_t i,lwocr_item_view* out) {
    if(!out || out->struct_size<sizeof(*out) || i>=lwocr_result_count(r))
        return fail(LWOCR_INVALID_ARGUMENT,"invalid result index or size");
    const auto& a=r->items[i];
    *out={sizeof(*out),i,a.text.c_str(),a.text.size(),a.score,0,LWOCR_HAS_TEXT|LWOCR_HAS_REC_SCORE,
          0,nullptr,nullptr};
    if(r->detected){
        const auto& region=r->regions[i];
        out->source_index=0;
        out->flags=LWOCR_HAS_DET_SCORE|LWOCR_HAS_GEOMETRY;
        if(r->recognized)out->flags|=LWOCR_HAS_TEXT|LWOCR_HAS_REC_SCORE;
        else out->text_utf8=nullptr;
        out->det_score=region.score;
        out->polygon_count=uint32_t(region.polygon.size());
        out->polygon=region.polygon.data();
        out->quad=region.quad.data();
    }
    return LWOCR_OK;
}
int32_t LWOCR_CALL lwocr_result_timing(const lwocr_result* r,lwocr_timing* out) {
    if(!r || !out || out->struct_size<sizeof(*out)) return fail(LWOCR_INVALID_ARGUMENT,"invalid timing output");
    *out=r->timing;
    return LWOCR_OK;
}
void LWOCR_CALL lwocr_result_free(lwocr_result* r) { delete r; }
}
