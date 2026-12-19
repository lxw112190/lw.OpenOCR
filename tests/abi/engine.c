#include "lw_openocr.h"
#include <stddef.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) {fprintf(stderr,"failed line %d: %s\n",__LINE__,lwocr_last_error());return 1;} } while(0)
int main(int argc,char** argv) {
    lwocr_config cfg;
    lwocr_context* ctx=NULL;
    lwocr_result* r=NULL;
    lwocr_image img={0};
    lwocr_item_view item={0};
    lwocr_timing t={0};
    int32_t actual=0;
    unsigned char data[12]={0};
    CHECK(sizeof(cfg)==56 && offsetof(lwocr_config,max_workspace_bytes)==48);
    CHECK(sizeof(img)==40 && offsetof(lwocr_image,data)==24);
    CHECK(sizeof(item)==56 && offsetof(lwocr_item_view,polygon)==40);
    CHECK(sizeof(t)==64 && offsetof(lwocr_timing,total_ms)==56);
    CHECK(lwocr_config_init(&cfg,1)==LWOCR_INVALID_ARGUMENT);
    CHECK(!lwocr_config_init(&cfg,sizeof(cfg)));
    CHECK(cfg.logical_batch==32 && cfg.micro_batch==8 && cfg.threads==1);
    CHECK(lwocr_create(&cfg,&ctx)==LWOCR_INVALID_ARGUMENT && !ctx);
    CHECK(lwocr_run(ctx,NULL,&r)==LWOCR_INVALID_ARGUMENT && !r);
    lwocr_destroy(NULL);
    lwocr_result_free(NULL);
    CHECK(lwocr_get_cpu_isa(NULL,&actual)==LWOCR_INVALID_ARGUMENT);
    cfg.model_dir_utf8="missing";
    cfg.cpu_isa=LWOCR_ISA_AVX512;
    CHECK(lwocr_create(&cfg,&ctx)==LWOCR_UNSUPPORTED && !ctx);
    cfg.cpu_isa=LWOCR_ISA_AUTO;
    cfg.backend=LWOCR_VULKAN;
    cfg.device_index=-2;
    CHECK(lwocr_create(&cfg,&ctx)==LWOCR_UNSUPPORTED && !ctx);
    cfg.backend=LWOCR_CPU;
    cfg.device_index=-1;
    CHECK(lwocr_create(&cfg,&ctx)==LWOCR_IO_ERROR && !ctx);
    if(argc<2) return 0;
    cfg.model_dir_utf8=argv[1];
    for(int i=0;i<2;i++) {
        CHECK(!lwocr_create(&cfg,&ctx));
        lwocr_destroy(ctx);
    }
    CHECK(!lwocr_create(&cfg,&ctx));
    CHECK(!lwocr_get_cpu_isa(ctx,&actual));
    CHECK(actual==LWOCR_ISA_SCALAR || actual==LWOCR_ISA_SSE2 || actual==LWOCR_ISA_AVX2);
    CHECK(lwocr_get_cpu_isa(ctx,NULL)==LWOCR_INVALID_ARGUMENT);
    img.struct_size=sizeof(img);
    img.width=img.height=2;
    img.pixel_format=LWOCR_BGR8;
    img.stride_bytes=6;
    img.data=data;
    img.data_size=11;
    CHECK(lwocr_run(ctx,&img,&r)==LWOCR_INVALID_ARGUMENT && !r);
    img.data_size=12;
    CHECK(!lwocr_run(ctx,&img,&r));
    lwocr_destroy(ctx);
    CHECK(lwocr_result_count(r)==1);
    CHECK(lwocr_result_get(r,0,&item)==LWOCR_INVALID_ARGUMENT);
    item.struct_size=sizeof(item);
    CHECK(!lwocr_result_get(r,0,&item));
    CHECK(item.flags==3 && !item.quad && !item.polygon && strlen(item.text_utf8)==item.text_bytes);
    t.struct_size=sizeof(t);
    CHECK(!lwocr_result_timing(r,&t) && t.total_ms>0);
    for(int request=LWOCR_ISA_SCALAR;request<=LWOCR_ISA_AVX2;request++){
        lwocr_result* other=NULL;
        lwocr_item_view value={0};
        int32_t selected=0;
        cfg.cpu_isa=request;
        cfg.threads=4;
        if(request==LWOCR_ISA_AVX2 && actual!=LWOCR_ISA_AVX2){
            CHECK(lwocr_create(&cfg,&ctx)==LWOCR_UNSUPPORTED && !ctx);
            continue;
        }
        CHECK(!lwocr_create(&cfg,&ctx));
        CHECK(!lwocr_get_cpu_isa(ctx,&selected) && selected==request);
        CHECK(!lwocr_run(ctx,&img,&other));
        value.struct_size=sizeof(value);
        CHECK(!lwocr_result_get(other,0,&value));
        CHECK(strcmp(item.text_utf8,value.text_utf8)==0);
        // Only the opt-in AVX2 approximation vs scalar uses REC parity tolerance.
        // AUTO vs explicit AVX2 across thread counts stays exact.
#ifdef LWOCR_TEST_APPROX_REC
        if(actual==LWOCR_ISA_AVX2 && selected==LWOCR_ISA_SCALAR){
            fprintf(stderr,"Fast vs scalar score delta %.9g\n",fabsf(item.rec_score-value.rec_score));
            CHECK(fabsf(item.rec_score-value.rec_score)<=1e-5f);
        }else
#endif
        {CHECK(item.rec_score==value.rec_score);}
        lwocr_result_free(other);
        lwocr_destroy(ctx);
    }
    lwocr_result_free(r);
    return 0;
}
