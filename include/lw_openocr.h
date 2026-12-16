#pragma once
#include <stdint.h>

#ifdef _WIN32
# define LWOCR_CALL __cdecl
# ifdef LWOCR_BUILD_DLL
#  define LWOCR_API __declspec(dllexport)
# else
#  define LWOCR_API __declspec(dllimport)
# endif
#else
# define LWOCR_CALL
# define LWOCR_API __attribute__((visibility("default")))
#endif

#define LWOCR_ABI_VERSION 1u
#ifdef __cplusplus
extern "C" {
#endif
/* Set struct_size before calls. Arrays require exact v1 stride.
 * Inputs are borrowed through return. Item views live until result_free.
 * Serialize calls per context. Destroy only after all calls return. */
enum { LWOCR_HAS_TEXT=1, LWOCR_HAS_REC_SCORE=2, LWOCR_HAS_DET_SCORE=4, LWOCR_HAS_GEOMETRY=8 };
typedef struct lwocr_context lwocr_context;
typedef struct lwocr_result lwocr_result;
/* int32_t values, not ABI-dependent C enum storage */
enum { LWOCR_OK=0, LWOCR_INVALID_ARGUMENT=1, LWOCR_IO_ERROR=2,
       LWOCR_BAD_MODEL=3, LWOCR_UNSUPPORTED=4, LWOCR_OUT_OF_MEMORY=5,
       LWOCR_BUSY=6, LWOCR_INTERNAL=7 };
enum { LWOCR_CPU=0, LWOCR_VULKAN=1, LWOCR_AUTO=2 };
/* DET_ONLY, FULL_CTC and FULL_AR accept one page. Each region has source_index 0.
 * Points are in original image coordinates, quad order TL/TR/BR/BL. */
enum { LWOCR_REC_CTC=1, LWOCR_DET_ONLY=2, LWOCR_FULL_CTC=3,
       LWOCR_REC_AR=4, LWOCR_FULL_AR=5 };
enum { LWOCR_BGR8=1, LWOCR_RGB8=2, LWOCR_GRAY8=3 };
enum { LWOCR_FP32=0, LWOCR_FP16=1 };
enum { LWOCR_ISA_AUTO=0, LWOCR_ISA_SCALAR=1, LWOCR_ISA_AVX2=2,
       LWOCR_ISA_AVX512=3, LWOCR_ISA_SSE2=4 /* query only */ };

typedef struct {
    uint32_t struct_size;
    uint32_t abi_version;
    const char* model_dir_utf8;
    int32_t backend, mode, precision, device_index;
    int32_t threads, logical_batch, micro_batch, cpu_isa;
    uint64_t max_workspace_bytes; /* 0: documented runtime default */
} lwocr_config;

typedef struct {
    uint32_t struct_size;
    int32_t width, height, stride_bytes, pixel_format;
    const uint8_t* data;
    uint64_t data_size;
} lwocr_image;

typedef struct { float x, y; } lwocr_point;
typedef struct {
    uint32_t struct_size;
    uint32_t source_index;
    const char* text_utf8;
    uint64_t text_bytes;
    float rec_score, det_score;
    uint32_t flags; /* documented: HAS_TEXT, HAS_REC_SCORE, HAS_DET_SCORE, HAS_GEOMETRY */
    uint32_t polygon_count;
    const lwocr_point* polygon;
    const lwocr_point* quad; /* 4 points if non-null */
} lwocr_item_view;

typedef struct {
    uint32_t struct_size;
    uint32_t reserved;
    double preprocess_ms, det_ms, crop_ms, rec_encoder_ms;
    double rec_head_ms, decode_ms, total_ms;
} lwocr_timing;

/* Vulkan uses physical device indices. -1 prefers a discrete GPU.
 * count returns total adapters, up to capacity records are written.
 * backend_info returns -1 for CPU, and a cumulative compute dispatch count. */
typedef struct {int32_t index; char name[256];} lwocr_device;
LWOCR_API int32_t LWOCR_CALL lwocr_vulkan_devices(lwocr_device* devices,uint32_t capacity,uint32_t* count);
LWOCR_API int32_t LWOCR_CALL lwocr_backend_info(lwocr_context* ctx,lwocr_device* device,uint64_t* dispatches);
/* Actual CPU kernel policy, independent of image mode. Unsupported for GPU contexts. */
LWOCR_API int32_t LWOCR_CALL lwocr_get_cpu_isa(const lwocr_context* ctx,int32_t* actual_isa);
LWOCR_API uint32_t LWOCR_CALL lwocr_get_abi_version(void);
LWOCR_API int32_t LWOCR_CALL lwocr_config_init(lwocr_config* cfg, uint32_t size);
LWOCR_API int32_t LWOCR_CALL lwocr_create(const lwocr_config* cfg, lwocr_context** out);
LWOCR_API void LWOCR_CALL lwocr_destroy(lwocr_context* ctx);
LWOCR_API int32_t LWOCR_CALL lwocr_run(lwocr_context* ctx, const lwocr_image* image,
                                    lwocr_result** out);
LWOCR_API int32_t LWOCR_CALL lwocr_recognize_batch(lwocr_context* ctx,
                            const lwocr_image* images, uint32_t count, lwocr_result** out);
LWOCR_API uint32_t LWOCR_CALL lwocr_result_count(const lwocr_result* result);
LWOCR_API int32_t LWOCR_CALL lwocr_result_get(const lwocr_result* result,
                                     uint32_t index, lwocr_item_view* out);
LWOCR_API int32_t LWOCR_CALL lwocr_result_timing(const lwocr_result* result,
                                         lwocr_timing* out);
LWOCR_API void LWOCR_CALL lwocr_result_free(lwocr_result* result);
/* thread-local UTF-8 error, valid until next API call that modifies it */
LWOCR_API const char* LWOCR_CALL lwocr_last_error(void);
#ifdef __cplusplus
}
#endif
