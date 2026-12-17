#pragma once
#include "lw_openocr.h"
#if defined(_M_X64)
#include <intrin.h>
#endif

namespace lw {
struct CpuFeatures { bool sse2, avx2; };

inline CpuFeatures cpu_features() {
#if defined(_M_X64)
    int regs[4];
    __cpuid(regs,0);
    if(regs[0]<7)return {true,false};
    __cpuid(regs,1);
    // OSXSAVE and AVX must both be present before XGETBV is legal.
    if((regs[2]&0x18000000)!=0x18000000 || (_xgetbv(0)&6)!=6)return {true,false};
#ifdef LWOCR_FAST_FP32
    if(!(regs[2] & (1<<12)))return {true,false};
#endif
    __cpuidex(regs,7,0);
    return {true,(regs[1]&32)!=0};
#elif defined(__x86_64__)
#ifdef LWOCR_FAST_FP32
    if(!__builtin_cpu_supports("fma"))return {true,false};
#endif
    return {true,!!__builtin_cpu_supports("avx2")};
#else
    return {false,false};
#endif
}

struct CpuPolicy {
    int isa = LWOCR_ISA_SCALAR;
    constexpr bool packed() const {return avx2() || isa==LWOCR_ISA_SSE2;}
    constexpr bool avx2() const {return isa==LWOCR_ISA_AVX2;}
    constexpr bool supported() const {return isa!=LWOCR_ISA_AUTO;}
};

// AUTO in the result means no implementation satisfies the request.
constexpr CpuPolicy select_cpu(int request,CpuFeatures caps) {
    if(request==LWOCR_ISA_AUTO)
        return {caps.avx2?LWOCR_ISA_AVX2:caps.sse2?LWOCR_ISA_SSE2:LWOCR_ISA_SCALAR};
    if(request==LWOCR_ISA_SCALAR || (request==LWOCR_ISA_AVX2 && caps.avx2))
        return {request};
    return {LWOCR_ISA_AUTO};
}
inline CpuPolicy auto_cpu() {return select_cpu(LWOCR_ISA_AUTO,cpu_features());}
}
