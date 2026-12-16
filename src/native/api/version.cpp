#include "lw_openocr.h"

extern "C" uint32_t LWOCR_CALL lwocr_get_abi_version(void) {
    return LWOCR_ABI_VERSION;
}
