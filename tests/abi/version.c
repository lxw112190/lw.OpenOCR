#include "lw_openocr.h"
int main(void) {
    uint32_t (LWOCR_CALL *query)(void) = lwocr_get_abi_version;
    return query() == 1u && query() == LWOCR_ABI_VERSION ? 0 : 1;
}
