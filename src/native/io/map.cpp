#include "model.h"
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lw {
static_assert(sizeof(size_t) == 8, "64-bit platform required");
Mapping::Mapping(const Path& path) {
#ifdef _WIN32
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path.u8string());
    LARGE_INTEGER n{};
    HANDLE m = nullptr;
    if (GetFileSizeEx(f, &n) && n.QuadPart > 0) {
        size = static_cast<size_t>(n.QuadPart);
        m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    }
    CloseHandle(f);
    if (m) {
        data = static_cast<const unsigned char*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(m);
    }
#else
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + path.u8string());
    struct stat st{};
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0) {
        size = st.st_size;
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p != MAP_FAILED) data = static_cast<const unsigned char*>(p);
    }
    close(fd);
#endif
    if (!data) throw std::runtime_error("empty or unmappable file: " + path.u8string());
}

Mapping::~Mapping() {
#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    munmap(const_cast<unsigned char*>(data), size);
#endif
}
}
