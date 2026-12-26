#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include <memory>
#include <string>
#include <stdexcept>
#include <initializer_list>

namespace lw::gpu {
using U=uint32_t;
using V=std::vector<float>;
struct Error:std::runtime_error { using runtime_error::runtime_error; };
struct Adapter { int index; std::string name; bool discrete; };
std::vector<Adapter> enumerate();
enum Kernel { Gemm, Point, Spatial, Attention, Normalize, Vector, Tile, Softmax, Top, Wide, Narrow, Compact, Depthwise, Resize, Qkv, VectorPair, Count };

// All graph addresses and lengths are in floats. One serialized queue per engine.
class Device {
    struct State;
    std::unique_ptr<State> state;
public:
    Adapter adapter;
    static constexpr U stagingWords=8*1024*1024;
    U capacity=0;
    uint64_t dispatches=0;
    Device(int index,U floats);
    ~Device();
    void begin();
    struct Rows {
        const uint8_t* data;
        size_t stride,bytes,height;
        size_t words()const{return (bytes*height+3)/4;}
    };
    void beginInput(U dst,const void* data,size_t words,Rows rows={});
    void upload(U dst,const V&);
    void run(Kernel,U x,U y,std::initializer_list<U>);
    V read(U offset,U length);
};
}
