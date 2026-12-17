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
enum Kernel { Gemm, Point, Spatial, Attention, Normalize, Vector, Tile, Softmax, Top, Wide, Narrow, Compact, Depthwise, Count };

// All graph addresses and lengths are in floats. One serialized queue per engine.
class Device {
    struct State;
    std::unique_ptr<State> state;
public:
    Adapter adapter;
    U capacity=0;
    uint64_t dispatches=0;
    Device(int index,U floats);
    ~Device();
    void begin();
    void beginInput(U dst,const V&);
    void upload(U dst,const V&);
    void run(Kernel,U x,U y,std::initializer_list<U>);
    V read(U offset,U length);
};
}
