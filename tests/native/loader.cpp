#include "model.h"
#include <fstream>
#include <iostream>

static const auto path = lw::Path(u8"模型 测试.safetensors");
static void write(const std::string& s) {
    std::ofstream f(path,std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(s.data(),s.size());
}
static std::string pack(std::string header) {
    uint64_t n = header.size();
    return std::string(reinterpret_cast<char*>(&n),8)+header+std::string("\0\0\x80\x3f",4);
}
int main() {
    std::string item = R"({"dtype":"F32","shape":[],"data_offsets":[0,4]})";
    std::string good = "{\"x\":"+item+"}";
    write(pack(good));
    {
        auto view = lw::Weights(path).require("x");
        if (view.copy_f32()!=std::vector<float>{1.f}) return 1;
    }
    write(pack(R"({"z":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"x":)" + item + "}"));
    if (lw::Weights(path).require("z").bytes) return 2;
    std::vector<std::string> bad = {"","short","version https://git-lfs.github.com/spec/v1",
        std::string(8,'\xff'),pack(good)+"x",pack(good).substr(0,10),
        pack("{\"x\":"+item+",\"x\":"+item+"}"),pack("{\"x\":"+item+",\"y\":"+item+"}"),
        pack(R"({"x":{"dtype":"F32","shape":[0],"data_offsets":[4,4]}})"),
        pack(R"({"x":{"dtype":"F32","shape":[9223372036854775808],"data_offsets":[0,4]}})"),
        pack(R"({"x":{"dtype":"F32","shape":[],"data_offsets":[1,5]}})"),
        pack(R"({"x":{"dtype":"BAD","shape":[],"data_offsets":[0,4]}})"),
        pack(std::string(64,'[')+std::string(64,']'))};
    for (const auto& b : bad) {
        write(b);
        try { lw::Weights weights(path); return 3; }
        catch (const std::exception&) {}
    }
    std::filesystem::remove(path);
    std::cout << bad.size() << " invalid files rejected\n";
}
