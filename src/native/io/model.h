#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>
#include <nlohmann/json.hpp>

namespace lw {
using Json = nlohmann::json;
using Path = std::filesystem::path;

struct Mapping {
    const unsigned char* data = nullptr;
    size_t size = 0;
    explicit Mapping(const Path&);
    ~Mapping();
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};

struct TensorView {
    std::shared_ptr<const Mapping> owner;
    size_t offset, bytes;
    std::vector<size_t> shape;
    std::vector<float> copy_f32() const;
    bool f32;
};

class Weights {
    std::shared_ptr<const Mapping> file;
    size_t base;
    Json entries;
public:
    explicit Weights(const Path&);
    TensorView require(const std::string&) const;
    Json inventory() const;
};

struct Model {
    Weights weights;
    std::vector<std::string> characters;
    explicit Model(const Path& directory,bool ar=false);
};
}
