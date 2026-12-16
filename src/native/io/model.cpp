#include "model.h"
#include "schema.inc"
#include "ar_schema.inc"
#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>

namespace lw {
static void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

static Json parse(const unsigned char* p, size_t n) {
    using Event = Json::parse_event_t;
    std::vector<std::set<std::string>> stack;
    size_t events = 0;
    check(!std::memchr(p, 0, n), "embedded NUL");
    return Json::parse(p, p+n, [&](int depth, Event e, Json& x) {
        check(depth <= 32 && ++events <= 500000, "JSON complexity limit");
        if (e == Event::object_start) stack.emplace_back();
        if (e == Event::key)
            check(stack.back().insert(x.get<std::string>()).second, "duplicate key");
        if (e == Event::object_end) stack.pop_back();
        return true;
    });
}

static Json read_json(const Path& path) {
    Mapping file(path);
    check(file.size <= 4194304, "oversize JSON");
    return parse(file.data, file.size);
}

static size_t natural(const Json& n) {
    check(n.is_number_unsigned(), "unsigned integer required");
    return n.get<size_t>();
}

Weights::Weights(const Path& path) : file(std::make_shared<Mapping>(path)) {
    auto p = file->data;
    check(file->size >= 8, "truncated size");
    check(std::memcmp(p, "version ", 8) != 0, "Git LFS pointer, download real weights");
    size_t len = 0;
    for (unsigned i = 0; i < 8; ++i) len |= size_t(p[i]) << (8*i);
    check(len && len <= 100000000 && len <= file->size-8 && p[8]=='{', "bad header");
    base = 8 + len;
    entries = parse(p+8, len);
    check(entries.is_object() && entries.size() <= 10000, "bad tensor table");
    std::vector<std::pair<size_t,size_t>> spans;
    for (const auto& [name,t] : entries.items()) {
        if (name == "__metadata__") {
            check(t.is_object(), "bad metadata");
            for (const auto& v : t) check(v.is_string(), "bad metadata value");
            continue;
        }
        const auto& shape = t.at("shape");
        const auto& offsets = t.at("data_offsets");
        check(t.size()==3 && shape.is_array() && shape.size()<=16 &&
              offsets.is_array() && offsets.size()==2, "bad descriptor: "+name);
        size_t first = natural(offsets.at(0)), end = natural(offsets.at(1));
        check(first<=end && end<=file->size-base, "invalid offsets: "+name);
        const auto& type = t.at("dtype");
        check(type=="F32" || type=="I64", "unsupported dtype: "+name);
        size_t bytes = type=="F32" ? 4 : 8;
        for (auto& dim : shape) {
            size_t d = natural(dim);
            check(!d || bytes <= SIZE_MAX/d, "shape overflow");
            bytes *= d;
        }
        check(end-first==bytes, "size mismatch: "+name);
        spans.emplace_back(first,end);
    }
    std::sort(spans.begin(), spans.end());
    size_t cursor = 0;
    for (auto [start,end] : spans) {
        check(start==cursor, "overlap or gap");
        cursor = end;
    }
    check(cursor==file->size-base, "unindexed bytes");
}

TensorView Weights::require(const std::string& key) const {
    check(key!="__metadata__" && entries.contains(key), "missing tensor: "+key);
    const auto& t = entries.at(key);
    auto& a = t.at("data_offsets");
    return {file, base+natural(a.at(0)), natural(a.at(1))-natural(a.at(0)),
            t.at("shape").get<std::vector<size_t>>(), t.at("dtype")=="F32"};
}

std::vector<float> TensorView::copy_f32() const {
    static_assert(sizeof(float)==4);
    check(f32 && owner && offset<=owner->size && bytes<=owner->size-offset && bytes%4==0,
          "invalid F32 view");
    std::vector<float> out(bytes/4);
    if (bytes) std::memcpy(out.data(),owner->data+offset,bytes);
    return out;
}

Json Weights::inventory() const {
    Json tensors = entries, counts = Json::object();
    Json meta = tensors.value("__metadata__", Json::object());
    tensors.erase("__metadata__");
    size_t total = 0;
    for (auto& [key,t] : tensors.items()) {
        auto type = t.at("dtype").get<std::string>();
        counts[type] = counts.value(type,0)+1;
        total += require(key).bytes/(type=="F32"?4:8);
    }
    return {{"file_bytes",file->size},{"elements",total},{"tensor_count",tensors.size()},
            {"tensors",tensors},{"metadata",meta},{"dtype_counts",counts}};
}

Model::Model(const Path& dir,bool ar) : weights(dir/"model.safetensors") {
    auto config = read_json(dir/"config.json");
    auto chars = read_json(dir/"characters.json");
    check(chars.is_array() && chars.size()==(ar?19687u:19685u) &&
          (ar ? chars.at(0)=="</s>" && chars.at(19685)=="<s>" && chars.at(19686)=="<pad>"
              : chars.at(0)=="blank") &&
          config.at("characters")==chars, "dictionary mismatch");
    characters = chars.get<std::vector<std::string>>();
    config.erase("characters");
    auto schema = Json::parse(ar?ar_schema:rec_schema);
    check(config==schema.at("config"), "unsupported REC config");
    auto& expected = schema.at("weights");
    check(weights.inventory().at("tensor_count")==expected.size(), "tensor count mismatch");
    for (auto& [name,item] : expected.items()) {
        auto view = weights.require(name);
        check(view.shape==item.at(1).get<std::vector<size_t>>() &&
              view.f32==(item.at(0)=="F32"), "wrong tensor: "+name);
    }
}
}
