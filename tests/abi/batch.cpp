#include "lw_openocr.h"
#include <cmath>
#include <string>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <nlohmann/json.hpp>

static void check(int code) {
    if (code != LWOCR_OK) throw std::runtime_error(lwocr_last_error());
}

int main(int argc, char** argv) try {
    bool ar=argc==3 && std::string(argv[2])=="--ar";
    if (argc != 2 && !ar) return 1;
    lwocr_config cfg{};
    check(lwocr_config_init(&cfg, sizeof(cfg)));
    cfg.model_dir_utf8 = argv[1];
    if(ar){cfg.mode=LWOCR_REC_AR;cfg.threads=2;}
    cfg.logical_batch = 2;
    cfg.micro_batch = 1;
    lwocr_context* context = nullptr;
    check(lwocr_create(&cfg, &context));
    std::unique_ptr<lwocr_context, decltype(&lwocr_destroy)> owner(context, lwocr_destroy);
    std::vector<lwocr_image> batch;
    std::vector<std::vector<uint8_t>> storage;
    int h, w;
    while (std::cin >> h >> w) {
        if (h < 1 || w < 1 || h > 4096 || w > 4096) return 2;
        const int stride = w * 3 + 7;
        auto& data = storage.emplace_back(h * stride, 0x55);
        std::ifstream file(std::to_string(batch.size()) + ".raw", std::ios::binary);
        for (int i = 0; i < h; ++i)
            if (!file.read(reinterpret_cast<char*>(data.data() + i * stride), w * 3)) return 3;
        batch.push_back({sizeof(lwocr_image), w, h, stride, LWOCR_BGR8,
                         data.data(), data.size() - 7});
    }
    if (batch.empty()) return 4;
    lwocr_result* result = nullptr;
    check(lwocr_recognize_batch(context, batch.data(), uint32_t(batch.size()), &result));
    std::unique_ptr<lwocr_result, decltype(&lwocr_result_free)> output(result, lwocr_result_free);
    storage.clear();
    owner.reset();
    if (lwocr_result_count(result) != batch.size()) return 5;
    auto items = nlohmann::json::array();
    for (uint32_t i = 0; i < batch.size(); ++i) {
        lwocr_item_view item{};
        item.struct_size = sizeof(item);
        check(lwocr_result_get(result, i, &item));
        if (item.source_index != i || item.flags != 3 || item.quad || item.polygon ||
            !item.text_utf8 || !std::isfinite(item.rec_score)) return 6;
        items.push_back({std::string(item.text_utf8, item.text_bytes), item.rec_score});
    }
    std::cout << items.dump() << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 7;
}
