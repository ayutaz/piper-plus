#pragma once

// The decoder hop size of a voice, read from its config.json.
//
// docs/spec/phoneme-timing-contract.toml [calculation]: hop_length is the
// config's `audio.hop_size`; when it is absent, not an integer or not
// positive, `default_hop_length` (256) is used. Python
// (`PiperConfig.hop_size`), Rust, Go, C# and WASM read it the same way.
//
// One function for every C++ caller (the CLI's timing JSON, the SSML segment
// offsets, the trims in piper.cpp). The CLI used to pass the constant 256 for
// `frame_shift_ms`, so a model with another hop wrote a frame shift that did
// not match its frames (issue #1084 item 2).

#include <limits>

#include "json.hpp"

namespace piper {

constexpr int kDefaultHopSize = 256;

inline int configHopSize(const nlohmann::json& configRoot) {
    if (configRoot.is_object() && configRoot.contains("audio")) {
        const auto& audio = configRoot["audio"];
        if (audio.is_object() && audio.contains("hop_size") &&
            audio["hop_size"].is_number_integer()) {
            const auto hop = audio["hop_size"].get<long long>();
            if (hop > 0 && hop <= std::numeric_limits<int>::max()) {
                return static_cast<int>(hop);
            }
        }
    }
    return kDefaultHopSize;
}

}  // namespace piper
