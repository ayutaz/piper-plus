// Self-contained phoneme-to-ID conversion.
// Replaces piper-phonemize/phoneme_ids.hpp to eliminate the header dependency.
// The ID layout follows the training-side preprocessing (Issue #1067).

#ifndef PIPER_PHONEME_IDS_HPP
#define PIPER_PHONEME_IDS_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "phoneme_parser.hpp" // piper::Phoneme = char32_t

namespace piper {

// PhonemeId and PhonemeIdMap are defined in phoneme_parser.hpp.

// config.json phoneme_id_aliases (docs/spec/phoneme-alias-contract.toml):
// the codepoint of an alias key -> its canonical key as written in the
// config. The alias keys are ordinary phoneme_id_map keys (they encode like
// any other); this only lets the reverse map skip them and --phoneme-silence
// refuse them.
using PhonemeIdAliases = std::map<Phoneme, std::string>;

struct PhonemeIdConfig {
  Phoneme pad = U'_';
  Phoneme bos = U'^';
  Phoneme eos = U'$';

  bool interspersePad = true;
  bool addBos = true;
  bool addEos = true;

  // Phoneme ID map loaded from the model's config.json.
  std::shared_ptr<PhonemeIdMap> phonemeIdMap;
};

// Convert a vector of phoneme codepoints to phoneme IDs using the provided map.
// Optionally adds BOS/EOS symbols and inter-phoneme padding.
// Missing phonemes are tracked in `missingPhonemes` (phoneme -> count).
//
// With interspersePad the layout is the one the multilingual models were
// trained on (_post_process_ids in
// src/python/piper_train/tools/prepare_multilingual_dataset.py):
//
//   BOS, PAD, (id, PAD)..., EOS
//
// PAD follows every ID, except an ID that is itself PAD (the pause `_`), and a
// phoneme that maps to several IDs gets PAD after each of them (Issue #1067).
// Without interspersePad (openjtalk) the IDs are written one after another.
//
// `sourceIndex`, when given, receives one entry per ID appended to
// `phonemeIds`: the index in `phonemes` the ID came from, or -1 for BOS, PAD
// and EOS. The callers use it to put each phoneme's prosody on its IDs.
inline void phonemes_to_ids(const std::vector<Phoneme>& phonemes, PhonemeIdConfig& config,
                            std::vector<PhonemeId>& phonemeIds,
                            std::map<Phoneme, std::size_t>& missingPhonemes,
                            std::vector<std::ptrdiff_t>* sourceIndex = nullptr) {
    if (!config.phonemeIdMap) {
        return;
    }

    auto& idMap = *config.phonemeIdMap;
    const std::vector<PhonemeId>* padIds = nullptr;
    if (config.interspersePad) {
        auto padIt = idMap.find(config.pad);
        if (padIt != idMap.end()) {
            padIds = &padIt->second;
        }
    }

    auto append = [&](PhonemeId id, std::ptrdiff_t source) {
        phonemeIds.push_back(id);
        if (sourceIndex) {
            sourceIndex->push_back(source);
        }
    };
    auto appendPad = [&]() {
        if (padIds && !padIds->empty()) {
            append(padIds->front(), -1);
        }
    };
    auto isPad = [&](PhonemeId id) {
        return padIds && std::find(padIds->begin(), padIds->end(), id) != padIds->end();
    };

    // BOS, then one PAD
    if (config.addBos) {
        auto it = idMap.find(config.bos);
        if (it != idMap.end()) {
            for (auto id : it->second) {
                append(id, -1);
            }
            appendPad();
        }
    }

    // Phonemes, each ID followed by PAD unless it is PAD
    for (std::size_t i = 0; i < phonemes.size(); ++i) {
        auto it = idMap.find(phonemes[i]);
        if (it == idMap.end()) {
            missingPhonemes[phonemes[i]]++;
            continue;
        }
        for (auto id : it->second) {
            append(id, static_cast<std::ptrdiff_t>(i));
            if (padIds && !isPad(id)) {
                appendPad();
            }
        }
    }

    // EOS
    if (config.addEos) {
        auto it = idMap.find(config.eos);
        if (it != idMap.end()) {
            for (auto id : it->second) {
                append(id, -1);
            }
        }
    }
}

} // namespace piper

#endif // PIPER_PHONEME_IDS_HPP
