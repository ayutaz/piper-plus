// Speaker-embedding file loading, shared by src/cpp/main.cpp and
// src/cpp/tests/test_speaker_embedding.cpp.
//
// Both loaders lived in main.cpp: `loadSpeakerEmbeddingBin` as `static`
// (internal linkage, unreachable from anywhere) and `loadSpeakerEmbedding`
// in a translation unit that defines `main()`, so no test could link either.
// test_speaker_embedding.cpp therefore carried a hand-written copy and said
// so:
//
//     // Standalone reimplementation of loadSpeakerEmbedding() from main.cpp.
//     // We replicate the logic here rather than including main.cpp ...
//     // If the production implementation ever changes, this mirror must be
//     // updated.
//
// That last line is the problem: nothing enforces it, and a mirror cannot
// catch drift in the thing it mirrors (issue #703). What these functions
// decide is how many floats a file yields and what happens when that is not
// the model's width -- get it wrong and the voice silently changes rather than
// failing, so the padding/truncation rule is exactly the part that needs a
// test against the real code.
//
// The readers never pad or truncate, and no width is assumed here.
// fitSpeakerEmbeddingDimIn pads with zeros or truncates to a width the caller
// gives: the CLI's --speaker-embedding file for a zero-shot model
// (speaker_embedding without a mask) is fitted to the width the voice resolved
// at load (ModelSession::speakerEmbeddingDim: the graph's static width, else
// config.json's speaker_embedding_dim, #1082; docs/spec/onnx-io-signature.toml
// [runtime_feed], docs/spec/inference-input-contract.toml
// [speaker_embedding.resolution]), as the Rust and C# CLIs do. A model with a
// mask, the JSONL speaker_embedding and the C API reject another length
// ("piper-plus: speaker_embedding: wrong-dim") instead.
//
// Warnings go through a callback rather than spdlog so this header stays
// dependency-free; main.cpp passes a lambda that calls spdlog::warn.
//
// Depends only on the standard library, so the test links neither onnxruntime
// nor spdlog.

#ifndef PIPER_PLUS_SPEAKER_EMBEDDING_IO_HPP
#define PIPER_PLUS_SPEAKER_EMBEDDING_IO_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace piper {

// Load a speaker embedding from a raw float32 little-endian binary file.
//
// Format matches the Rust CLI's `--speaker-embedding`
// (src/rust/piper-cli/src/main.rs:load_speaker_embedding), so a file written
// by one runtime is readable by the other. It does NOT pad or truncate: the
// caller decides what another length means for the model it feeds.
inline std::vector<float> loadSpeakerEmbeddingBinIn(
    const std::filesystem::path &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f.good()) {
    throw std::runtime_error("Failed to open speaker embedding file: " +
                             path.string());
  }
  const auto bytes = static_cast<std::streamsize>(f.tellg());
  if (bytes < 0) {
    throw std::runtime_error("Failed to stat speaker embedding file: " +
                             path.string());
  }
  if (bytes % 4 != 0) {
    throw std::runtime_error("Speaker embedding file size (" +
                             std::to_string(bytes) +
                             " bytes) is not a multiple of 4 (float32)");
  }
  f.seekg(0, std::ios::beg);
  std::vector<float> floats(static_cast<std::size_t>(bytes) / sizeof(float));
  if (!floats.empty()) {
    f.read(reinterpret_cast<char *>(floats.data()), bytes);
    if (!f) {
      throw std::runtime_error("Failed to read speaker embedding file: " +
                               path.string());
    }
  }
  return floats;
}

namespace detail {

// The value of `key` in an .npy header (a Python dict literal), from the
// first character after the colon; npos when the key is missing.
inline std::size_t npyHeaderValue(const std::string& header, const std::string& key) {
    for (const char quote : {'\'', '"'}) {
        const auto at = header.find(quote + key + quote);
        if (at == std::string::npos) {
            continue;
        }
        auto pos = header.find(':', at + key.size() + 2);
        if (pos == std::string::npos) {
            return std::string::npos;
        }
        pos = header.find_first_not_of(" \t", pos + 1);
        return pos;
    }
    return std::string::npos;
}

[[noreturn]] inline void npyError(const std::filesystem::path& path, const std::string& what) {
    throw std::runtime_error("Speaker embedding .npy file " + path.string() + ": " + what);
}

}  // namespace detail

// Read a speaker embedding file: a NumPy .npy file when it starts with the
// magic "\x93NUMPY", otherwise raw float32 little-endian
// (loadSpeakerEmbeddingBinIn). The file is told apart by its content, not its
// name, as the Rust, Go and C# CLIs do. No padding or truncation: the caller
// decides what length the model needs.
//
// An .npy file is read as the Python runtime's np.load(path).flatten() cast
// to float32, narrowed to what an embedding can be (issue #1422,
// tests/fixtures/speaker_embedding/cases.json): format 1.0 / 2.0 / 3.0;
// descr <f4, >f4, <f8 or >f8 (float64 cast to float32), any other is an
// error naming "dtype"; the values in C order, so fortran_order is read only
// with at most one dimension above 1 (else an error naming "fortran_order");
// fewer data bytes than the shape needs is an error naming "truncated", bytes
// after them are ignored, as np.load does.
inline std::vector<float> readSpeakerEmbeddingFileIn(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.good()) {
        throw std::runtime_error("Cannot open speaker embedding file: " + path.string());
    }
    const std::string bytes((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
    if (bytes.size() < 6 || bytes.compare(0, 6, "\x93NUMPY") != 0) {
        return loadSpeakerEmbeddingBinIn(path);
    }

    // magic(6) + major(1) + minor(1) + headerLen (uint16 LE in 1.0, uint32 LE
    // from 2.0) + header + data.
    const auto byteAt = [&bytes](std::size_t i) {
        return static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i]));
    };
    const bool v1 = byteAt(6) < 2;
    const std::size_t lenBytes = v1 ? 2 : 4;
    if (bytes.size() < 8 + lenBytes) {
        detail::npyError(path, "truncated header");
    }
    std::uint64_t headerLen = byteAt(8) | (byteAt(9) << 8);
    if (!v1) {
        headerLen |= (byteAt(10) << 16) | (byteAt(11) << 24);
    }
    const std::uint64_t dataOffset = 8 + lenBytes + headerLen;
    if (dataOffset > bytes.size()) {
        detail::npyError(path, "truncated header");
    }
    const std::string header = bytes.substr(8 + lenBytes, static_cast<std::size_t>(headerLen));

    // descr
    auto pos = detail::npyHeaderValue(header, "descr");
    if (pos == std::string::npos || (header[pos] != '\'' && header[pos] != '"')) {
        detail::npyError(path, "no readable 'descr' in the header (dtype)");
    }
    const auto descrEnd = header.find(header[pos], pos + 1);
    if (descrEnd == std::string::npos) {
        detail::npyError(path, "no readable 'descr' in the header (dtype)");
    }
    const std::string descr = header.substr(pos + 1, descrEnd - pos - 1);
    std::size_t itemSize = 0;
    if (descr == "<f4" || descr == ">f4") {
        itemSize = 4;
    } else if (descr == "<f8" || descr == ">f8") {
        itemSize = 8;
    } else {
        detail::npyError(
            path, "unsupported dtype '" + descr + "' (float32 or float64: <f4, >f4, <f8, >f8)");
    }
    const bool bigEndian = descr[0] == '>';

    // fortran_order
    pos = detail::npyHeaderValue(header, "fortran_order");
    bool fortran = false;
    if (pos != std::string::npos && header.compare(pos, 4, "True") == 0) {
        fortran = true;
    } else if (pos == std::string::npos || header.compare(pos, 5, "False") != 0) {
        detail::npyError(path, "no readable 'fortran_order' in the header");
    }

    // shape
    pos = detail::npyHeaderValue(header, "shape");
    const auto shapeEnd = pos == std::string::npos ? pos : header.find(')', pos);
    if (pos == std::string::npos || header[pos] != '(' || shapeEnd == std::string::npos) {
        detail::npyError(path, "no readable 'shape' in the header");
    }
    std::uint64_t count = 1;
    int dimsAboveOne = 0;
    const std::uint64_t maxCount = bytes.size();
    for (std::size_t k = pos + 1; k < shapeEnd;) {
        k = header.find_first_not_of(" ,", k);
        if (k == std::string::npos || k >= shapeEnd) {
            break;
        }
        if (header[k] < '0' || header[k] > '9') {
            detail::npyError(path, "no readable 'shape' in the header");
        }
        std::uint64_t dim = 0;
        while (k < shapeEnd && header[k] >= '0' && header[k] <= '9') {
            dim = dim * 10 + static_cast<std::uint64_t>(header[k] - '0');
            if (dim > maxCount) {
                detail::npyError(path, "truncated data (the shape needs more bytes than the file)");
            }
            ++k;
        }
        if (dim > 1) {
            ++dimsAboveOne;
        }
        count *= dim;
        if (count > maxCount) {
            detail::npyError(path, "truncated data (the shape needs more bytes than the file)");
        }
    }
    if (fortran && dimsAboveOne > 1) {
        detail::npyError(path,
                         "fortran_order with more than one dimension above 1 is not read "
                         "(save the array in C order)");
    }

    const std::uint64_t needed = count * itemSize;
    if (bytes.size() - dataOffset < needed) {
        detail::npyError(path, "truncated data: the shape needs " + std::to_string(needed) +
                                   " bytes, the file has " +
                                   std::to_string(bytes.size() - dataOffset));
    }

    std::vector<float> floats(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < floats.size(); ++i) {
        const std::size_t at = static_cast<std::size_t>(dataOffset) + i * itemSize;
        std::uint64_t bits = 0;
        for (std::size_t b = 0; b < itemSize; ++b) {
            const std::size_t shift = bigEndian ? (itemSize - 1 - b) : b;
            bits |= byteAt(at + b) << (8 * shift);
        }
        if (itemSize == 4) {
            const auto bits32 = static_cast<std::uint32_t>(bits);
            std::memcpy(&floats[i], &bits32, sizeof(float));
        } else {
            double value = 0.0;
            std::memcpy(&value, &bits, sizeof(double));
            floats[i] = static_cast<float>(value);
        }
    }
    return floats;
}

// Pad with zeros or truncate `embedding` to `dim`, the width of the zero-shot
// model's speaker_embedding input resolved at load (the Rust and C# CLIs do
// the same). A `dim` of 0 or less (no speaker_embedding input) leaves the
// values alone. An empty embedding is an error, not `dim` zeros: only one
// with at least one value is padded (the Rust and Go CLIs reject an empty
// file too). `onDimensionAdjusted(actual, expected)` is invoked, when set,
// whenever that resize happens. Padding with zeros produces a valid-looking
// but wrong voice rather than an error, so the notification is the only
// signal the caller gets.
inline void fitSpeakerEmbeddingDimIn(
    std::vector<float>& embedding, std::int64_t dim,
    const std::function<void(std::size_t, std::int64_t)>& onDimensionAdjusted = nullptr) {
    if (dim <= 0) return;
    if (embedding.empty()) {
        throw std::runtime_error("Speaker embedding file is empty (no values)");
    }
    if (static_cast<std::int64_t>(embedding.size()) != dim) {
        if (onDimensionAdjusted) {
            onDimensionAdjusted(embedding.size(), dim);
        }
        embedding.resize(static_cast<std::size_t>(dim), 0.0f);
    }
}

// readSpeakerEmbeddingFileIn, then fitSpeakerEmbeddingDimIn: a raw binary
// file (float32) or a NumPy .npy file as `dim` values.
inline std::vector<float> loadSpeakerEmbeddingIn(
    const std::filesystem::path& path, std::int64_t dim,
    const std::function<void(std::size_t, std::int64_t)>& onDimensionAdjusted = nullptr) {
    auto embedding = readSpeakerEmbeddingFileIn(path);
    fitSpeakerEmbeddingDimIn(embedding, dim, onDimensionAdjusted);
    return embedding;
}

}  // namespace piper

#endif  // PIPER_PLUS_SPEAKER_EMBEDDING_IO_HPP
