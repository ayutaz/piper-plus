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
// 192 -- get it wrong and the voice silently changes rather than failing, so
// the padding/truncation rule is exactly the part that needs a test against
// the real code.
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

// The dimension every shipped speaker encoder produces (CAM++ / ECAPA-TDNN).
inline constexpr std::int64_t kSpeakerEmbeddingDim = 192;

// Load a speaker embedding from a raw float32 little-endian binary file.
//
// Format matches the Rust CLI's `--speaker-embedding`
// (src/rust/piper-cli/src/main.rs:load_speaker_embedding), so a file written
// by one runtime is readable by the other. Unlike the .npy-aware loader below
// this one does NOT pad or truncate: the caller compares the length against
// the model's own speaker_embedding dimension and fails on a mismatch, which
// is the behaviour a cross-runtime format needs.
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

// Read a speaker embedding file as it is: a NumPy .npy file when it starts
// with the magic "\x93NUMPY" (format 1.0 or 2.0, float32 data after the
// header), otherwise raw float32 little-endian (loadSpeakerEmbeddingBinIn).
// The file is told apart by its content, not its name, as the Rust, Go and
// C# CLIs do. No padding or truncation: the caller decides what length the
// model needs. Throws when the data is not a whole number of float32.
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
        return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[i]));
    };
    const bool v1 = byteAt(6) < 2;
    const std::size_t lenBytes = v1 ? 2 : 4;
    if (bytes.size() < 8 + lenBytes) {
        throw std::runtime_error("Speaker embedding .npy file is truncated: " + path.string());
    }
    std::uint32_t headerLen = byteAt(8) | (byteAt(9) << 8);
    if (!v1) {
        headerLen |= (byteAt(10) << 16) | (byteAt(11) << 24);
    }
    const std::size_t dataOffset = 8 + lenBytes + headerLen;
    if (dataOffset > bytes.size()) {
        throw std::runtime_error("Speaker embedding .npy file is truncated: " + path.string());
    }
    const std::size_t dataBytes = bytes.size() - dataOffset;
    if (dataBytes % sizeof(float) != 0) {
        throw std::runtime_error("Speaker embedding .npy data (" + std::to_string(dataBytes) +
                                 " bytes) is not a multiple of 4 (float32)");
    }
    std::vector<float> floats(dataBytes / sizeof(float));
    if (!floats.empty()) {
        std::memcpy(floats.data(), bytes.data() + dataOffset, dataBytes);
    }
    return floats;
}

// Pad with zeros or truncate `embedding` to kSpeakerEmbeddingDim, the length
// a zero-shot model reads (the Rust and C# CLIs do the same).
// `onDimensionAdjusted(actual, expected)` is invoked, when set, whenever that
// resize happens. Padding with zeros produces a valid-looking but wrong voice
// rather than an error, so the notification is the only signal the caller
// gets.
inline void fitSpeakerEmbeddingDimIn(
    std::vector<float>& embedding,
    const std::function<void(std::size_t, std::int64_t)>& onDimensionAdjusted = nullptr) {
    if (static_cast<std::int64_t>(embedding.size()) != kSpeakerEmbeddingDim) {
        if (onDimensionAdjusted) {
            onDimensionAdjusted(embedding.size(), kSpeakerEmbeddingDim);
        }
        embedding.resize(kSpeakerEmbeddingDim, 0.0f);
    }
}

// readSpeakerEmbeddingFileIn, then fitSpeakerEmbeddingDimIn: a raw binary
// file (192 float32 = 768 bytes) or a NumPy .npy file (header + 192 float32)
// as 192 values.
inline std::vector<float> loadSpeakerEmbeddingIn(
    const std::filesystem::path& path,
    const std::function<void(std::size_t, std::int64_t)>& onDimensionAdjusted = nullptr) {
    auto embedding = readSpeakerEmbeddingFileIn(path);
    fitSpeakerEmbeddingDimIn(embedding, onDimensionAdjusted);
    return embedding;
}

}  // namespace piper

#endif  // PIPER_PLUS_SPEAKER_EMBEDDING_IO_HPP
