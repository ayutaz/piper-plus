// Compatibility declaration for the CoreML provider entry point.
//
// Microsoft.ML.OnnxRuntime packages ship the native library and the common C
// API headers, but omit provider-specific factory headers. The exported symbol
// is part of the official ONNX Runtime C API and is preserved here so the
// macOS C++ consumer can keep CoreML support without depending on a removed
// GitHub release archive.
//
// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "onnxruntime_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

ORT_API_STATUS(OrtSessionOptionsAppendExecutionProvider_CoreML,
               _In_ OrtSessionOptions* options, uint32_t coreml_flags);

#ifdef __cplusplus
}
#endif
