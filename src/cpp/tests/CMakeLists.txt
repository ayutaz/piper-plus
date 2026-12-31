# C++ Tests CMake configuration

# Resolve ONNX Runtime paths (Windows uses ONNXRUNTIME_INCLUDE_DIR/ONNXRUNTIME_LIB, Linux/macOS uses ort/ prefix)
if(ONNXRUNTIME_INCLUDE_DIR)
    set(ORT_INCLUDE_DIR ${ONNXRUNTIME_INCLUDE_DIR})
else()
    set(ORT_INCLUDE_DIR ${CMAKE_BINARY_DIR}/ort/include)
endif()

if(ONNXRUNTIME_LIB)
    get_filename_component(ORT_LIB_DIR ${ONNXRUNTIME_LIB} DIRECTORY)
else()
    set(ORT_LIB_DIR ${CMAKE_BINARY_DIR}/ort/lib)
endif()

# Add global compile definitions for all tests
add_compile_definitions(SPDLOG_FMT_EXTERNAL=1)
add_compile_definitions(FMT_HEADER_ONLY=1)

# Macro: Link OpenJTalk static library and dependencies to a test target
macro(link_openjtalk_to_test target_name)
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_BINARY_DIR}/oj/include
        ${CMAKE_BINARY_DIR}/oj/include/openjtalk
        # hts_stub/include: OpenJTalk ヘッダーの HTS_engine.h 依存を満たす互換シム
        ${CMAKE_BINARY_DIR}/hts_stub/include
    )
    if(WIN32)
        target_link_libraries(${target_name} ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)
    else()
        target_link_libraries(${target_name} ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
    endif()
    # hts_engine_stub: HTS 合成は不使用。OpenJTalk のリンク時シンボル解決にのみ必要。
    if(TARGET hts_engine_stub)
        target_link_libraries(${target_name} hts_engine_stub)
    endif()
    if(TARGET openjtalk_external)
        add_dependencies(${target_name} openjtalk_external)
    endif()
endmacro()

# Test sources
set(TEST_SOURCES
    test_phonemize.cpp
    test_piper_core.cpp
    test_openjtalk_security.cpp
    test_openjtalk_error_handling.cpp
    test_gpu_device_id.cpp
    test_phoneme_parser.cpp
    test_inline_phoneme_contract.cpp
    test_streaming.cpp
    test_phoneme_timing_text_path.cpp
    test_synthesize_append_scope.cpp
    test_rms_trim_entry.cpp
    test_ssml_synth.cpp
    test_streaming_simple.cpp
    test_streaming_raw_phonemes.cpp
    test_n_variants.cpp
    test_question_markers.cpp
    test_model_speaker_detection.cpp
    test_custom_dictionary.cpp
    test_custom_dictionary_contract.cpp
    test_text_input.cpp
    test_model_manager.cpp
    test_download_utils.cpp
    test_multilingual_g2p.cpp
    test_swedish_phonemize.cpp
    test_short_text_mitigation.cpp
    test_split_sentences.cpp
    test_zh_en_loanword.cpp
    test_g2p_parallelism.cpp
    test_speaker_encoder_golden.cpp
    test_voice_cloning_cli.cpp
    test_phoneme_silence_cli.cpp
    test_speaker_embedding.cpp
    test_channels_convention.cpp
    test_output_name.cpp
    test_cli_streaming.cpp
)

# Add Unix-only tests (require open_jtalk binary or Unix APIs)
if(NOT WIN32 AND NOT MSVC)
    list(APPEND TEST_SOURCES
        test_dictionary_manager.cpp
        test_openjtalk_optimized.cpp
    )
endif()

# Add prosody inference test only when ONNX Runtime headers are available
if(EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h" OR EXISTS "${CMAKE_BINARY_DIR}/pi/include/onnxruntime_cxx_api.h")
    list(APPEND TEST_SOURCES test_prosody_inference.cpp)
    # Speaker Encoder E2E gate also requires ONNX Runtime (skips at runtime
    # when PIPER_PLUS_SPEAKER_ENCODER_ONNX_PATH is unset, but compilation needs
    # the C++ API headers).
    list(APPEND TEST_SOURCES test_speaker_encoder_e2e.cpp)
endif()

# Issue #426: speaker_embedding inference fallback gate. Uses `piper.hpp` only
# (no direct ORT headers needed), so we gate on `piper_common` target existence
# rather than the broken `${ORT_INCLUDE_DIR}` / `pi/include` checks above
# (which silently evaluate to false → those gated tests are unbuilt on dev too,
# but that's a pre-existing issue out of scope for this PR). Auto-skips at
# runtime when the fixture has not been generated.
if(TARGET piper_common)
    list(APPEND TEST_SOURCES test_speaker_embedding_inference.cpp)
    # v1.12.0 multi-codepoint phoneme leak (ɔɪ/œ̃/ɐ̃) regression guard. Uses
    # `piper.hpp` + exercises parsePhonemizeConfig() / isSingleCodepoint() from
    # piper.cpp, so it links the full library like test_speaker_embedding_inference.
    list(APPEND TEST_SOURCES test_phonemize_config.cpp)
    # Issue #1066: phoneme tokens -> IDs against the training-side golden
    # (tests/fixtures/g2p/encode_training_layout.json) with the functions the
    # multilingual text path uses. No model or dictionary is needed.
    list(APPEND TEST_SOURCES test_encode_training_layout.cpp)
    # Issue #1011: the phoneme type passed to parsePhonemeString() by the
    # [[ ]] notation (piper.cpp) and the raw phoneme input (main.cpp) is the
    # piper.hpp PhonemeType enum. Calls phonemizeText(), so it links the full
    # library; no model is needed.
    list(APPEND TEST_SOURCES test_phoneme_type_contract.cpp)
    # The openjtalk text path against the Python runtime's IDs and prosody
    # (tests/fixtures/g2p/ja_openjtalk_runtime_ids.json). Calls phonemizeText()
    # with the post9 dictionary the build extracts; no model is needed.
    if(DEFINED OPENJTALK_DIC_DIR)
        list(APPEND TEST_SOURCES test_openjtalk_runtime_ids.cpp)
        # The multilingual text path against the training side's IDs and
        # prosody_features rows (tests/fixtures/g2p/text_prosody_cases.json).
        # Calls phonemizeText(); the ja cases use the post9 dictionary.
        list(APPEND TEST_SOURCES test_text_prosody_parity.cpp)
    endif()
    # Issue #1073: warmupModel() against the in-tree model -- counts the ORT
    # Run() calls it completes and checks PIPER_PLUS_DISABLE_WARMUP.
    list(APPEND TEST_SOURCES test_warmup.cpp)
    # Issues #1071 / #1082: how config.json is read (scales precedence,
    # phoneme_type, speaker_embedding width) against
    # tests/fixtures/config/config_interpretation_cases.json, through the
    # resolvers and loadVoice. Links the full library like test_warmup.
    list(APPEND TEST_SOURCES test_config_interpretation.cpp)
endif()

# Create test executables
foreach(test_source ${TEST_SOURCES})
    get_filename_component(test_name ${test_source} NAME_WE)
    add_executable(${test_name} ${test_source})

    # Base libraries
    target_link_libraries(${test_name}
        gtest
        gtest_main
    )

    # Add Windows-specific library directories for all tests
    if(WIN32)
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/fi/lib
            ${CMAKE_BINARY_DIR}/si/lib
        )

        # Issue #383 follow-up: Windows ML ships an out-of-date
        # onnxruntime.dll under C:\Windows\System32. When a test exe has no
        # DLL alongside it, the loader picks up that older DLL and ORT
        # rejects the modern model with "The given version [N] is not
        # supported, only version 1 to 10 is supported in this build."
        # Copy the bundled ORT DLLs next to every test exe so the loader
        # finds the matching version first.
        if(ONNXRUNTIME_DLL)
            add_custom_command(TARGET ${test_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ONNXRUNTIME_DLL}"
                    "$<TARGET_FILE_DIR:${test_name}>/onnxruntime.dll"
                COMMENT "Staging onnxruntime.dll next to ${test_name}"
            )
            get_filename_component(_ORT_DLL_DIR "${ONNXRUNTIME_DLL}" DIRECTORY)
            file(GLOB _ORT_PROVIDER_DLLS "${_ORT_DLL_DIR}/onnxruntime_providers*.dll")
            foreach(_ort_dll ${_ORT_PROVIDER_DLLS})
                add_custom_command(TARGET ${test_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${_ort_dll}"
                        "$<TARGET_FILE_DIR:${test_name}>/"
                    COMMENT "Staging ORT provider DLL next to ${test_name}"
                )
            endforeach()
        endif()
    endif()

    # Add spdlog/fmt dependencies for all tests
    if(TARGET spdlog_external)
        add_dependencies(${test_name} spdlog_external)
    endif()
    if(TARGET fmt_external)
        add_dependencies(${test_name} fmt_external)
    endif()

    # Add include directories for spdlog/fmt
    target_include_directories(${test_name} PRIVATE
        ${CMAKE_SOURCE_DIR}/cmake/ort_compat
        ${CMAKE_BINARY_DIR}/si/include
        ${CMAKE_BINARY_DIR}/fi/include
    )

    # Link additional dependencies for dictionary manager test
    if(${test_name} STREQUAL "test_dictionary_manager" AND NOT WIN32 AND NOT MSVC)
        target_sources(${test_name} PRIVATE
            ../openjtalk_dictionary_manager.c
            ../piper_proc_exec.c
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        target_compile_definitions(${test_name} PRIVATE
            OPENJTALK_DIC_PATH="../share/open_jtalk/dic"
        )
    endif()

    # test_download_utils includes ../download_validation.hpp, i.e. the
    # PRODUCTION shell-injection / path-traversal validators rather than
    # hand-written copies (issue #703). Header-only and dependency-free, so no
    # extra link libraries and no piper.cpp linkage -- only the include path.
    # test_channels_convention includes ../wavfile.hpp and
    # ../phoneme_timing_concat.hpp, i.e. the PRODUCTION header writer and the
    # timing cursor, to check they read one sample count the same way
    # (issue #693). Both are header-only and ORT-free.
    if(${test_name} STREQUAL "test_channels_convention")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    if(${test_name} STREQUAL "test_download_utils")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    # test_short_text_mitigation now includes ../trim_helpers.hpp, i.e. the
    # PRODUCTION trim helpers rather than hand-written copies, so it needs the
    # src/cpp include path and spdlog (one debug line per helper). It still
    # links no piper.cpp: the helpers are header-only inline functions, so the
    # suite stays model-free and onnxruntime-free.
    if(${test_name} STREQUAL "test_short_text_mitigation")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        # Mirror cmake/PiperLink.cmake: MSVC builds spdlog/fmt with a `d`
        # suffix in Debug, and spdlog is compiled with SPDLOG_FMT_EXTERNAL so it
        # needs fmt at link time too. Hardcoding spdlog.lib made the Windows
        # Debug job fail with LNK1104 (the file is spdlogd.lib there).
        if(WIN32)
            target_link_libraries(${test_name}
                optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
                debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
                optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
                debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
            )
        else()
            # Absolute paths: the ExternalProject install prefixes are not on
            # this target's link search path (only their include dirs are).
            target_link_libraries(${test_name}
                ${CMAKE_BINARY_DIR}/si/lib/libspdlog.a
                ${CMAKE_BINARY_DIR}/fi/lib/libfmt.a
            )
        endif()
        if(TARGET spdlog_external)
            add_dependencies(${test_name} spdlog_external)
        endif()
    endif()

    # Link utf8_utils.hpp include path for split sentences test
    if(${test_name} STREQUAL "test_split_sentences")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    # These tests call production headers under src/cpp directly rather than a
    # hand-written copy (issue #703), so they need src/cpp on the include path.
    if(${test_name} STREQUAL "test_speaker_embedding")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        # tests/fixtures/speaker_embedding (issue #1422).
        target_compile_definitions(${test_name} PRIVATE
            PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        )
    endif()

    # Issue #1089: --streaming selection helper of the CLI (cli_streaming.hpp).
    if(${test_name} STREQUAL "test_cli_streaming")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    # Issue #1089: --streaming selection helper of the CLI (cli_streaming.hpp).
    if(${test_name} STREQUAL "test_cli_streaming")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    if(${test_name} STREQUAL "test_phoneme_silence_cli")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        target_compile_definitions(${test_name} PRIVATE
            PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        )
    endif()

    # Issue #383 Phase 1: parallelism helper test needs src/cpp on include path.
    if(${test_name} STREQUAL "test_g2p_parallelism")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    # Link additional dependencies for custom dictionary tests
    # (test_custom_dictionary_contract reads tests/fixtures/dictionary/apply_cases.json)
    if(${test_name} STREQUAL "test_custom_dictionary" OR
       ${test_name} STREQUAL "test_custom_dictionary_contract")
        target_sources(${test_name} PRIVATE
            ../custom_dictionary.cpp
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    # ZH-EN loanword test depends on chinese_loanword + chinese_phonemize
    # (TICKET-05 P6). chinese_phonemize.cpp uses utf8.h / json.hpp (header-only).
    if(${test_name} STREQUAL "test_zh_en_loanword")
        target_sources(${test_name} PRIVATE
            ../chinese_loanword.cpp
            ../chinese_phonemize.cpp
            ../phoneme_parser.cpp
            ../library_path.c
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/si/include
            ${CMAKE_BINARY_DIR}/fi/include
        )
        if(UNIX AND NOT APPLE)
            target_link_libraries(${test_name} dl)
        endif()
        # ``getDefaultLoanwordData()`` resolves data via the exe-relative
        # ``<exe-dir>/data/zh_en_loanword.json`` layout (matching desktop install).
        # Copy the JSON next to the test binary so the bundled-data path is
        # populated for ``ZhEnLoanwordTest.FixtureMatrixLoadable``.
        add_custom_command(TARGET ${test_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory
                $<TARGET_FILE_DIR:${test_name}>/data
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${CMAKE_SOURCE_DIR}/src/cpp/data/zh_en_loanword.json
                $<TARGET_FILE_DIR:${test_name}>/data/zh_en_loanword.json
            COMMENT "Staging zh_en_loanword.json next to ${test_name}"
        )
    endif()

    # Link additional dependencies for model manager test
    if(${test_name} STREQUAL "test_model_manager")
        target_sources(${test_name} PRIVATE
            ../model_manager.cpp
            ../library_path.c
            # piper_proc_exec.c provides piper_run_argv used by model_manager.cpp
            # after the argv-based exec refactor (CodeQL fix).
            ../piper_proc_exec.c
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        # Reads test/model_resolution_vectors.json (canonical voice_catalog).
        target_compile_definitions(${test_name} PRIVATE
            PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        )
        # model_manager.cpp uses spdlog for logging
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/si/lib
            ${CMAKE_BINARY_DIR}/fi/lib
        )
        if(WIN32)
            target_link_libraries(${test_name}
                optimized spdlog.lib
                debug spdlogd.lib
                optimized fmt.lib
                debug fmtd.lib
            )
        else()
            target_link_libraries(${test_name} spdlog fmt)
            # library_path.c uses dladdr which requires libdl on Linux
            if(UNIX AND NOT APPLE)
                target_link_libraries(${test_name} dl)
            endif()
        endif()
    endif()

    # Link additional dependencies for security test
    if(${test_name} STREQUAL "test_openjtalk_security")
        target_sources(${test_name} PRIVATE
            ../openjtalk_wrapper.c
            ../openjtalk_dictionary_manager.c
            ../openjtalk_error.c
            ../piper_proc_exec.c
            ../openjtalk_security.c
            ../openjtalk_api.c
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        find_package(Threads REQUIRED)
        target_link_libraries(${test_name}
            Threads::Threads
        )
        link_openjtalk_to_test(${test_name})
    endif()

    # Link additional dependencies for error handling test
    if(${test_name} STREQUAL "test_openjtalk_error_handling")
        target_sources(${test_name} PRIVATE
            ../openjtalk_wrapper.c
            ../openjtalk_dictionary_manager.c
            ../openjtalk_error.c
            ../piper_proc_exec.c
            ../openjtalk_security.c
            ../openjtalk_api.c
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        find_package(Threads REQUIRED)
        target_link_libraries(${test_name}
            Threads::Threads
        )
        link_openjtalk_to_test(${test_name})
    endif()

    # Link additional dependencies for optimized test
    if(${test_name} STREQUAL "test_openjtalk_optimized")
        target_sources(${test_name} PRIVATE
            ../openjtalk_wrapper.c
            ../openjtalk_dictionary_manager.c
            ../openjtalk_error.c
            ../piper_proc_exec.c
            ../openjtalk_security.c
            ../openjtalk_optimized.c
            ../openjtalk_api.c
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
        find_package(Threads REQUIRED)
        target_link_libraries(${test_name}
            Threads::Threads
        )
        link_openjtalk_to_test(${test_name})
    endif()

    # Link additional dependencies for streaming test
    # Issue #426: speaker_embedding inference fallback integration test.
    # Reuses the same piper.cpp + dependency set as test_streaming since it
    # links the full library to call loadVoice / phonemesToAudio against the
    # in-tree fixture model.
    if(${test_name} STREQUAL "test_speaker_embedding_inference" OR
        ${test_name} STREQUAL "test_phonemize_config" OR
        ${test_name} STREQUAL "test_encode_training_layout" OR
        ${test_name} STREQUAL "test_phoneme_type_contract" OR
        ${test_name} STREQUAL "test_openjtalk_runtime_ids" OR
        ${test_name} STREQUAL "test_text_prosody_parity" OR
        ${test_name} STREQUAL "test_warmup" OR
        ${test_name} STREQUAL "test_config_interpretation" OR
        ${test_name} STREQUAL "test_phoneme_timing_text_path" OR
        ${test_name} STREQUAL "test_synthesize_append_scope" OR
        ${test_name} STREQUAL "test_rms_trim_entry" OR
        ${test_name} STREQUAL "test_ssml_synth" OR
        ${test_name} STREQUAL "test_streaming")
        target_sources(${test_name} PRIVATE
            ../piper.cpp
            ../phoneme_parser.cpp
            ../custom_dictionary.cpp
            ../chinese_loanword.cpp
            ../model_manager.cpp
            ../library_path.c
            ../language_detector.cpp
            ../english_phonemize.cpp
            ../chinese_phonemize.cpp
            ../korean_phonemize.cpp
            ../spanish_phonemize.cpp
            ../french_phonemize.cpp
            ../portuguese_phonemize.cpp
            ../swedish_phonemize.cpp
            ../openjtalk_phonemize.cpp
            ../openjtalk_phonemize_utils.cpp
            ../openjtalk_wrapper.c
            ../openjtalk_dictionary_manager.c
            ../openjtalk_error.c
            ../piper_proc_exec.c
            ../openjtalk_security.c
            ../openjtalk_optimized.c
            ../openjtalk_api.c
            # piper.cpp's textToAudioStreaming synthesizes an SSML envelope
            # through the SSML loop (#1080), so every target that compiles
            # piper.cpp needs the parser and the loop.
            ../ssml.cpp
            ../ssml_synth.cpp
        )
        # test_config_interpretation resolves a language code as the CLI and
        # the C API do (default_languages, #1442).
        if(${test_name} STREQUAL "test_config_interpretation")
            target_sources(${test_name} PRIVATE ../language_code.cpp)
        endif()

        # Include directories
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/fi/include
            ${CMAKE_BINARY_DIR}/si/include
            ${ORT_INCLUDE_DIR}
            ${CMAKE_BINARY_DIR}/oj/include
            ${CMAKE_BINARY_DIR}/oj/include/openjtalk
        )

        # Add library directories
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/fi/lib
            ${CMAKE_BINARY_DIR}/si/lib
            ${ORT_LIB_DIR}
        )

        # Platform-specific library linking (same as main piper)
        if(WIN32)
            # Windows: Link libraries directly
            target_link_libraries(${test_name}
                optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
                debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
                optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
                debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
                ${ORT_LIB_DIR}/onnxruntime.lib
            )
        else()
            # Unix: Use library names and let CMake find them in link directories
            target_link_libraries(${test_name}
                fmt
                spdlog
                onnxruntime
            )
        endif()

        # Platform-specific linking
        if(UNIX)
            find_package(Threads REQUIRED)
            target_link_libraries(${test_name} Threads::Threads)
            # library_path.c uses dladdr which requires libdl on Linux
            if(NOT APPLE)
                target_link_libraries(${test_name} dl)
            endif()
        endif()

        # Link OpenJTalk static library
        link_openjtalk_to_test(${test_name})

        # Add dependencies to ensure build order
        add_dependencies(${test_name}
            fmt_external
            spdlog_external
        )
        # piper.cpp は <onnxruntime_cxx_api.h> を直接 include するため
        # onnxruntime_external にも明示依存させないと並列ビルドで ORT 展開前に
        # compile が走り `fatal error: onnxruntime_cxx_api.h: No such file` で
        # 失敗する。Windows 系は ExternalProject ではなく find_onnxruntime_windows.cmake
        # 経由で download するため target が存在しない (条件分岐で skip)。
        if(TARGET onnxruntime_external)
            add_dependencies(${test_name} onnxruntime_external)
        endif()

        # test_encode_training_layout reads tests/fixtures/g2p/encode_training_layout.json
        # and the config it names from the repository root (Issue #1066);
        # test_config_interpretation reads tests/fixtures/config/ (#1071 / #1082).
        if(${test_name} STREQUAL "test_config_interpretation" OR
            ${test_name} STREQUAL "test_encode_training_layout")
            target_compile_definitions(${test_name} PRIVATE
                PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            )
        endif()

        if(${test_name} STREQUAL "test_openjtalk_runtime_ids" OR
            ${test_name} STREQUAL "test_text_prosody_parity")
            target_compile_definitions(${test_name} PRIVATE
                PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                PIPER_PLUS_OPENJTALK_POST9_DIC_DIR="${OPENJTALK_DIC_DIR}"
            )
            if(TARGET openjtalk_dic_download)
                add_dependencies(${test_name} openjtalk_dic_download)
            endif()
        endif()
    endif()

    # Link additional dependencies for streaming test - using same approach as test_piper
    if(${test_name} STREQUAL "test_streaming_simple")
        target_sources(${test_name} PRIVATE
            ../piper.cpp
            ../phoneme_parser.cpp
            ../custom_dictionary.cpp
            ../chinese_loanword.cpp
            ../model_manager.cpp
            ../library_path.c
            ../language_detector.cpp
            ../english_phonemize.cpp
            ../chinese_phonemize.cpp
            ../korean_phonemize.cpp
            ../spanish_phonemize.cpp
            ../french_phonemize.cpp
            ../portuguese_phonemize.cpp
            ../swedish_phonemize.cpp
            ../openjtalk_phonemize.cpp
            ../openjtalk_phonemize_utils.cpp
            ../openjtalk_wrapper.c
            ../openjtalk_dictionary_manager.c
            ../openjtalk_error.c
            ../piper_proc_exec.c
            ../openjtalk_security.c
            ../openjtalk_optimized.c
            ../openjtalk_api.c
            # piper.cpp's textToAudioStreaming synthesizes an SSML envelope
            # through the SSML loop (#1080), so every target that compiles
            # piper.cpp needs the parser and the loop.
            ../ssml.cpp
            ../ssml_synth.cpp
        )

        # Include directories
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/fi/include
            ${CMAKE_BINARY_DIR}/si/include
            ${ORT_INCLUDE_DIR}
            ${CMAKE_BINARY_DIR}/oj/include
            ${CMAKE_BINARY_DIR}/oj/include/openjtalk
        )

        # Add library directories
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/fi/lib
            ${CMAKE_BINARY_DIR}/si/lib
            ${ORT_LIB_DIR}
        )

        # Platform-specific library linking (same as main piper)
        if(WIN32)
            # Windows: Link libraries directly
            target_link_libraries(${test_name}
                optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
                debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
                optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
                debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
                ${ORT_LIB_DIR}/onnxruntime.lib
            )
        else()
            # Unix: Use library names and let CMake find them in link directories
            target_link_libraries(${test_name}
                fmt
                spdlog
                onnxruntime
            )
        endif()

        # Platform-specific linking
        if(UNIX)
            find_package(Threads REQUIRED)
            target_link_libraries(${test_name} Threads::Threads)
            # library_path.c uses dladdr which requires libdl on Linux
            if(NOT APPLE)
                target_link_libraries(${test_name} dl)
            endif()
        endif()

        # Link OpenJTalk static library
        link_openjtalk_to_test(${test_name})

        # Add dependencies to ensure build order
        add_dependencies(${test_name}
            fmt_external
            spdlog_external
        )
    endif()

    # Link additional dependencies for prosody inference test
    if(${test_name} STREQUAL "test_prosody_inference")
        # Test-only: No additional source files needed (pure unit tests)
        # Just needs ONNX Runtime headers and libraries

        # Include directories
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/fi/include
            ${CMAKE_BINARY_DIR}/si/include
            ${ORT_INCLUDE_DIR}
        )

        # Add library directories
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/fi/lib
            ${CMAKE_BINARY_DIR}/si/lib
            ${ORT_LIB_DIR}
        )

        # Platform-specific library linking
        if(WIN32)
            target_link_libraries(${test_name}
                ${ORT_LIB_DIR}/onnxruntime.lib
            )
        else()
            target_link_libraries(${test_name}
                onnxruntime
            )
        endif()

        # Platform-specific linking
        if(UNIX)
            find_package(Threads REQUIRED)
            target_link_libraries(${test_name} Threads::Threads)
        endif()
    endif()

    # Link additional dependencies for speaker encoder E2E test (Layer 2).
    # Same shape as test_prosody_inference: pure unit test that #includes
    # <onnxruntime_cxx_api.h> directly, so it needs ${ORT_INCLUDE_DIR} on the
    # include path and onnxruntime on the link line.
    if(${test_name} STREQUAL "test_speaker_encoder_e2e")
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/fi/include
            ${CMAKE_BINARY_DIR}/si/include
            ${ORT_INCLUDE_DIR}
        )
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/fi/lib
            ${CMAKE_BINARY_DIR}/si/lib
            ${ORT_LIB_DIR}
        )
        if(WIN32)
            target_link_libraries(${test_name}
                ${ORT_LIB_DIR}/onnxruntime.lib
            )
        else()
            target_link_libraries(${test_name}
                onnxruntime
            )
        endif()
        if(UNIX)
            find_package(Threads REQUIRED)
            target_link_libraries(${test_name} Threads::Threads)
        endif()
    endif()

    # Link additional dependencies for streaming raw phonemes test
    if(${test_name} STREQUAL "test_streaming_raw_phonemes")
        target_sources(${test_name} PRIVATE
            ../piper.cpp
            ../phoneme_parser.cpp
            ../custom_dictionary.cpp
            ../chinese_loanword.cpp
            ../model_manager.cpp
            ../library_path.c
            ../language_detector.cpp
            ../english_phonemize.cpp
            ../chinese_phonemize.cpp
            ../korean_phonemize.cpp
            ../spanish_phonemize.cpp
            ../french_phonemize.cpp
            ../portuguese_phonemize.cpp
            ../swedish_phonemize.cpp
            ../openjtalk_phonemize.cpp
            ../openjtalk_phonemize_utils.cpp
            ../openjtalk_wrapper.c
            ../openjtalk_dictionary_manager.c
            ../openjtalk_error.c
            ../piper_proc_exec.c
            ../openjtalk_security.c
            ../openjtalk_optimized.c
            ../openjtalk_api.c
            # piper.cpp's textToAudioStreaming synthesizes an SSML envelope
            # through the SSML loop (#1080), so every target that compiles
            # piper.cpp needs the parser and the loop.
            ../ssml.cpp
            ../ssml_synth.cpp
        )

        # Include directories
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/fi/include
            ${CMAKE_BINARY_DIR}/si/include
            ${ORT_INCLUDE_DIR}
            ${CMAKE_BINARY_DIR}/oj/include
            ${CMAKE_BINARY_DIR}/oj/include/openjtalk
        )

        # Add library directories
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/fi/lib
            ${CMAKE_BINARY_DIR}/si/lib
            ${ORT_LIB_DIR}
        )

        # Platform-specific library linking (same as main piper)
        if(WIN32)
            # Windows: Link libraries directly
            target_link_libraries(${test_name}
                optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
                debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
                optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
                debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
                ${ORT_LIB_DIR}/onnxruntime.lib
            )
        else()
            # Unix: Use library names and let CMake find them in link directories
            target_link_libraries(${test_name}
                fmt
                spdlog
                onnxruntime
            )
        endif()

        # Platform-specific linking
        if(UNIX)
            find_package(Threads REQUIRED)
            target_link_libraries(${test_name} Threads::Threads)
            # library_path.c uses dladdr which requires libdl on Linux
            if(NOT APPLE)
                target_link_libraries(${test_name} dl)
            endif()
        endif()

        # Link OpenJTalk static library
        link_openjtalk_to_test(${test_name})

        # Add dependencies to ensure build order
        add_dependencies(${test_name}
            fmt_external
            spdlog_external
        )
    endif()

    # Link additional dependencies for phoneme parser test
    # (test_inline_phoneme_contract reads tests/fixtures/phoneme_input/inline_cases.json,
    # Issue #1087)
    if(${test_name} STREQUAL "test_phoneme_parser" OR
       ${test_name} STREQUAL "test_inline_phoneme_contract")
        target_sources(${test_name} PRIVATE
            ../phoneme_parser.cpp
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/si/include
            ${CMAKE_BINARY_DIR}/fi/include
        )
        # Add library directories
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/si/lib
            ${CMAKE_BINARY_DIR}/fi/lib
        )
        if(WIN32)
            target_link_libraries(${test_name}
                optimized spdlog.lib
                debug spdlogd.lib
                optimized fmt.lib
                debug fmtd.lib
            )
        else()
            target_link_libraries(${test_name}
                spdlog
                fmt
            )
        endif()
        # Ensure dependencies are built first
        add_dependencies(${test_name} spdlog_external fmt_external)
        target_compile_definitions(${test_name} PRIVATE
            PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        )
    endif()

    # Link utils source for N variants and question markers tests
    if(${test_name} STREQUAL "test_n_variants" OR ${test_name} STREQUAL "test_question_markers")
        target_sources(${test_name} PRIVATE
            ../openjtalk_phonemize_utils.cpp
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    # Link additional dependencies for multilingual G2P test
    if(${test_name} STREQUAL "test_multilingual_g2p")
        target_sources(${test_name} PRIVATE
            ../language_detector.cpp
            ../english_phonemize.cpp
            ../chinese_phonemize.cpp
            ../spanish_phonemize.cpp
            ../french_phonemize.cpp
            ../portuguese_phonemize.cpp
            ../swedish_phonemize.cpp
            ../korean_phonemize.cpp
            ../phoneme_parser.cpp
            # language_detector.cpp loads sv_function_words.json via
            # piper_plus_get_exe_dir() (library_path.c), mirroring the
            # zh_en_loanword loader (Issue #539).
            ../library_path.c
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
            ${CMAKE_BINARY_DIR}/si/include
            ${CMAKE_BINARY_DIR}/fi/include
            ${ORT_INCLUDE_DIR}
        )
        # Add library directories
        target_link_directories(${test_name} PRIVATE
            ${CMAKE_BINARY_DIR}/si/lib
            ${CMAKE_BINARY_DIR}/fi/lib
        )
        if(WIN32)
            target_link_libraries(${test_name}
                optimized spdlog.lib
                debug spdlogd.lib
                optimized fmt.lib
                debug fmtd.lib
            )
        else()
            target_link_libraries(${test_name}
                spdlog
                fmt
            )
        endif()
        # library_path.c uses dladdr which requires libdl on Linux
        if(UNIX AND NOT APPLE)
            target_link_libraries(${test_name} dl)
        endif()
        # Ensure dependencies are built first
        add_dependencies(${test_name} spdlog_external fmt_external)
        # Stage sv_function_words.json next to the test binary so the bundled
        # default-data path (resolved via piper_plus_get_exe_dir() +
        # "/data/sv_function_words.json") is populated for the Swedish per-word
        # LID tests (Issue #539). Mirrors the zh_en_loanword staging.
        add_custom_command(TARGET ${test_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory
                $<TARGET_FILE_DIR:${test_name}>/data
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${CMAKE_SOURCE_DIR}/src/cpp/data/sv_function_words.json
                $<TARGET_FILE_DIR:${test_name}>/data/sv_function_words.json
            COMMENT "Staging sv_function_words.json next to ${test_name}"
        )
    endif()

    # Link additional dependencies for Swedish phonemize test
    if(${test_name} STREQUAL "test_swedish_phonemize")
        target_sources(${test_name} PRIVATE
            ../swedish_phonemize.cpp
        )
        target_include_directories(${test_name} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..
        )
    endif()

    add_test(NAME ${test_name} COMMAND ${test_name})
    set_tests_properties(${test_name} PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )
endforeach()

# Issue #652: the generic loop above sets no TIMEOUT, and CI invokes
# `ctest --timeout 120`. This target loads the fixture model, so it gets the
# same explicit 300 s budget as the other model-backed tests below.
set_tests_properties(test_phoneme_timing_text_path PROPERTIES TIMEOUT 300)
set_tests_properties(test_synthesize_append_scope PROPERTIES TIMEOUT 300)
set_tests_properties(test_rms_trim_entry PROPERTIES TIMEOUT 300)
set_tests_properties(test_ssml_synth PROPERTIES TIMEOUT 300)
# test_config_interpretation loads the fixture model too and is built only
# with the full library (see TEST_SOURCES); it took 104 s of ctest's 120 on
# windows-2022 Debug and timed out under parallel ctest.
if(TEST test_config_interpretation)
    set_tests_properties(test_config_interpretation PROPERTIES TIMEOUT 300)
endif()

# Direct unit tests for piper_proc_exec.c (argv-based process spawn helpers).
# Self-contained: compiles piper_proc_exec.c directly + links gtest. No other
# piper-library symbols required. PR #401 introduced these helpers to remove
# shell-based system()/popen() and clear CodeQL command-line-injection
# alerts; this test file gives them direct coverage that previously only
# existed indirectly through model_manager / dictionary_manager.
add_executable(test_piper_proc_exec
    test_piper_proc_exec.cpp
    ../piper_proc_exec.c
)
target_include_directories(test_piper_proc_exec PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
)
target_link_libraries(test_piper_proc_exec gtest_main)
add_test(NAME test_piper_proc_exec COMMAND test_piper_proc_exec)
set_tests_properties(test_piper_proc_exec PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# PIPER_PLUS_DEFAULT_MODEL / PIPER_PLUS_DEFAULT_CONFIG: the CLI's parseArgs()
# takes them when --model / --config is omitted. main.cpp has its own main(),
# so the test starts the real piper-plus binary instead of copying parseArgs().
if(TARGET piper)
    add_executable(test_default_model_env test_default_model_env.cpp)
    target_link_libraries(test_default_model_env gtest_main)
    add_dependencies(test_default_model_env piper)
    target_compile_definitions(test_default_model_env PRIVATE
        PIPER_PLUS_CLI_PATH="$<TARGET_FILE:piper>"
    )
    add_test(NAME test_default_model_env COMMAND test_default_model_env)
    set_tests_properties(test_default_model_env PROPERTIES TIMEOUT 120)

    # Issue #1422: the --speaker-embedding "will be ignored" warning follows
    # the model's speaker_embedding input (zero-shot model not warned).
    add_executable(test_speaker_embedding_cli test_speaker_embedding_cli.cpp)
    target_link_libraries(test_speaker_embedding_cli gtest_main)
    add_dependencies(test_speaker_embedding_cli piper)
    target_compile_definitions(test_speaker_embedding_cli PRIVATE
        PIPER_PLUS_CLI_PATH="$<TARGET_FILE:piper>"
        PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME test_speaker_embedding_cli COMMAND test_speaker_embedding_cli)
    set_tests_properties(test_speaker_embedding_cli PROPERTIES TIMEOUT 180)

    # docs/spec/onnx-io-signature.toml [runtime_feed]: the CLI (JSONL
    # phoneme_ids, warmup on) against every kind of
    # tests/fixtures/onnx_io_kinds/cases.json, and the JSONL speaker_embedding
    # width rule for a model with speaker_embedding_mask.
    add_executable(test_onnx_io_kinds_cli test_onnx_io_kinds_cli.cpp)
    target_link_libraries(test_onnx_io_kinds_cli gtest_main)
    add_dependencies(test_onnx_io_kinds_cli piper)
    target_compile_definitions(test_onnx_io_kinds_cli PRIVATE
        PIPER_PLUS_CLI_PATH="$<TARGET_FILE:piper>"
        PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    # It starts the CLI about 140 times (every kind, with warmup on). As one
    # entry it took 202-299 s on the Windows Debug job against a 600 s limit,
    # so it is registered as PIPER_PLUS_ONNX_IO_KINDS_CLI_SHARDS ctest entries
    # that each run one GoogleTest shard (GTEST_TOTAL_SHARDS /
    # GTEST_SHARD_INDEX), the way test_c_api_integration is: the TIMEOUT bounds
    # a shard, and a parallel ctest runs the shards side by side. The names
    # keep the test_onnx_io_kinds_cli prefix, so `ctest -R
    # test_onnx_io_kinds_cli` still selects all of them. A shard that selects
    # no test fails (FAIL_REGULAR_EXPRESSION; GoogleTest 1.14 has no
    # --gtest_fail_if_no_test_selected) rather than passing with 0 tests.
    set(PIPER_PLUS_ONNX_IO_KINDS_CLI_SHARDS 4 CACHE STRING
        "Number of ctest entries test_onnx_io_kinds_cli is split into")
    math(EXPR _onnx_io_kinds_cli_last_shard "${PIPER_PLUS_ONNX_IO_KINDS_CLI_SHARDS} - 1")
    foreach(_shard RANGE 0 ${_onnx_io_kinds_cli_last_shard})
        add_test(NAME test_onnx_io_kinds_cli_shard${_shard} COMMAND test_onnx_io_kinds_cli)
        set_tests_properties(test_onnx_io_kinds_cli_shard${_shard} PROPERTIES
            ENVIRONMENT "GTEST_TOTAL_SHARDS=${PIPER_PLUS_ONNX_IO_KINDS_CLI_SHARDS};GTEST_SHARD_INDEX=${_shard}"
            FAIL_REGULAR_EXPRESSION "\\[  PASSED  \\] 0 tests"
            TIMEOUT 300
        )
    endforeach()

    # docs/spec/output-file-contract.toml: --output_file / --output_dir /
    # --output-timing written by the rules of
    # tests/fixtures/output_file/output_file_cases.json, one CLI start per case
    # (warmup off, as the fixture's env says).
    add_executable(test_cli_output_file test_cli_output_file.cpp)
    target_link_libraries(test_cli_output_file gtest_main)
    add_dependencies(test_cli_output_file piper)
    target_compile_definitions(test_cli_output_file PRIVATE
        PIPER_PLUS_CLI_PATH="$<TARGET_FILE:piper>"
        PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME test_cli_output_file COMMAND test_cli_output_file)
    set_tests_properties(test_cli_output_file PROPERTIES TIMEOUT 300)

    # docs/spec/onnx-io-signature.toml [runtime_feed.invalid_input]: every case
    # of tests/fixtures/onnx_io_kinds/invalid_input_cases.json that applies to
    # cpp, one CLI start per case (warmup off; two cases start it again with
    # --quiet). About 70 starts: split into GoogleTest shards like
    # test_onnx_io_kinds_cli, so a parallel ctest runs them side by side and
    # the TIMEOUT bounds a shard on the slow Windows Debug job. `ctest -R
    # test_cli_input_rejection` selects every shard; a shard that selects no
    # test fails rather than passing with 0 tests.
    add_executable(test_cli_input_rejection test_cli_input_rejection.cpp)
    target_link_libraries(test_cli_input_rejection gtest_main)
    add_dependencies(test_cli_input_rejection piper)
    target_compile_definitions(test_cli_input_rejection PRIVATE
        PIPER_PLUS_CLI_PATH="$<TARGET_FILE:piper>"
        PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    set(PIPER_PLUS_CLI_INPUT_REJECTION_SHARDS 3 CACHE STRING
        "Number of ctest entries test_cli_input_rejection is split into")
    math(EXPR _cli_input_rejection_last_shard "${PIPER_PLUS_CLI_INPUT_REJECTION_SHARDS} - 1")
    foreach(_shard RANGE 0 ${_cli_input_rejection_last_shard})
        add_test(NAME test_cli_input_rejection_shard${_shard} COMMAND test_cli_input_rejection)
        set_tests_properties(test_cli_input_rejection_shard${_shard} PROPERTIES
            ENVIRONMENT "GTEST_TOTAL_SHARDS=${PIPER_PLUS_CLI_INPUT_REJECTION_SHARDS};GTEST_SHARD_INDEX=${_shard}"
            FAIL_REGULAR_EXPRESSION "\\[  PASSED  \\] 0 tests"
            TIMEOUT 300
        )
    endforeach()
endif()

# Add test_ssml - self-contained SSML parser unit tests + contract fixture parity.
# Compiles ../ssml.cpp directly + links gtest + json.hpp (header-only). No
# spdlog/fmt/ORT/OpenJTalk dependency needed (the parser is pure stdlib).
add_executable(test_ssml
    test_ssml.cpp
    ../ssml.cpp
)
target_include_directories(test_ssml PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
)
target_link_libraries(test_ssml
    gtest_main
)
add_test(NAME test_ssml COMMAND test_ssml)
# Run from repo root so the fixture-parity test can locate
# tests/fixtures/ssml/contract.json via the in-tree search.
set_tests_properties(test_ssml PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Add test_swedish_lid_degradation - Swedish per-word LID degradation path
# (Issue #539). Self-contained: compiles ../language_detector.cpp +
# ../library_path.c directly + links gtest (language_detector.cpp pulls in
# json.hpp / utf8.h header-only — no spdlog/fmt/ORT/OpenJTalk dependency).
#
# DELIBERATELY does NOT stage sv_function_words.json next to the binary, and
# runs from the repo root (where no `data/sv_function_words.json` exists), so
# the std::call_once loader finds no data and leaves BOTH the function-word and
# strong-char sets EMPTY. This pins the contract that C++ has NO hardcoded å/Å
# fallback and degrades identically to Python/Rust/Go (whole post-pass no-ops).
add_executable(test_swedish_lid_degradation
    test_swedish_lid_degradation.cpp
    ../language_detector.cpp
    ../library_path.c
)
target_include_directories(test_swedish_lid_degradation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
)
target_link_libraries(test_swedish_lid_degradation
    gtest_main
)
# library_path.c uses dladdr which requires libdl on Linux
if(UNIX AND NOT APPLE)
    target_link_libraries(test_swedish_lid_degradation dl)
endif()
# Place this binary in its OWN output directory so its <exe-dir> never contains
# a staged data/sv_function_words.json. Sibling targets (e.g.
# test_multilingual_g2p) stage the JSON into their own <exe-dir>/data/, which
# is the shared tests/ output dir — putting this one in a dedicated subdir
# isolates it so the loader genuinely finds no data file. (Belt-and-braces with
# WORKING_DIRECTORY=repo-root, which also has no `data/sv_function_words.json`.)
set_target_properties(test_swedish_lid_degradation PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/swedish_lid_degradation_nodata
)
add_test(NAME test_swedish_lid_degradation
    COMMAND test_swedish_lid_degradation
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Add test_phoneme_timing - only uses gtest and json.hpp (no spdlog/fmt)
add_executable(test_phoneme_timing test_phoneme_timing.cpp)
target_include_directories(test_phoneme_timing PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_link_libraries(test_phoneme_timing
    gtest_main
)

add_test(NAME test_phoneme_timing COMMAND test_phoneme_timing)

# Add test_phoneme_timing_concat - model-free unit tests for the timing
# concatenation cursor (issue #652). Header-only subject
# (src/cpp/phoneme_timing_concat.hpp), so only gtest is needed; it keeps
# running when the fixture model is absent.
add_executable(test_phoneme_timing_concat test_phoneme_timing_concat.cpp)
target_include_directories(test_phoneme_timing_concat PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_link_libraries(test_phoneme_timing_concat
    gtest_main
)

add_test(NAME test_phoneme_timing_concat COMMAND test_phoneme_timing_concat)
set_tests_properties(test_phoneme_timing_concat PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Cross-runtime phoneme timing parity test.
# Reads tests/fixtures/phoneme_timing/golden_matrix.json (generated from the
# Python canonical timing.py) and asserts the spec cursor-walk algorithm in
# C++ produces matching output. Self-contained: only links gtest + json.hpp,
# no piper-library dependency.
add_executable(test_phoneme_timing_parity test_phoneme_timing_parity.cpp)
target_include_directories(test_phoneme_timing_parity PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_link_libraries(test_phoneme_timing_parity
    gtest_main
)
add_test(NAME test_phoneme_timing_parity COMMAND test_phoneme_timing_parity)
set_tests_properties(test_phoneme_timing_parity PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Direct tests for the PRODUCTION phoneme timing cursor walk
# (src/cpp/timing_helpers.hpp, called by piper.cpp:extractTimingsFromDurations).
# The parity test above reads the cross-runtime fixture but re-implements the
# spec algorithm, so until this target existed the C++ timing arithmetic had
# no coverage at all. The header depends only on phoneme_ids.hpp + utf8, so
# this links gtest alone -- no onnxruntime.
add_executable(test_timing_helpers test_timing_helpers.cpp)
target_include_directories(test_timing_helpers PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_link_libraries(test_timing_helpers
    gtest_main
)
add_test(NAME test_timing_helpers COMMAND test_timing_helpers)
set_tests_properties(test_timing_helpers PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# English text normalization (#821): the C++ port of g2p_en's number
# expansion, character filter and TweetTokenizer subset
# (src/cpp/english_normalize.hpp) against the fixture generated from Python
# (tests/fixtures/g2p/english_normalize_cases.json), plus the OOV ladder and
# phoneme stream of english_phonemize.cpp against the CMU dictionary in the
# source tree. Links gtest alone -- no onnxruntime.
add_executable(test_english_normalize
    test_english_normalize.cpp
    ../english_phonemize.cpp
)
target_include_directories(test_english_normalize PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_compile_definitions(test_english_normalize PRIVATE
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_english_normalize
    gtest_main
)
add_test(NAME test_english_normalize COMMAND test_english_normalize)
set_tests_properties(test_english_normalize PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Cross-runtime speaker encoder mel parity test.
# Reads test/fixtures/speaker_encoder_golden.json (generated from the Python
# torchaudio reference) and asserts the spec mel pipeline (Hann + slaney mel
# filterbank + STFT magnitude → log-mel) in C++ produces matching output.
# Self-contained: only links gtest + json.hpp, no piper-library dependency.
# (The C API speaker_encoder symbols are EXPERIMENTAL/unimplemented; this
# test re-implements the spec independently as a forward-compat gate.)
add_executable(test_speaker_encoder_parity test_speaker_encoder_parity.cpp)
target_include_directories(test_speaker_encoder_parity PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_link_libraries(test_speaker_encoder_parity
    gtest_main
)
add_test(NAME test_speaker_encoder_parity COMMAND test_speaker_encoder_parity)
set_tests_properties(test_speaker_encoder_parity PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Cross-runtime short-text mitigation contract test.
# Reads tests/fixtures/short_text/contract.json (generated from
# docs/spec/short-text-contract.toml) and asserts the constants and the
# Strategy B helper in ../trim_helpers.hpp -- the ones piper.cpp uses -- match
# the canonical values (issue #1073; it used to re-declare its own copies).
# No piper.cpp / onnxruntime: trim_helpers.hpp is header-only, but it logs
# through spdlog, so spdlog and fmt are linked as for test_short_text_mitigation.
# ../ssml.cpp is compiled in for piper::ssml::isSsml, the SSML half of the
# Strategy C decision checked against is_short_cases (issue #1092).
add_executable(test_short_text_contract test_short_text_contract.cpp ../ssml.cpp)
target_include_directories(test_short_text_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
)
target_link_libraries(test_short_text_contract
    gtest_main
)
if(WIN32)
    target_link_libraries(test_short_text_contract
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
    )
else()
    target_link_libraries(test_short_text_contract
        ${CMAKE_BINARY_DIR}/si/lib/libspdlog.a
        ${CMAKE_BINARY_DIR}/fi/lib/libfmt.a
    )
endif()
if(TARGET spdlog_external)
    add_dependencies(test_short_text_contract spdlog_external)
endif()
if(TARGET fmt_external)
    add_dependencies(test_short_text_contract fmt_external)
endif()
add_test(NAME test_short_text_contract COMMAND test_short_text_contract)
set_tests_properties(test_short_text_contract PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Phoneme timing of one trimmed inference (issue #1447): reads
# tests/fixtures/phoneme_timing/post_trim_offset_cases.json and drives the
# production pieces synthesize() is made of -- padPhonemeIds,
# appendUnitAsInt16 / appendUnitAsNormalisedFloat (the post-trim, whose return
# value is the front cut), walkTimingSpans / computePhonemeTimings and
# appendUnitTimings. Header-only; trim_helpers.hpp logs through spdlog, so
# spdlog and fmt are linked as for test_short_text_contract.
add_executable(test_post_trim_timing_offset test_post_trim_timing_offset.cpp)
target_include_directories(test_post_trim_timing_offset PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
)
target_link_libraries(test_post_trim_timing_offset
    gtest_main
)
if(WIN32)
    target_link_libraries(test_post_trim_timing_offset
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
    )
else()
    target_link_libraries(test_post_trim_timing_offset
        ${CMAKE_BINARY_DIR}/si/lib/libspdlog.a
        ${CMAKE_BINARY_DIR}/fi/lib/libfmt.a
    )
endif()
if(TARGET spdlog_external)
    add_dependencies(test_post_trim_timing_offset spdlog_external)
endif()
if(TARGET fmt_external)
    add_dependencies(test_post_trim_timing_offset fmt_external)
endif()
add_test(NAME test_post_trim_timing_offset COMMAND test_post_trim_timing_offset)
set_tests_properties(test_post_trim_timing_offset PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# JSONL prosody_features reader contract test (Issue #1086).
# Reads tests/fixtures/phoneme_input/jsonl_prosody_cases.json and runs every
# case through ../jsonl_prosody.hpp, the parser main.cpp uses for
# --json-input. Header-only (json.hpp), so only gtest is linked.
add_executable(test_jsonl_prosody_contract test_jsonl_prosody_contract.cpp)
target_include_directories(test_jsonl_prosody_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
)
target_compile_definitions(test_jsonl_prosody_contract PRIVATE
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_jsonl_prosody_contract
    gtest_main
)
add_test(NAME test_jsonl_prosody_contract COMMAND test_jsonl_prosody_contract)
set_tests_properties(test_jsonl_prosody_contract PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# float32 -> int16 conversion contract test (Issue #1084).
# Reads tests/fixtures/int16_conversion/cases.json (generated from the
# training-side audio_float_to_int16) and runs every case through
# ../audio_int16.hpp, the conversion piper::synthesize() uses.
# Header-only (json.hpp), so only gtest is linked.
add_executable(test_int16_conversion_contract test_int16_conversion_contract.cpp)
target_include_directories(test_int16_conversion_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
)
target_compile_definitions(test_int16_conversion_contract PRIVATE
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_int16_conversion_contract
    gtest_main
)
add_test(NAME test_int16_conversion_contract COMMAND test_int16_conversion_contract)
set_tests_properties(test_int16_conversion_contract PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Cross-runtime text-splitter contract test.
# Reads tests/fixtures/text_splitter/contract.json (generated from
# docs/spec/text-splitter-contract.toml) and asserts the production splitter
# in sentence_split.hpp matches the terminator / closing-punctuation sets and
# split_cases (Issue #831). Self-contained: only links gtest + json.hpp, no
# piper-library dependency.
add_executable(test_text_splitter_contract test_text_splitter_contract.cpp)
target_include_directories(test_text_splitter_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_link_libraries(test_text_splitter_contract
    gtest_main
)
add_test(NAME test_text_splitter_contract COMMAND test_text_splitter_contract)
set_tests_properties(test_text_splitter_contract PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# Cross-runtime Japanese question marker test.
# Reads tests/fixtures/g2p/ja_question_marker_cases.json and checks
# getQuestionType() against every case, including a question mark followed by
# closing brackets (Issue #204 / #1079). Also checks that the closing set it
# skips (isClosingPunctuation in sentence_split.hpp) is the fixture's set.
# Self-contained: links openjtalk_phonemize_utils.cpp, gtest and json.hpp.
add_executable(test_ja_question_marker_contract
    test_ja_question_marker_contract.cpp
    ../openjtalk_phonemize_utils.cpp
)
target_include_directories(test_ja_question_marker_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_compile_definitions(test_ja_question_marker_contract PRIVATE
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_link_libraries(test_ja_question_marker_contract
    gtest_main
)
add_test(NAME test_ja_question_marker_contract COMMAND test_ja_question_marker_contract)

# Cross-runtime ORT session contract test.
# Reads tests/fixtures/ort_session/contract.json (generated from
# docs/spec/ort-session-contract.toml) and asserts the session/warmup
# constants in ../ort_session_constants.hpp -- the ones piper.cpp uses -- match
# the canonical values that Python/Rust/Go/C# also assert (issue #1073; it
# used to re-declare its own copies). The header is free of onnxruntime, so
# this still links only gtest. Cache rows are pinned to the fixture for
# forward-compat drift detection (C++ does not implement the model cache).
add_executable(test_ort_session_contract test_ort_session_contract.cpp)
target_include_directories(test_ort_session_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)
target_link_libraries(test_ort_session_contract
    gtest_main
)
add_test(NAME test_ort_session_contract COMMAND test_ort_session_contract)
set_tests_properties(test_ort_session_contract PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
)

# ---- test_library_path: library_path.c unit tests ----
add_executable(test_library_path
    test_library_path.cpp
    ../library_path.c
)

target_link_libraries(test_library_path
    gtest
    gtest_main
)

target_include_directories(test_library_path PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

# library_path.c uses dladdr which requires libdl on Linux
if(UNIX AND NOT APPLE)
    target_link_libraries(test_library_path dl)
endif()

add_test(NAME test_library_path COMMAND test_library_path)

# ---- test_c_api: C API shared library unit tests ----
# Compiles piper_plus_c_api.cpp directly with piper_common static library.
# piper_plus_c_api.cpp wraps the full piper:: namespace, so it needs
# the same dependencies as the streaming tests (onnxruntime, openjtalk, etc.).
# (issue #377: piper_common is STATIC since iOS toolchain regression.)
add_executable(test_c_api
    test_c_api.cpp
    test_c_api_g2p.cpp
    test_c_api_g2p_golden.cpp
    test_c_api_ssml_envelope.cpp
    test_cjk_punctuation_contract.cpp
    test_input_sanitize_contract.cpp
    test_c_api_scale_range.cpp
    test_pt_dialect_parity.cpp
    # Portuguese A2 on falling diphthongs / hiatuses (mirror of
    # src/python/g2p/tests/test_portuguese_diphthong_stress.py).
    test_pt_diphthong_stress.cpp
    # docs/spec/onnx-io-signature.toml [runtime_feed]: every model kind in
    # tests/fixtures/onnx_io_kinds/cases.json through warmup, the int16 /
    # float synthesis paths and piper_plus_create.
    test_onnx_io_kinds.cpp
    test_language_code.cpp
    ../piper_plus_c_api.cpp
)

target_link_libraries(test_c_api PRIVATE
    piper_common
    gtest
    gtest_main
)

target_compile_definitions(test_c_api PRIVATE
    PIPER_PLUS_BUILDING_DLL
    _PIPER_VERSION=${piper_version}
    # test_c_api_g2p_golden.cpp reads the shared golden fixture, the PUA
    # table and the CMU / pinyin dictionaries from the source tree;
    # test_cjk_punctuation_contract.cpp reads the CJK punctuation fixture
    # (Issue #823); test_pt_dialect_parity.cpp and test_language_code.cpp the
    # Portuguese BR / EU fixture; test_c_api_ssml_envelope.cpp the SSML
    # contract fixture (Issue #1080).
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

# Include directories: piper_plus.h lives in src/cpp/
target_include_directories(test_c_api PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
    ${ORT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/oj/include
    ${CMAKE_BINARY_DIR}/oj/include/openjtalk
)

# Library directories
target_link_directories(test_c_api PRIVATE
    ${CMAKE_BINARY_DIR}/fi/lib
    ${CMAKE_BINARY_DIR}/si/lib
    ${ORT_LIB_DIR}
)

# Platform-specific library linking
if(WIN32)
    target_link_libraries(test_c_api PRIVATE
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
        ${ORT_LIB_DIR}/onnxruntime.lib
    )
    target_link_libraries(test_c_api PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)
else()
    target_link_libraries(test_c_api PRIVATE
        fmt
        spdlog
        onnxruntime
    )
    target_link_libraries(test_c_api PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
endif()

# HTS Engine stub
if(TARGET hts_engine_stub)
    target_link_libraries(test_c_api PRIVATE hts_engine_stub)
endif()

# Platform-specific threading
if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(test_c_api PRIVATE Threads::Threads)
    # library_path.c uses dladdr which requires libdl on Linux
    if(NOT APPLE)
        target_link_libraries(test_c_api PRIVATE dl)
    endif()
endif()

# Build order dependencies
if(TARGET fmt_external)
    add_dependencies(test_c_api fmt_external)
endif()
if(TARGET spdlog_external)
    add_dependencies(test_c_api spdlog_external)
endif()
if(TARGET openjtalk_external)
    add_dependencies(test_c_api openjtalk_external)
endif()

add_test(NAME test_c_api COMMAND test_c_api --gtest_filter=-OnnxIoKinds.*)
# test_input_sanitize_contract.cpp (#943) made this a model-backed test: five
# of its suites load the fixture model and the dictionaries, about 6 s each in
# a Windows Debug build. The run took 25 s before it and 58.8 s after (60 s
# limit), and timed out on the next run. Same 300 s budget as the other
# model-backed tests (Issue #652).
set_tests_properties(test_c_api PROPERTIES TIMEOUT 300)

# OnnxIoKinds.* (test_onnx_io_kinds.cpp, every kind of
# tests/fixtures/onnx_io_kinds/cases.json) runs from the same binary in its
# own entries: test_c_api timed out at 300 s with it inside on the ASan Debug
# job. As one entry it still timed out there with ctest --parallel 2 (8 of
# its 13 tests took 275 s; the two that synthesize every kind take about 60 s
# each), so it is split into PIPER_PLUS_C_API_ONNX_IO_KINDS_SHARDS GoogleTest
# shards like test_onnx_io_kinds_cli. The two filters are each other's
# complement, so every test of the binary still runs exactly once, and
# `ctest -R test_c_api_onnx_io_kinds` selects every shard. A shard that
# selects no test fails (FAIL_REGULAR_EXPRESSION) rather than passing with 0
# tests.
set(PIPER_PLUS_C_API_ONNX_IO_KINDS_SHARDS 3 CACHE STRING
    "Number of ctest entries the OnnxIoKinds.* tests of test_c_api are split into")
math(EXPR _c_api_onnx_io_kinds_last_shard "${PIPER_PLUS_C_API_ONNX_IO_KINDS_SHARDS} - 1")
foreach(_shard RANGE 0 ${_c_api_onnx_io_kinds_last_shard})
    add_test(NAME test_c_api_onnx_io_kinds_shard${_shard}
        COMMAND test_c_api --gtest_filter=OnnxIoKinds.*)
    set_tests_properties(test_c_api_onnx_io_kinds_shard${_shard} PROPERTIES
        ENVIRONMENT "GTEST_TOTAL_SHARDS=${PIPER_PLUS_C_API_ONNX_IO_KINDS_SHARDS};GTEST_SHARD_INDEX=${_shard}"
        FAIL_REGULAR_EXPRESSION "\\[  PASSED  \\] 0 tests"
        TIMEOUT 300
    )
endforeach()

# Stage zh_en_loanword.json next to the test_c_api binary so the bundled
# loanword default-data path (resolved via piper_plus_get_exe_dir() +
# "/data/zh_en_loanword.json") is populated for the new CApiLoanword
# round-trip tests. Without this, those tests skip (gracefully) — staging
# upgrades them from skip to pass.
add_custom_command(TARGET test_c_api POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        $<TARGET_FILE_DIR:test_c_api>/data
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/src/cpp/data/zh_en_loanword.json
        $<TARGET_FILE_DIR:test_c_api>/data/zh_en_loanword.json
    COMMENT "Staging zh_en_loanword.json next to test_c_api"
)

# ---- test_c_api_integration: C API integration tests (model required) ----
# Links against the piper_plus shared library (or static lib for embedded build).
# Uses piper_common static library for the full piper engine. (issue #377)
add_executable(test_c_api_integration
    test_c_api_integration.cpp
    test_phoneme_ids_layout.cpp
    # Issue #1089: inferences per streaming chunk, over the split_cases of
    # tests/fixtures/text_splitter/contract.json.
    test_c_api_streaming_inference_count.cpp
    # Issue #1503: piper_plus_synthesize infers once per sentence of the
    # split_cases and puts the sentence silence after each sentence.
    test_c_api_nonstreaming_sentences.cpp
    # Issue #1416: piper_plus_synth_cancel stops the iterator part-way.
    test_c_api_synth_cancel.cpp
    # Issue #1421: a sentence's chunk length does not depend on its position,
    # over the stream_cases of tests/fixtures/short_text/contract.json.
    test_c_api_short_text_stream_cases.cpp
    ../piper_plus_c_api.cpp
)

target_link_libraries(test_c_api_integration PRIVATE
    piper_common
    gtest
    gtest_main
)

target_compile_definitions(test_c_api_integration PRIVATE
    PIPER_PLUS_BUILDING_DLL
    _PIPER_VERSION=${piper_version}
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_include_directories(test_c_api_integration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
    ${ORT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/oj/include
    ${CMAKE_BINARY_DIR}/oj/include/openjtalk
)

target_link_directories(test_c_api_integration PRIVATE
    ${CMAKE_BINARY_DIR}/fi/lib
    ${CMAKE_BINARY_DIR}/si/lib
    ${ORT_LIB_DIR}
)

if(WIN32)
    target_link_libraries(test_c_api_integration PRIVATE
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
        ${ORT_LIB_DIR}/onnxruntime.lib
    )
    target_link_libraries(test_c_api_integration PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)
else()
    target_link_libraries(test_c_api_integration PRIVATE
        fmt
        spdlog
        onnxruntime
    )
    target_link_libraries(test_c_api_integration PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
endif()

if(TARGET hts_engine_stub)
    target_link_libraries(test_c_api_integration PRIVATE hts_engine_stub)
endif()

if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(test_c_api_integration PRIVATE Threads::Threads)
    # library_path.c uses dladdr which requires libdl on Linux
    if(NOT APPLE)
        target_link_libraries(test_c_api_integration PRIVATE dl)
    endif()
endif()

if(TARGET fmt_external)
    add_dependencies(test_c_api_integration fmt_external)
endif()
if(TARGET spdlog_external)
    add_dependencies(test_c_api_integration spdlog_external)
endif()
if(TARGET openjtalk_external)
    add_dependencies(test_c_api_integration openjtalk_external)
endif()

# The suite is registered as PIPER_PLUS_C_API_INTEGRATION_SHARDS ctest
# entries that each run one GoogleTest shard (GTEST_TOTAL_SHARDS /
# GTEST_SHARD_INDEX), so the per-test TIMEOUT bounds a shard rather than the
# whole suite. As one entry it took 238 s of its 300 s on the Windows Debug
# job and timed out as soon as a pull request added cases; CI runs ctest
# with --parallel 2, so the shards also finish sooner. The names keep the
# test_c_api_integration prefix that the workflow's INTEGRATION_TESTS regex
# excludes.
set(PIPER_PLUS_C_API_INTEGRATION_SHARDS 4 CACHE STRING
    "Number of ctest entries test_c_api_integration is split into")
math(EXPR _c_api_integration_last_shard "${PIPER_PLUS_C_API_INTEGRATION_SHARDS} - 1")
foreach(_shard RANGE 0 ${_c_api_integration_last_shard})
    add_test(NAME test_c_api_integration_shard${_shard} COMMAND test_c_api_integration)
    # Working directory is the project root for model path resolution.
    set_tests_properties(test_c_api_integration_shard${_shard} PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        ENVIRONMENT "GTEST_TOTAL_SHARDS=${PIPER_PLUS_C_API_INTEGRATION_SHARDS};GTEST_SHARD_INDEX=${_shard}"
        TIMEOUT 300
    )
endforeach()

# ---- cli_language_code: piper-plus --language / --json-input language ----
# Issue #1019 / #1399: runs the CLI binary on the multilingual test model and
# checks the exit status and message of each case (cli_language_code_test.cmake).
# Skipped (not registered) when the CLI is not built or the model is absent.
# About 160 CLI starts: as one entry it took 591 s of its 600 s on the Windows
# Debug job and timed out once plain text went sentence by sentence (#1503).
# Registered as PIPER_PLUS_CLI_LANGUAGE_CODE_SHARDS entries that each run the
# cases of one shard in their own work directory, so the TIMEOUT bounds a
# shard and a parallel ctest runs them side by side. `ctest -R
# cli_language_code` selects every shard; a shard that runs no case fails.
if(TARGET piper AND EXISTS "${CMAKE_SOURCE_DIR}/test/models/multilingual-test-medium.onnx")
    set(PIPER_PLUS_CLI_LANGUAGE_CODE_SHARDS 4 CACHE STRING
        "Number of ctest entries cli_language_code is split into")
    math(EXPR _cli_language_code_last_shard "${PIPER_PLUS_CLI_LANGUAGE_CODE_SHARDS} - 1")
    foreach(_shard RANGE 0 ${_cli_language_code_last_shard})
        add_test(NAME cli_language_code_shard${_shard}
            COMMAND ${CMAKE_COMMAND}
                -DPIPER_CLI=$<TARGET_FILE:piper>
                -DMODEL=${CMAKE_SOURCE_DIR}/test/models/multilingual-test-medium.onnx
                -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli_language_code/shard${_shard}
                -DSOURCE_DIR=${CMAKE_SOURCE_DIR}
                -DTOTAL_SHARDS=${PIPER_PLUS_CLI_LANGUAGE_CODE_SHARDS}
                -DSHARD_INDEX=${_shard}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_language_code_test.cmake)
        set_tests_properties(cli_language_code_shard${_shard} PROPERTIES
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            TIMEOUT 300
        )
    endforeach()
endif()

# ---- test_streaming_sentence_language (issue #1422, model required) ----
# textToAudioStreaming (the CLI's --streaming) and the C API iterator take
# each sentence's language from that sentence alone; the ids of each sentence
# are those of tests/fixtures/g2p/text_prosody_cases.json. The ja cases use
# the post9 dictionary the build extracts, so the test is built only with it.
if(DEFINED OPENJTALK_DIC_DIR)
    add_executable(test_streaming_sentence_language
        test_streaming_sentence_language.cpp
        ../piper_plus_c_api.cpp
    )
    target_link_libraries(test_streaming_sentence_language PRIVATE
        piper_common
        gtest
        gtest_main
    )
    target_compile_definitions(test_streaming_sentence_language PRIVATE
        PIPER_PLUS_BUILDING_DLL
        _PIPER_VERSION=${piper_version}
        PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        PIPER_PLUS_OPENJTALK_POST9_DIC_DIR="${OPENJTALK_DIC_DIR}"
    )
    target_include_directories(test_streaming_sentence_language PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_BINARY_DIR}/fi/include
        ${CMAKE_BINARY_DIR}/si/include
        ${ORT_INCLUDE_DIR}
        ${CMAKE_BINARY_DIR}/oj/include
        ${CMAKE_BINARY_DIR}/oj/include/openjtalk
    )
    target_link_directories(test_streaming_sentence_language PRIVATE
        ${CMAKE_BINARY_DIR}/fi/lib
        ${CMAKE_BINARY_DIR}/si/lib
        ${ORT_LIB_DIR}
    )
    if(WIN32)
        target_link_libraries(test_streaming_sentence_language PRIVATE
            optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
            debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
            optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
            debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
            ${ORT_LIB_DIR}/onnxruntime.lib
            ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib
        )
    else()
        target_link_libraries(test_streaming_sentence_language PRIVATE
            fmt
            spdlog
            onnxruntime
            ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a
        )
    endif()
    if(TARGET hts_engine_stub)
        target_link_libraries(test_streaming_sentence_language PRIVATE hts_engine_stub)
    endif()
    if(UNIX)
        find_package(Threads REQUIRED)
        target_link_libraries(test_streaming_sentence_language PRIVATE Threads::Threads)
        if(NOT APPLE)
            target_link_libraries(test_streaming_sentence_language PRIVATE dl)
        endif()
    endif()
    foreach(dep fmt_external spdlog_external openjtalk_external openjtalk_dic_download)
        if(TARGET ${dep})
            add_dependencies(test_streaming_sentence_language ${dep})
        endif()
    endforeach()
    add_test(NAME test_streaming_sentence_language COMMAND test_streaming_sentence_language)
    set_tests_properties(test_streaming_sentence_language PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        TIMEOUT 300
    )
endif()

# ---- test_phrase_prosody_openjtalk (model required) ----
# With phoneme silence an openjtalk sentence is synthesized per phrase, and
# each phrase gets the prosody rows of its own phonemes (textToAudio,
# textToAudioStreaming, piper_plus_synthesize, the C API iterator). Uses the
# post9 dictionary the build extracts, so the test is built only with it.
if(DEFINED OPENJTALK_DIC_DIR)
    add_executable(test_phrase_prosody_openjtalk
        test_phrase_prosody_openjtalk.cpp
        ../piper_plus_c_api.cpp
    )
    target_link_libraries(test_phrase_prosody_openjtalk PRIVATE
        piper_common
        gtest
        gtest_main
    )
    target_compile_definitions(test_phrase_prosody_openjtalk PRIVATE
        PIPER_PLUS_BUILDING_DLL
        _PIPER_VERSION=${piper_version}
        PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        PIPER_PLUS_OPENJTALK_POST9_DIC_DIR="${OPENJTALK_DIC_DIR}"
    )
    target_include_directories(test_phrase_prosody_openjtalk PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${CMAKE_BINARY_DIR}/fi/include
        ${CMAKE_BINARY_DIR}/si/include
        ${ORT_INCLUDE_DIR}
        ${CMAKE_BINARY_DIR}/oj/include
        ${CMAKE_BINARY_DIR}/oj/include/openjtalk
    )
    target_link_directories(test_phrase_prosody_openjtalk PRIVATE
        ${CMAKE_BINARY_DIR}/fi/lib
        ${CMAKE_BINARY_DIR}/si/lib
        ${ORT_LIB_DIR}
    )
    if(WIN32)
        target_link_libraries(test_phrase_prosody_openjtalk PRIVATE
            optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
            debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
            optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
            debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
            ${ORT_LIB_DIR}/onnxruntime.lib
            ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib
        )
    else()
        target_link_libraries(test_phrase_prosody_openjtalk PRIVATE
            fmt
            spdlog
            onnxruntime
            ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a
        )
    endif()
    if(TARGET hts_engine_stub)
        target_link_libraries(test_phrase_prosody_openjtalk PRIVATE hts_engine_stub)
    endif()
    if(UNIX)
        find_package(Threads REQUIRED)
        target_link_libraries(test_phrase_prosody_openjtalk PRIVATE Threads::Threads)
        if(NOT APPLE)
            target_link_libraries(test_phrase_prosody_openjtalk PRIVATE dl)
        endif()
    endif()
    foreach(dep fmt_external spdlog_external openjtalk_external openjtalk_dic_download)
        if(TARGET ${dep})
            add_dependencies(test_phrase_prosody_openjtalk ${dep})
        endif()
    endforeach()
    add_test(NAME test_phrase_prosody_openjtalk COMMAND test_phrase_prosody_openjtalk)
    set_tests_properties(test_phrase_prosody_openjtalk PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        TIMEOUT 300
    )
endif()

# ---- test_c_api_audio_regression: Audio regression tests (M5-21, model required) ----
# Near-deterministic synthesis output checked for sample count range + RMS energy.
add_executable(test_c_api_audio_regression
    test_c_api_audio_regression.cpp
    ../piper_plus_c_api.cpp
)

target_link_libraries(test_c_api_audio_regression PRIVATE
    piper_common
    gtest
    gtest_main
)

target_compile_definitions(test_c_api_audio_regression PRIVATE
    PIPER_PLUS_BUILDING_DLL
    _PIPER_VERSION=${piper_version}
)

target_include_directories(test_c_api_audio_regression PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
    ${ORT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/oj/include
    ${CMAKE_BINARY_DIR}/oj/include/openjtalk
)

target_link_directories(test_c_api_audio_regression PRIVATE
    ${CMAKE_BINARY_DIR}/fi/lib
    ${CMAKE_BINARY_DIR}/si/lib
    ${ORT_LIB_DIR}
)

if(WIN32)
    target_link_libraries(test_c_api_audio_regression PRIVATE
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
        ${ORT_LIB_DIR}/onnxruntime.lib
    )
    target_link_libraries(test_c_api_audio_regression PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)
else()
    target_link_libraries(test_c_api_audio_regression PRIVATE
        fmt
        spdlog
        onnxruntime
    )
    target_link_libraries(test_c_api_audio_regression PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
endif()

if(TARGET hts_engine_stub)
    target_link_libraries(test_c_api_audio_regression PRIVATE hts_engine_stub)
endif()

if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(test_c_api_audio_regression PRIVATE Threads::Threads)
    # library_path.c uses dladdr which requires libdl on Linux
    if(NOT APPLE)
        target_link_libraries(test_c_api_audio_regression PRIVATE dl)
    endif()
endif()

if(TARGET fmt_external)
    add_dependencies(test_c_api_audio_regression fmt_external)
endif()
if(TARGET spdlog_external)
    add_dependencies(test_c_api_audio_regression spdlog_external)
endif()
if(TARGET openjtalk_external)
    add_dependencies(test_c_api_audio_regression openjtalk_external)
endif()

add_test(NAME test_c_api_audio_regression COMMAND test_c_api_audio_regression)

# Set working directory to project root for model path resolution
set_tests_properties(test_c_api_audio_regression PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    TIMEOUT 300
)

# ---- test_c_api_concurrent_ja: JA concurrent + Iterator parity stress (Issue #383 follow-up) ----
# Adds three regression tests:
#   - ConcurrentJaSynthesis_NoCrash         (4 threads × per-thread engine)
#   - ConcurrentJaSynthesis_DeterministicLength (length parity within ±20%)
#   - IteratorVsOneShotJapanese            (JA equivalent of IteratorVsOneShot)
#
# These would have caught (a) the C# `MeCabTokenizer` race that Phase 1 missed
# until commit c567f5be, and (b) the C++ phonemesToAudioFloat sentence-silence
# regression fixed in a8e776d9. Same dependency set as test_c_api_integration.
add_executable(test_c_api_concurrent_ja
    test_c_api_concurrent_ja.cpp
    ../piper_plus_c_api.cpp
)

target_link_libraries(test_c_api_concurrent_ja PRIVATE
    piper_common
    gtest
    gtest_main
)

target_compile_definitions(test_c_api_concurrent_ja PRIVATE
    PIPER_PLUS_BUILDING_DLL
    _PIPER_VERSION=${piper_version}
)

target_include_directories(test_c_api_concurrent_ja PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
    ${ORT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/oj/include
    ${CMAKE_BINARY_DIR}/oj/include/openjtalk
)

target_link_directories(test_c_api_concurrent_ja PRIVATE
    ${CMAKE_BINARY_DIR}/fi/lib
    ${CMAKE_BINARY_DIR}/si/lib
    ${ORT_LIB_DIR}
)

if(WIN32)
    target_link_libraries(test_c_api_concurrent_ja PRIVATE
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
        ${ORT_LIB_DIR}/onnxruntime.lib
    )
    target_link_libraries(test_c_api_concurrent_ja PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)

    # Issue #383 follow-up: stage onnxruntime.dll next to the test exe so the
    # Windows DLL loader does not pick up the older System32 onnxruntime.dll
    # (Windows ML). Mirrors the logic in the standard TEST_SOURCES loop.
    if(ONNXRUNTIME_DLL)
        add_custom_command(TARGET test_c_api_concurrent_ja POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_DLL}"
                "$<TARGET_FILE_DIR:test_c_api_concurrent_ja>/onnxruntime.dll"
            COMMENT "Staging onnxruntime.dll next to test_c_api_concurrent_ja"
        )
        get_filename_component(_ORT_DLL_DIR "${ONNXRUNTIME_DLL}" DIRECTORY)
        file(GLOB _ORT_PROVIDER_DLLS "${_ORT_DLL_DIR}/onnxruntime_providers*.dll")
        foreach(_ort_dll ${_ORT_PROVIDER_DLLS})
            add_custom_command(TARGET test_c_api_concurrent_ja POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${_ort_dll}"
                    "$<TARGET_FILE_DIR:test_c_api_concurrent_ja>/"
                COMMENT "Staging ORT provider DLL next to test_c_api_concurrent_ja"
            )
        endforeach()
    endif()
else()
    target_link_libraries(test_c_api_concurrent_ja PRIVATE
        fmt
        spdlog
        onnxruntime
    )
    target_link_libraries(test_c_api_concurrent_ja PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
endif()

if(TARGET hts_engine_stub)
    target_link_libraries(test_c_api_concurrent_ja PRIVATE hts_engine_stub)
endif()

if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(test_c_api_concurrent_ja PRIVATE Threads::Threads)
    if(NOT APPLE)
        target_link_libraries(test_c_api_concurrent_ja PRIVATE dl)
    endif()
endif()

if(TARGET fmt_external)
    add_dependencies(test_c_api_concurrent_ja fmt_external)
endif()
if(TARGET spdlog_external)
    add_dependencies(test_c_api_concurrent_ja spdlog_external)
endif()
if(TARGET openjtalk_external)
    add_dependencies(test_c_api_concurrent_ja openjtalk_external)
endif()

add_test(NAME test_c_api_concurrent_ja COMMAND test_c_api_concurrent_ja)

# Concurrent threads + JA G2P + 3 sub-tests can take a while in Debug.
set_tests_properties(test_c_api_concurrent_ja PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    TIMEOUT 300
)

# ---- test_zero_shot_e2e: Zero-Shot TTS end-to-end integration tests ----
# Requires test/models/zero-shot-test.onnx and test/models/test_speaker.npy.
# Auto-skips when the test model files are absent.
# Uses the same link configuration as test_c_api_integration.
add_executable(test_zero_shot_e2e
    test_zero_shot_e2e.cpp
    ../piper_plus_c_api.cpp
)

target_link_libraries(test_zero_shot_e2e PRIVATE
    piper_common
    gtest
    gtest_main
)

target_compile_definitions(test_zero_shot_e2e PRIVATE
    PIPER_PLUS_BUILDING_DLL
    _PIPER_VERSION=${piper_version}
)

target_include_directories(test_zero_shot_e2e PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
    ${ORT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/oj/include
    ${CMAKE_BINARY_DIR}/oj/include/openjtalk
)

target_link_directories(test_zero_shot_e2e PRIVATE
    ${CMAKE_BINARY_DIR}/fi/lib
    ${CMAKE_BINARY_DIR}/si/lib
    ${ORT_LIB_DIR}
)

if(WIN32)
    target_link_libraries(test_zero_shot_e2e PRIVATE
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
        ${ORT_LIB_DIR}/onnxruntime.lib
    )
    target_link_libraries(test_zero_shot_e2e PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)
else()
    target_link_libraries(test_zero_shot_e2e PRIVATE
        fmt
        spdlog
        onnxruntime
    )
    target_link_libraries(test_zero_shot_e2e PRIVATE ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
endif()

if(TARGET hts_engine_stub)
    target_link_libraries(test_zero_shot_e2e PRIVATE hts_engine_stub)
endif()

if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(test_zero_shot_e2e PRIVATE Threads::Threads)
    if(NOT APPLE)
        target_link_libraries(test_zero_shot_e2e PRIVATE dl)
    endif()
endif()

if(TARGET fmt_external)
    add_dependencies(test_zero_shot_e2e fmt_external)
endif()
if(TARGET spdlog_external)
    add_dependencies(test_zero_shot_e2e spdlog_external)
endif()
if(TARGET openjtalk_external)
    add_dependencies(test_zero_shot_e2e openjtalk_external)
endif()

add_test(NAME test_zero_shot_e2e COMMAND test_zero_shot_e2e)

set_tests_properties(test_zero_shot_e2e PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    TIMEOUT 300
)

# ---- test_c_api_config_interpretation: config.json rules through the C API ----
# Issues #1071 / #1082: piper_plus_create / piper_plus_synthesize / the
# streaming entry points against the in-tree zero-shot model, with configs
# written per case (tests/fixtures/config/config_interpretation_cases.json).
# Same link configuration as test_zero_shot_e2e.
add_executable(test_c_api_config_interpretation
    test_c_api_config_interpretation.cpp
    ../piper_plus_c_api.cpp
)
target_link_libraries(test_c_api_config_interpretation PRIVATE
    piper_common
    gtest
    gtest_main
)
target_compile_definitions(test_c_api_config_interpretation PRIVATE
    PIPER_PLUS_BUILDING_DLL
    _PIPER_VERSION=${piper_version}
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
target_include_directories(test_c_api_config_interpretation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
    ${ORT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/oj/include
    ${CMAKE_BINARY_DIR}/oj/include/openjtalk
)
target_link_directories(test_c_api_config_interpretation PRIVATE
    ${CMAKE_BINARY_DIR}/fi/lib
    ${CMAKE_BINARY_DIR}/si/lib
    ${ORT_LIB_DIR}
)
if(WIN32)
    target_link_libraries(test_c_api_config_interpretation PRIVATE
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
        ${ORT_LIB_DIR}/onnxruntime.lib
    )
    target_link_libraries(test_c_api_config_interpretation PRIVATE
        ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)
else()
    target_link_libraries(test_c_api_config_interpretation PRIVATE
        fmt
        spdlog
        onnxruntime
    )
    target_link_libraries(test_c_api_config_interpretation PRIVATE
        ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
endif()
if(TARGET hts_engine_stub)
    target_link_libraries(test_c_api_config_interpretation PRIVATE hts_engine_stub)
endif()
if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(test_c_api_config_interpretation PRIVATE Threads::Threads)
    if(NOT APPLE)
        target_link_libraries(test_c_api_config_interpretation PRIVATE dl)
    endif()
endif()
if(TARGET fmt_external)
    add_dependencies(test_c_api_config_interpretation fmt_external)
endif()
if(TARGET spdlog_external)
    add_dependencies(test_c_api_config_interpretation spdlog_external)
endif()
if(TARGET openjtalk_external)
    add_dependencies(test_c_api_config_interpretation openjtalk_external)
endif()
# Registered as PIPER_PLUS_C_API_CONFIG_INTERPRETATION_SHARDS ctest entries,
# each running one GoogleTest shard, the way test_c_api_integration is: each
# default_languages case (#1442) creates engines that load the CMU and pinyin
# dictionaries, about 4 s each on the Windows Debug job, and as one entry the
# binary passed its 300 s TIMEOUT. The names keep the
# test_c_api_config_interpretation prefix for `ctest -R`.
set(PIPER_PLUS_C_API_CONFIG_INTERPRETATION_SHARDS 4 CACHE STRING
    "Number of ctest entries test_c_api_config_interpretation is split into")
math(EXPR _c_api_config_last_shard "${PIPER_PLUS_C_API_CONFIG_INTERPRETATION_SHARDS} - 1")
foreach(_shard RANGE 0 ${_c_api_config_last_shard})
    add_test(NAME test_c_api_config_interpretation_shard${_shard}
        COMMAND test_c_api_config_interpretation)
    set_tests_properties(test_c_api_config_interpretation_shard${_shard} PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        ENVIRONMENT "GTEST_TOTAL_SHARDS=${PIPER_PLUS_C_API_CONFIG_INTERPRETATION_SHARDS};GTEST_SHARD_INDEX=${_shard}"
        TIMEOUT 300
    )
endforeach()

# ---- test_phoneme_alias_contract: phoneme_id_aliases (#1440) ----
# docs/spec/phoneme-alias-contract.toml over tests/fixtures/phoneme_aliases/cases.json:
# token / text ids, the timing names and the [config] load errors through
# loadVoice and piper_plus_create, and the CLI's --phoneme-silence and load
# errors through the built piper-plus binary. Same link configuration as
# test_c_api_config_interpretation.
add_executable(test_phoneme_alias_contract
    test_phoneme_alias_contract.cpp
    ../piper_plus_c_api.cpp
)
target_link_libraries(test_phoneme_alias_contract PRIVATE
    piper_common
    gtest
    gtest_main
)
target_compile_definitions(test_phoneme_alias_contract PRIVATE
    PIPER_PLUS_BUILDING_DLL
    _PIPER_VERSION=${piper_version}
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    PIPER_PLUS_CLI_PATH="$<TARGET_FILE:piper>"
)
target_include_directories(test_phoneme_alias_contract PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_BINARY_DIR}/fi/include
    ${CMAKE_BINARY_DIR}/si/include
    ${ORT_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/oj/include
    ${CMAKE_BINARY_DIR}/oj/include/openjtalk
)
target_link_directories(test_phoneme_alias_contract PRIVATE
    ${CMAKE_BINARY_DIR}/fi/lib
    ${CMAKE_BINARY_DIR}/si/lib
    ${ORT_LIB_DIR}
)
if(WIN32)
    target_link_libraries(test_phoneme_alias_contract PRIVATE
        optimized ${CMAKE_BINARY_DIR}/fi/lib/fmt.lib
        debug ${CMAKE_BINARY_DIR}/fi/lib/fmtd.lib
        optimized ${CMAKE_BINARY_DIR}/si/lib/spdlog.lib
        debug ${CMAKE_BINARY_DIR}/si/lib/spdlogd.lib
        ${ORT_LIB_DIR}/onnxruntime.lib
    )
    target_link_libraries(test_phoneme_alias_contract PRIVATE
        ${CMAKE_BINARY_DIR}/oj/lib/openjtalk.lib)
else()
    target_link_libraries(test_phoneme_alias_contract PRIVATE
        fmt
        spdlog
        onnxruntime
    )
    target_link_libraries(test_phoneme_alias_contract PRIVATE
        ${CMAKE_BINARY_DIR}/oj/lib/libopenjtalk.a)
endif()
if(TARGET hts_engine_stub)
    target_link_libraries(test_phoneme_alias_contract PRIVATE hts_engine_stub)
endif()
if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(test_phoneme_alias_contract PRIVATE Threads::Threads)
    if(NOT APPLE)
        target_link_libraries(test_phoneme_alias_contract PRIVATE dl)
    endif()
endif()
if(TARGET fmt_external)
    add_dependencies(test_phoneme_alias_contract fmt_external)
endif()
if(TARGET spdlog_external)
    add_dependencies(test_phoneme_alias_contract spdlog_external)
endif()
if(TARGET openjtalk_external)
    add_dependencies(test_phoneme_alias_contract openjtalk_external)
endif()
add_dependencies(test_phoneme_alias_contract piper)
add_test(NAME test_phoneme_alias_contract COMMAND test_phoneme_alias_contract)
set_tests_properties(test_phoneme_alias_contract PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    TIMEOUT 300
)

# ---- test_cli_config_interpretation: config.json rules through the CLI ----
# Issues #1071 / #1082: runs the built piper-plus binary (target `piper`)
# with configs written per case. Needs only gtest and json.hpp itself.
add_executable(test_cli_config_interpretation test_cli_config_interpretation.cpp)
target_link_libraries(test_cli_config_interpretation PRIVATE gtest gtest_main)
if(WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(test_cli_config_interpretation PRIVATE Threads::Threads)
endif()
target_include_directories(test_cli_config_interpretation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_compile_definitions(test_cli_config_interpretation PRIVATE
    PIPER_PLUS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    PIPER_PLUS_CLI_PATH="$<TARGET_FILE:piper>"
)
add_dependencies(test_cli_config_interpretation piper)
add_test(NAME test_cli_config_interpretation COMMAND test_cli_config_interpretation)
set_tests_properties(test_cli_config_interpretation PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    TIMEOUT 300
)

# ---- CLI scale range (docs/spec/inference-input-contract.toml [scales]) ----
# The CLI stops with "piper-plus: scales: <code> ..." and exit code 1 when a
# --noise-scale / --length-scale / --noise-w value is out of range. The range
# itself is tested against tests/fixtures/phoneme_input/scale_range_cases.json
# in test_c_api_scale_range.cpp; these only check that the CLI is wired to it.
# The rejection happens while the arguments are read, before the model loads.
if(TARGET piper)
    set(_scale_cli_cases
        "length_scale_5_01|--length-scale|5.01|length-scale-out-of-range"
        "length_scale_0|--length-scale|0|length-scale-out-of-range"
        "noise_scale_nan|--noise-scale|nan|noise-scale-out-of-range"
        "noise_scale_neg|--noise_scale|-0.1|noise-scale-out-of-range"
        "noise_w_inf|--noise-w|inf|noise-w-out-of-range"
        "noise_w_5_01|--noise_w|5.01|noise-w-out-of-range"
    )
    foreach(_case IN LISTS _scale_cli_cases)
        string(REPLACE "|" ";" _parts "${_case}")
        list(GET _parts 0 _name)
        list(GET _parts 1 _flag)
        list(GET _parts 2 _value)
        list(GET _parts 3 _code)
        add_test(NAME test_cli_scale_range_${_name}
            COMMAND $<TARGET_FILE:piper> ${_flag} ${_value} --text x)
        set_tests_properties(test_cli_scale_range_${_name} PROPERTIES
            PASS_REGULAR_EXPRESSION "piper-plus: scales: ${_code} \\("
            TIMEOUT 60
        )
        # --streaming (#1089) reads the same flags and stops at the same check.
        add_test(NAME test_cli_scale_range_streaming_${_name}
            COMMAND $<TARGET_FILE:piper> --streaming ${_flag} ${_value} --text x)
        set_tests_properties(test_cli_scale_range_streaming_${_name} PROPERTIES
            PASS_REGULAR_EXPRESSION "piper-plus: scales: ${_code} \\("
            TIMEOUT 60
        )
    endforeach()

    # The boundary values are accepted and synthesize.
    add_test(NAME test_cli_scale_range_boundaries_accepted
        COMMAND $<TARGET_FILE:piper>
            --model ${CMAKE_SOURCE_DIR}/test/models/multilingual-test-medium.onnx
            --language es --text "Hola." --no-warmup
            --noise-scale 0 --length-scale 5 --noise-w 5
            --output_file ${CMAKE_CURRENT_BINARY_DIR}/cli_scale_range_boundaries.wav)
    set_tests_properties(test_cli_scale_range_boundaries_accepted PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        TIMEOUT 300
    )
endif()
