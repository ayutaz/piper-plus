# CLI language code resolution (Issue #1019 / #1399), run by ctest as
#   cmake -DPIPER_CLI=<piper-plus> -DMODEL=<model.onnx> -DWORK_DIR=<dir>
#         -DSOURCE_DIR=<repository root> -P cli_language_code_test.cmake
#
# The rules are the ones of the C++ resolver (src/cpp/language_code.hpp):
#   - --language / the --json-input `language` with a code that the model's
#     language_id_map lacks, and an out-of-range numeric id: non-zero exit,
#     and the message names the code and the codes the model has.
#   - pt / pt-BR / pt-br / pt-PT / pt-pt are accepted (the language id of pt),
#     and the phonemes (--output-timing) are the fixture's BR / EU tokens.
#   - A model config without a language_id_map: a warning, then synthesis.

foreach(var PIPER_CLI MODEL WORK_DIR SOURCE_DIR)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "${var} is not set")
  endif()
endforeach()

file(MAKE_DIRECTORY "${WORK_DIR}")
set(failures "")

# run_case(<name> <expect: ok|fail> <stdin file or ""> <regex or ""> <args...>)
function(run_case name expect stdin_file regex)
  set(input_args "")
  if(stdin_file)
    set(input_args INPUT_FILE "${stdin_file}")
  endif()
  execute_process(
    COMMAND "${PIPER_CLI}" --no-warmup ${ARGN}
    ${input_args}
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    TIMEOUT 120)
  set(ok TRUE)
  if(expect STREQUAL "ok" AND NOT rc EQUAL 0)
    set(ok FALSE)
  elseif(expect STREQUAL "fail" AND rc EQUAL 0)
    set(ok FALSE)
  endif()
  if(regex AND NOT err MATCHES "${regex}")
    set(ok FALSE)
  endif()
  if(ok)
    message(STATUS "PASS ${name} (exit ${rc})")
  else()
    message(STATUS "FAIL ${name}: exit ${rc}, expected ${expect}, stderr must match '${regex}'\n${err}")
    set(failures "${failures};${name}" PARENT_SCOPE)
  endif()
endfunction()

set(out_wav "${WORK_DIR}/out.wav")
set(common --model "${MODEL}" --output_file "${out_wav}")

# --language with a code the map lacks / an out-of-range id: error.
run_case(unknown_code fail "" "xx.*available: en, es, fr, ja, pt, zh"
  ${common} --language xx --text "hello")
run_case(other_pt_spelling fail "" "PT-pt"
  ${common} --language PT-pt --text "olá")
run_case(numeric_out_of_range fail "" "out of range"
  ${common} --language 99 --text "hello")
run_case(numeric_negative fail "" "out of range"
  ${common} --language -1 --text "hello")

# The five Portuguese codes synthesize, and the phonemes of the timing output
# are the BR / EU tokens of tests/fixtures/g2p/pt_dialect_parity.json (pt-PT /
# pt-pt: European). One model load per word, so the CLI reads the first word
# of each case; test_language_code.cpp and the C API tests read every word.
# A fixture token the model's phoneme_id_map lacks is not fed to the model
# and so not in the timing (the 6lang test model has no id for the EU ɫ,
# docs/spec/pt-dialect-contract.toml [limitations]); tʃ / dʒ are in the map
# as their PUA codepoints.
file(READ "${SOURCE_DIR}/tests/fixtures/g2p/pt_dialect_parity.json" pt_fixture)
file(READ "${MODEL}.json" model_config)
set(pua_tokens "tʃ" "dʒ")
string(JSON pt_case_count LENGTH "${pt_fixture}" test_cases)
math(EXPR pt_last "${pt_case_count} - 1")
foreach(code pt pt-BR pt-br pt-PT pt-pt)
  if(code STREQUAL "pt-PT" OR code STREQUAL "pt-pt")
    set(dialect eu)
  else()
    set(dialect br)
  endif()
  foreach(c RANGE ${pt_last})
    string(JSON pt_examples GET "${pt_fixture}" test_cases ${c} examples)
    set(i 0)
    string(JSON word GET "${pt_examples}" ${i} word)
    string(JSON tokens GET "${pt_examples}" ${i} ${dialect})
    string(JSON token_count LENGTH "${tokens}")
    set(want "")
    math(EXPR token_last "${token_count} - 1")
    foreach(t RANGE ${token_last})
      string(JSON token GET "${tokens}" ${t})
      string(JSON token_id ERROR_VARIABLE no_id GET "${model_config}" phoneme_id_map "${token}")
      if(no_id AND NOT token IN_LIST pua_tokens)
        message(STATUS "note: the model has no id for '${token}' (${word}, ${dialect})")
        continue()
      endif()
      list(APPEND want "${token}")
    endforeach()
    set(timing "${WORK_DIR}/timing.json")
    file(REMOVE "${timing}")
    run_case(pt_code_${code}_${word} ok "" "" ${common} --language ${code}
      --text "${word}" --output-timing "${timing}" --timing-format json)
    if(NOT EXISTS "${timing}")
      list(APPEND failures "pt_code_${code}_${word}_no_timing")
      continue()
    endif()
    file(READ "${timing}" timing_json)
    string(JSON got_count LENGTH "${timing_json}" phonemes)
    set(got "")
    if(got_count GREATER 0)
      math(EXPR got_last "${got_count} - 1")
      foreach(t RANGE ${got_last})
        string(JSON token GET "${timing_json}" phonemes ${t} phoneme)
        list(APPEND got "${token}")
      endforeach()
    endif()
    if(NOT got STREQUAL want)
      message(STATUS "FAIL pt_code_${code}_${word}: phonemes '${got}', want ${dialect} '${want}'")
      list(APPEND failures "pt_code_${code}_${word}_phonemes")
    else()
      message(STATUS "PASS pt_code_${code}_${word}: ${dialect} '${got}'")
    endif()
  endforeach()
endforeach()
run_case(numeric_in_range ok "" "" ${common} --language 1 --text "hello")

# --json-input: the per-line language / language_id follow the same rules.
file(WRITE "${WORK_DIR}/unknown_code.jsonl" "{\"text\": \"hello\", \"language\": \"xx\"}\n")
run_case(json_unknown_code fail "${WORK_DIR}/unknown_code.jsonl" "xx.*available"
  ${common} --json-input)
file(WRITE "${WORK_DIR}/bad_id.jsonl" "{\"text\": \"hello\", \"language_id\": 42}\n")
run_case(json_language_id_out_of_range fail "${WORK_DIR}/bad_id.jsonl" "out of range"
  ${common} --json-input)
file(WRITE "${WORK_DIR}/pt_pt.jsonl" "{\"text\": \"noite\", \"language\": \"pt-PT\"}\n")
run_case(json_pt_pt ok "${WORK_DIR}/pt_pt.jsonl" "" ${common} --json-input)

# A config without language_id_map: warn and synthesize.
string(JSON config_text REMOVE "${model_config}" language_id_map)
file(WRITE "${WORK_DIR}/no_map.onnx.json" "${config_text}")
run_case(no_map_warns ok "" "no language_id_map"
  --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --language en --text "hello")
file(WRITE "${WORK_DIR}/no_map.jsonl" "{\"text\": \"hello\", \"language\": \"xx\"}\n")
run_case(no_map_json_warns ok "${WORK_DIR}/no_map.jsonl" "no language_id_map"
  --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --json-input)

if(failures)
  message(FATAL_ERROR "failed cases:${failures}")
endif()
