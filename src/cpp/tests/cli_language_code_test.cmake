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
#   - A model config without a language_id_map (or with an empty one): a
#     warning, then synthesis. With --quiet the warning is not printed; an
#     error still is. A code no G2P reads ("xx") is an error for text input.
#   - With a map, the language ids are the map's values (a sparse map skips
#     ids; num_languages is not read).
#   - An empty code (--language "", a JSON line's "language": "") is no
#     language: no error and no warning.

# `cmake -P` sets no policies, so without this CMake 3.x runs the script with
# CMP0057 (if IN_LIST) and CMP0054 (quoted if arguments) OLD: `IN_LIST` is an
# "Unknown arguments specified" error. Same minimum as the root CMakeLists.txt.
cmake_minimum_required(VERSION 3.15)

foreach(var PIPER_CLI MODEL WORK_DIR SOURCE_DIR)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "${var} is not set")
  endif()
endforeach()

# -DTOTAL_SHARDS=<n> -DSHARD_INDEX=<i>: run only the cases whose number modulo
# n is i, so ctest can register the script as n entries whose TIMEOUT bounds a
# shard (the whole script took 591 s of its 600 s on the Windows Debug job).
# Each CLI start (run_case / run_case_without) is one case; runs whose results
# are compared with each other form one unit (begin_unit / end_unit). Without them the
# script runs every case.
if(NOT DEFINED TOTAL_SHARDS)
  set(TOTAL_SHARDS 1)
endif()
if(NOT DEFINED SHARD_INDEX)
  set(SHARD_INDEX 0)
endif()
set_property(GLOBAL PROPERTY cli_language_case_number 0)
set_property(GLOBAL PROPERTY cli_language_cases_run 0)

# take_case(<out var>): TRUE when the next case belongs to this shard. Inside
# a unit (begin_unit / end_unit: cases whose results are compared with each
# other) every case runs and the unit counts as one case.
function(take_case out_var)
  get_property(in_unit GLOBAL PROPERTY cli_language_in_unit)
  if(in_unit)
    set(${out_var} TRUE PARENT_SCOPE)
    return()
  endif()
  get_property(number GLOBAL PROPERTY cli_language_case_number)
  math(EXPR next "${number} + 1")
  set_property(GLOBAL PROPERTY cli_language_case_number ${next})
  math(EXPR shard "${number} % ${TOTAL_SHARDS}")
  if(shard EQUAL SHARD_INDEX)
    get_property(ran GLOBAL PROPERTY cli_language_cases_run)
    math(EXPR ran "${ran} + 1")
    set_property(GLOBAL PROPERTY cli_language_cases_run ${ran})
    set(${out_var} TRUE PARENT_SCOPE)
  else()
    set(${out_var} FALSE PARENT_SCOPE)
  endif()
endfunction()

# begin_unit(<out var>): TRUE when the unit belongs to this shard; then the
# cases up to end_unit() all run.
function(begin_unit out_var)
  take_case(mine)
  set_property(GLOBAL PROPERTY cli_language_in_unit ${mine})
  set(${out_var} ${mine} PARENT_SCOPE)
endfunction()
function(end_unit)
  set_property(GLOBAL PROPERTY cli_language_in_unit FALSE)
endfunction()

file(MAKE_DIRECTORY "${WORK_DIR}")
set(failures "")

# run_case(<name> <expect: ok|fail> <stdin file or ""> <regex or ""> <args...>)
# Sets case_ran in the caller: FALSE when the case belongs to another shard.
function(run_case name expect stdin_file regex)
  take_case(mine)
  set(case_ran ${mine} PARENT_SCOPE)
  if(NOT mine)
    return()
  endif()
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

# run_case_without(<name> <stdin file or ""> <forbidden regex> <empty_language>
#                  <args...>): the run must succeed and its stderr must not
# match the regex. With <empty_language> TRUE, --language "" is added (an
# unquoted ${ARGN} drops an empty element, so it is written out here).
function(run_case_without name stdin_file forbidden empty_language)
  take_case(mine)
  if(NOT mine)
    return()
  endif()
  set(input_args "")
  if(stdin_file)
    set(input_args INPUT_FILE "${stdin_file}")
  endif()
  if(empty_language)
    execute_process(
      COMMAND "${PIPER_CLI}" --no-warmup ${ARGN} --language ""
      ${input_args}
      RESULT_VARIABLE rc
      OUTPUT_VARIABLE out
      ERROR_VARIABLE err
      TIMEOUT 120)
  else()
    execute_process(
      COMMAND "${PIPER_CLI}" --no-warmup ${ARGN}
      ${input_args}
      RESULT_VARIABLE rc
      OUTPUT_VARIABLE out
      ERROR_VARIABLE err
      TIMEOUT 120)
  endif()
  if(rc EQUAL 0 AND NOT err MATCHES "${forbidden}")
    message(STATUS "PASS ${name} (exit ${rc})")
  else()
    message(STATUS "FAIL ${name}: exit ${rc}, expected 0 and stderr without '${forbidden}'\n${err}")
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
    if(NOT case_ran)
      continue()
    endif()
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
file(WRITE "${WORK_DIR}/no_map.jsonl" "{\"text\": \"hello\", \"language\": \"en\"}\n")
run_case(no_map_json_warns ok "${WORK_DIR}/no_map.jsonl" "no language_id_map"
  --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --json-input)

# Without a map, a code no G2P of the C++ runtime reads stops text input with
# one line, exit 1, before inference and with no audio
# (cli-flag-contract.toml [language_resolution] no_map_unknown_text_code),
# also under --quiet and for a JSONL text line. A JSONL phoneme_ids line's
# code needs no G2P and stays a warning (jsonl_language_id_cases.json,
# test_onnx_io_kinds_cli.cpp).
set(unknown_text_code "piper-plus: language_id: unknown-language-code \\('xx'")
file(WRITE "${WORK_DIR}/no_map_xx.jsonl" "{\"text\": \"hello\", \"language\": \"xx\"}\n")
foreach(quiet "" --quiet)
  file(REMOVE "${out_wav}")
  run_case(no_map_unknown_text_code${quiet} fail "" "${unknown_text_code}"
    ${quiet} --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
    --output_file "${out_wav}" --language xx --text "hello")
  file(REMOVE "${out_wav}")
  run_case(no_map_json_unknown_text_code${quiet} fail "${WORK_DIR}/no_map_xx.jsonl"
    "${unknown_text_code}"
    ${quiet} --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
    --output_file "${out_wav}" --json-input)
  if(EXISTS "${out_wav}")
    message(STATUS "FAIL no_map_unknown_text_code${quiet}: audio written")
    list(APPEND failures "no_map_unknown_text_code${quiet}_audio")
  endif()
endforeach()
# --language xx with --json-input: a text line without a language of its own
# reads --language, so it stops too; a phoneme_ids line only warns.
file(WRITE "${WORK_DIR}/no_map_text_line.jsonl" "{\"text\": \"hello\"}\n")
run_case(no_map_flag_unknown_code_json_text_line fail "${WORK_DIR}/no_map_text_line.jsonl"
  "${unknown_text_code}"
  --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --language xx --json-input)
file(WRITE "${WORK_DIR}/no_map_ids_line.jsonl" "{\"phoneme_ids\": [1, 8, 9, 10, 2]}\n")
run_case(no_map_flag_unknown_code_json_ids_line ok "${WORK_DIR}/no_map_ids_line.jsonl"
  "no language_id_map"
  --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --language xx --json-input)

# The language set (cli-flag-contract.toml [language_resolution]
# language_set / empty_map / config_counts): with a map, its values, whatever
# num_languages says; "language_id_map": {} is no map; num_speakers absent
# still loads.
string(JSON sparse_config SET "${model_config}" language_id_map "{\"ja\": 0, \"en\": 2}")
file(WRITE "${WORK_DIR}/sparse_map.onnx.json" "${sparse_config}")
run_case(sparse_map_id_outside_the_map fail "" "piper-plus: language_id: out-of-range \\("
  --model "${MODEL}" --config "${WORK_DIR}/sparse_map.onnx.json"
  --output_file "${out_wav}" --language 1 --text "hello")
run_case(sparse_map_id_in_the_map ok "" ""
  --model "${MODEL}" --config "${WORK_DIR}/sparse_map.onnx.json"
  --output_file "${out_wav}" --language 2 --text "hello")
string(JSON one_language_config SET "${model_config}" num_languages 1)
file(WRITE "${WORK_DIR}/map_num_languages_1.onnx.json" "${one_language_config}")
run_case(map_num_languages_1_id_1 ok "" ""
  --model "${MODEL}" --config "${WORK_DIR}/map_num_languages_1.onnx.json"
  --output_file "${out_wav}" --language 1 --text "hello")
run_case(map_num_languages_1_code_en ok "" ""
  --model "${MODEL}" --config "${WORK_DIR}/map_num_languages_1.onnx.json"
  --output_file "${out_wav}" --language en --text "hello")
string(JSON empty_map_config SET "${model_config}" language_id_map "{}")
file(WRITE "${WORK_DIR}/empty_map.onnx.json" "${empty_map_config}")
run_case(empty_map_code_warns ok "" "no language_id_map"
  --model "${MODEL}" --config "${WORK_DIR}/empty_map.onnx.json"
  --output_file "${out_wav}" --language en --text "hello")
run_case(empty_map_unknown_text_code fail "" "${unknown_text_code}"
  --model "${MODEL}" --config "${WORK_DIR}/empty_map.onnx.json"
  --output_file "${out_wav}" --language xx --text "hello")
string(JSON no_speakers_config REMOVE "${model_config}" num_speakers)
file(WRITE "${WORK_DIR}/no_num_speakers.onnx.json" "${no_speakers_config}")
run_case(num_speakers_absent_loads ok "" ""
  --model "${MODEL}" --config "${WORK_DIR}/no_num_speakers.onnx.json"
  --output_file "${out_wav}" --language en --text "hello")

# --quiet: no warning for a model without a map (rule 7); an unknown code on
# a model with a map is still an error with its message.
run_case_without(quiet_no_map_no_warning "" "no language_id_map" FALSE
  --quiet --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --language en --text "hello")
run_case_without(quiet_no_map_json_no_warning "${WORK_DIR}/no_map.jsonl" "no language_id_map" FALSE
  --quiet --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --json-input)
run_case(quiet_unknown_code_errors fail "" "xx.*available: en, es, fr, ja, pt, zh"
  --quiet ${common} --language xx --text "hello")

# An empty code is no language (rule 8): no error, no warning.
set(no_language_message "unknown-language-code|no language_id_map")
run_case_without(empty_language "" "${no_language_message}" TRUE
  --model "${MODEL}" --output_file "${out_wav}" --text "hello")
run_case_without(empty_language_no_map "" "${no_language_message}" TRUE
  --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --text "hello")
file(WRITE "${WORK_DIR}/empty_language.jsonl" "{\"text\": \"hello\", \"language\": \"\"}\n")
run_case_without(json_empty_language "${WORK_DIR}/empty_language.jsonl" "${no_language_message}" FALSE
  --model "${MODEL}" --output_file "${out_wav}" --json-input)
run_case_without(json_empty_language_no_map "${WORK_DIR}/empty_language.jsonl"
  "${no_language_message}" FALSE
  --model "${MODEL}" --config "${WORK_DIR}/no_map.onnx.json"
  --output_file "${out_wav}" --json-input)

# An empty line language keeps the --language of the run: with --language
# pt-PT the line reads European Portuguese, as a line without "language".
set(first_pt_examples "")
string(JSON first_pt_examples GET "${pt_fixture}" test_cases 0 examples)
string(JSON first_pt_word GET "${first_pt_examples}" 0 word)
begin_unit(empty_language_unit_mine)
if(empty_language_unit_mine)
foreach(variant absent empty)
  if(variant STREQUAL "absent")
    file(WRITE "${WORK_DIR}/pt_line_${variant}.jsonl" "{\"text\": \"${first_pt_word}\"}\n")
  else()
    file(WRITE "${WORK_DIR}/pt_line_${variant}.jsonl"
      "{\"text\": \"${first_pt_word}\", \"language\": \"\"}\n")
  endif()
  set(timing "${WORK_DIR}/timing_${variant}.json")
  file(REMOVE "${timing}")
  run_case(json_line_language_${variant} ok "${WORK_DIR}/pt_line_${variant}.jsonl" ""
    ${common} --language pt-PT --json-input --output-timing "${timing}" --timing-format json)
  # The phonemes only: the times follow the stochastic durations.
  set(timing_${variant} "")
  if(EXISTS "${timing}")
    file(READ "${timing}" timing_json)
    string(JSON got_count LENGTH "${timing_json}" phonemes)
    if(got_count GREATER 0)
      math(EXPR got_last "${got_count} - 1")
      foreach(t RANGE ${got_last})
        string(JSON token GET "${timing_json}" phonemes ${t} phoneme)
        list(APPEND timing_${variant} "${token}")
      endforeach()
    endif()
  endif()
endforeach()
if(timing_absent STREQUAL "" OR NOT timing_empty STREQUAL timing_absent)
  message(STATUS "FAIL json_line_empty_language_keeps_run_language:\n absent: ${timing_absent}\n empty: ${timing_empty}")
  list(APPEND failures "json_line_empty_language_keeps_run_language")
else()
  message(STATUS "PASS json_line_empty_language_keeps_run_language")
endif()
endif()
end_unit()

# A JSONL text line's language (cli-flag-contract.toml [language_resolution]
# jsonl_text_line): "language" acts as --language does (the G2P that reads
# Latin text, and lid); "language_id" is checked against the language set,
# fed as lid, and with a map its code picks the G2P too; with both,
# "language_id" wins in both. A Portuguese word reads differently with the
# en and pt G2P, so the phonemes of the timing output show the G2P used, and
# the --debug feed line shows the lid. The references are the --language runs.
# timing_phonemes(<name> <stdin file or ""> <want lid> <out var> <args...>)
function(timing_phonemes name stdin_file want_lid out_var)
  set(timing "${WORK_DIR}/timing_${name}.json")
  file(REMOVE "${timing}")
  set(input_args "")
  if(stdin_file)
    set(input_args INPUT_FILE "${stdin_file}")
  endif()
  execute_process(
    COMMAND "${PIPER_CLI}" --no-warmup --debug ${ARGN}
      --output-timing "${timing}" --timing-format json
    ${input_args}
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    TIMEOUT 120)
  set(got "")
  if(rc EQUAL 0 AND EXISTS "${timing}")
    file(READ "${timing}" timing_json)
    string(JSON got_count LENGTH "${timing_json}" phonemes)
    if(got_count GREATER 0)
      math(EXPR got_last "${got_count} - 1")
      foreach(t RANGE ${got_last})
        string(JSON token GET "${timing_json}" phonemes ${t} phoneme)
        list(APPEND got "${token}")
      endforeach()
    endif()
  endif()
  set(lid_regex "\"lid\":{\"dtype\":\"int64\",\"shape\":\\[1\\],\"values\":\\[${want_lid}\\]}")
  if(NOT rc EQUAL 0 OR got STREQUAL "" OR NOT err MATCHES "${lid_regex}")
    message(STATUS "FAIL ${name}: exit ${rc}, phonemes '${got}', want lid ${want_lid}\n${err}")
    set(failures "${failures};${name}" PARENT_SCOPE)
  endif()
  set(${out_var} "${got}" PARENT_SCOPE)
endfunction()

begin_unit(timing_section_mine)
if(timing_section_mine)
set(line_word "noite")
timing_phonemes(line_ref_pt "" 5 ref_pt ${common} --language pt --text "${line_word}")
timing_phonemes(line_ref_en "" 1 ref_en ${common} --language en --text "${line_word}")
if(ref_pt STREQUAL ref_en)
  message(STATUS "FAIL line_refs: the pt and en G2P read '${line_word}' alike ('${ref_pt}')")
  list(APPEND failures "line_refs")
endif()
# name | line fields | want lid | want G2P
set(line_cases
  "line_code_pt|\"language\": \"pt\"|5|pt"
  "line_id_pt|\"language_id\": 5|5|pt"
  "line_id_wins_over_en|\"language\": \"en\", \"language_id\": 5|5|pt"
  "line_id_wins_over_pt|\"language\": \"pt-PT\", \"language_id\": 1|1|en")
foreach(line_case IN LISTS line_cases)
  string(REPLACE "|" ";" fields "${line_case}")
  list(GET fields 0 case_name)
  list(GET fields 1 case_json)
  list(GET fields 2 case_lid)
  list(GET fields 3 case_g2p)
  file(WRITE "${WORK_DIR}/${case_name}.jsonl"
    "{\"text\": \"${line_word}\", ${case_json}}\n")
  timing_phonemes(${case_name} "${WORK_DIR}/${case_name}.jsonl" ${case_lid} got
    ${common} --json-input)
  if(NOT got STREQUAL "${ref_${case_g2p}}")
    message(STATUS "FAIL ${case_name}: phonemes '${got}', want the ${case_g2p} G2P '${ref_${case_g2p}}'")
    list(APPEND failures "${case_name}_g2p")
  else()
    message(STATUS "PASS ${case_name}: lid ${case_lid}, ${case_g2p} G2P '${got}'")
  endif()
endforeach()
endif()
end_unit()

get_property(cases_run GLOBAL PROPERTY cli_language_cases_run)
get_property(case_count GLOBAL PROPERTY cli_language_case_number)
message(STATUS "shard ${SHARD_INDEX}/${TOTAL_SHARDS}: ${cases_run} of ${case_count} cases")
if(cases_run EQUAL 0)
  message(FATAL_ERROR "shard ${SHARD_INDEX} of ${TOTAL_SHARDS} ran no case")
endif()

if(failures)
  message(FATAL_ERROR "failed cases:${failures}")
endif()
