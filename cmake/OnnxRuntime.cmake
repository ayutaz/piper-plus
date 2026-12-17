# cmake/OnnxRuntime.cmake
# ONNX Runtime download + platform-specific configuration

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm|armhf|armv[5-8].*)$")
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/OnnxRuntimeArmv7.cmake)
  piper_check_linux_armv7_ort("${ONNXRUNTIME_DIR}")
endif()

# ---- ONNX Runtime ---
if(WIN32)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/find_onnxruntime_windows.cmake)
elseif(NOT DEFINED ONNXRUNTIME_DIR)
  # Linux/macOS: Download the official Microsoft NuGet package if not already available.
  # The legacy GitHub release archives for 1.20.0 are no longer served (404),
  # while the matching NuGet package remains available and contains the same
  # headers and native libraries for Linux and macOS.
  #
  # Source of truth for the C++ pipeline ORT version. The CI gate
  # `scripts/check_ort_versions.py` (workflow: lint-gates.yml) cross-
  # checks every cmake / GitHub Actions reference against this value.
  #
  # Issue #383 follow-up: bumped 1.17.0 → 1.20.0 alongside the parallelism
  # work. The proximate trigger was a Windows model-load SEH (`The given
  # version [14] is not supported, only version 1 to 10`); investigation in
  # `tools/benchmark/issue-383/cpp_ort_upgrade.md` showed the real root
  # cause was the loader picking up an older `onnxruntime.dll` from
  # System32, not 1.17.0 itself. Fixed by staging the bundled DLL next to
  # test executables (commit 734aa5c6) and by upgrading the pipeline ORT
  # to 1.20.0 across cmake + the iOS/Android release workflows
  # (`release-shared-lib.yml`, `android-build.yml`, `release-kotlin-g2p.yml`,
  # `build-piper.yml`, `_build-test-cpp.yml`) so all artefacts ship the
  # same runtime version. Updating this constant is the canonical change;
  # the CI gate fails if any of the above drift away from it.
  set(ONNXRUNTIME_VERSION "1.20.0")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    if(APPLE)
      set(ONNXRUNTIME_ARCH "arm64")
    else()
      set(ONNXRUNTIME_ARCH "aarch64")
    endif()
  else()
    set(ONNXRUNTIME_ARCH "x64")
  endif()
  set(ONNXRUNTIME_NUGET_URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg")
  set(ONNXRUNTIME_NUGET_SHA512 "f12216976b3762ddb49c98c18ed7447553684465a6cef9e02d115707dcaa0daa6c226c7692071e44466a29211c9404e4388996f441cb357d26064cc6cb304321")
  if(APPLE)
    set(ONNXRUNTIME_NUGET_RID "osx-${ONNXRUNTIME_ARCH}")
  elseif(ONNXRUNTIME_ARCH STREQUAL "aarch64")
    set(ONNXRUNTIME_NUGET_RID "linux-arm64")
  else()
    set(ONNXRUNTIME_NUGET_RID "linux-x64")
  endif()
  set(ONNXRUNTIME_DIR "${CMAKE_CURRENT_BINARY_DIR}/ort")
  if(APPLE)
    set(ONNXRUNTIME_INSTALL_SYMLINK_COMMAND
      COMMAND ${CMAKE_COMMAND} -E create_symlink
        "libonnxruntime.dylib"
        "${ONNXRUNTIME_DIR}/lib/libonnxruntime.${ONNXRUNTIME_VERSION}.dylib")
  elseif(UNIX)
    set(ONNXRUNTIME_INSTALL_SYMLINK_COMMAND
      COMMAND ${CMAKE_COMMAND} -E create_symlink
        "libonnxruntime.so"
        "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so.1")
  else()
    set(ONNXRUNTIME_INSTALL_SYMLINK_COMMAND)
  endif()

  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/DownloadCache.cmake)
  piper_seed_download("${CMAKE_CURRENT_BINARY_DIR}/ort_dl/src"
    "microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg")

  include(ExternalProject)
  ExternalProject_Add(
    onnxruntime_external
    PREFIX "${CMAKE_CURRENT_BINARY_DIR}/ort_dl"
    URL "${ONNXRUNTIME_NUGET_URL}"
    DOWNLOAD_NAME "microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg"
    URL_HASH "SHA512=${ONNXRUNTIME_NUGET_SHA512}"
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ${CMAKE_COMMAND} -E copy_directory <SOURCE_DIR>/runtimes/${ONNXRUNTIME_NUGET_RID}/native ${ONNXRUNTIME_DIR}/lib
    COMMAND ${CMAKE_COMMAND} -E copy_directory <SOURCE_DIR>/build/native/include ${ONNXRUNTIME_DIR}/include
    ${ONNXRUNTIME_INSTALL_SYMLINK_COMMAND}
  )
  add_dependencies(piper_common onnxruntime_external)
  if(TARGET piper)
    add_dependencies(piper onnxruntime_external)
    add_dependencies(test_piper onnxruntime_external)
  endif()

  target_include_directories(piper_common PUBLIC ${ONNXRUNTIME_DIR}/include)
  if(TARGET piper)
    target_include_directories(piper PUBLIC ${ONNXRUNTIME_DIR}/include)
    target_include_directories(test_piper PUBLIC ${ONNXRUNTIME_DIR}/include)
    target_link_directories(piper PUBLIC ${ONNXRUNTIME_DIR}/lib)
    target_link_directories(test_piper PUBLIC ${ONNXRUNTIME_DIR}/lib)
  endif()
else()
  # ONNXRUNTIME_DIR was pre-defined externally: Android / iOS cross builds,
  # the ARMv7 source SDK, or the ORT that CI restores from
  # ./.github/actions/ort-cache (build-piper.yml, _build-test-cpp.yml), so the
  # NuGet package is not downloaded again on every build.
  #
  # A plain <dir>/lib + <dir>/include layout is enough: default the include
  # directory and the library path the way the cross builds pass them, so the
  # tests in src/cpp/tests/CMakeLists.txt (ORT_INCLUDE_DIR / ORT_LIB_DIR) look
  # in <dir> and not in the ${CMAKE_BINARY_DIR}/ort download location.
  if(NOT DEFINED ONNXRUNTIME_INCLUDE_DIR)
    set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_DIR}/include")
  endif()
  if(NOT DEFINED ONNXRUNTIME_LIB)
    if(APPLE)
      set(_piper_ort_lib "${ONNXRUNTIME_DIR}/lib/libonnxruntime.dylib")
    else()
      set(_piper_ort_lib "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
    endif()
    if(EXISTS "${_piper_ort_lib}")
      set(ONNXRUNTIME_LIB "${_piper_ort_lib}")
    endif()
    unset(_piper_ort_lib)
  endif()
  if(NOT EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(WARNING "ONNXRUNTIME_DIR=${ONNXRUNTIME_DIR}: no onnxruntime_cxx_api.h in ${ONNXRUNTIME_INCLUDE_DIR}")
  endif()
  message(STATUS "ONNX Runtime (pre-defined): ${ONNXRUNTIME_DIR}")
  if(DEFINED ONNXRUNTIME_DIR)
    if(DEFINED ONNXRUNTIME_INCLUDE_DIR)
      target_include_directories(piper_common PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
    else()
      target_include_directories(piper_common PUBLIC ${ONNXRUNTIME_DIR}/include)
    endif()
    target_link_directories(piper_common PUBLIC ${ONNXRUNTIME_DIR}/lib)
  endif()
endif()
