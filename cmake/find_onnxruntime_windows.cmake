# Find or download ONNX Runtime for Windows
if(WIN32)
  # See cmake/OnnxRuntime.cmake for the rationale behind 1.20.0
  # (issue #383 follow-up: 1.17.0 cannot load multilingual-test-medium.onnx).
  set(ONNXRUNTIME_VERSION "1.20.0")
  if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(ONNX_ARCH "x64")
  else()
    set(ONNX_ARCH "x86")
  endif()

  # First try an existing ONNX Runtime (NuGet layout or a FetchContent build)
  set(ONNXRUNTIME_SEARCH_PATHS
    "${ONNXRUNTIME_ROOT_PATH}/runtimes/win-${ONNX_ARCH}/native"
    "${CMAKE_CURRENT_BINARY_DIR}/_deps/onnxruntime-src/lib"
  )

  # Search for ONNX Runtime library
  find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    PATHS ${ONNXRUNTIME_SEARCH_PATHS}
    NO_DEFAULT_PATH
  )

  # Search for include directory
  find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
    PATHS
      "${ONNXRUNTIME_ROOT_PATH}/build/native"
      "${CMAKE_CURRENT_BINARY_DIR}/_deps/onnxruntime-src"
    NO_DEFAULT_PATH
  )

  # If not found, download it from the official Microsoft NuGet package.
  # The legacy GitHub release archive for 1.20.0 is no longer served (404).
  if(NOT ONNXRUNTIME_LIB OR NOT ONNXRUNTIME_INCLUDE_DIR)
    message(STATUS "ONNX Runtime not found, downloading...")

    set(ONNXRUNTIME_URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg")
    set(ONNXRUNTIME_SHA512 "f12216976b3762ddb49c98c18ed7447553684465a6cef9e02d115707dcaa0daa6c226c7692071e44466a29211c9404e4388996f441cb357d26064cc6cb304321")
    set(ONNXRUNTIME_DOWNLOAD_DIR "${CMAKE_CURRENT_BINARY_DIR}/onnxruntime")
    set(ONNXRUNTIME_ZIP "${ONNXRUNTIME_DOWNLOAD_DIR}/onnxruntime.nupkg")

    # Create download directory
    file(MAKE_DIRECTORY ${ONNXRUNTIME_DOWNLOAD_DIR})

    # Download: the copy scripts/prefetch_cmake_deps.py --with-onnxruntime
    # left in PIPER_DOWNLOAD_CACHE_DIR first, then NuGet. Up to three rounds,
    # 10 s and 30 s apart; the hash is checked here so that a bad copy falls
    # through to the next URL instead of failing the configure step.
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/DownloadCache.cmake)
    piper_local_download_url(PIPER_LOCAL_ORT_NUGET_URL
      "microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg")
    if(NOT EXISTS "${ONNXRUNTIME_ZIP}")
      set(_ort_downloaded FALSE)
      foreach(_ort_round 1 2 3)
        foreach(_ort_url IN ITEMS ${PIPER_LOCAL_ORT_NUGET_URL} ${ONNXRUNTIME_URL})
          message(STATUS "Downloading ONNX Runtime from: ${_ort_url} (round ${_ort_round}/3)")
          file(DOWNLOAD
            ${_ort_url}
            "${ONNXRUNTIME_ZIP}.part"
            STATUS download_status
            TIMEOUT 300
          )
          list(GET download_status 0 status_code)
          if(status_code EQUAL 0)
            file(SHA512 "${ONNXRUNTIME_ZIP}.part" _ort_sha512)
            if(_ort_sha512 STREQUAL ONNXRUNTIME_SHA512)
              file(RENAME "${ONNXRUNTIME_ZIP}.part" "${ONNXRUNTIME_ZIP}")
              set(_ort_downloaded TRUE)
              break()
            endif()
            message(WARNING "ONNX Runtime from ${_ort_url}: SHA512 mismatch (${_ort_sha512})")
          else()
            message(WARNING "ONNX Runtime from ${_ort_url}: ${download_status}")
          endif()
          file(REMOVE "${ONNXRUNTIME_ZIP}.part")
        endforeach()
        if(_ort_downloaded)
          break()
        endif()
        if(_ort_round EQUAL 1)
          execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 10)
        elseif(_ort_round EQUAL 2)
          execute_process(COMMAND ${CMAKE_COMMAND} -E sleep 30)
        endif()
      endforeach()
      if(NOT _ort_downloaded)
        message(FATAL_ERROR "Failed to download ONNX Runtime")
      endif()
    endif()

    # Extract
    if(EXISTS "${ONNXRUNTIME_ZIP}")
      message(STATUS "Extracting ONNX Runtime...")
      execute_process(
        COMMAND ${CMAKE_COMMAND} -E tar xf "${ONNXRUNTIME_ZIP}"
        WORKING_DIRECTORY "${ONNXRUNTIME_DOWNLOAD_DIR}"
        RESULT_VARIABLE extract_result
      )

      if(extract_result EQUAL 0)
        set(ONNXRUNTIME_ROOT "${ONNXRUNTIME_DOWNLOAD_DIR}")
        set(ONNXRUNTIME_LIB "${ONNXRUNTIME_ROOT}/runtimes/win-${ONNX_ARCH}/native/onnxruntime.lib")
        set(ONNXRUNTIME_DLL "${ONNXRUNTIME_ROOT}/runtimes/win-${ONNX_ARCH}/native/onnxruntime.dll")
        set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/build/native/include")

        # Set variables for parent scope
        set(ONNXRUNTIME_LIB ${ONNXRUNTIME_LIB})
        set(ONNXRUNTIME_DLL ${ONNXRUNTIME_DLL})
        set(ONNXRUNTIME_INCLUDE_DIR ${ONNXRUNTIME_INCLUDE_DIR})
      else()
        message(FATAL_ERROR "Failed to extract ONNX Runtime")
      endif()
    endif()
  else()
    # Found an existing ONNX Runtime, set DLL path
    get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
    set(ONNXRUNTIME_DLL "${ONNXRUNTIME_LIB_DIR}/onnxruntime.dll")
    set(ONNXRUNTIME_LIB ${ONNXRUNTIME_LIB})
    set(ONNXRUNTIME_INCLUDE_DIR ${ONNXRUNTIME_INCLUDE_DIR})
  endif()

  message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIB}")
  message(STATUS "ONNX Runtime DLL: ${ONNXRUNTIME_DLL}")
  message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
endif()
