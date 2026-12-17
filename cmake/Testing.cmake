# cmake/Testing.cmake
# Google Test fetch + BUILD_TESTS option + add_subdirectory(src/cpp/tests)

option(BUILD_TESTS "Build unit tests" OFF)
if(BUILD_TESTS)
  enable_testing()

  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/DownloadCache.cmake)
  set(PIPER_GOOGLETEST_VERSION "1.14.0")
  set(PIPER_GOOGLETEST_DOWNLOAD_DIR "${CMAKE_BINARY_DIR}/_deps/googletest-download")
  piper_seed_download("${PIPER_GOOGLETEST_DOWNLOAD_DIR}" "googletest-${PIPER_GOOGLETEST_VERSION}.zip")

  # Use FetchContent for Google Test. The GitHub archive URL redirects to the
  # codeload URL, so both serve the same bytes (URL_HASH).
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL
      "https://github.com/google/googletest/archive/refs/tags/v${PIPER_GOOGLETEST_VERSION}.zip"
      "https://codeload.github.com/google/googletest/zip/refs/tags/v${PIPER_GOOGLETEST_VERSION}"
    DOWNLOAD_DIR "${PIPER_GOOGLETEST_DOWNLOAD_DIR}"
    DOWNLOAD_NAME "googletest-${PIPER_GOOGLETEST_VERSION}.zip"
    URL_HASH SHA256=1f357c27ca988c3f7c6b4bf68a9395005ac6761f034046e9dde0896e3aba00e4
  )
  # For Windows: Prevent overriding the parent project's compiler/linker settings
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  # Note: add_subdirectory(src/cpp/tests) is deferred to after all ExternalProject
  # targets are defined, so that if(TARGET openjtalk_external) etc. work correctly.
endif()
