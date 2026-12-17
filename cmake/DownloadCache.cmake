# cmake/DownloadCache.cmake
# Optional directory of archives fetched ahead of the build.
#
# CI runs scripts/prefetch_cmake_deps.py, which downloads the pinned archives
# (googletest, fmt, spdlog, pyopenjtalk-plus, the ONNX Runtime NuGet package)
# with retries and hash checks, and passes the directory here. Each download
# below copies its archive into its download directory at configure time.
# The download step then finds the file, checks it against URL_HASH and skips
# the network; on a mismatch it deletes the file and downloads as before.
#
# Why: CMake retries a failed download only for some curl errors and waits
# about 85 seconds in all, and on Windows it cannot skip the certificate
# revocation check, so CRYPT_E_REVOCATION_OFFLINE failed the googletest fetch.
#
# A file:// entry cannot go into the URL list instead: ExternalProject strips
# file:// and rejects a local path in a list of URLs.

include_guard(GLOBAL)

set(PIPER_DOWNLOAD_CACHE_DIR "" CACHE PATH
  "Directory with archives fetched ahead by scripts/prefetch_cmake_deps.py (optional)")

# _piper_cached_file(<out_var> <file_name>)
# The CMake path of <file_name> in PIPER_DOWNLOAD_CACHE_DIR, or "" when absent.
function(_piper_cached_file out_var file_name)
  set(found "")
  if(PIPER_DOWNLOAD_CACHE_DIR)
    # TO_CMAKE_PATH: CI on Windows passes D:\a\_temp/cmake-deps.
    file(TO_CMAKE_PATH "${PIPER_DOWNLOAD_CACHE_DIR}/${file_name}" candidate)
    if(EXISTS "${candidate}")
      set(found "${candidate}")
    endif()
  endif()
  set(${out_var} "${found}" PARENT_SCOPE)
endfunction()

# piper_seed_download(<download_dir> <file_name>)
# Copy <file_name> from PIPER_DOWNLOAD_CACHE_DIR into <download_dir> (the
# ExternalProject / FetchContent DOWNLOAD_DIR; <file_name> must be its
# DOWNLOAD_NAME) unless a copy is already there.
function(piper_seed_download download_dir file_name)
  _piper_cached_file(cached "${file_name}")
  if(cached AND NOT EXISTS "${download_dir}/${file_name}")
    file(MAKE_DIRECTORY "${download_dir}")
    file(COPY "${cached}" DESTINATION "${download_dir}")
    message(STATUS "Seeded ${file_name} from ${PIPER_DOWNLOAD_CACHE_DIR}")
  endif()
endfunction()

# piper_local_download_url(<out_var> <file_name>)
# A file:// URL for <file_name> in PIPER_DOWNLOAD_CACHE_DIR, or "" when
# absent, for file(DOWNLOAD) loops (cmake/find_onnxruntime_windows.cmake).
function(piper_local_download_url out_var file_name)
  _piper_cached_file(cached "${file_name}")
  set(url "")
  if(cached MATCHES "^/")
    set(url "file://${cached}")
  elseif(cached)
    # Windows drive path (C:/...): file:///C:/...
    set(url "file:///${cached}")
  endif()
  set(${out_var} "${url}" PARENT_SCOPE)
endfunction()
