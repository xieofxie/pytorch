#pragma once

#include <torch/headeronly/macros/Export.h>

#if defined(_WIN32) && defined(_MSC_VER) && defined(_DLL) && \
    defined(C10_BUILD_SHARED_LIBS) && defined(C10_MSVC_DEBUG_RUNTIME)
#if C10_MSVC_DEBUG_RUNTIME && !defined(_DEBUG)
#error "LibTorch MSVC runtime mismatch: use /MDd with this Debug build or switch to Release LibTorch."
#elif !C10_MSVC_DEBUG_RUNTIME && defined(_DEBUG)
#error "LibTorch MSVC runtime mismatch: use /MD with this Release build or switch to Debug LibTorch."
#endif
#endif
