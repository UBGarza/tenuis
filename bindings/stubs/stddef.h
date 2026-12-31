/* Minimal C headers for bindgen, so one host can generate the bindings for every
   target without that platform's SDK. Used only by scripts/generate-bindings.sh. */
#pragma once
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;
typedef __WCHAR_TYPE__ wchar_t;
#define NULL ((void*)0)
