/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/* Minimal Linux LP64 integer typedefs for non-Linux host ABI verification. */
#ifndef _AMDA_UAPI_SHIM_LINUX_TYPES_H
#define _AMDA_UAPI_SHIM_LINUX_TYPES_H

#include <stdint.h>

typedef uint8_t __u8;
typedef int8_t __s8;
typedef uint16_t __u16;
typedef int16_t __s16;
typedef uint32_t __u32;
typedef int32_t __s32;
typedef uint64_t __u64;
typedef int64_t __s64;

#endif /* _AMDA_UAPI_SHIM_LINUX_TYPES_H */
