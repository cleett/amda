/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room no-op NVIDIA Tools Extension (`nvToolsExt.h`) header.
 */
#ifndef AMDA_STD_NVTOOLSEXT_H
#define AMDA_STD_NVTOOLSEXT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef NVTX_VERSION
#define NVTX_VERSION 3
#endif

typedef uint64_t nvtxRangeId_t;
typedef struct nvtxDomainRegistration_st *nvtxDomainHandle_t;

typedef struct nvtxEventAttributes_v2 {
    uint16_t version;
    uint16_t size;
    uint32_t category;
    int32_t colorType;
    uint32_t color;
    int32_t payloadType;
    int32_t reserved0;
    union {
        uint64_t ullValue;
        int64_t llValue;
        double dValue;
        uint32_t uiValue;
        int32_t iValue;
        float fValue;
    } payload;
    int32_t messageType;
    union {
        const char *ascii;
    } message;
} nvtxEventAttributes_t;

static inline int nvtxRangePushA(const char *message) {
    (void)message;
    return 0;
}
static inline int nvtxRangePushEx(const nvtxEventAttributes_t *eventAttrib) {
    (void)eventAttrib;
    return 0;
}
static inline int nvtxRangePop(void) {
    return 0;
}
static inline void nvtxMarkA(const char *message) {
    (void)message;
}
static inline void nvtxMarkEx(const nvtxEventAttributes_t *eventAttrib) {
    (void)eventAttrib;
}
static inline nvtxRangeId_t nvtxRangeStartA(const char *message) {
    (void)message;
    return 0;
}
static inline void nvtxRangeEnd(nvtxRangeId_t id) {
    (void)id;
}
static inline nvtxDomainHandle_t nvtxDomainCreateA(const char *name) {
    (void)name;
    return (nvtxDomainHandle_t)0;
}
static inline void nvtxDomainDestroy(nvtxDomainHandle_t domain) {
    (void)domain;
}
static inline int nvtxDomainRangePushEx(nvtxDomainHandle_t domain, const nvtxEventAttributes_t *eventAttrib) {
    (void)domain;
    (void)eventAttrib;
    return 0;
}
static inline int nvtxDomainRangePop(nvtxDomainHandle_t domain) {
    (void)domain;
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* AMDA_STD_NVTOOLSEXT_H */
