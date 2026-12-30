/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal clean-room rocWMMA header guard for TileLang `tl_templates/hip/common.h`.
 * TileLang's HIP MFMA templates invoke Clang `__builtin_amdgcn_mfma_*` directly and
 * make zero `rocwmma::` references.
 */
#ifndef AMDA_ROCWMMA_HPP
#define AMDA_ROCWMMA_HPP

#pragma once

namespace rocwmma {
} // namespace rocwmma

#endif /* AMDA_ROCWMMA_HPP */
