/*
 * Copyright 2026 AMDA Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room IEEE-754 floating-point math constants header.
 */
#ifndef AMDA_MATH_CONSTANTS_H
#define AMDA_MATH_CONSTANTS_H

#pragma once

#if defined(__cplusplus)
#define AMDA_MATH_CONST_QUAL static constexpr
#else
#define AMDA_MATH_CONST_QUAL static const
#endif

/* Single-precision constants */
#define CUDART_INF_F            __builtin_huge_valf()
#define CUDART_NAN_F            __builtin_nanf("")
#define CUDART_MIN_DENORM_F     1.401298464e-45f
#define CUDART_MAX_NORMAL_F     3.402823466e+38f
#define CUDART_NEG_ZERO_F       (-0.0f)
#define CUDART_ZERO_F           0.0f
#define CUDART_ONE_F            1.0f
#define CUDART_SQRT_HALF_F      0.707106781f
#define CUDART_SQRT_HALF_HI_F   0.707106769f
#define CUDART_SQRT_HALF_LO_F   1.210161749e-8f
#define CUDART_SQRT_TWO_F       1.414213562f
#define CUDART_THIRD_F          0.333333343f
#define CUDART_PIO4_F           0.785398163f
#define CUDART_PIO2_F           1.570796327f
#define CUDART_3PIO4_F          2.356194490f
#define CUDART_2_OVER_PI_F      0.636619772f
#define CUDART_RECIP_PI_F       0.318309886f
#define CUDART_SQRT_PI_F        1.772453851f
#define CUDART_2_OVER_SQRT_PI_F 1.128379167f
#define CUDART_PI_F             3.141592654f
#define CUDART_PI_HI_F          3.141592741f
#define CUDART_PI_LO_F          (-8.742277657e-8f)
#define CUDART_L2E_F            1.442695041f
#define CUDART_L2T_F            3.321928095f
#define CUDART_LG2_F            0.301029996f
#define CUDART_LN2_F            0.693147181f
#define CUDART_LN10_F           2.302585093f

/* Double-precision constants */
#define CUDART_INF              __builtin_huge_val()
#define CUDART_NAN              __builtin_nan("")
#define CUDART_NEG_ZERO         (-0.0)
#define CUDART_ZERO             0.0
#define CUDART_ONE              1.0
#define CUDART_SQRT_HALF        0.70710678118654752440
#define CUDART_SQRT_TWO         1.41421356237309504880
#define CUDART_THIRD            0.33333333333333333333
#define CUDART_PIO4             0.78539816339744830962
#define CUDART_PIO2             1.57079632679489661923
#define CUDART_3PIO4            2.35619449019234492885
#define CUDART_2_OVER_PI        0.63661977236758134308
#define CUDART_RECIP_PI         0.31830988618379067154
#define CUDART_SQRT_PI          1.77245385090551602730
#define CUDART_2_OVER_SQRT_PI   1.12837916709551257390
#define CUDART_PI               3.14159265358979323846
#define CUDART_L2E              1.44269504088896340736
#define CUDART_L2T              3.32192809488736234787
#define CUDART_LG2              0.30102999566398119521
#define CUDART_LN2              0.69314718055994530942
#define CUDART_LN10             2.30258509299404568402

#undef AMDA_MATH_CONST_QUAL

#endif /* AMDA_MATH_CONSTANTS_H */
