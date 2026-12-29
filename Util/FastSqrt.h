#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

// https://en.wikipedia.org/wiki/Fast_inverse_square_root
static inline float fastInvSqrt(float number) noexcept
{
    static_assert(sizeof(float) == sizeof(std::uint32_t));
    static_assert(std::numeric_limits<float>::is_iec559);

    // Treat vanishing energy as silence. With flush-to-zero, tiny squares sum
    // to zero while the signal itself is nonzero, so the Newton correction
    // vanishes and the phase estimate can overshoot its +/-0.5 bound.
    if (number < 2.f * std::numeric_limits<float>::min())
        return 0.f;

    // Fixed-width and alias-safe, including on hosts where long is 64 bits.
    std::uint32_t bits;
    std::memcpy(&bits, &number, sizeof bits);
    bits = 0x5f3759dfu - (bits >> 1);
    float y;
    std::memcpy(&y, &bits, sizeof y);
    return y * (1.5f - (0.5f * number * y * y));
}

static inline float fastSqrt(float x) noexcept
{
    return fastInvSqrt(x) * x;
}
