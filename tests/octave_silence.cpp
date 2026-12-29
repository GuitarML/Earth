// Standalone regression test for octave stability as input decays to silence.
//
// Build and run from the repository root without external dependencies:
//   g++ -std=c++20 -Ofast tests/octave_silence.cpp -o octave_silence && ./octave_silence
//   g++ -std=c++20 -O3 -ffast-math tests/octave_silence.cpp -o octave_silence && ./octave_silence
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined tests/octave_silence.cpp -o octave_silence && ./octave_silence
//
// To also exercise OctaveGenerator directly, add the gcem include directory:
//   g++ -std=c++20 -Ofast -I/path/to/gcem/include tests/octave_silence.cpp -o octave_silence && ./octave_silence

#include "../Util/BandShifter.h"

#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__has_include)
#if __has_include(<gcem.hpp>)
#include <gcem.hpp>
#include "../Util/OctaveGenerator.h"
#define EARTH_OCTAVE_TEST_HAS_GENERATOR 1
#endif
#endif

namespace
{
constexpr float kSampleRate = 8000.f;
constexpr int kNumBands = 80;
constexpr int kSilenceSamples = 48000;
constexpr int kWindowSamples = 4800;
constexpr double kTwoPi = 6.283185307179586476925286766559;

/// @brief Return the raw IEEE-754 binary32 bit pattern of a float.
std::uint32_t floatBits(float value) noexcept
{
    static_assert(sizeof(float) == sizeof(std::uint32_t), "Expected 32-bit float");
    static_assert(std::numeric_limits<float>::is_iec559, "Expected IEC 60559 float");
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

/// @brief Check finiteness from the exponent field because -ffast-math folds away std::isfinite.
bool isFiniteBits(float value) noexcept
{
    return (floatBits(value) & 0x7f800000u) != 0x7f800000u;
}

/// @brief Update a running peak with a magnitude that already passed isFiniteBits.
void updatePeak(float& peak, float value) noexcept
{
    const float m = std::fabs(value);
    if (m > peak)
        peak = m;
}

/// @brief Compute center frequency of band n using the OctaveGenerator formula.
float centerFreq(int n) noexcept
{
    return 480.f * std::pow(2.0f, 0.027f * static_cast<float>(n)) - 420.f;
}

/// @brief Compute harmonic-mean bandwidth of band n using the OctaveGenerator formula.
float bandwidth(int n) noexcept
{
    const float f0 = centerFreq(n - 1);
    const float f1 = centerFreq(n);
    const float f2 = centerFreq(n + 1);
    const float a = f2 - f1;
    const float b = f1 - f0;
    return 2.f * (a * b) / (a + b);
}

/// @brief Track early and late silent-tail peaks for up1, down1, and down2.
struct DecayPeaks
{
    float early_up = 0.f;
    float early_down1 = 0.f;
    float early_down2 = 0.f;
    float late_up = 0.f;
    float late_down1 = 0.f;
    float late_down2 = 0.f;
};

/// @brief Record one sample into the early (0 to 0.6 s) or late (5.4 to 6.0 s) silence window.
void recordPeaks(DecayPeaks& peaks, int silence_sample, float up, float down1, float down2) noexcept
{
    if (silence_sample >= 0 && silence_sample < kWindowSamples)
    {
        updatePeak(peaks.early_up, up);
        updatePeak(peaks.early_down1, down1);
        updatePeak(peaks.early_down2, down2);
    }
    else if (silence_sample >= kSilenceSamples - kWindowSamples)
    {
        updatePeak(peaks.late_up, up);
        updatePeak(peaks.late_down1, down1);
        updatePeak(peaks.late_down2, down2);
    }
}

/// @brief Print a descriptive failure with raw IEEE-754 bits.
bool fail(const char* what, int band, int sample, float value)
{
    std::fprintf(stderr,
                 "FAIL: %s (band %d, sample %d, value=%g, bits=0x%08" PRIx32 ")\n",
                 what, band, sample, static_cast<double>(value), floatBits(value));
    return false;
}

/// @brief Verify one channel was audibly excited and then decayed away naturally.
bool checkChannelDecay(const char* label, const char* channel, float early, float late)
{
    // A pure silence-producing stub must not pass: early peak has to exceed 1e-12 (-240 dBFS).
    if (!(early > 1e-12f))
    {
        std::fprintf(stderr,
                     "FAIL: %s %s produced no signal (early=%g)\n",
                     label, channel, static_cast<double>(early));
        return false;
    }
    // After 5.4 to 6.0 s of silence, fixed code tails are below 1.2e-35 (-Ofast) or 8e-42 (-O2).
    if (!(late < 1e-6f) || !(late < 1e-4f * early))
    {
        std::fprintf(stderr,
                     "FAIL: %s %s did not decay naturally (early=%g, late=%g)\n",
                     label, channel, static_cast<double>(early), static_cast<double>(late));
        return false;
    }
    return true;
}

/// @brief Check natural decay on octave up, octave down, and double octave down.
bool checkDecay(const DecayPeaks& peaks, const char* label)
{
    bool ok = true;
    ok &= checkChannelDecay(label, "up1 (octave up)", peaks.early_up, peaks.late_up);
    ok &= checkChannelDecay(label, "down1 (octave down)", peaks.early_down1, peaks.late_down1);
    ok &= checkChannelDecay(label, "down2 (double octave down)", peaks.early_down2, peaks.late_down2);
    return ok;
}

/// @brief Verify fastInvSqrt and fastSqrt guard zero/subnormal energy and negative sqrt inputs.
bool checkPrimitiveGuards()
{
    struct ScalarCheck
    {
        const char* name;
        float value;
    };

    const ScalarCheck finite_checks[] = {
        {"fastInvSqrt(0.0f)", fastInvSqrt(0.0f)},
        {"fastInvSqrt(denorm_min)", fastInvSqrt(std::numeric_limits<float>::denorm_min())},
        {"fastSqrt(0.0f)", fastSqrt(0.0f)},
        {"fastSqrt(-0.0f)", fastSqrt(-0.0f)},
        {"fastSqrt(denorm_min)", fastSqrt(std::numeric_limits<float>::denorm_min())},
        {"fastSqrt(-1e-20f)", fastSqrt(-1e-20f)},
        {"fastSqrt(-0.25f)", fastSqrt(-0.25f)},
    };
    for (const auto& c : finite_checks)
    {
        if (!isFiniteBits(c.value))
            return fail(c.name, -1, -1, c.value);
        if (std::fabs(c.value) != 0.f)
        {
            std::fprintf(stderr, "FAIL: %s expected zero, got %g\n", c.name, static_cast<double>(c.value));
            return false;
        }
    }

    // Inputs above 2 * min() are still ordinary normalized values and must remain accurate.
    const float norm_cases[] = {1.0f, 0.25f, 4.0f, 2.0f, 1e-30f, 1e30f};
    for (float x : norm_cases)
    {
        const float inv = fastInvSqrt(x);
        const float root = fastSqrt(x);
        if (!isFiniteBits(inv) || !isFiniteBits(root))
        {
            fail("normal input produced nonfinite fast square root", -1, -1, x);
            return false;
        }
        const double expected_inv = 1.0 / std::sqrt(static_cast<double>(x));
        const double expected_root = std::sqrt(static_cast<double>(x));
        if (std::fabs(static_cast<double>(inv) / expected_inv - 1.0) > 0.01 ||
            std::fabs(static_cast<double>(root) / expected_root - 1.0) > 0.01)
        {
            std::fprintf(stderr,
                         "FAIL: accuracy outside 1%% for x=%g (inv=%g expected=%g, sqrt=%g expected=%g)\n",
                         static_cast<double>(x), static_cast<double>(inv), expected_inv,
                         static_cast<double>(root), expected_root);
            return false;
        }
    }

    std::printf("  primitive guards and normal-range accuracy: ok\n");
    return true;
}

/// @brief Run the exact reported single-band reproduction (60 Hz, bandwidth 480 * 0.018714).
bool runReportedReproduction()
{
    BandShifter shifter(60.f, kSampleRate, 480.f * 0.018714f);
    DecayPeaks peaks{};

    for (int n = 0; n < kSilenceSamples; ++n)
    {
        shifter.update(n == 0 ? 0.25f : 0.f);
        const float up = shifter.up1();
        const float down1 = shifter.down1();
        const float down2 = shifter.down2();
        if (!isFiniteBits(up)) return fail("reported reproduction up1 nonfinite", 0, n, up);
        if (!isFiniteBits(down1)) return fail("reported reproduction down1 nonfinite", 0, n, down1);
        if (!isFiniteBits(down2)) return fail("reported reproduction down2 nonfinite", 0, n, down2);
        recordPeaks(peaks, n, up, down1, down2);
    }

    std::printf("  reported band0 impulse 0.25: early=(%.3e, %.3e, %.3e) late=(%.3e, %.3e, %.3e)\n",
                static_cast<double>(peaks.early_up), static_cast<double>(peaks.early_down1), static_cast<double>(peaks.early_down2),
                static_cast<double>(peaks.late_up), static_cast<double>(peaks.late_down1), static_cast<double>(peaks.late_down2));
    return checkDecay(peaks, "reported band0");
}

/// @brief Describe one excitation followed by 48000 silent samples.
struct ExcitationCase
{
    const char* label;
    float amplitude;
    float tone_freq;
    int excitation_samples;
    bool impulse;
};

/// @brief Run all 80 BandShifter bands for an impulse or sustained tone followed by silence.
bool runAllBands(const ExcitationCase& c)
{
    std::array<BandShifter, kNumBands> shifters;
    for (int i = 0; i < kNumBands; ++i)
        shifters[i] = BandShifter(centerFreq(i), kSampleRate, bandwidth(i));

    std::array<DecayPeaks, kNumBands> band_peaks{};
    DecayPeaks sum_peaks{};

    for (int n = 0; n < c.excitation_samples + kSilenceSamples; ++n)
    {
        float x = 0.f;
        if (c.impulse)
        {
            if (n == 0)
                x = c.amplitude;
        }
        else if (n < c.excitation_samples)
        {
            x = static_cast<float>(c.amplitude * std::sin(kTwoPi * static_cast<double>(c.tone_freq) * n / kSampleRate));
        }

        float sum_up = 0.f, sum_down1 = 0.f, sum_down2 = 0.f;
        for (int i = 0; i < kNumBands; ++i)
        {
            shifters[i].update(x);
            const float u = shifters[i].up1();
            const float d1 = shifters[i].down1();
            const float d2 = shifters[i].down2();
            if (!isFiniteBits(u)) return fail(c.label, i, n, u);
            if (!isFiniteBits(d1)) return fail(c.label, i, n, d1);
            if (!isFiniteBits(d2)) return fail(c.label, i, n, d2);

            sum_up += u;
            sum_down1 += d1;
            sum_down2 += d2;
            recordPeaks(band_peaks[i], n - c.excitation_samples, u, d1, d2);
        }

        // OctaveGenerator sums up1, down1, and down2 across all 80 bands.
        if (!isFiniteBits(sum_up)) return fail(c.label, -1, n, sum_up);
        if (!isFiniteBits(sum_down1)) return fail(c.label, -1, n, sum_down1);
        if (!isFiniteBits(sum_down2)) return fail(c.label, -1, n, sum_down2);
        recordPeaks(sum_peaks, n - c.excitation_samples, sum_up, sum_down1, sum_down2);
    }

    bool ok = checkDecay(sum_peaks, c.label);
    for (int i = 0; i < kNumBands && ok; ++i)
        ok = checkDecay(band_peaks[i], c.label);
    std::printf("  80-band %-26s sum early=(%.3e, %.3e, %.3e) late=(%.3e, %.3e, %.3e)\n",
                c.label,
                static_cast<double>(sum_peaks.early_up), static_cast<double>(sum_peaks.early_down1), static_cast<double>(sum_peaks.early_down2),
                static_cast<double>(sum_peaks.late_up), static_cast<double>(sum_peaks.late_down1), static_cast<double>(sum_peaks.late_down2));
    return ok;
}

#ifdef EARTH_OCTAVE_TEST_HAS_GENERATOR
/// @brief Run the real OctaveGenerator class for an impulse or sustained tone followed by silence.
bool runOctaveGenerator(const ExcitationCase& c)
{
    OctaveGenerator generator(kSampleRate);
    DecayPeaks peaks{};

    for (int n = 0; n < c.excitation_samples + kSilenceSamples; ++n)
    {
        float x = 0.f;
        if (c.impulse)
        {
            if (n == 0)
                x = c.amplitude;
        }
        else if (n < c.excitation_samples)
        {
            x = static_cast<float>(c.amplitude * std::sin(kTwoPi * static_cast<double>(c.tone_freq) * n / kSampleRate));
        }

        generator.update(x);
        const float u = generator.up1();
        const float d1 = generator.down1();
        const float d2 = generator.down2();
        if (!isFiniteBits(u)) return fail(c.label, -2, n, u);
        if (!isFiniteBits(d1)) return fail(c.label, -2, n, d1);
        if (!isFiniteBits(d2)) return fail(c.label, -2, n, d2);
        recordPeaks(peaks, n - c.excitation_samples, u, d1, d2);
    }

    std::printf("  OctaveGenerator %-20s early=(%.3e, %.3e, %.3e) late=(%.3e, %.3e, %.3e)\n",
                c.label,
                static_cast<double>(peaks.early_up), static_cast<double>(peaks.early_down1), static_cast<double>(peaks.early_down2),
                static_cast<double>(peaks.late_up), static_cast<double>(peaks.late_down1), static_cast<double>(peaks.late_down2));
    return checkDecay(peaks, c.label);
}
#endif

} // namespace

/// @brief Run primitive, reported-reproduction, 80-band, and OctaveGenerator decay checks.
int main()
{
    std::printf("Running octave silence regression tests (sample rate %g Hz)...\n", static_cast<double>(kSampleRate));
#ifdef EARTH_OCTAVE_TEST_HAS_GENERATOR
    std::printf("gcem.hpp found: OctaveGenerator direct checks enabled.\n");
#else
    std::printf("gcem.hpp not on include path: using 80-band BandShifter bank with OctaveGenerator formulas.\n");
#endif

    bool ok = checkPrimitiveGuards();
    ok &= runReportedReproduction();

    const ExcitationCase cases[] = {
        {"impulse 0.25 (normal)", 0.25f, 0.f, 1, true},
        {"impulse 0.001 (low)", 0.001f, 0.f, 1, true},
        {"impulse 0.0001 (low)", 1e-4f, 0.f, 1, true},
        {"tone 110Hz 0.5 (normal)", 0.5f, 110.f, 4800, false},
        {"tone 440Hz 0.25 (normal)", 0.25f, 440.f, 2400, false},
        {"tone 110Hz 0.001 (low)", 0.001f, 110.f, 4800, false},
        {"tone 440Hz 0.001 (low)", 0.001f, 440.f, 2400, false},
    };

    for (const auto& c : cases)
        ok &= runAllBands(c);

#ifdef EARTH_OCTAVE_TEST_HAS_GENERATOR
    for (const auto& c : cases)
        ok &= runOctaveGenerator(c);
#endif

    if (!ok)
    {
        std::fprintf(stderr, "RESULT: FAIL\n");
        return 1;
    }

    std::printf("RESULT: PASS (all octave outputs finite and decayed naturally)\n");
    return 0;
}
