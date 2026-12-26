#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

#if !defined(LF_MATH_NO_SSE2) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#include <emmintrin.h>
#endif

#if defined(_MSC_VER)
#define LF_MATH_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define LF_MATH_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LF_MATH_FORCEINLINE inline
#endif

// Explicit SSE2 fast paths for Mat4 / rsqrt on x86/x64.
// Define LF_MATH_NO_SSE2 to force portable scalar code.
// Define LF_MATH_USE_FAST_NORMALIZE to use the approximate rsqrt in Normalize().
#ifndef LF_MATH_NO_SSE2
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define LF_MATH_SSE2 1
#endif
#endif
#ifndef LF_MATH_SSE2
#define LF_MATH_SSE2 0
#endif

namespace lightfeather {

inline constexpr const char* kMathVersion = "1.4.0";

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTau = 6.28318530717958647692f;
inline constexpr float kDegToRad = kPi / 180.0f;
inline constexpr float kRadToDeg = 180.0f / kPi;
inline constexpr float kEpsilon = 1e-6f;
inline constexpr float kNormalizeEpsilon = 0.0001f;
inline constexpr float kNormalizeEpsilonSq = kNormalizeEpsilon * kNormalizeEpsilon;

// Hardware rsqrt approximation for positive x (~12-bit / 3e-4 relative error).
// The fastest option when slight precision loss is acceptable (e.g. particles).
LF_MATH_FORCEINLINE float FastInvSqrtApprox(float x) noexcept {
#if LF_MATH_SSE2
    return _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Fast approximate 1/sqrt(x) for positive x. Uses _mm_rsqrt_ss with one
// Newton-Raphson step (~1e-7 relative error), otherwise exact 1/sqrt(x).
LF_MATH_FORCEINLINE float FastInvSqrt(float x) noexcept {
#if LF_MATH_SSE2
    const __m128 v = _mm_set_ss(x);
    __m128 r = _mm_rsqrt_ss(v);
    const __m128 halfX = _mm_mul_ss(_mm_set_ss(0.5f), v);
    r = _mm_mul_ss(r, _mm_sub_ss(_mm_set_ss(1.5f), _mm_mul_ss(halfX, _mm_mul_ss(r, r))));
    return _mm_cvtss_f32(r);
#else
    return 1.0f / std::sqrt(x);
#endif
}

LF_MATH_FORCEINLINE constexpr float Radians(float degrees) noexcept { return degrees * kDegToRad; }
LF_MATH_FORCEINLINE constexpr float Degrees(float radians) noexcept { return radians * kRadToDeg; }

LF_MATH_FORCEINLINE constexpr float Min(float a, float b) noexcept { return a < b ? a : b; }
LF_MATH_FORCEINLINE constexpr float Max(float a, float b) noexcept { return a > b ? a : b; }
LF_MATH_FORCEINLINE constexpr int Min(int a, int b) noexcept { return a < b ? a : b; }
LF_MATH_FORCEINLINE constexpr int Max(int a, int b) noexcept { return a > b ? a : b; }

LF_MATH_FORCEINLINE constexpr float Clamp(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

LF_MATH_FORCEINLINE constexpr int Clamp(int v, int lo, int hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

LF_MATH_FORCEINLINE constexpr float Saturate(float v) noexcept { return Clamp(v, 0.0f, 1.0f); }

LF_MATH_FORCEINLINE constexpr float Lerp(float a, float b, float t) noexcept {
    // FMA-friendly form.
    return a + t * (b - a);
}

LF_MATH_FORCEINLINE constexpr bool ApproxEqual(float a, float b, float epsilon = 1e-5f) noexcept {
    const float d = a - b;
    return (d <= epsilon) && (d >= -epsilon);
}

LF_MATH_FORCEINLINE constexpr float Abs(float v) noexcept { return v < 0.0f ? -v : v; }
LF_MATH_FORCEINLINE constexpr int Abs(int v) noexcept { return v < 0 ? -v : v; }
LF_MATH_FORCEINLINE constexpr float Sign(float v) noexcept { return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f); }
LF_MATH_FORCEINLINE constexpr float Square(float v) noexcept { return v * v; }
LF_MATH_FORCEINLINE constexpr bool AlmostZero(float v, float epsilon = kEpsilon) noexcept {
    return v <= epsilon && v >= -epsilon;
}
LF_MATH_FORCEINLINE constexpr float Step(float edge, float x) noexcept { return x < edge ? 0.0f : 1.0f; }

LF_MATH_FORCEINLINE constexpr float SmoothStep(float edge0, float edge1, float t) noexcept {
    const float d = edge1 - edge0;
    if (d <= 1e-8f && d >= -1e-8f) return t < edge0 ? 0.0f : 1.0f;
    const float x = Saturate((t - edge0) / d);
    return x * x * (3.0f - 2.0f * x);
}

LF_MATH_FORCEINLINE constexpr float SmootherStep(float edge0, float edge1, float t) noexcept {
    const float d = edge1 - edge0;
    if (d <= 1e-8f && d >= -1e-8f) return t < edge0 ? 0.0f : 1.0f;
    const float x = Saturate((t - edge0) / d);
    return x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
}

LF_MATH_FORCEINLINE float Wrap(float v, float minV, float maxV) noexcept {
    const float range = maxV - minV;
    if (range <= 0.0f) return minV;
    const float r = std::fmod(v - minV, range);
    return minV + (r < 0.0f ? r + range : r);
}

LF_MATH_FORCEINLINE float PingPong(float t, float length) noexcept {
    if (length <= 0.0f) return 0.0f;
    const float wrapped = Wrap(t, 0.0f, length * 2.0f);
    return wrapped <= length ? wrapped : length * 2.0f - wrapped;
}

LF_MATH_FORCEINLINE float Remap(float v, float inMin, float inMax, float outMin, float outMax) noexcept {
    const float d = inMax - inMin;
    if (d <= 1e-8f && d >= -1e-8f) return outMin;
    return outMin + (v - inMin) * ((outMax - outMin) / d);
}

LF_MATH_FORCEINLINE constexpr float MoveTowards(float current, float target, float maxDelta) noexcept {
    const float delta = target - current;
    if (maxDelta <= 0.0f || Abs(delta) <= maxDelta) return target;
    return current + Sign(delta) * maxDelta;
}

// Wraps an angle in radians to [-pi, pi).
LF_MATH_FORCEINLINE float WrapAngle(float radians) noexcept {
    return Wrap(radians, -kPi, kPi);
}

// Shortest signed angular difference from `from` to `to` in [-pi, pi).
LF_MATH_FORCEINLINE float DeltaAngle(float from, float to) noexcept {
    return WrapAngle(to - from);
}

LF_MATH_FORCEINLINE constexpr float EaseInQuad(float t) noexcept { t = Saturate(t); return t * t; }
LF_MATH_FORCEINLINE constexpr float EaseOutQuad(float t) noexcept { t = Saturate(t); return 1.0f - (1.0f - t) * (1.0f - t); }
LF_MATH_FORCEINLINE constexpr float EaseInOutQuad(float t) noexcept {
    t = Saturate(t);
    return t < 0.5f ? 2.0f * t * t : 1.0f - 2.0f * (1.0f - t) * (1.0f - t);
}
LF_MATH_FORCEINLINE constexpr float EaseInCubic(float t) noexcept { t = Saturate(t); return t * t * t; }
LF_MATH_FORCEINLINE constexpr float EaseOutCubic(float t) noexcept {
    t = Saturate(t);
    const float u = 1.0f - t;
    return 1.0f - u * u * u;
}
LF_MATH_FORCEINLINE constexpr float EaseInOutCubic(float t) noexcept {
    t = Saturate(t);
    return t < 0.5f ? 4.0f * t * t * t : 1.0f - 4.0f * (1.0f - t) * (1.0f - t) * (1.0f - t);
}
LF_MATH_FORCEINLINE float EaseInOutSine(float t) noexcept {
    return 0.5f - 0.5f * std::cos(kPi * Saturate(t));
}
LF_MATH_FORCEINLINE constexpr float EaseOutBack(float t) noexcept {
    t = Saturate(t);
    constexpr float c1 = 1.70158f;
    constexpr float c3 = c1 + 1.0f;
    const float u = t - 1.0f;
    return 1.0f + c3 * u * u * u + c1 * u * u;
}

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    constexpr Vec2() noexcept = default;
    constexpr Vec2(float x_, float y_) noexcept : x(x_), y(y_) {}

    LF_MATH_FORCEINLINE constexpr Vec2 operator+(const Vec2& o) const noexcept { return { x + o.x, y + o.y }; }
    LF_MATH_FORCEINLINE constexpr Vec2 operator-(const Vec2& o) const noexcept { return { x - o.x, y - o.y }; }
    LF_MATH_FORCEINLINE constexpr Vec2 operator*(float s) const noexcept { return { x * s, y * s }; }
    LF_MATH_FORCEINLINE constexpr Vec2 operator/(float s) const noexcept { const float inv = 1.0f / s; return { x * inv, y * inv }; }
    LF_MATH_FORCEINLINE constexpr Vec2 operator-() const noexcept { return { -x, -y }; }
    LF_MATH_FORCEINLINE constexpr Vec2& operator+=(const Vec2& o) noexcept { x += o.x; y += o.y; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec2& operator-=(const Vec2& o) noexcept { x -= o.x; y -= o.y; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec2& operator*=(float s) noexcept { x *= s; y *= s; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec2& operator/=(float s) noexcept { const float inv = 1.0f / s; x *= inv; y *= inv; return *this; }
    LF_MATH_FORCEINLINE constexpr bool operator==(const Vec2& o) const noexcept { return x == o.x && y == o.y; }
    LF_MATH_FORCEINLINE constexpr bool operator!=(const Vec2& o) const noexcept { return !(*this == o); }
};

LF_MATH_FORCEINLINE constexpr Vec2 operator*(float s, const Vec2& v) noexcept { return v * s; }

LF_MATH_FORCEINLINE constexpr float Dot(const Vec2& a, const Vec2& b) noexcept {
    return a.x * b.x + a.y * b.y;
}

LF_MATH_FORCEINLINE constexpr float LengthSq(const Vec2& v) noexcept { return Dot(v, v); }

LF_MATH_FORCEINLINE float Length(const Vec2& v) noexcept {
    return std::sqrt(LengthSq(v));
}

LF_MATH_FORCEINLINE constexpr float DistanceSq(const Vec2& a, const Vec2& b) noexcept {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return dx * dx + dy * dy;
}
LF_MATH_FORCEINLINE float Distance(const Vec2& a, const Vec2& b) noexcept { return std::sqrt(DistanceSq(a, b)); }

LF_MATH_FORCEINLINE Vec2 Normalize(const Vec2& v, float epsilon = kNormalizeEpsilon) noexcept {
    const float lenSq = LengthSq(v);
    if (lenSq <= epsilon * epsilon) return { 0.0f, 0.0f };
#if defined(LF_MATH_USE_FAST_NORMALIZE)
    const float invLen = FastInvSqrt(lenSq);
#else
    const float invLen = 1.0f / std::sqrt(lenSq);
#endif
    return { v.x * invLen, v.y * invLen };
}

LF_MATH_FORCEINLINE Vec2 FastNormalize(const Vec2& v, float epsilon = kNormalizeEpsilon) noexcept {
    const float lenSq = LengthSq(v);
    if (lenSq <= epsilon * epsilon) return { 0.0f, 0.0f };
    const float invLen = FastInvSqrtApprox(lenSq);
    return { v.x * invLen, v.y * invLen };
}

LF_MATH_FORCEINLINE constexpr Vec2 Lerp(const Vec2& a, const Vec2& b, float t) noexcept {
    return { a.x + t * (b.x - a.x), a.y + t * (b.y - a.y) };
}

LF_MATH_FORCEINLINE constexpr Vec2 PerpLeft(const Vec2& v) noexcept { return { -v.y, v.x }; }
LF_MATH_FORCEINLINE constexpr Vec2 PerpRight(const Vec2& v) noexcept { return { v.y, -v.x }; }

LF_MATH_FORCEINLINE constexpr Vec2 operator*(const Vec2& a, const Vec2& b) noexcept { return { a.x * b.x, a.y * b.y }; }
LF_MATH_FORCEINLINE constexpr Vec2 operator/(const Vec2& a, const Vec2& b) noexcept { return { a.x / b.x, a.y / b.y }; }
LF_MATH_FORCEINLINE constexpr Vec2 Abs(const Vec2& v) noexcept { return { Abs(v.x), Abs(v.y) }; }
LF_MATH_FORCEINLINE constexpr Vec2 Min(const Vec2& a, const Vec2& b) noexcept {
    return { a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y };
}
LF_MATH_FORCEINLINE constexpr Vec2 Max(const Vec2& a, const Vec2& b) noexcept {
    return { a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y };
}
LF_MATH_FORCEINLINE constexpr Vec2 Clamp(const Vec2& v, const Vec2& lo, const Vec2& hi) noexcept {
    return { Clamp(v.x, lo.x, hi.x), Clamp(v.y, lo.y, hi.y) };
}
LF_MATH_FORCEINLINE constexpr Vec2 Saturate(const Vec2& v) noexcept { return Clamp(v, { 0.0f, 0.0f }, { 1.0f, 1.0f }); }
LF_MATH_FORCEINLINE constexpr bool ApproxEqual(const Vec2& a, const Vec2& b, float epsilon = 1e-5f) noexcept {
    return ApproxEqual(a.x, b.x, epsilon) && ApproxEqual(a.y, b.y, epsilon);
}
LF_MATH_FORCEINLINE constexpr Vec2 Reflect(const Vec2& v, const Vec2& normal) noexcept {
    return v - normal * (2.0f * Dot(v, normal));
}
LF_MATH_FORCEINLINE Vec2 Rotate(const Vec2& v, float radians) noexcept {
    const float c = std::cos(radians), s = std::sin(radians);
    return { v.x * c - v.y * s, v.x * s + v.y * c };
}
LF_MATH_FORCEINLINE float Angle(const Vec2& v) noexcept { return std::atan2(v.y, v.x); }
LF_MATH_FORCEINLINE Vec2 FromAngle(float radians) noexcept { return { std::cos(radians), std::sin(radians) }; }
LF_MATH_FORCEINLINE constexpr Vec2 MoveTowards(const Vec2& current, const Vec2& target, float maxDelta) noexcept {
    const float d2 = DistanceSq(current, target);
    if (maxDelta <= 0.0f || d2 <= maxDelta * maxDelta) return target;
    return current + (target - current) * (maxDelta / std::sqrt(d2));
}

LF_MATH_FORCEINLINE Vec2 ClampLength(const Vec2& v, float maxLength) noexcept {
    if (maxLength <= 0.0f) return { 0.0f, 0.0f };
    const float lenSq = LengthSq(v);
    const float maxSq = maxLength * maxLength;
    if (lenSq <= maxSq || lenSq <= kNormalizeEpsilonSq) return v;
    return v * (maxLength / std::sqrt(lenSq));
}

inline constexpr Vec2 kVec2Zero{ 0.0f, 0.0f };
inline constexpr Vec2 kVec2One{ 1.0f, 1.0f };
inline constexpr Vec2 kVec2UnitX{ 1.0f, 0.0f };
inline constexpr Vec2 kVec2UnitY{ 0.0f, 1.0f };

struct Rect {
    float x = 0.0f; // center x
    float y = 0.0f; // center y
    float w = 0.0f;
    float h = 0.0f;

    LF_MATH_FORCEINLINE constexpr float Left() const noexcept { return x - w * 0.5f; }
    LF_MATH_FORCEINLINE constexpr float Right() const noexcept { return x + w * 0.5f; }
    LF_MATH_FORCEINLINE constexpr float Top() const noexcept { return y - h * 0.5f; }
    LF_MATH_FORCEINLINE constexpr float Bottom() const noexcept { return y + h * 0.5f; }
    LF_MATH_FORCEINLINE constexpr float Area() const noexcept {
        const float cw = w > 0.0f ? w : 0.0f;
        const float ch = h > 0.0f ? h : 0.0f;
        return cw * ch;
    }
    LF_MATH_FORCEINLINE constexpr bool IsEmpty() const noexcept { return w <= 0.0f || h <= 0.0f; }

    LF_MATH_FORCEINLINE constexpr bool Contains(const Vec2& p) const noexcept {
        const float hw = w * 0.5f;
        const float hh = h * 0.5f;
        return p.x >= x - hw && p.x <= x + hw && p.y >= y - hh && p.y <= y + hh;
    }
    LF_MATH_FORCEINLINE constexpr bool Contains(const Rect& o) const noexcept {
        const float hw = w * 0.5f;
        const float hh = h * 0.5f;
        const float ohw = o.w * 0.5f;
        const float ohh = o.h * 0.5f;
        return (o.x - ohw) >= (x - hw) && (o.x + ohw) <= (x + hw) &&
               (o.y - ohh) >= (y - hh) && (o.y + ohh) <= (y + hh);
    }

    LF_MATH_FORCEINLINE constexpr Rect Expanded(float amount) const noexcept {
        return { x, y, w + amount * 2.0f, h + amount * 2.0f };
    }

    static LF_MATH_FORCEINLINE constexpr Rect FromCenterSize(float cx, float cy, float width, float height) noexcept {
        return { cx, cy, width, height };
    }
    static LF_MATH_FORCEINLINE constexpr Rect FromMinMax(float left, float top, float right, float bottom) noexcept {
        return { (left + right) * 0.5f, (top + bottom) * 0.5f, right - left, bottom - top };
    }

    LF_MATH_FORCEINLINE constexpr Vec2 MinCorner() const noexcept { return { Left(), Top() }; }
    LF_MATH_FORCEINLINE constexpr Vec2 MaxCorner() const noexcept { return { Right(), Bottom() }; }
    LF_MATH_FORCEINLINE constexpr Vec2 Size() const noexcept { return { w, h }; }

    static LF_MATH_FORCEINLINE constexpr Rect Union(const Rect& a, const Rect& b) noexcept {
        const float l = Min(a.Left(), b.Left());
        const float t = Min(a.Top(), b.Top());
        const float r = Max(a.Right(), b.Right());
        const float bot = Max(a.Bottom(), b.Bottom());
        return FromMinMax(l, t, r, bot);
    }

    LF_MATH_FORCEINLINE constexpr bool operator==(const Rect& o) const noexcept {
        return x == o.x && y == o.y && w == o.w && h == o.h;
    }
    LF_MATH_FORCEINLINE constexpr bool operator!=(const Rect& o) const noexcept { return !(*this == o); }
};

LF_MATH_FORCEINLINE constexpr Rect Intersection(const Rect& a, const Rect& b) noexcept {
    const float l = Max(a.Left(), b.Left());
    const float t = Max(a.Top(), b.Top());
    const float r = Min(a.Right(), b.Right());
    const float bot = Min(a.Bottom(), b.Bottom());
    if (l >= r || t >= bot) return { 0.0f, 0.0f, 0.0f, 0.0f };
    return Rect::FromMinMax(l, t, r, bot);
}

LF_MATH_FORCEINLINE constexpr bool Intersects(const Rect& a, const Rect& b) noexcept {
    const float ax0 = a.x - a.w * 0.5f;
    const float ax1 = a.x + a.w * 0.5f;
    const float bx0 = b.x - b.w * 0.5f;
    const float bx1 = b.x + b.w * 0.5f;
    if (ax0 >= bx1 || ax1 <= bx0) return false;
    const float ay0 = a.y - a.h * 0.5f;
    const float ay1 = a.y + a.h * 0.5f;
    const float by0 = b.y - b.h * 0.5f;
    const float by1 = b.y + b.h * 0.5f;
    return ay0 < by1 && ay1 > by0;
}

inline float RandFloat(std::mt19937& rng, float minV, float maxV) {
    std::uniform_real_distribution<float> dist(minV, maxV);
    return dist(rng);
}

inline int RandInt(std::mt19937& rng, int minV, int maxV) {
    std::uniform_int_distribution<int> dist(minV, maxV);
    return dist(rng);
}

// --- 3D math (left-handed, +Y up, +Z forward) --------------------------------

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    LF_MATH_FORCEINLINE constexpr Vec3 operator+(const Vec3& o) const noexcept { return { x + o.x, y + o.y, z + o.z }; }
    LF_MATH_FORCEINLINE constexpr Vec3 operator-(const Vec3& o) const noexcept { return { x - o.x, y - o.y, z - o.z }; }
    LF_MATH_FORCEINLINE constexpr Vec3 operator*(float s) const noexcept { return { x * s, y * s, z * s }; }
    LF_MATH_FORCEINLINE constexpr Vec3 operator/(float s) const noexcept { const float inv = 1.0f / s; return { x * inv, y * inv, z * inv }; }
    LF_MATH_FORCEINLINE constexpr Vec3 operator-() const noexcept { return { -x, -y, -z }; }
    LF_MATH_FORCEINLINE constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec3& operator/=(float s) noexcept { const float inv = 1.0f / s; x *= inv; y *= inv; z *= inv; return *this; }
    LF_MATH_FORCEINLINE constexpr bool operator==(const Vec3& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
    LF_MATH_FORCEINLINE constexpr bool operator!=(const Vec3& o) const noexcept { return !(*this == o); }
};

LF_MATH_FORCEINLINE constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }

LF_MATH_FORCEINLINE constexpr float Dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

LF_MATH_FORCEINLINE constexpr Vec3 Cross(const Vec3& a, const Vec3& b) noexcept {
    return { a.y * b.z - a.z * b.y,
             a.z * b.x - a.x * b.z,
             a.x * b.y - a.y * b.x };
}

LF_MATH_FORCEINLINE constexpr float LengthSq(const Vec3& v) noexcept { return Dot(v, v); }

LF_MATH_FORCEINLINE float Length(const Vec3& v) noexcept {
    return std::sqrt(LengthSq(v));
}

LF_MATH_FORCEINLINE constexpr float DistanceSq(const Vec3& a, const Vec3& b) noexcept {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    const float dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}
LF_MATH_FORCEINLINE float Distance(const Vec3& a, const Vec3& b) noexcept { return std::sqrt(DistanceSq(a, b)); }

LF_MATH_FORCEINLINE Vec3 Normalize(const Vec3& v, float epsilon = kNormalizeEpsilon) noexcept {
    const float lenSq = Dot(v, v);
    if (lenSq <= epsilon * epsilon) return { 0.0f, 0.0f, 0.0f };
#if defined(LF_MATH_USE_FAST_NORMALIZE)
    const float invLen = FastInvSqrt(lenSq);
#else
    const float invLen = 1.0f / std::sqrt(lenSq);
#endif
    return { v.x * invLen, v.y * invLen, v.z * invLen };
}

LF_MATH_FORCEINLINE Vec3 FastNormalize(const Vec3& v, float epsilon = kNormalizeEpsilon) noexcept {
    const float lenSq = Dot(v, v);
    if (lenSq <= epsilon * epsilon) return { 0.0f, 0.0f, 0.0f };
    const float invLen = FastInvSqrtApprox(lenSq);
    return { v.x * invLen, v.y * invLen, v.z * invLen };
}

LF_MATH_FORCEINLINE constexpr Vec3 Lerp(const Vec3& a, const Vec3& b, float t) noexcept {
    return { a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z) };
}

LF_MATH_FORCEINLINE constexpr Vec3 Min(const Vec3& a, const Vec3& b) noexcept {
    return { a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z };
}

LF_MATH_FORCEINLINE constexpr Vec3 Max(const Vec3& a, const Vec3& b) noexcept {
    return { a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z };
}

LF_MATH_FORCEINLINE constexpr Vec3 Clamp(const Vec3& v, const Vec3& lo, const Vec3& hi) noexcept {
    return { Clamp(v.x, lo.x, hi.x), Clamp(v.y, lo.y, hi.y), Clamp(v.z, lo.z, hi.z) };
}

LF_MATH_FORCEINLINE constexpr Vec3 Mul(const Vec3& a, const Vec3& b) noexcept { return { a.x * b.x, a.y * b.y, a.z * b.z }; }
LF_MATH_FORCEINLINE constexpr Vec3 Div(const Vec3& a, const Vec3& b) noexcept { return { a.x / b.x, a.y / b.y, a.z / b.z }; }
LF_MATH_FORCEINLINE constexpr Vec3 Abs(const Vec3& v) noexcept { return { Abs(v.x), Abs(v.y), Abs(v.z) }; }
LF_MATH_FORCEINLINE constexpr Vec3 Saturate(const Vec3& v) noexcept {
    return Clamp(v, { 0.0f, 0.0f, 0.0f }, { 1.0f, 1.0f, 1.0f });
}
LF_MATH_FORCEINLINE constexpr bool ApproxEqual(const Vec3& a, const Vec3& b, float epsilon = 1e-5f) noexcept {
    return ApproxEqual(a.x, b.x, epsilon) && ApproxEqual(a.y, b.y, epsilon) && ApproxEqual(a.z, b.z, epsilon);
}
LF_MATH_FORCEINLINE constexpr Vec3 Reflect(const Vec3& v, const Vec3& normal) noexcept {
    return v - normal * (2.0f * Dot(v, normal));
}
LF_MATH_FORCEINLINE constexpr Vec3 Project(const Vec3& v, const Vec3& onto) noexcept {
    const float lenSq = LengthSq(onto);
    if (lenSq <= kNormalizeEpsilonSq) return { 0.0f, 0.0f, 0.0f };
    return onto * (Dot(v, onto) / lenSq);
}
LF_MATH_FORCEINLINE constexpr Vec3 Reject(const Vec3& v, const Vec3& normal) noexcept {
    return v - Project(v, normal);
}
LF_MATH_FORCEINLINE float Angle(const Vec3& a, const Vec3& b) noexcept {
    const float denom = std::sqrt(LengthSq(a) * LengthSq(b));
    if (denom <= kNormalizeEpsilonSq) return 0.0f;
    return std::acos(Clamp(Dot(a, b) / denom, -1.0f, 1.0f));
}
LF_MATH_FORCEINLINE Vec3 Slerp(const Vec3& a, const Vec3& b, float t) noexcept {
    const Vec3 na = Normalize(a), nb = Normalize(b);
    const float d = Clamp(Dot(na, nb), -1.0f, 1.0f);
    if (d >= 0.9995f) return Normalize(Lerp(na, nb, t));
    const float theta = std::acos(d) * t;
    const float sinTheta = std::sin(theta);
    const float invSin = 1.0f / std::sin(std::acos(d));
    return Normalize(na * (std::cos(theta) - d * sinTheta * invSin) + nb * (sinTheta * invSin));
}
LF_MATH_FORCEINLINE constexpr Vec3 MoveTowards(const Vec3& current, const Vec3& target, float maxDelta) noexcept {
    const float d2 = DistanceSq(current, target);
    if (maxDelta <= 0.0f || d2 <= maxDelta * maxDelta) return target;
    return current + (target - current) * (maxDelta / std::sqrt(d2));
}

LF_MATH_FORCEINLINE Vec3 ClampLength(const Vec3& v, float maxLength) noexcept {
    if (maxLength <= 0.0f) return { 0.0f, 0.0f, 0.0f };
    const float lenSq = LengthSq(v);
    const float maxSq = maxLength * maxLength;
    if (lenSq <= maxSq || lenSq <= kNormalizeEpsilonSq) return v;
    return v * (maxLength / std::sqrt(lenSq));
}

inline constexpr Vec3 kVec3Zero{ 0.0f, 0.0f, 0.0f };
inline constexpr Vec3 kVec3One{ 1.0f, 1.0f, 1.0f };
inline constexpr Vec3 kVec3UnitX{ 1.0f, 0.0f, 0.0f };
inline constexpr Vec3 kVec3UnitY{ 0.0f, 1.0f, 0.0f };
inline constexpr Vec3 kVec3UnitZ{ 0.0f, 0.0f, 1.0f };

// Column-major 4x4 matrix: m[column * 4 + row]. Matches HLSL column_major
// constant buffers, so `mul(matrix, vector)` in shaders behaves like
// TransformPoint/TransformDir on the CPU.
struct alignas(16) Mat4 {
    float m[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };

    static LF_MATH_FORCEINLINE constexpr Mat4 Identity() noexcept { return Mat4{}; }
};

LF_MATH_FORCEINLINE constexpr bool ApproxEqual(const Mat4& a, const Mat4& b, float epsilon = 1e-5f) noexcept {
    for (int i = 0; i < 16; ++i) {
        const float d = a.m[i] - b.m[i];
        if (d > epsilon || d < -epsilon) return false;
    }
    return true;
}

LF_MATH_FORCEINLINE Mat4 Transpose(const Mat4& a) noexcept {
    Mat4 out;
#if LF_MATH_SSE2
    __m128 c0 = _mm_load_ps(a.m + 0);
    __m128 c1 = _mm_load_ps(a.m + 4);
    __m128 c2 = _mm_load_ps(a.m + 8);
    __m128 c3 = _mm_load_ps(a.m + 12);
    _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
    _mm_store_ps(out.m + 0, c0);
    _mm_store_ps(out.m + 4, c1);
    _mm_store_ps(out.m + 8, c2);
    _mm_store_ps(out.m + 12, c3);
#else
    out.m[0] = a.m[0];  out.m[1] = a.m[4];  out.m[2] = a.m[8];   out.m[3] = a.m[12];
    out.m[4] = a.m[1];  out.m[5] = a.m[5];  out.m[6] = a.m[9];   out.m[7] = a.m[13];
    out.m[8] = a.m[2];  out.m[9] = a.m[6];  out.m[10] = a.m[10]; out.m[11] = a.m[14];
    out.m[12] = a.m[3]; out.m[13] = a.m[7]; out.m[14] = a.m[11]; out.m[15] = a.m[15];
#endif
    return out;
}

LF_MATH_FORCEINLINE Mat4 operator*(const Mat4& a, const Mat4& b) noexcept {
    Mat4 out;
#if LF_MATH_SSE2
    // out_col_c = a_col0 * b[0,c] + a_col1 * b[1,c] + a_col2 * b[2,c] + a_col3 * b[3,c]
    const __m128 a0 = _mm_load_ps(a.m + 0);
    const __m128 a1 = _mm_load_ps(a.m + 4);
    const __m128 a2 = _mm_load_ps(a.m + 8);
    const __m128 a3 = _mm_load_ps(a.m + 12);
    for (int c = 0; c < 4; ++c) {
        const __m128 bc = _mm_load_ps(b.m + c * 4);
        __m128 r = _mm_mul_ps(a0, _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(0, 0, 0, 0)));
        r = _mm_add_ps(r, _mm_mul_ps(a1, _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(1, 1, 1, 1))));
        r = _mm_add_ps(r, _mm_mul_ps(a2, _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(2, 2, 2, 2))));
        r = _mm_add_ps(r, _mm_mul_ps(a3, _mm_shuffle_ps(bc, bc, _MM_SHUFFLE(3, 3, 3, 3))));
        _mm_store_ps(out.m + c * 4, r);
    }
#else
    // Column-major multiply: out_col = A * b_col.
    for (int c = 0; c < 4; ++c) {
        const int c4 = c * 4;
        const float b0 = b.m[c4 + 0];
        const float b1 = b.m[c4 + 1];
        const float b2 = b.m[c4 + 2];
        const float b3 = b.m[c4 + 3];
        out.m[c4 + 0] = a.m[0] * b0 + a.m[4] * b1 + a.m[8]  * b2 + a.m[12] * b3;
        out.m[c4 + 1] = a.m[1] * b0 + a.m[5] * b1 + a.m[9]  * b2 + a.m[13] * b3;
        out.m[c4 + 2] = a.m[2] * b0 + a.m[6] * b1 + a.m[10] * b2 + a.m[14] * b3;
        out.m[c4 + 3] = a.m[3] * b0 + a.m[7] * b1 + a.m[11] * b2 + a.m[15] * b3;
    }
#endif
    return out;
}

LF_MATH_FORCEINLINE constexpr Vec3 TransformPoint(const Mat4& m, const Vec3& p) noexcept {
    return {
        m.m[0] * p.x + m.m[4] * p.y + m.m[8]  * p.z + m.m[12],
        m.m[1] * p.x + m.m[5] * p.y + m.m[9]  * p.z + m.m[13],
        m.m[2] * p.x + m.m[6] * p.y + m.m[10] * p.z + m.m[14]
    };
}

LF_MATH_FORCEINLINE constexpr Vec3 TransformDir(const Mat4& m, const Vec3& v) noexcept {
    return {
        m.m[0] * v.x + m.m[4] * v.y + m.m[8]  * v.z,
        m.m[1] * v.x + m.m[5] * v.y + m.m[9]  * v.z,
        m.m[2] * v.x + m.m[6] * v.y + m.m[10] * v.z
    };
}

LF_MATH_FORCEINLINE constexpr Mat4 Translation(const Vec3& t) noexcept {
    Mat4 r;
    r.m[12] = t.x;
    r.m[13] = t.y;
    r.m[14] = t.z;
    return r;
}

LF_MATH_FORCEINLINE constexpr Mat4 Scaling(float x, float y, float z) noexcept {
    Mat4 r;
    r.m[0] = x;
    r.m[5] = y;
    r.m[10] = z;
    return r;
}

LF_MATH_FORCEINLINE constexpr Mat4 Scaling(const Vec3& s) noexcept {
    return Scaling(s.x, s.y, s.z);
}

// Positive pitch tilts +Z toward +Y (look up).
LF_MATH_FORCEINLINE Mat4 RotationX(float radians) noexcept {
    Mat4 r;
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    r.m[5] = c;  r.m[6] = -s;
    r.m[9] = s;  r.m[10] = c;
    return r;
}

// Positive yaw turns +Z toward +X (look right from the viewer's perspective).
LF_MATH_FORCEINLINE Mat4 RotationY(float radians) noexcept {
    Mat4 r;
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    r.m[0] = c;  r.m[2] = -s;
    r.m[8] = s;  r.m[10] = c;
    return r;
}

// Positive roll tilts +X toward +Y.
LF_MATH_FORCEINLINE Mat4 RotationZ(float radians) noexcept {
    Mat4 r;
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    r.m[0] = c;  r.m[1] = s;
    r.m[4] = -s; r.m[5] = c;
    return r;
}

LF_MATH_FORCEINLINE Mat4 RotationYawPitchRoll(float yawRadians, float pitchRadians, float rollRadians) noexcept {
    return RotationY(yawRadians) * RotationX(pitchRadians) * RotationZ(rollRadians);
}

// Rotation that maps +Z to `forward` while keeping +Y close to `upHint`.
LF_MATH_FORCEINLINE Mat4 BasisFromForward(const Vec3& forward, const Vec3& upHint) noexcept {
    const Vec3 f = Normalize(forward);
    Vec3 r = Cross(upHint, f);
    float rLenSq = LengthSq(r);
    if (rLenSq <= kNormalizeEpsilonSq) {
        r = Cross(Vec3{ 0.0f, 0.0f, 1.0f }, f);
        rLenSq = LengthSq(r);
        if (rLenSq <= kNormalizeEpsilonSq) r = { 1.0f, 0.0f, 0.0f };
    }
    r = Normalize(r);
    const Vec3 u = Cross(f, r);
    Mat4 out;
    out.m[0] = r.x; out.m[1] = r.y; out.m[2] = r.z;
    out.m[4] = u.x; out.m[5] = u.y; out.m[6] = u.z;
    out.m[8] = f.x; out.m[9] = f.y; out.m[10] = f.z;
    return out;
}

// Left-handed view matrix (camera looks down +Z in view space).
LF_MATH_FORCEINLINE Mat4 LookAtLH(const Vec3& eye, const Vec3& target, const Vec3& up) noexcept {
    const Vec3 f = Normalize(target - eye);
    Vec3 r = Cross(up, f);
    float rLenSq = LengthSq(r);
    if (rLenSq <= kNormalizeEpsilonSq) {
        r = Cross(Vec3{ 0.0f, 1.0f, 0.0f }, f);
        rLenSq = LengthSq(r);
        if (rLenSq <= kNormalizeEpsilonSq) r = { 1.0f, 0.0f, 0.0f };
    }
    r = Normalize(r);
    const Vec3 u = Cross(f, r);
    Mat4 out;
    out.m[0] = r.x;  out.m[4] = r.y;  out.m[8]  = r.z;  out.m[12] = -(r.x * eye.x + r.y * eye.y + r.z * eye.z);
    out.m[1] = u.x;  out.m[5] = u.y;  out.m[9]  = u.z;  out.m[13] = -(u.x * eye.x + u.y * eye.y + u.z * eye.z);
    out.m[2] = f.x;  out.m[6] = f.y;  out.m[10] = f.z;  out.m[14] = -(f.x * eye.x + f.y * eye.y + f.z * eye.z);
    out.m[3] = 0.0f; out.m[7] = 0.0f; out.m[11] = 0.0f; out.m[15] = 1.0f;
    return out;
}

// Left-handed projection with NDC depth in [0, 1].
LF_MATH_FORCEINLINE Mat4 PerspectiveFovLH(float fovYRadians, float aspect, float nearZ, float farZ) noexcept {
    const float yScale = 1.0f / std::tan(fovYRadians * 0.5f);
    const float xScale = yScale / (aspect > 0.0001f ? aspect : 1.0f);
    const float range = farZ - nearZ;
    const float invRange = 1.0f / range;
    Mat4 out;
    out.m[0] = xScale;
    out.m[5] = yScale;
    out.m[10] = farZ * invRange;
    out.m[11] = 1.0f;
    out.m[14] = -nearZ * farZ * invRange;
    out.m[15] = 0.0f;
    return out;
}

// Left-handed orthographic projection with NDC depth in [0, 1].
LF_MATH_FORCEINLINE constexpr Mat4 OrthographicOffCenterLH(float left, float right, float bottom, float top,
                                                           float nearZ, float farZ) noexcept {
    Mat4 out;
    const float rw = 1.0f / (right - left);
    const float rh = 1.0f / (top - bottom);
    const float rz = 1.0f / (farZ - nearZ);
    out.m[0] = 2.0f * rw;
    out.m[5] = 2.0f * rh;
    out.m[10] = rz;
    out.m[12] = -(right + left) * rw;
    out.m[13] = -(top + bottom) * rh;
    out.m[14] = -nearZ * rz;
    out.m[15] = 1.0f;
    return out;
}

// Inverse-transpose of the upper-left 3x3 (cofactor / determinant).
LF_MATH_FORCEINLINE constexpr Mat4 NormalMatrix(const Mat4& world) noexcept {
    const float a00 = world.m[0], a01 = world.m[4], a02 = world.m[8];
    const float a10 = world.m[1], a11 = world.m[5], a12 = world.m[9];
    const float a20 = world.m[2], a21 = world.m[6], a22 = world.m[10];

    const float c00 =  (a11 * a22 - a12 * a21);
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 =  (a10 * a21 - a11 * a20);
    const float c10 = -(a01 * a22 - a02 * a21);
    const float c11 =  (a00 * a22 - a02 * a20);
    const float c12 = -(a00 * a21 - a01 * a20);
    const float c20 =  (a01 * a12 - a02 * a11);
    const float c21 = -(a00 * a12 - a02 * a10);
    const float c22 =  (a00 * a11 - a01 * a10);

    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (det <= 1e-8f && det >= -1e-8f) return Mat4{};
    const float invDet = 1.0f / det;
    Mat4 out;
    out.m[0] = c00 * invDet; out.m[1] = c10 * invDet; out.m[2] = c20 * invDet;
    out.m[4] = c01 * invDet; out.m[5] = c11 * invDet; out.m[6] = c21 * invDet;
    out.m[8] = c02 * invDet; out.m[9] = c12 * invDet; out.m[10] = c22 * invDet;
    out.m[15] = 1.0f;
    return out;
}

LF_MATH_FORCEINLINE constexpr Vec2 ProjectToScreen(const Mat4& viewProj, const Vec3& world,
                                                  float width, float height, Vec2& outNdc) noexcept {
    const float cx = viewProj.m[0] * world.x + viewProj.m[4] * world.y + viewProj.m[8]  * world.z + viewProj.m[12];
    const float cy = viewProj.m[1] * world.x + viewProj.m[5] * world.y + viewProj.m[9]  * world.z + viewProj.m[13];
    const float cw = viewProj.m[3] * world.x + viewProj.m[7] * world.y + viewProj.m[11] * world.z + viewProj.m[15];
    if (cw <= 0.001f) {
        outNdc = { 0.0f, 0.0f };
        return { 0.0f, 0.0f };
    }
    const float invW = 1.0f / cw;
    outNdc = { cx * invW, cy * invW };
    const float halfW = width * 0.5f;
    const float halfH = height * 0.5f;
    return { outNdc.x * halfW + halfW, halfH - outNdc.y * halfH };
}

// --- Vec4 --------------------------------------------------------------------

struct Vec4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;

    constexpr Vec4() noexcept = default;
    constexpr Vec4(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(const Vec3& v, float w_) noexcept : x(v.x), y(v.y), z(v.z), w(w_) {}

    LF_MATH_FORCEINLINE constexpr Vec4 operator+(const Vec4& o) const noexcept { return { x + o.x, y + o.y, z + o.z, w + o.w }; }
    LF_MATH_FORCEINLINE constexpr Vec4 operator-(const Vec4& o) const noexcept { return { x - o.x, y - o.y, z - o.z, w - o.w }; }
    LF_MATH_FORCEINLINE constexpr Vec4 operator*(float s) const noexcept { return { x * s, y * s, z * s, w * s }; }
    LF_MATH_FORCEINLINE constexpr Vec4 operator/(float s) const noexcept {
        const float inv = 1.0f / s;
        return { x * inv, y * inv, z * inv, w * inv };
    }
    LF_MATH_FORCEINLINE constexpr Vec4 operator-() const noexcept { return { -x, -y, -z, -w }; }
    LF_MATH_FORCEINLINE constexpr Vec4& operator+=(const Vec4& o) noexcept { x += o.x; y += o.y; z += o.z; w += o.w; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec4& operator-=(const Vec4& o) noexcept { x -= o.x; y -= o.y; z -= o.z; w -= o.w; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec4& operator*=(float s) noexcept { x *= s; y *= s; z *= s; w *= s; return *this; }
    LF_MATH_FORCEINLINE constexpr Vec4& operator/=(float s) noexcept {
        const float inv = 1.0f / s;
        x *= inv; y *= inv; z *= inv; w *= inv;
        return *this;
    }
    LF_MATH_FORCEINLINE constexpr Vec3 Xyz() const noexcept { return { x, y, z }; }
    LF_MATH_FORCEINLINE constexpr bool operator==(const Vec4& o) const noexcept {
        return x == o.x && y == o.y && z == o.z && w == o.w;
    }
    LF_MATH_FORCEINLINE constexpr bool operator!=(const Vec4& o) const noexcept { return !(*this == o); }
};

LF_MATH_FORCEINLINE constexpr Vec4 operator*(float s, const Vec4& v) noexcept { return v * s; }
LF_MATH_FORCEINLINE constexpr float Dot(const Vec4& a, const Vec4& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
LF_MATH_FORCEINLINE constexpr float LengthSq(const Vec4& v) noexcept { return Dot(v, v); }
LF_MATH_FORCEINLINE float Length(const Vec4& v) noexcept { return std::sqrt(LengthSq(v)); }
LF_MATH_FORCEINLINE constexpr Vec4 Abs(const Vec4& v) noexcept { return { Abs(v.x), Abs(v.y), Abs(v.z), Abs(v.w) }; }
LF_MATH_FORCEINLINE constexpr Vec4 Min(const Vec4& a, const Vec4& b) noexcept {
    return { Min(a.x, b.x), Min(a.y, b.y), Min(a.z, b.z), Min(a.w, b.w) };
}
LF_MATH_FORCEINLINE constexpr Vec4 Max(const Vec4& a, const Vec4& b) noexcept {
    return { Max(a.x, b.x), Max(a.y, b.y), Max(a.z, b.z), Max(a.w, b.w) };
}
LF_MATH_FORCEINLINE constexpr Vec4 Lerp(const Vec4& a, const Vec4& b, float t) noexcept {
    return { Lerp(a.x, b.x, t), Lerp(a.y, b.y, t), Lerp(a.z, b.z, t), Lerp(a.w, b.w, t) };
}
LF_MATH_FORCEINLINE constexpr bool ApproxEqual(const Vec4& a, const Vec4& b, float epsilon = 1e-5f) noexcept {
    return ApproxEqual(a.x, b.x, epsilon) && ApproxEqual(a.y, b.y, epsilon) &&
           ApproxEqual(a.z, b.z, epsilon) && ApproxEqual(a.w, b.w, epsilon);
}
LF_MATH_FORCEINLINE Vec4 Normalize(const Vec4& v, float epsilon = kNormalizeEpsilon) noexcept {
    const float lenSq = LengthSq(v);
    if (lenSq <= epsilon * epsilon) return {};
    const float invLen = 1.0f / std::sqrt(lenSq);
    return v * invLen;
}

LF_MATH_FORCEINLINE constexpr Vec4 Transform(const Mat4& m, const Vec4& v) noexcept {
    return {
        m.m[0] * v.x + m.m[4] * v.y + m.m[8]  * v.z + m.m[12] * v.w,
        m.m[1] * v.x + m.m[5] * v.y + m.m[9]  * v.z + m.m[13] * v.w,
        m.m[2] * v.x + m.m[6] * v.y + m.m[10] * v.z + m.m[14] * v.w,
        m.m[3] * v.x + m.m[7] * v.y + m.m[11] * v.z + m.m[15] * v.w
    };
}

// --- Extended Mat4 operations ------------------------------------------------

LF_MATH_FORCEINLINE constexpr float Determinant(const Mat4& m) noexcept {
    const float* a = m.m;
    const float b00 = a[0] * a[5] - a[1] * a[4];
    const float b01 = a[0] * a[6] - a[2] * a[4];
    const float b02 = a[0] * a[7] - a[3] * a[4];
    const float b03 = a[1] * a[6] - a[2] * a[5];
    const float b04 = a[1] * a[7] - a[3] * a[5];
    const float b05 = a[2] * a[7] - a[3] * a[6];
    const float b06 = a[8] * a[13] - a[9] * a[12];
    const float b07 = a[8] * a[14] - a[10] * a[12];
    const float b08 = a[8] * a[15] - a[11] * a[12];
    const float b09 = a[9] * a[14] - a[10] * a[13];
    const float b10 = a[9] * a[15] - a[11] * a[13];
    const float b11 = a[10] * a[15] - a[11] * a[14];
    return b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
}

// Returns identity for singular matrices.
LF_MATH_FORCEINLINE Mat4 Inverse(const Mat4& m) noexcept {
    const float* a = m.m;
    const float b00 = a[0] * a[5] - a[1] * a[4];
    const float b01 = a[0] * a[6] - a[2] * a[4];
    const float b02 = a[0] * a[7] - a[3] * a[4];
    const float b03 = a[1] * a[6] - a[2] * a[5];
    const float b04 = a[1] * a[7] - a[3] * a[5];
    const float b05 = a[2] * a[7] - a[3] * a[6];
    const float b06 = a[8] * a[13] - a[9] * a[12];
    const float b07 = a[8] * a[14] - a[10] * a[12];
    const float b08 = a[8] * a[15] - a[11] * a[12];
    const float b09 = a[9] * a[14] - a[10] * a[13];
    const float b10 = a[9] * a[15] - a[11] * a[13];
    const float b11 = a[10] * a[15] - a[11] * a[14];
    const float det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (det <= 1e-12f && det >= -1e-12f) return Mat4{};
    const float invDet = 1.0f / det;
    Mat4 out;
    out.m[0]  = ( a[5] * b11 - a[6] * b10 + a[7] * b09) * invDet;
    out.m[1]  = (-a[1] * b11 + a[2] * b10 - a[3] * b09) * invDet;
    out.m[2]  = ( a[13] * b05 - a[14] * b04 + a[15] * b03) * invDet;
    out.m[3]  = (-a[9] * b05 + a[10] * b04 - a[11] * b03) * invDet;
    out.m[4]  = (-a[4] * b11 + a[6] * b08 - a[7] * b07) * invDet;
    out.m[5]  = ( a[0] * b11 - a[2] * b08 + a[3] * b07) * invDet;
    out.m[6]  = (-a[12] * b05 + a[14] * b02 - a[15] * b01) * invDet;
    out.m[7]  = ( a[8] * b05 - a[10] * b02 + a[11] * b01) * invDet;
    out.m[8]  = ( a[4] * b10 - a[5] * b08 + a[7] * b06) * invDet;
    out.m[9]  = (-a[0] * b10 + a[1] * b08 - a[3] * b06) * invDet;
    out.m[10] = ( a[12] * b04 - a[13] * b02 + a[15] * b00) * invDet;
    out.m[11] = (-a[8] * b04 + a[9] * b02 - a[11] * b00) * invDet;
    out.m[12] = (-a[4] * b09 + a[5] * b07 - a[6] * b06) * invDet;
    out.m[13] = ( a[0] * b09 - a[1] * b07 + a[2] * b06) * invDet;
    out.m[14] = (-a[12] * b03 + a[13] * b01 - a[14] * b00) * invDet;
    out.m[15] = ( a[8] * b03 - a[9] * b01 + a[10] * b00) * invDet;
    return out;
}

// Right-hand rotation about an arbitrary normalized axis (Rodrigues).
// Matches RotationY/RotationZ; RotationX uses the opposite (left-hand) pitch sign.
LF_MATH_FORCEINLINE Mat4 RotationAxis(const Vec3& axis, float radians) noexcept {
    const Vec3 n = Normalize(axis);
    const float c = std::cos(radians), s = std::sin(radians);
    const float t = 1.0f - c;
    const float x = n.x, y = n.y, z = n.z;
    Mat4 out;
    out.m[0]  = t * x * x + c;
    out.m[1]  = t * x * y + s * z;
    out.m[2]  = t * x * z - s * y;
    out.m[4]  = t * x * y - s * z;
    out.m[5]  = t * y * y + c;
    out.m[6]  = t * y * z + s * x;
    out.m[8]  = t * x * z + s * y;
    out.m[9]  = t * y * z - s * x;
    out.m[10] = t * z * z + c;
    return out;
}

// --- Quaternions (right-hand Hamilton convention) ----------------------------

struct Quat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;

    constexpr Quat() noexcept = default;
    constexpr Quat(float x_, float y_, float z_, float w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Quat(const Vec3& xyz, float w_) noexcept : x(xyz.x), y(xyz.y), z(xyz.z), w(w_) {}

    static LF_MATH_FORCEINLINE constexpr Quat Identity() noexcept { return {}; }
    LF_MATH_FORCEINLINE constexpr Vec3 Xyz() const noexcept { return { x, y, z }; }
    LF_MATH_FORCEINLINE constexpr bool operator==(const Quat& o) const noexcept {
        return x == o.x && y == o.y && z == o.z && w == o.w;
    }
    LF_MATH_FORCEINLINE constexpr bool operator!=(const Quat& o) const noexcept { return !(*this == o); }
};

LF_MATH_FORCEINLINE constexpr Quat Conjugate(const Quat& q) noexcept { return { -q.x, -q.y, -q.z, q.w }; }
LF_MATH_FORCEINLINE constexpr float Dot(const Quat& a, const Quat& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
LF_MATH_FORCEINLINE constexpr float LengthSq(const Quat& q) noexcept { return Dot(q, q); }
LF_MATH_FORCEINLINE float Length(const Quat& q) noexcept { return std::sqrt(LengthSq(q)); }
LF_MATH_FORCEINLINE constexpr bool ApproxEqual(const Quat& a, const Quat& b, float epsilon = 1e-5f) noexcept {
    return ApproxEqual(a.x, b.x, epsilon) && ApproxEqual(a.y, b.y, epsilon) &&
           ApproxEqual(a.z, b.z, epsilon) && ApproxEqual(a.w, b.w, epsilon);
}

LF_MATH_FORCEINLINE Quat Normalize(const Quat& q, float epsilon = kNormalizeEpsilon) noexcept {
    const float lenSq = LengthSq(q);
    if (lenSq <= epsilon * epsilon) return Quat::Identity();
    const float invLen = 1.0f / std::sqrt(lenSq);
    return { q.x * invLen, q.y * invLen, q.z * invLen, q.w * invLen };
}

LF_MATH_FORCEINLINE Quat Inverse(const Quat& q) noexcept {
    const float lenSq = LengthSq(q);
    if (lenSq <= kNormalizeEpsilonSq) return Quat::Identity();
    const float inv = 1.0f / lenSq;
    return { -q.x * inv, -q.y * inv, -q.z * inv, q.w * inv };
}

LF_MATH_FORCEINLINE constexpr Quat operator*(const Quat& a, const Quat& b) noexcept {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    };
}

LF_MATH_FORCEINLINE Quat FromAxisAngle(const Vec3& axis, float radians) noexcept {
    const Vec3 n = Normalize(axis);
    if (LengthSq(n) <= kNormalizeEpsilonSq) return Quat::Identity();
    const float half = radians * 0.5f;
    const float s = std::sin(half);
    return { n.x * s, n.y * s, n.z * s, std::cos(half) };
}

// Matches RotationYawPitchRoll(yaw, pitch, roll), including left-hand pitch.
LF_MATH_FORCEINLINE Quat FromYawPitchRoll(float yawRadians, float pitchRadians, float rollRadians) noexcept {
    const Quat qy = FromAxisAngle({ 0.0f, 1.0f, 0.0f }, yawRadians);
    const Quat qx = FromAxisAngle({ 1.0f, 0.0f, 0.0f }, -pitchRadians);
    const Quat qz = FromAxisAngle({ 0.0f, 0.0f, 1.0f }, rollRadians);
    return qy * qx * qz;
}

LF_MATH_FORCEINLINE constexpr Vec3 Rotate(const Quat& q, const Vec3& v) noexcept {
    const Vec3 t = Cross(q.Xyz(), v) * 2.0f;
    return v + t * q.w + Cross(q.Xyz(), t);
}

// Assumes q is normalized.
LF_MATH_FORCEINLINE constexpr Mat4 ToMat4(const Quat& q) noexcept {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float xw = q.x * q.w, yw = q.y * q.w, zw = q.z * q.w;
    Mat4 out;
    out.m[0]  = 1.0f - 2.0f * (yy + zz);
    out.m[1]  = 2.0f * (xy + zw);
    out.m[2]  = 2.0f * (xz - yw);
    out.m[4]  = 2.0f * (xy - zw);
    out.m[5]  = 1.0f - 2.0f * (xx + zz);
    out.m[6]  = 2.0f * (yz + xw);
    out.m[8]  = 2.0f * (xz + yw);
    out.m[9]  = 2.0f * (yz - xw);
    out.m[10] = 1.0f - 2.0f * (xx + yy);
    return out;
}

LF_MATH_FORCEINLINE Quat FromMat4(const Mat4& m) noexcept {
    const float tr = m.m[0] + m.m[5] + m.m[10];
    Quat q;
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (m.m[6] - m.m[9]) / s;
        q.y = (m.m[8] - m.m[2]) / s;
        q.z = (m.m[1] - m.m[4]) / s;
    } else if (m.m[0] > m.m[5] && m.m[0] > m.m[10]) {
        const float s = std::sqrt(1.0f + m.m[0] - m.m[5] - m.m[10]) * 2.0f;
        q.w = (m.m[6] - m.m[9]) / s;
        q.x = 0.25f * s;
        q.y = (m.m[4] + m.m[1]) / s;
        q.z = (m.m[8] + m.m[2]) / s;
    } else if (m.m[5] > m.m[10]) {
        const float s = std::sqrt(1.0f + m.m[5] - m.m[0] - m.m[10]) * 2.0f;
        q.w = (m.m[8] - m.m[2]) / s;
        q.x = (m.m[4] + m.m[1]) / s;
        q.y = 0.25f * s;
        q.z = (m.m[9] + m.m[6]) / s;
    } else {
        const float s = std::sqrt(1.0f + m.m[10] - m.m[0] - m.m[5]) * 2.0f;
        q.w = (m.m[1] - m.m[4]) / s;
        q.x = (m.m[8] + m.m[2]) / s;
        q.y = (m.m[9] + m.m[6]) / s;
        q.z = 0.25f * s;
    }
    return Normalize(q);
}

LF_MATH_FORCEINLINE constexpr Quat Lerp(const Quat& a, const Quat& b, float t) noexcept {
    return { Lerp(a.x, b.x, t), Lerp(a.y, b.y, t), Lerp(a.z, b.z, t), Lerp(a.w, b.w, t) };
}

LF_MATH_FORCEINLINE Quat Nlerp(const Quat& a, const Quat& b, float t) noexcept {
    return Normalize(Lerp(a, b, t));
}

LF_MATH_FORCEINLINE Quat Slerp(const Quat& a, const Quat& b, float t) noexcept {
    float d = Dot(a, b);
    Quat end = b;
    if (d < 0.0f) { d = -d; end = { -b.x, -b.y, -b.z, -b.w }; }
    if (d >= 0.9995f) return Nlerp(a, end, t);
    const float theta = std::acos(Clamp(d, -1.0f, 1.0f));
    const float sinTheta = std::sin(theta);
    const float w1 = std::sin((1.0f - t) * theta) / sinTheta;
    const float w2 = std::sin(t * theta) / sinTheta;
    return Normalize(Quat{ a.x * w1 + end.x * w2, a.y * w1 + end.y * w2,
                           a.z * w1 + end.z * w2, a.w * w1 + end.w * w2 });
}

// --- Geometry: AABB, Ray, Sphere, Plane, Frustum -----------------------------

struct AABB {
    Vec3 min{ 0.0f, 0.0f, 0.0f };
    Vec3 max{ 0.0f, 0.0f, 0.0f };

    static LF_MATH_FORCEINLINE constexpr AABB Empty() noexcept {
        constexpr float big = 1e30f;
        return { { big, big, big }, { -big, -big, -big } };
    }
    static LF_MATH_FORCEINLINE constexpr AABB FromCenterSize(const Vec3& center, const Vec3& size) noexcept {
        const Vec3 h = size * 0.5f;
        return { center - h, center + h };
    }
    static LF_MATH_FORCEINLINE constexpr AABB FromMinMax(const Vec3& mn, const Vec3& mx) noexcept {
        return { mn, mx };
    }

    LF_MATH_FORCEINLINE constexpr bool IsEmpty() const noexcept {
        return min.x > max.x || min.y > max.y || min.z > max.z;
    }
    LF_MATH_FORCEINLINE constexpr Vec3 Center() const noexcept { return (min + max) * 0.5f; }
    LF_MATH_FORCEINLINE constexpr Vec3 Size() const noexcept { return max - min; }
    LF_MATH_FORCEINLINE constexpr Vec3 Extents() const noexcept { return Size() * 0.5f; }
    LF_MATH_FORCEINLINE constexpr float Volume() const noexcept {
        const Vec3 s = Max(Size(), Vec3{});
        return s.x * s.y * s.z;
    }
    LF_MATH_FORCEINLINE constexpr float SurfaceArea() const noexcept {
        const Vec3 s = Max(Size(), Vec3{});
        return 2.0f * (s.x * s.y + s.y * s.z + s.z * s.x);
    }
    LF_MATH_FORCEINLINE constexpr AABB Expanded(float amount) const noexcept {
        return { min - Vec3{ amount, amount, amount }, max + Vec3{ amount, amount, amount } };
    }
    LF_MATH_FORCEINLINE constexpr bool Contains(const Vec3& p) const noexcept {
        return p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y && p.z >= min.z && p.z <= max.z;
    }
    LF_MATH_FORCEINLINE constexpr bool Contains(const AABB& o) const noexcept {
        return o.min.x >= min.x && o.max.x <= max.x && o.min.y >= min.y &&
               o.max.y <= max.y && o.min.z >= min.z && o.max.z <= max.z;
    }
    LF_MATH_FORCEINLINE constexpr bool Intersects(const AABB& o) const noexcept {
        return min.x <= o.max.x && max.x >= o.min.x && min.y <= o.max.y &&
               max.y >= o.min.y && min.z <= o.max.z && max.z >= o.min.z;
    }
    LF_MATH_FORCEINLINE constexpr Vec3 ClosestPoint(const Vec3& p) const noexcept {
        return Clamp(p, min, max);
    }
    LF_MATH_FORCEINLINE static constexpr AABB Union(const AABB& a, const AABB& b) noexcept {
        if (a.IsEmpty()) return b;
        if (b.IsEmpty()) return a;
        return { Min(a.min, b.min), Max(a.max, b.max) };
    }
    LF_MATH_FORCEINLINE constexpr bool operator==(const AABB& o) const noexcept {
        return min == o.min && max == o.max;
    }
    LF_MATH_FORCEINLINE constexpr bool operator!=(const AABB& o) const noexcept { return !(*this == o); }
};

struct Ray {
    Vec3 origin{ 0.0f, 0.0f, 0.0f };
    Vec3 dir{ 0.0f, 0.0f, 1.0f }; // normalized

    LF_MATH_FORCEINLINE constexpr Vec3 At(float t) const noexcept { return origin + dir * t; }
};

struct Sphere {
    Vec3 center{ 0.0f, 0.0f, 0.0f };
    float radius = 0.0f;

    LF_MATH_FORCEINLINE constexpr bool Contains(const Vec3& p) const noexcept {
        return DistanceSq(center, p) <= radius * radius;
    }
    LF_MATH_FORCEINLINE constexpr bool Intersects(const Sphere& o) const noexcept {
        const float r = radius + o.radius;
        return DistanceSq(center, o.center) <= r * r;
    }
    LF_MATH_FORCEINLINE constexpr bool Intersects(const AABB& box) const noexcept {
        return DistanceSq(center, box.ClosestPoint(center)) <= radius * radius;
    }
};

// Plane equation: Dot(normal, p) + d = 0; positive side is the front.
struct Plane {
    Vec3 normal{ 0.0f, 1.0f, 0.0f };
    float d = 0.0f;

    static LF_MATH_FORCEINLINE Plane FromPointNormal(const Vec3& point, const Vec3& normal_) noexcept {
        const Vec3 n = Normalize(normal_);
        return { n, -Dot(n, point) };
    }
    LF_MATH_FORCEINLINE constexpr float Distance(const Vec3& p) const noexcept {
        return Dot(normal, p) + d;
    }
};

LF_MATH_FORCEINLINE constexpr bool Intersects(const AABB& a, const AABB& b) noexcept { return a.Intersects(b); }
LF_MATH_FORCEINLINE constexpr bool Intersects(const Sphere& a, const Sphere& b) noexcept { return a.Intersects(b); }
LF_MATH_FORCEINLINE constexpr bool Intersects(const Sphere& s, const AABB& b) noexcept { return s.Intersects(b); }
LF_MATH_FORCEINLINE constexpr bool Intersects(const AABB& b, const Sphere& s) noexcept { return s.Intersects(b); }

// Slab test. Returns the entry parameter (0 when the origin is inside).
LF_MATH_FORCEINLINE bool IntersectRay(const AABB& box, const Ray& ray, float& tOut) noexcept {
    float t0 = 0.0f;
    float t1 = (std::numeric_limits<float>::max)();
    const float o[3] = { ray.origin.x, ray.origin.y, ray.origin.z };
    const float d[3] = { ray.dir.x, ray.dir.y, ray.dir.z };
    const float mn[3] = { box.min.x, box.min.y, box.min.z };
    const float mx[3] = { box.max.x, box.max.y, box.max.z };
    for (int i = 0; i < 3; ++i) {
        if (Abs(d[i]) < 1e-8f) {
            if (o[i] < mn[i] || o[i] > mx[i]) return false;
        } else {
            const float inv = 1.0f / d[i];
            float a = (mn[i] - o[i]) * inv;
            float b = (mx[i] - o[i]) * inv;
            if (a > b) { const float tmp = a; a = b; b = tmp; }
            if (a > t0) t0 = a;
            if (b < t1) t1 = b;
            if (t0 > t1) return false;
        }
    }
    tOut = t0;
    return true;
}

// Assumes ray.dir is normalized. Returns the nearest non-negative hit.
LF_MATH_FORCEINLINE bool IntersectRay(const Sphere& sphere, const Ray& ray, float& tOut) noexcept {
    const Vec3 m = ray.origin - sphere.center;
    const float b = Dot(m, ray.dir);
    const float c = Dot(m, m) - sphere.radius * sphere.radius;
    if (c > 0.0f && b > 0.0f) return false;
    const float disc = b * b - c;
    if (disc < 0.0f) return false;
    float t = -b - std::sqrt(disc);
    if (t < 0.0f) t = 0.0f;
    tOut = t;
    return true;
}

LF_MATH_FORCEINLINE bool IntersectRay(const Plane& plane, const Ray& ray, float& tOut) noexcept {
    const float denom = Dot(plane.normal, ray.dir);
    if (Abs(denom) < 1e-8f) return false;
    const float t = -(Dot(plane.normal, ray.origin) + plane.d) / denom;
    if (t < 0.0f) return false;
    tOut = t;
    return true;
}

struct Frustum {
    Plane planes[6]; // left, right, bottom, top, near, far (inside: Distance >= 0)

    static LF_MATH_FORCEINLINE Frustum FromMatrix(const Mat4& m) noexcept {
        const float r0[4] = { m.m[0], m.m[4], m.m[8],  m.m[12] };
        const float r1[4] = { m.m[1], m.m[5], m.m[9],  m.m[13] };
        const float r2[4] = { m.m[2], m.m[6], m.m[10], m.m[14] };
        const float r3[4] = { m.m[3], m.m[7], m.m[11], m.m[15] };
        Plane out[6];
        auto make = [](float a, float b, float c, float dd) noexcept -> Plane {
            const float len = std::sqrt(a * a + b * b + c * c);
            if (len <= 1e-8f) return { { 0.0f, 1.0f, 0.0f }, 0.0f };
            const float inv = 1.0f / len;
            return { { a * inv, b * inv, c * inv }, dd * inv };
        };
        out[0] = make(r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]); // left
        out[1] = make(r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]); // right
        out[2] = make(r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]); // bottom
        out[3] = make(r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]); // top
        out[4] = make(r2[0], r2[1], r2[2], r2[3]);                                 // near
        out[5] = make(r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]); // far
        return { { out[0], out[1], out[2], out[3], out[4], out[5] } };
    }

    LF_MATH_FORCEINLINE constexpr bool Contains(const Vec3& p) const noexcept {
        for (int i = 0; i < 6; ++i) {
            if (planes[i].Distance(p) < 0.0f) return false;
        }
        return true;
    }

    LF_MATH_FORCEINLINE constexpr bool Intersects(const Sphere& s) const noexcept {
        for (int i = 0; i < 6; ++i) {
            if (planes[i].Distance(s.center) < -s.radius) return false;
        }
        return true;
    }

    // Conservative p-vertex test: never reports a false negative.
    LF_MATH_FORCEINLINE constexpr bool Intersects(const AABB& box) const noexcept {
        for (int i = 0; i < 6; ++i) {
            const Vec3& n = planes[i].normal;
            const Vec3 p{ n.x >= 0.0f ? box.max.x : box.min.x,
                          n.y >= 0.0f ? box.max.y : box.min.y,
                          n.z >= 0.0f ? box.max.z : box.min.z };
            if (planes[i].Distance(p) < 0.0f) return false;
        }
        return true;
    }
};

// --- Extra random helpers ----------------------------------------------------

inline Vec2 RandVec2(std::mt19937& rng, const Vec2& minV, const Vec2& maxV) {
    return { RandFloat(rng, minV.x, maxV.x), RandFloat(rng, minV.y, maxV.y) };
}

inline Vec3 RandVec3(std::mt19937& rng, const Vec3& minV, const Vec3& maxV) {
    return { RandFloat(rng, minV.x, maxV.x), RandFloat(rng, minV.y, maxV.y), RandFloat(rng, minV.z, maxV.z) };
}

inline Vec2 RandVec2InUnitCircle(std::mt19937& rng) {
    for (;;) {
        const Vec2 p = RandVec2(rng, { -1.0f, -1.0f }, { 1.0f, 1.0f });
        if (LengthSq(p) <= 1.0f) return p;
    }
}

inline Vec3 RandUnitVec3(std::mt19937& rng) {
    for (;;) {
        const Vec3 p = RandVec3(rng, { -1.0f, -1.0f, -1.0f }, { 1.0f, 1.0f, 1.0f });
        const float lenSq = LengthSq(p);
        if (lenSq > kNormalizeEpsilonSq && lenSq <= 1.0f) return p * (1.0f / std::sqrt(lenSq));
    }
}

} // namespace lightfeather


