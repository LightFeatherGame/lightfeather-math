#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

namespace lightfeather {

inline constexpr const char* kMathVersion = "1.1.0";

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;

    Vec2() = default;
    Vec2(float x_, float y_) : x(x_), y(y_) {}

    Vec2 operator+(const Vec2& o) const { return { x + o.x, y + o.y }; }
    Vec2 operator-(const Vec2& o) const { return { x - o.x, y - o.y }; }
    Vec2 operator*(float s) const { return { x * s, y * s }; }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
};

inline float Clamp(float v, float lo, float hi) {
    return (std::max)(lo, (std::min)(v, hi));
}

inline float Length(const Vec2& v) {
    return std::sqrt(v.x * v.x + v.y * v.y);
}

inline Vec2 Normalize(const Vec2& v) {
    float len = Length(v);
    if (len <= 0.0001f) return { 0.0f, 0.0f };
    return { v.x / len, v.y / len };
}

struct Rect {
    float x = 0.0f; // center x
    float y = 0.0f; // center y
    float w = 0.0f;
    float h = 0.0f;
};

inline bool Intersects(const Rect& a, const Rect& b) {
    float ax0 = a.x - a.w * 0.5f, ax1 = a.x + a.w * 0.5f;
    float ay0 = a.y - a.h * 0.5f, ay1 = a.y + a.h * 0.5f;
    float bx0 = b.x - b.w * 0.5f, bx1 = b.x + b.w * 0.5f;
    float by0 = b.y - b.h * 0.5f, by1 = b.y + b.h * 0.5f;
    return ax0 < bx1 && ax1 > bx0 && ay0 < by1 && ay1 > by0;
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

    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    Vec3 operator+(const Vec3& o) const { return { x + o.x, y + o.y, z + o.z }; }
    Vec3 operator-(const Vec3& o) const { return { x - o.x, y - o.y, z - o.z }; }
    Vec3 operator*(float s) const { return { x * s, y * s, z * s }; }
    Vec3 operator-() const { return { -x, -y, -z }; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

inline float Dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 Cross(const Vec3& a, const Vec3& b) {
    return { a.y * b.z - a.z * b.y,
             a.z * b.x - a.x * b.z,
             a.x * b.y - a.y * b.x };
}

inline float Length(const Vec3& v) {
    return std::sqrt(Dot(v, v));
}

inline Vec3 Normalize(const Vec3& v) {
    const float len = Length(v);
    if (len <= 0.0001f) return { 0.0f, 0.0f, 0.0f };
    return { v.x / len, v.y / len, v.z / len };
}

inline Vec3 Lerp(const Vec3& a, const Vec3& b, float t) {
    return a + (b - a) * t;
}

// Column-major 4x4 matrix: m[column * 4 + row]. Matches HLSL column_major
// constant buffers, so `mul(matrix, vector)` in shaders behaves like
// TransformPoint/TransformDir on the CPU.
struct Mat4 {
    float m[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
};

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 out;
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[k * 4 + r] * b.m[c * 4 + k];
            }
            out.m[c * 4 + r] = sum;
        }
    }
    return out;
}

inline Vec3 TransformPoint(const Mat4& m, const Vec3& p) {
    return {
        m.m[0] * p.x + m.m[4] * p.y + m.m[8] * p.z + m.m[12],
        m.m[1] * p.x + m.m[5] * p.y + m.m[9] * p.z + m.m[13],
        m.m[2] * p.x + m.m[6] * p.y + m.m[10] * p.z + m.m[14]
    };
}

inline Vec3 TransformDir(const Mat4& m, const Vec3& v) {
    return {
        m.m[0] * v.x + m.m[4] * v.y + m.m[8] * v.z,
        m.m[1] * v.x + m.m[5] * v.y + m.m[9] * v.z,
        m.m[2] * v.x + m.m[6] * v.y + m.m[10] * v.z
    };
}

inline Mat4 Translation(const Vec3& t) {
    Mat4 r;
    r.m[12] = t.x;
    r.m[13] = t.y;
    r.m[14] = t.z;
    return r;
}

inline Mat4 Scaling(float x, float y, float z) {
    Mat4 r;
    r.m[0] = x;
    r.m[5] = y;
    r.m[10] = z;
    return r;
}

inline Mat4 Scaling(const Vec3& s) {
    return Scaling(s.x, s.y, s.z);
}

// Positive pitch tilts +Z toward +Y (look up).
inline Mat4 RotationX(float radians) {
    Mat4 r;
    const float c = std::cos(radians), s = std::sin(radians);
    r.m[5] = c;  r.m[6] = -s;
    r.m[9] = s;  r.m[10] = c;
    return r;
}

// Positive yaw turns +Z toward +X (look right from the viewer's perspective).
inline Mat4 RotationY(float radians) {
    Mat4 r;
    const float c = std::cos(radians), s = std::sin(radians);
    r.m[0] = c;  r.m[2] = -s;
    r.m[8] = s;  r.m[10] = c;
    return r;
}

// Positive roll tilts +X toward +Y.
inline Mat4 RotationZ(float radians) {
    Mat4 r;
    const float c = std::cos(radians), s = std::sin(radians);
    r.m[0] = c;  r.m[1] = s;
    r.m[4] = -s; r.m[5] = c;
    return r;
}

// Rotation that maps +Z to `forward` while keeping +Y close to `upHint`.
inline Mat4 BasisFromForward(const Vec3& forward, const Vec3& upHint) {
    const Vec3 f = Normalize(forward);
    Vec3 r = Cross(upHint, f);
    if (Length(r) <= 0.0001f) r = Cross(Vec3{ 0.0f, 0.0f, 1.0f }, f);
    r = Normalize(r);
    const Vec3 u = Cross(f, r);
    Mat4 out;
    out.m[0] = r.x; out.m[1] = r.y; out.m[2] = r.z;
    out.m[4] = u.x; out.m[5] = u.y; out.m[6] = u.z;
    out.m[8] = f.x; out.m[9] = f.y; out.m[10] = f.z;
    return out;
}

// Left-handed view matrix (camera looks down +Z in view space).
inline Mat4 LookAtLH(const Vec3& eye, const Vec3& target, const Vec3& up) {
    const Vec3 f = Normalize(target - eye);
    const Vec3 r = Normalize(Cross(up, f));
    const Vec3 u = Cross(f, r);
    Mat4 out;
    out.m[0] = r.x;  out.m[4] = r.y;  out.m[8] = r.z;   out.m[12] = -Dot(r, eye);
    out.m[1] = u.x;  out.m[5] = u.y;  out.m[9] = u.z;   out.m[13] = -Dot(u, eye);
    out.m[2] = f.x;  out.m[6] = f.y;  out.m[10] = f.z;  out.m[14] = -Dot(f, eye);
    out.m[3] = 0.0f; out.m[7] = 0.0f; out.m[11] = 0.0f; out.m[15] = 1.0f;
    return out;
}

// Left-handed projection with NDC depth in [0, 1].
inline Mat4 PerspectiveFovLH(float fovYRadians, float aspect, float nearZ, float farZ) {
    const float yScale = 1.0f / std::tan(fovYRadians * 0.5f);
    const float xScale = yScale / (aspect > 0.0001f ? aspect : 1.0f);
    Mat4 out;
    out.m[0] = xScale;
    out.m[5] = yScale;
    out.m[10] = farZ / (farZ - nearZ);
    out.m[11] = 1.0f;
    out.m[14] = -nearZ * farZ / (farZ - nearZ);
    out.m[15] = 0.0f;
    return out;
}
// Left-handed orthographic projection with NDC depth in [0, 1].
inline Mat4 OrthographicOffCenterLH(float left, float right, float bottom, float top, float nearZ, float farZ) {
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
inline Mat4 NormalMatrix(const Mat4& world) {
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
    if (std::fabs(det) <= 1e-8f) return Mat4{};
    const float invDet = 1.0f / det;
    const float cof[3][3] = {
        { c00, c01, c02 },
        { c10, c11, c12 },
        { c20, c21, c22 }
    };
    Mat4 out;
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            out.m[c * 4 + r] = cof[r][c] * invDet;
        }
    }
    out.m[15] = 1.0f;
    return out;
}

inline Vec2 ProjectToScreen(const Mat4& viewProj, const Vec3& world,
                            float width, float height, Vec2& outNdc) {
    const float cx = viewProj.m[0] * world.x + viewProj.m[4] * world.y +
                     viewProj.m[8] * world.z + viewProj.m[12];
    const float cy = viewProj.m[1] * world.x + viewProj.m[5] * world.y +
                     viewProj.m[9] * world.z + viewProj.m[13];
    const float cw = viewProj.m[3] * world.x + viewProj.m[7] * world.y +
                     viewProj.m[11] * world.z + viewProj.m[15];
    if (cw <= 0.001f) return { 0.0f, 0.0f };
    outNdc = { cx / cw, cy / cw };
    return { (outNdc.x * 0.5f + 0.5f) * width, (1.0f - (outNdc.y * 0.5f + 0.5f)) * height };
}

} // namespace lightfeather
