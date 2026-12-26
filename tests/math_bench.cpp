#include "lightfeather_math.h"

#include <chrono>
#include <cstdint>
#include <iostream>

using namespace lightfeather;

namespace {

volatile float g_sink = 0.0f;

template <typename Fn>
double RunMs(Fn&& fn, int iters) {
    const auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) fn(i);
    const auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

int main() {
    constexpr int N = 2000000;
    Vec3 v{ 1.0f, 2.0f, 3.0f };
    Mat4 m = RotationYawPitchRoll(0.3f, 0.1f, -0.2f);
    Mat4 proj = PerspectiveFovLH(Radians(75.0f), 16.0f / 9.0f, 0.1f, 500.0f);
    Mat4 view = LookAtLH(Vec3{ 0, 3, -5 }, Vec3{ 0, 1, 0 }, Vec3{ 0, 1, 0 });
    Mat4 vp = proj * view;

    const double normMs = RunMs([&](int i) {
        v.x += 0.0001f * (float)(i & 1);
        const Vec3 n = Normalize(v);
        g_sink += n.x + n.y + n.z;
    }, N);

    const double fastNormMs = RunMs([&](int i) {
        v.x += 0.0001f * (float)(i & 1);
        const Vec3 n = FastNormalize(v);
        g_sink += n.x + n.y + n.z;
    }, N);

    const double transformMs = RunMs([&](int i) {
        const Vec3 p = TransformPoint(m, Vec3{ (float)i * 0.001f, 1.0f, 2.0f });
        g_sink += p.x + p.y + p.z;
    }, N);

    const double mulMs = RunMs([&](int i) {
        Mat4 r = m * vp;
        g_sink += r.m[i & 15];
    }, N / 2);

    const double projectMs = RunMs([&](int i) {
        Vec2 ndc;
        const Vec2 s = ProjectToScreen(vp, Vec3{ (float)(i % 100) * 0.1f, 0.0f, 5.0f }, 1920.0f, 1080.0f, ndc);
        g_sink += s.x + ndc.y;
    }, N);

    std::cout << "Normalize:      " << normMs << " ms / " << N << "\n";
    std::cout << "FastNormalize:  " << fastNormMs << " ms / " << N << "\n";
    std::cout << "TransformPoint: " << transformMs << " ms / " << N << "\n";
    std::cout << "Mat4 multiply:  " << mulMs << " ms / " << (N / 2) << "\n";
    std::cout << "ProjectToScreen:" << projectMs << " ms / " << N << "\n";
    std::cout << "sink=" << g_sink << "\n";
    return 0;
}
