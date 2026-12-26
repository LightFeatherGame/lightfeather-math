#include "lightfeather_math.h"

#include <cmath>
#include <iostream>
#include <random>

using namespace lightfeather;

namespace {

int g_failures = 0;

void Check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++g_failures;
    }
}

void CheckFloat(float actual, float expected, float epsilon, const char* message) {
    if (std::fabs(actual - expected) > epsilon) {
        std::cerr << "FAIL: " << message << " (actual=" << actual << " expected=" << expected << ")\n";
        ++g_failures;
    }
}

void CheckVec3(const Vec3& actual, const Vec3& expected, float epsilon, const char* message) {
    CheckFloat(actual.x, expected.x, epsilon, message);
    CheckFloat(actual.y, expected.y, epsilon, message);
    CheckFloat(actual.z, expected.z, epsilon, message);
}

void TestScalars() {
    Check(ApproxEqual(Clamp(-1.0f, 0.0f, 1.0f), 0.0f), "Clamp low");
    Check(ApproxEqual(Clamp(2.0f, 0.0f, 1.0f), 1.0f), "Clamp high");
    Check(ApproxEqual(Saturate(1.5f), 1.0f), "Saturate");
    Check(ApproxEqual(Lerp(2.0f, 6.0f, 0.25f), 3.0f), "Lerp scalar");
    Check(ApproxEqual(Degrees(kPi), 180.0f), "Degrees");
    Check(ApproxEqual(Radians(180.0f), kPi), "Radians");
}

void TestVec2() {
    const Vec2 a{ 3.0f, 4.0f };
    const Vec2 b{ 1.0f, 2.0f };
    Check(ApproxEqual(Length(a), 5.0f), "Vec2 length");
    Check(ApproxEqual(LengthSq(a), 25.0f), "Vec2 length sq");
    Check(ApproxEqual(Dot(a, b), 11.0f), "Vec2 dot");
    const Vec2 n = Normalize(a);
    CheckFloat(n.x, 0.6f, 1e-5f, "Vec2 normalize x");
    CheckFloat(n.y, 0.8f, 1e-5f, "Vec2 normalize y");
    Check(ApproxEqual(Length(Normalize(Vec2{})), 0.0f), "Vec2 normalize zero");
    const Vec2 l = Lerp(Vec2{ 0.0f, 0.0f }, Vec2{ 10.0f, -2.0f }, 0.5f);
    CheckFloat(l.x, 5.0f, 1e-5f, "Vec2 lerp x");
    CheckFloat(l.y, -1.0f, 1e-5f, "Vec2 lerp y");
    Check(ApproxEqual(Distance(Vec2{ 0.0f, 0.0f }, Vec2{ 0.0f, 5.0f }), 5.0f), "Vec2 distance");
    const Vec2 p = PerpLeft(Vec2{ 1.0f, 0.0f });
    CheckFloat(p.x, 0.0f, 1e-5f, "PerpLeft x");
    CheckFloat(p.y, 1.0f, 1e-5f, "PerpLeft y");
}

void TestRect() {
    const Rect r = Rect::FromMinMax(10.0f, 20.0f, 30.0f, 60.0f);
    CheckFloat(r.x, 20.0f, 1e-5f, "Rect center x");
    CheckFloat(r.y, 40.0f, 1e-5f, "Rect center y");
    CheckFloat(r.w, 20.0f, 1e-5f, "Rect width");
    CheckFloat(r.h, 40.0f, 1e-5f, "Rect height");
    Check(r.Contains(Vec2{ 20.0f, 40.0f }), "Rect contains center");
    Check(!r.Contains(Vec2{ 100.0f, 0.0f }), "Rect excludes point");
    Check(r.Contains(Rect::FromCenterSize(20.0f, 40.0f, 10.0f, 10.0f)), "Rect contains rect");
    Check(Intersects(r, Rect::FromMinMax(25.0f, 30.0f, 50.0f, 80.0f)), "Rects intersect");
    Check(!Intersects(r, Rect::FromMinMax(31.0f, 20.0f, 40.0f, 60.0f)), "Rects do not intersect");
    CheckFloat(r.Expanded(2.0f).w, 24.0f, 1e-5f, "Rect expanded width");
}

void TestVec3() {
    const Vec3 a{ 1.0f, 2.0f, 3.0f };
    const Vec3 b{ 4.0f, 5.0f, 6.0f };
    CheckFloat(Dot(a, b), 32.0f, 1e-5f, "Vec3 dot");
    const Vec3 c = Cross(Vec3{ 1.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 1.0f, 0.0f });
    CheckVec3(c, Vec3{ 0.0f, 0.0f, 1.0f }, 1e-5f, "Vec3 cross");
    CheckFloat(LengthSq(Vec3{ 2.0f, 3.0f, 6.0f }), 49.0f, 1e-5f, "Vec3 length sq");
    CheckFloat(Distance(Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 0.0f, 5.0f }), 5.0f, 1e-5f, "Vec3 distance");
    CheckVec3(Lerp(a, b, 0.5f), Vec3{ 2.5f, 3.5f, 4.5f }, 1e-5f, "Vec3 lerp");
    CheckVec3(Min(a, b), a, 1e-5f, "Vec3 min");
    CheckVec3(Max(a, b), b, 1e-5f, "Vec3 max");
    CheckVec3(Clamp(Vec3{ -1.0f, 2.0f, 9.0f }, Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 1.0f, 1.0f, 1.0f }),
              Vec3{ 0.0f, 1.0f, 1.0f }, 1e-5f, "Vec3 clamp");
}

void TestMatrix() {
    const Mat4 id = Mat4::Identity();
    const Vec3 p{ 2.0f, 3.0f, 4.0f };
    CheckVec3(TransformPoint(id, p), p, 1e-5f, "identity transform point");
    CheckVec3(TransformDir(id, p), p, 1e-5f, "identity transform dir");

    const Mat4 t = Translation(Vec3{ 10.0f, -2.0f, 5.0f });
    CheckVec3(TransformPoint(t, Vec3{ 1.0f, 2.0f, 3.0f }), Vec3{ 11.0f, 0.0f, 8.0f }, 1e-5f, "translation");

    const Mat4 s = Scaling(2.0f, 3.0f, 4.0f);
    CheckVec3(TransformPoint(s, Vec3{ 1.0f, 1.0f, 1.0f }), Vec3{ 2.0f, 3.0f, 4.0f }, 1e-5f, "scaling");

    const Mat4 ry = RotationY(Radians(90.0f));
    CheckVec3(TransformDir(ry, Vec3{ 0.0f, 0.0f, 1.0f }), Vec3{ 1.0f, 0.0f, 0.0f }, 1e-3f, "rotation Y");

    const Mat4 rx = RotationX(Radians(90.0f));
    CheckVec3(TransformDir(rx, Vec3{ 0.0f, 0.0f, 1.0f }), Vec3{ 0.0f, 1.0f, 0.0f }, 1e-3f, "rotation X");

    const Mat4 tr = t * ry;
    Check(ApproxEqual(tr, t * ry), "matrix equality");

    const Mat4 view = LookAtLH(Vec3{ 0.0f, 0.0f, -5.0f }, Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 1.0f, 0.0f });
    const Vec3 viewPos = TransformPoint(view, Vec3{ 0.0f, 0.0f, 0.0f });
    CheckFloat(viewPos.z, 5.0f, 1e-4f, "LookAtLH forward depth");

    const Mat4 proj = PerspectiveFovLH(Radians(90.0f), 1.0f, 1.0f, 100.0f);
    Check(proj.m[11] == 1.0f, "perspective w row");
    Check(std::fabs(proj.m[15]) < 1e-5f, "perspective no translation w");

    const Mat4 ortho = OrthographicOffCenterLH(-2.0f, 2.0f, -1.0f, 1.0f, 0.0f, 10.0f);
    CheckFloat(TransformPoint(ortho, Vec3{ 2.0f, 1.0f, 10.0f }).x, 1.0f, 1e-5f, "ortho right");
    CheckFloat(TransformPoint(ortho, Vec3{ -2.0f, -1.0f, 0.0f }).y, -1.0f, 1e-5f, "ortho bottom");
    CheckFloat(TransformPoint(ortho, Vec3{ 0.0f, 0.0f, 10.0f }).z, 1.0f, 1e-5f, "ortho far depth");

    const Mat4 n = NormalMatrix(Scaling(2.0f, 1.0f, 1.0f));
    CheckFloat(n.m[0], 0.5f, 1e-4f, "normal matrix inverse scale x");
    CheckFloat(n.m[5], 1.0f, 1e-4f, "normal matrix inverse scale y");

    const Mat4 basis = BasisFromForward(Vec3{ 0.0f, 0.0f, 2.0f }, Vec3{ 0.0f, 1.0f, 0.0f });
    CheckVec3(TransformDir(basis, Vec3{ 0.0f, 0.0f, 1.0f }), Vec3{ 0.0f, 0.0f, 1.0f }, 1e-4f, "basis forward");

    const Mat4 deg = NormalMatrix(Mat4{});
    // zero matrix returns identity fallback
    (void)deg;
}

void TestProjection() {
    const Mat4 view = LookAtLH(Vec3{ 0.0f, 0.0f, -10.0f }, Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 1.0f, 0.0f });
    const Mat4 proj = PerspectiveFovLH(Radians(90.0f), 1.0f, 0.1f, 100.0f);
    const Mat4 vp = proj * view;
    Vec2 ndc{};
    const Vec2 screen = ProjectToScreen(vp, Vec3{ 0.0f, 0.0f, 0.0f }, 800.0f, 600.0f, ndc);
    CheckFloat(screen.x, 400.0f, 1.0f, "project center x");
    CheckFloat(screen.y, 300.0f, 1.0f, "project center y");
    CheckFloat(ndc.x, 0.0f, 1e-3f, "project ndc x");
    CheckFloat(ndc.y, 0.0f, 1e-3f, "project ndc y");
}

void TestSimdAndFastMath() {
    const Mat4 a = RotationYawPitchRoll(0.4f, -0.3f, 0.7f);
    const Mat4 t = Transpose(a);
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            CheckFloat(t.m[c * 4 + r], a.m[r * 4 + c], 1e-5f, "Transpose element");
        }
    }
    Check(ApproxEqual(Transpose(t), a, 1e-5f), "double transpose returns original");

    const Vec3 x{ 1.0f, 2.0f, -3.0f };
    const Vec3 y{ -2.0f, 0.5f, 4.0f };
    CheckFloat(Dot(x, y), -13.0f, 1e-4f, "Dot SSE/scalar");
    const Vec3 cross = Cross(x, y);
    CheckVec3(cross, Vec3{ 9.5f, 2.0f, 4.5f }, 1e-4f, "Cross SSE/scalar");

    for (float s : { 0.01f, 1.0f, 42.0f, 10000.0f }) {
        const float expected = 1.0f / std::sqrt(s);
        CheckFloat(FastInvSqrt(s), expected, 2e-6f * expected, "FastInvSqrt accuracy");
        CheckFloat(FastInvSqrtApprox(s), expected, 4e-4f * expected, "FastInvSqrtApprox accuracy");
    }
    const Vec3 n = FastNormalize(Vec3{ 3.0f, 4.0f, 0.0f });
    CheckVec3(n, Vec3{ 0.6f, 0.8f, 0.0f }, 5e-4f, "FastNormalize Vec3");
    const Vec2 n2 = FastNormalize(Vec2{ 3.0f, 4.0f });
    CheckFloat(n2.x, 0.6f, 5e-4f, "FastNormalize Vec2 x");
    CheckFloat(n2.y, 0.8f, 5e-4f, "FastNormalize Vec2 y");
    CheckVec3(FastNormalize(Vec3{}), Vec3{}, 1e-6f, "FastNormalize zero");
}

void TestRandom() {
    std::mt19937 rng(12345u);
    for (int i = 0; i < 100; ++i) {
        const float f = RandFloat(rng, -2.0f, 3.0f);
        Check(f >= -2.0f && f <= 3.0f, "RandFloat range");
        const int v = RandInt(rng, 4, 9);
        Check(v >= 4 && v <= 9, "RandInt range");
        const Vec2 rv = RandVec2(rng, { -1.0f, 2.0f }, { 3.0f, 4.0f });
        Check(rv.x >= -1.0f && rv.x <= 3.0f && rv.y >= 2.0f && rv.y <= 4.0f, "RandVec2 range");
        const Vec3 rv3 = RandVec3(rng, { -1.0f, -2.0f, -3.0f }, { 1.0f, 2.0f, 3.0f });
        Check(rv3.x >= -1.0f && rv3.x <= 1.0f && rv3.y >= -2.0f && rv3.y <= 2.0f &&
              rv3.z >= -3.0f && rv3.z <= 3.0f, "RandVec3 range");
        CheckFloat(Length(RandUnitVec3(rng)), 1.0f, 1e-4f, "RandUnitVec3 length");
        Check(LengthSq(RandVec2InUnitCircle(rng)) <= 1.0f, "RandVec2InUnitCircle bounds");
    }
}

void TestScalarHelpers() {
    CheckFloat(Abs(-3.5f), 3.5f, 1e-6f, "Abs float");
    Check(Abs(-7) == 7, "Abs int");
    CheckFloat(Sign(-2.0f), -1.0f, 1e-6f, "Sign negative");
    CheckFloat(Sign(0.0f), 0.0f, 1e-6f, "Sign zero");
    CheckFloat(Sign(4.0f), 1.0f, 1e-6f, "Sign positive");
    CheckFloat(Step(1.0f, 0.5f), 0.0f, 1e-6f, "Step below");
    CheckFloat(Step(1.0f, 1.5f), 1.0f, 1e-6f, "Step above");
    CheckFloat(SmoothStep(0.0f, 10.0f, 5.0f), 0.5f, 1e-5f, "SmoothStep midpoint");
    CheckFloat(SmoothStep(0.0f, 10.0f, -1.0f), 0.0f, 1e-5f, "SmoothStep clamp low");
    CheckFloat(SmoothStep(0.0f, 10.0f, 11.0f), 1.0f, 1e-5f, "SmoothStep clamp high");
    CheckFloat(SmootherStep(0.0f, 10.0f, 5.0f), 0.5f, 1e-5f, "SmootherStep midpoint");
    CheckFloat(Wrap(7.0f, 0.0f, 5.0f), 2.0f, 1e-5f, "Wrap positive");
    CheckFloat(Wrap(-1.0f, 0.0f, 5.0f), 4.0f, 1e-5f, "Wrap negative");
    CheckFloat(PingPong(7.0f, 5.0f), 3.0f, 1e-5f, "PingPong");
    CheckFloat(Remap(5.0f, 0.0f, 10.0f, 100.0f, 200.0f), 150.0f, 1e-5f, "Remap");
    CheckFloat(MoveTowards(10.0f, 4.0f, 2.0f), 8.0f, 1e-5f, "MoveTowards limited");
    CheckFloat(MoveTowards(10.0f, 4.0f, 10.0f), 4.0f, 1e-5f, "MoveTowards reaches target");
    CheckFloat(DeltaAngle(Radians(170.0f), Radians(-170.0f)), Radians(20.0f), 1e-4f, "DeltaAngle shortest path");
    CheckFloat(EaseInQuad(0.5f), 0.25f, 1e-5f, "EaseInQuad");
    CheckFloat(EaseOutQuad(0.5f), 0.75f, 1e-5f, "EaseOutQuad");
    CheckFloat(EaseInOutQuad(0.5f), 0.5f, 1e-5f, "EaseInOutQuad");
    CheckFloat(EaseInCubic(0.5f), 0.125f, 1e-5f, "EaseInCubic");
    CheckFloat(EaseOutCubic(0.5f), 0.875f, 1e-5f, "EaseOutCubic");
    CheckFloat(EaseInOutCubic(0.5f), 0.5f, 1e-5f, "EaseInOutCubic");
    CheckFloat(EaseInOutSine(0.5f), 0.5f, 1e-5f, "EaseInOutSine");
    CheckFloat(EaseOutBack(1.0f), 1.0f, 1e-5f, "EaseOutBack end");
}

void TestVec2Extras() {
    Check(Abs(Vec2{ -2.0f, 3.0f }) == Vec2{ 2.0f, 3.0f }, "Vec2 Abs");
    Check(Min(Vec2{ 1.0f, 5.0f }, Vec2{ 3.0f, 2.0f }) == Vec2{ 1.0f, 2.0f }, "Vec2 Min");
    Check(Max(Vec2{ 1.0f, 5.0f }, Vec2{ 3.0f, 2.0f }) == Vec2{ 3.0f, 5.0f }, "Vec2 Max");
    Check(Saturate(Vec2{ -1.0f, 2.0f }) == Vec2{ 0.0f, 1.0f }, "Vec2 Saturate");
    Check(Vec2{ 2.0f, 3.0f } * Vec2{ 4.0f, 5.0f } == Vec2{ 8.0f, 15.0f }, "Vec2 component mul");
    Check(ApproxEqual(Reflect(Vec2{ 1.0f, -1.0f }, Vec2{ 0.0f, 1.0f }), Vec2{ 1.0f, 1.0f }), "Vec2 Reflect");
    CheckVec3({ Rotate(Vec2{ 1.0f, 0.0f }, kPi * 0.5f).x, Rotate(Vec2{ 1.0f, 0.0f }, kPi * 0.5f).y, 0.0f },
              Vec3{ 0.0f, 1.0f, 0.0f }, 1e-5f, "Vec2 Rotate 90");
    CheckFloat(Angle(FromAngle(Radians(45.0f))), Radians(45.0f), 1e-5f, "Vec2 Angle/FromAngle");
    Check(ApproxEqual(MoveTowards(Vec2{ 0.0f, 0.0f }, Vec2{ 3.0f, 4.0f }, 2.0f), Vec2{ 1.2f, 1.6f }),
          "Vec2 MoveTowards");

    const Rect a = Rect::FromMinMax(0.0f, 0.0f, 10.0f, 10.0f);
    const Rect b = Rect::FromMinMax(5.0f, 5.0f, 15.0f, 15.0f);
    Check(Rect::Union(a, b) == Rect::FromMinMax(0.0f, 0.0f, 15.0f, 15.0f), "Rect Union");
    Check(Intersection(a, b) == Rect::FromMinMax(5.0f, 5.0f, 10.0f, 10.0f), "Rect Intersection");
    Check(Intersection(a, Rect::FromMinMax(20.0f, 20.0f, 30.0f, 30.0f)).IsEmpty(), "Rect disjoint intersection");
    Check(a.MinCorner() == Vec2{ 0.0f, 0.0f } && a.MaxCorner() == Vec2{ 10.0f, 10.0f }, "Rect corners");
}

void TestVec3Extras() {
    Check(Mul(Vec3{ 2.0f, 3.0f, 4.0f }, Vec3{ 5.0f, 6.0f, 7.0f }) == Vec3{ 10.0f, 18.0f, 28.0f }, "Vec3 Mul");
    Check(Abs(Vec3{ -1.0f, 2.0f, -3.0f }) == Vec3{ 1.0f, 2.0f, 3.0f }, "Vec3 Abs");
    Check(Saturate(Vec3{ -1.0f, 0.5f, 2.0f }) == Vec3{ 0.0f, 0.5f, 1.0f }, "Vec3 Saturate");
    CheckVec3(Reflect(Vec3{ 1.0f, -1.0f, 0.0f }, Vec3{ 0.0f, 1.0f, 0.0f }),
              Vec3{ 1.0f, 1.0f, 0.0f }, 1e-5f, "Vec3 Reflect");
    CheckVec3(Project(Vec3{ 3.0f, 4.0f, 5.0f }, Vec3{ 0.0f, 1.0f, 0.0f }),
              Vec3{ 0.0f, 4.0f, 0.0f }, 1e-5f, "Vec3 Project");
    CheckVec3(Reject(Vec3{ 3.0f, 4.0f, 5.0f }, Vec3{ 0.0f, 1.0f, 0.0f }),
              Vec3{ 3.0f, 0.0f, 5.0f }, 1e-5f, "Vec3 Reject");
    CheckFloat(Angle(Vec3{ 1.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 1.0f, 0.0f }), kPi * 0.5f, 1e-5f, "Vec3 Angle");
    CheckVec3(Slerp(Vec3{ 1.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 1.0f, 0.0f }, 0.5f),
              Vec3{ std::sqrt(0.5f), std::sqrt(0.5f), 0.0f }, 1e-4f, "Vec3 Slerp");
    CheckVec3(MoveTowards(Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 3.0f, 4.0f, 0.0f }, 2.5f),
              Vec3{ 1.5f, 2.0f, 0.0f }, 1e-4f, "Vec3 MoveTowards");
    Check(ApproxEqual(Vec4{ 1.0f, 2.0f, 3.0f, 4.0f } + Vec4{ 4.0f, 3.0f, 2.0f, 1.0f },
                      Vec4{ 5.0f, 5.0f, 5.0f, 5.0f }), "Vec4 addition");
    CheckFloat(Dot(Vec4{ 1.0f, 2.0f, 3.0f, 4.0f }, Vec4{ 1.0f, 1.0f, 1.0f, 1.0f }), 10.0f, 1e-5f, "Vec4 dot");
    CheckFloat(Length(Normalize(Vec4{ 3.0f, 4.0f, 0.0f, 0.0f })), 1.0f, 1e-5f, "Vec4 normalize");
}

void TestMat4Extras() {
    const Mat4 m = Translation(Vec3{ 3.0f, -2.0f, 7.0f }) *
                   RotationYawPitchRoll(0.5f, -0.3f, 0.2f) *
                   Scaling(2.0f, 3.0f, 4.0f);
    CheckFloat(Determinant(m), 24.0f, 1e-3f, "Mat4 determinant");
    Check(ApproxEqual(Inverse(m) * m, Mat4::Identity(), 1e-3f), "Mat4 inverse times original");
    Check(ApproxEqual(m * Inverse(m), Mat4::Identity(), 1e-3f), "Mat4 original times inverse");
    Check(ApproxEqual(Inverse(Mat4{}), Mat4::Identity(), 1e-6f), "Mat4 singular inverse");

    const Vec4 v{ 1.0f, 2.0f, 3.0f, 1.0f };
    CheckVec3(Transform(m, v).Xyz(), TransformPoint(m, v.Xyz()), 1e-4f, "Transform Vec4 matches TransformPoint");
    CheckFloat(Transform(m, v).w, 1.0f, 1e-5f, "Transform Vec4 affine w");

    const Mat4 ry = RotationAxis({ 0.0f, 1.0f, 0.0f }, Radians(90.0f));
    const Mat4 rz = RotationAxis({ 0.0f, 0.0f, 1.0f }, Radians(90.0f));
    Check(ApproxEqual(ry, RotationY(Radians(90.0f)), 1e-4f), "RotationAxis Y matches RotationY");
    Check(ApproxEqual(rz, RotationZ(Radians(90.0f)), 1e-4f), "RotationAxis Z matches RotationZ");
    CheckVec3(TransformDir(RotationAxis({ 1.0f, 0.0f, 0.0f }, Radians(90.0f)), Vec3{ 0.0f, 0.0f, 1.0f }),
              Vec3{ 0.0f, -1.0f, 0.0f }, 1e-4f, "RotationAxis X is right-hand");
}

void TestQuat() {
    Check(ApproxEqual(Quat::Identity(), Quat{ 0.0f, 0.0f, 0.0f, 1.0f }), "Quat identity");
    const Quat q = FromAxisAngle({ 0.0f, 1.0f, 0.0f }, Radians(90.0f));
    CheckVec3(Rotate(q, Vec3{ 0.0f, 0.0f, 1.0f }), Vec3{ 1.0f, 0.0f, 0.0f }, 1e-4f, "Quat rotate +Z around Y");
    Check(ApproxEqual(ToMat4(q), RotationY(Radians(90.0f)), 1e-4f), "ToMat4 matches RotationY");
    Check(ApproxEqual(FromMat4(ToMat4(q)), q, 1e-4f) ||
          ApproxEqual(FromMat4(ToMat4(q)), Quat{ -q.x, -q.y, -q.z, -q.w }, 1e-4f),
          "FromMat4 round-trip (q == -q)");
    Check(ApproxEqual(q * Inverse(q), Quat::Identity(), 1e-5f), "Quat times inverse");
    CheckVec3(Rotate(Inverse(q), Rotate(q, Vec3{ 2.0f, 3.0f, 4.0f })),
              Vec3{ 2.0f, 3.0f, 4.0f }, 1e-4f, "Quat inverse rotation");

    const Mat4 rotMat = RotationYawPitchRoll(0.5f, -0.3f, 0.2f);
    const Quat rotQuat = FromYawPitchRoll(0.5f, -0.3f, 0.2f);
    Check(ApproxEqual(ToMat4(rotQuat), rotMat, 1e-4f), "FromYawPitchRoll matches RotationYawPitchRoll");
    const Vec3 p{ 1.0f, 2.0f, 3.0f };
    CheckVec3(Rotate(rotQuat, p), TransformDir(rotMat, p), 1e-4f, "Quat rotation matches Mat4");

    const Quat q2 = FromAxisAngle({ 1.0f, 0.0f, 0.0f }, Radians(60.0f));
    CheckVec3(Rotate(Slerp(q, q2, 0.5f), p), Rotate(Nlerp(q, q2, 0.5f), p), 1e-3f,
              "Slerp/Nlerp midpoint rotation");
    CheckFloat(Length(Slerp(q, q2, 0.3f)), 1.0f, 1e-5f, "Slerp unit length");
}

void TestV14Helpers() {
    Check(ApproxEqual(Square(-3.0f), 9.0f), "Square");
    Check(AlmostZero(0.0f), "AlmostZero zero");
    Check(AlmostZero(1e-7f), "AlmostZero tiny");
    Check(!AlmostZero(0.01f), "AlmostZero rejects large");

    const Vec2 clamped2 = ClampLength(Vec2{ 3.0f, 4.0f }, 2.5f);
    Check(ApproxEqual(Length(clamped2), 2.5f), "ClampLength Vec2 magnitude");
    Check(ApproxEqual(clamped2.x, 1.5f) && ApproxEqual(clamped2.y, 2.0f), "ClampLength Vec2 direction");
    Check(ApproxEqual(ClampLength(Vec2{ 1.0f, 0.0f }, 5.0f).x, 1.0f), "ClampLength Vec2 no-op");

    const Vec3 clamped3 = ClampLength(Vec3{ 0.0f, 6.0f, 8.0f }, 5.0f);
    Check(ApproxEqual(Length(clamped3), 5.0f), "ClampLength Vec3 magnitude");
    Check(ApproxEqual(clamped3.y, 3.0f) && ApproxEqual(clamped3.z, 4.0f), "ClampLength Vec3 direction");

    Check(ApproxEqual(kVec2Zero.x, 0.0f) && ApproxEqual(kVec2One.x, 1.0f), "Vec2 constants");
    Check(ApproxEqual(kVec2UnitX.x, 1.0f) && ApproxEqual(kVec2UnitY.y, 1.0f), "Vec2 unit constants");
    Check(ApproxEqual(kVec3UnitX.x, 1.0f) && ApproxEqual(kVec3UnitY.y, 1.0f) && ApproxEqual(kVec3UnitZ.z, 1.0f), "Vec3 unit constants");
}

void TestGeometry() {
    const AABB box = AABB::FromCenterSize(Vec3{ 1.0f, 2.0f, 3.0f }, Vec3{ 4.0f, 6.0f, 8.0f });
    CheckVec3(box.min, Vec3{ -1.0f, -1.0f, -1.0f }, 1e-5f, "AABB min");
    CheckVec3(box.max, Vec3{ 3.0f, 5.0f, 7.0f }, 1e-5f, "AABB max");
    CheckFloat(box.Volume(), 4.0f * 6.0f * 8.0f, 1e-4f, "AABB volume");
    CheckFloat(box.SurfaceArea(), 2.0f * (24.0f + 48.0f + 32.0f), 1e-4f, "AABB surface area");
    Check(box.Contains(Vec3{ 0.0f, 0.0f, 0.0f }), "AABB contains point");
    Check(!box.Contains(Vec3{ 10.0f, 0.0f, 0.0f }), "AABB excludes point");
    CheckVec3(box.ClosestPoint(Vec3{ 10.0f, 0.0f, 0.0f }), Vec3{ 3.0f, 0.0f, 0.0f }, 1e-5f, "AABB closest point");
    Check(AABB::Empty().IsEmpty(), "AABB Empty is empty");
    Check(AABB::Union(AABB::Empty(), box) == box, "AABB union with empty");
    Check(box.Expanded(1.0f).Contains(box.max + Vec3{ 1.0f, 1.0f, 1.0f }), "AABB expanded");
    Check(Intersects(box, AABB::FromCenterSize(Vec3{ 3.0f, 5.0f, 7.0f }, Vec3{ 2.0f, 2.0f, 2.0f })), "AABB intersects");

    float t = -1.0f;
    const Ray ray{ Vec3{ -10.0f, 2.0f, 3.0f }, Vec3{ 1.0f, 0.0f, 0.0f } };
    Check(IntersectRay(box, ray, t), "Ray hits AABB");
    CheckFloat(t, 9.0f, 1e-4f, "Ray AABB entry t");
    CheckVec3(ray.At(t), Vec3{ -1.0f, 2.0f, 3.0f }, 1e-4f, "Ray At");
    Check(!IntersectRay(box, Ray{ Vec3{ -10.0f, 20.0f, 3.0f }, Vec3{ 1.0f, 0.0f, 0.0f } }, t),
          "Ray misses AABB");
    Check(IntersectRay(box, Ray{ box.Center(), Vec3{ 0.0f, 1.0f, 0.0f } }, t) && t == 0.0f,
          "Ray origin inside AABB");

    const Sphere sphere{ Vec3{ 0.0f, 0.0f, 0.0f }, 2.0f };
    Check(sphere.Contains(Vec3{ 1.0f, 1.0f, 0.0f }), "Sphere contains");
    Check(Intersects(sphere, Sphere{ Vec3{ 3.0f, 0.0f, 0.0f }, 2.0f }), "Sphere intersects sphere");
    Check(Intersects(sphere, AABB::FromCenterSize(Vec3{ 3.0f, 0.0f, 0.0f }, Vec3{ 2.0f, 2.0f, 2.0f })),
          "Sphere intersects AABB");
    Check(IntersectRay(sphere, Ray{ Vec3{ -5.0f, 0.0f, 0.0f }, Vec3{ 1.0f, 0.0f, 0.0f } }, t), "Ray hits sphere");
    CheckFloat(t, 3.0f, 1e-4f, "Ray sphere entry t");
    Check(!IntersectRay(sphere, Ray{ Vec3{ -5.0f, 3.0f, 0.0f }, Vec3{ 1.0f, 0.0f, 0.0f } }, t),
          "Ray misses sphere");

    const Plane plane = Plane::FromPointNormal(Vec3{ 0.0f, 0.0f, 5.0f }, Vec3{ 0.0f, 0.0f, 1.0f });
    CheckFloat(plane.Distance(Vec3{ 0.0f, 0.0f, 7.0f }), 2.0f, 1e-5f, "Plane distance");
    Check(IntersectRay(plane, Ray{ Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 0.0f, 1.0f } }, t), "Ray hits plane");
    CheckFloat(t, 5.0f, 1e-5f, "Ray plane t");
    Check(!IntersectRay(plane, Ray{ Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 0.0f, -1.0f } }, t),
          "Ray behind plane");

    const Mat4 view = LookAtLH(Vec3{ 0.0f, 0.0f, -10.0f }, Vec3{ 0.0f, 0.0f, 0.0f }, Vec3{ 0.0f, 1.0f, 0.0f });
    const Mat4 proj = PerspectiveFovLH(Radians(90.0f), 1.0f, 1.0f, 100.0f);
    const Frustum frustum = Frustum::FromMatrix(proj * view);
    Check(frustum.Contains(Vec3{ 0.0f, 0.0f, 0.0f }), "Frustum contains center");
    Check(frustum.Contains(Vec3{ 0.0f, 0.0f, 40.0f }), "Frustum contains forward point");
    Check(!frustum.Contains(Vec3{ 0.0f, 0.0f, -15.0f }), "Frustum excludes behind camera");
    Check(!frustum.Contains(Vec3{ 0.0f, 0.0f, 200.0f }), "Frustum excludes beyond far");
    Check(!frustum.Contains(Vec3{ 100.0f, 0.0f, 0.0f }), "Frustum excludes off-screen");
    Check(frustum.Intersects(Sphere{ Vec3{ 0.0f, 0.0f, 0.0f }, 1.0f }), "Frustum intersects sphere");
    Check(!frustum.Intersects(Sphere{ Vec3{ 0.0f, 0.0f, -50.0f }, 1.0f }), "Frustum rejects far behind sphere");
    Check(frustum.Intersects(AABB::FromCenterSize(Vec3{ 0.0f, 0.0f, 10.0f }, Vec3{ 2.0f, 2.0f, 2.0f })),
          "Frustum intersects AABB");
    Check(!frustum.Intersects(AABB::FromCenterSize(Vec3{ 0.0f, 0.0f, -50.0f }, Vec3{ 2.0f, 2.0f, 2.0f })),
          "Frustum rejects AABB behind camera");
}

} // namespace

int main() {
    TestScalars();
    TestVec2();
    TestRect();
    TestVec3();
    TestMatrix();
    TestProjection();
    TestSimdAndFastMath();
    TestScalarHelpers();
    TestVec2Extras();
    TestVec3Extras();
    TestMat4Extras();
    TestQuat();
    TestGeometry();
    TestRandom();
    TestV14Helpers();
    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "lightfeather_math_test: all checks passed\n";
    return 0;
}
