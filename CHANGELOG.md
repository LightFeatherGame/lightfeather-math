# Changelog

All notable changes to this project are documented in this file.
Format based on [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/),
versioning follows [Semantic Versioning](https://semver.org/lang/ru/).

## [1.4.0] - 2026-12-26

### Added
- Scalar helpers: `Square`, `AlmostZero`.
- `Vec2`/`Vec3`: `ClampLength` and common direction constants (`kVec2Zero/One/UnitX/UnitY`, `kVec3Zero/One/UnitX/UnitY/UnitZ`).

### Changed
- CMake package version and `kMathVersion` updated to 1.4.0.

## [1.3.0] - 2026-12-26

### Added
- Scalar helpers: `Abs`, `Sign`, `Step`, `SmoothStep`, `SmootherStep`, `Wrap`, `PingPong`, `Remap`, `MoveTowards`, `WrapAngle`, `DeltaAngle`, easing (`EaseInQuad`, `EaseOutQuad`, `EaseInOutQuad`, `EaseInCubic`, `EaseOutCubic`, `EaseInOutCubic`, `EaseInOutSine`, `EaseOutBack`).
- `Vec2`: component-wise `*`/`/`, `Abs`, `Min`, `Max`, `Clamp`, `Saturate`, `ApproxEqual`, `Reflect`, `Rotate`, `Angle`, `FromAngle`, `MoveTowards`, `==`/`!=`.
- `Rect`: `MinCorner`, `MaxCorner`, `Size`, `Union`, `Intersection`, `==`/`!=`.
- `Vec3`: `Mul`, `Div`, `Abs`, `Saturate`, `ApproxEqual`, `Reflect`, `Project`, `Reject`, `Angle`, `Slerp`, `MoveTowards`, `==`/`!=`.
- `Vec4`: arithmetic, `Dot`, `Length`/`LengthSq`, `Abs`, `Min`/`Max`, `Lerp`, `Normalize`, `ApproxEqual`, `Xyz`, `Transform(Mat4, Vec4)`, `==`/`!=`.
- `Mat4`: `Determinant`, `Inverse`, `RotationAxis` (Rodrigues, right-hand).
- Quaternions (`Quat`): `Identity`, `Conjugate`, `Dot`, `Length`/`LengthSq`, `Normalize`, `Inverse`, `operator*`, `FromAxisAngle`, `FromYawPitchRoll`, `Rotate`, `ToMat4`, `FromMat4`, `Lerp`, `Nlerp`, `Slerp`, `ApproxEqual`, `==`/`!=`.
- Geometry: `AABB`, `Ray`, `Sphere`, `Plane`, `Frustum` with containment/intersection and ray cast helpers (`IntersectRay`), plus `Frustum::FromMatrix` for LH [0,1] depth.
- Random helpers: `RandVec2`, `RandVec3`, `RandVec2InUnitCircle`, `RandUnitVec3`.
- Extended unit tests covering all new APIs.

### Changed
- CMake package version and `kMathVersion` updated to 1.3.0.

## [1.2.0] - 2026-12-26

### Added
- Scalar helpers: `kPi`, `kTau`, `kDegToRad`, `kRadToDeg`, `Radians`, `Degrees`, `Saturate`, scalar `Lerp`, `ApproxEqual` and `Clamp(int, ...)`.
- `Vec2`: unary minus, `-=`, `*=`, `/`, `/=`, scalar-left multiply, `Dot`, `LengthSq`, `Distance`, `DistanceSq`, `Lerp`, `PerpLeft`, `PerpRight`, and epsilon-aware `Normalize`.
- `Rect`: `Left/Right/Top/Bottom`, `Area`, `IsEmpty`, `Contains` (point/rect), `Expanded`, `FromCenterSize`, `FromMinMax`.
- `Vec3`: `/`, `/=`, scalar-left multiply, `LengthSq`, `Distance`, `DistanceSq`, `Min`, `Max`, `Clamp`, and epsilon-aware `Normalize`.
- `Mat4`: `Identity()`, `ApproxEqual`, `Transpose()`, `RotationYawPitchRoll()`.
- Robust `BasisFromForward`/`LookAtLH` handling for degenerate up/forward vectors.
- Fast reciprocal square root helpers: `FastInvSqrtApprox` (single hardware `rsqrtss`, ~3e-4 error) and `FastInvSqrt` (with one Newton-Raphson step, ~1e-7 error), plus `FastNormalize(Vec2/Vec3)` using the fastest approximation.
- Compile-time switches: `LF_MATH_USE_FAST_NORMALIZE` (use Newton-Raphson rsqrt in `Normalize`), `LF_MATH_NO_SSE2` (portable scalar fallback).
- Standalone test target `lightfeather_math_test` and benchmark `lightfeather_math_bench` (`-DLIGHTFEATHER_MATH_BUILD_TESTS=ON`).

### Changed
- Hot-path functions are force-inlined (`__forceinline` / `always_inline`) and marked `noexcept`/`constexpr` where possible.
- `Normalize` uses a single inverse-sqrt multiply instead of `sqrt` plus component divisions; `DistanceSq` avoids temporaries; `operator/`, `/=` and `ProjectToScreen` multiply by reciprocal.
- `Mat4` is `alignas(16)`; `operator*` and `Transpose` use explicit SSE2 column operations on x86/x64 (auto-vectorizable scalar fallback elsewhere).
- CMake package version and `kMathVersion` updated to 1.2.0.

## [1.1.0] - 2026-12-25

### Added
- OrthographicOffCenterLH for left-handed orthographic projection (depth [0, 1]).

## [1.0.0] - 2026-12-24

### Добавлено
- Header-only математические примитивы для LightFeather Engine: `Vec2`, `Rect`, `Clamp`, `Length`, `Normalize`, пересечение AABB и вспомогательные функции рандома.
- CMake-цель `lightfeather_math` (INTERFACE) и публичные заголовки в `include/`.
- Релизные метаданные: `LICENSE` (MIT), `.gitattributes`, `CHANGELOG.md`, версия `1.0.0` в коде и CMake.

### Изменено
- Документация приведена к единому стилю экосистемы LightFeather Engine.
