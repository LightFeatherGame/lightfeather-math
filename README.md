# lightfeather-math
> **Версия 1.3.0** · [CHANGELOG](CHANGELOG.md) · [Лицензия MIT](LICENSE) · [Релизы](https://github.com/LightFeatherGame/lightfeather-math/releases)

[![Build](https://github.com/LightFeatherGame/lightfeather-math/actions/workflows/build.yml/badge.svg)](https://github.com/LightFeatherGame/lightfeather-math/actions/workflows/build.yml)

Header-only math library for LightFeather Engine.

## Что внутри

- Scalars: `Clamp`, `Saturate`, `Lerp`, `ApproxEqual`, `Abs`, `Sign`, `Step`, `SmoothStep`, `SmootherStep`, `Wrap`, `PingPong`, `Remap`, `MoveTowards`, `WrapAngle`, `DeltaAngle`, easing, `Radians`/`Degrees`, `kPi`/`kTau`.
- `Vec2`: arithmetic (включая покомпонентные `*`/`/`), `Dot`, `Length`/`LengthSq`, `Distance`, `Normalize`, `Lerp`, `Reflect`, `Rotate`, `Angle`/`FromAngle`, `PerpLeft`/`PerpRight`, `Min`/`Max`/`Clamp`/`Abs`.
- `Rect`: center-size AABB с `Contains`, `Intersects`, `Union`, `Intersection`, `FromMinMax`/`FromCenterSize`, edges и `Expanded`.
- `Vec3`: arithmetic, `Dot`/`Cross`, length/distance, `Lerp`, `Slerp`, `Min`/`Max`/`Clamp`, `Normalize`, `Reflect`, `Project`/`Reject`, `Angle`, `MoveTowards`.
- `Vec4`: arithmetic, `Dot`, `Length`, `Normalize`, `Lerp`, `Transform(Mat4, Vec4)`.
- `Mat4`: column-major transforms (`Translation`, `Scaling`, `RotationX/Y/Z`, `RotationYawPitchRoll`, `RotationAxis`, `BasisFromForward`), `LookAtLH`, `PerspectiveFovLH`, `OrthographicOffCenterLH`, `NormalMatrix`, `Determinant`, `Inverse`, `TransformPoint/Dir`, `Transpose`.
- `Quat`: `FromAxisAngle`, `FromYawPitchRoll`, `FromMat4`/`ToMat4`, `Rotate`, `Inverse`/`Conjugate`, `Lerp`/`Nlerp`/`Slerp` (правовинтовая система, совместимая с `RotationY`/`RotationZ`).
- Geometry: `AABB`, `Ray`, `Sphere`, `Plane`, `Frustum` (`FromMatrix`, containment, `IntersectRay`).
- Utilities: `ProjectToScreen`, `RandFloat`, `RandInt`, `RandVec2`, `RandVec3`, `RandUnitVec3`, `RandVec2InUnitCircle`, `FastInvSqrt`, `FastInvSqrtApprox`, `FastNormalize`.

## Производительность

Горячие функции принудительно инлайнятся и помечены `noexcept`/`constexpr`; на x86/x64 для `Mat4` и приближённого `rsqrt` используются SSE2-интринсики.

| Функция | Поведение |
| --- | --- |
| `Normalize` | точный `1/sqrt(lenSq)`, один reciprocal на вектор |
| `Normalize` + `-DLF_MATH_USE_FAST_NORMALIZE` | `rsqrtss` + шаг Ньютона (~1e-7) |
| `FastNormalize` | один `rsqrtss` (~3e-4, максимальная скорость) |
| `-DLF_MATH_NO_SSE2` | переносимый скалярный путь |

## Сборка тестов

```bash
cmake -S . -B build -DLIGHTFEATHER_MATH_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```
