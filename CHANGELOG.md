# Changelog

All notable changes to this project are documented in this file.
Format based on [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/),
versioning follows [Semantic Versioning](https://semver.org/lang/ru/).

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
