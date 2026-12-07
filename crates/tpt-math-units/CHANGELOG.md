# Changelog

All notable changes to this crate are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed (breaking)

- `q` module re-exports now name the `f64` quantity types from `uom::si::f64`
  (`q::Length` is `Length<f64>`-backed, as the module documentation says). They
  previously re-exported the generic `uom::si` types, which needed explicit
  dimension, unit and storage parameters. Code that wrote those parameters must
  drop them, or use `uom::si::*` directly.

## [0.1.0]

### Added

- Initial workspace release.
- Compile-time dimensional analysis through a thin wrapper over `uom`. Unit
  mismatches, such as adding a `Mass` to a `Length`, are compile errors.
- `#![no_std]` crate. `uom` is built with `default-features = false` and the
  `si`, `f32`, `f64` and `autoconvert` features, so a `default-features = false`
  build of this crate is `no_std`.
- Full `uom` re-export as `tpt_math_units::uom`, plus a `si` module re-exporting
  `uom::si`.
- `q` module re-exporting eight `uom` quantity types: `Area`, `Length`, `Mass`,
  `Ratio`, `ThermodynamicTemperature`, `Time`, `Velocity` and `Volume`.
- `prelude` module that brings the `f64`-backed SI quantities and unit markers
  into scope (`uom::si::f64::*`).
- Features: `std` (default, enables `num-traits/std`; does not enable `uom`'s
  `std`) and `alloc` (a marker feature with no dependencies).
- Unit tests for compile-time dimension checks and kilometre-to-metre
  conversion, plus a doc example converting 3 km in 90 s to 120 km/h.
