# Changelog

All notable changes to this crate are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-08

### Added

- `Decimal`: base-10 fixed-point number (`i128` mantissa, scale up to 18) in
  normal form, with `new`, `parse`, `from_int`, `mantissa`, `scale`, `is_zero`,
  `is_negative`, `abs`, `ZERO`.
- Exact `checked_add`, `checked_sub` and `checked_mul`; overflow returns
  `MoneyError::Overflow` rather than wrapping.
- `checked_div` with an explicit target scale and `Rounding` mode.
- `round` with an explicit `Rounding` mode, and `to_fixed` for fixed-place output.
- `checked_cmp` and `PartialOrd`; `Display` in normal form.
- `Rounding`: `HalfEven` (banker's rounding), `HalfUp` and `Truncate`.
- `Currency`: validated three-letter uppercase code, with `new` and `code`.
- `Money`: an amount tagged with a currency, with `checked_add`, `checked_sub`
  (which refuse to mix currencies), `checked_mul`, `round`, and `allocate`, which
  splits an amount by integer weights without losing or creating a unit.
- `MoneyError` with `Display`, and `MAX_SCALE`.
- `no_std` with `alloc`; `#![forbid(unsafe_code)]`; no dependencies.
