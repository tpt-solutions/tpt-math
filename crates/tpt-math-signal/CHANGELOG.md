# Changelog

All notable changes to this crate are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0]

### Added

- Initial workspace release of the `tpt-math-signal` umbrella crate.
- `fft` re-export of `tpt-math-signal-fft`, gated behind the
  `tpt-math-signal-fft` Cargo feature.
- `filter` re-export of `tpt-math-signal-filter`, gated behind the
  `tpt-math-signal-filter` Cargo feature.
- Both features are enabled by default. Consumers can set
  `default-features = false` and enable only the module they need.
- docs.rs metadata builds with all features and the `docsrs` cfg.
- The crate contains no DSP code of its own. Its 17-line `lib.rs` only
  re-exports the two sub-crates, and their algorithms are documented in those
  crates.
