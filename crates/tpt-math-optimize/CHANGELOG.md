# Changelog

All notable changes to this crate are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0]

### Added

- Initial workspace release of the `tpt-math-optimize` umbrella crate.
- `general` re-export of `tpt-math-optimize-general`, gated behind the
  `tpt-math-optimize-general` Cargo feature.
- `convex` re-export of `tpt-math-optimize-convex`, gated behind the
  `tpt-math-optimize-convex` Cargo feature.
- Both features are enabled by default. Consumers can set
  `default-features = false` and enable only the solver family they need.
- docs.rs metadata builds with all features and the `docsrs` cfg.
- The crate contains no solver code of its own. Its 17-line `lib.rs` only
  re-exports the two sub-crates, and their algorithms are documented in those
  crates.
