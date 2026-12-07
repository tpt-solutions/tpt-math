# Changelog

All notable changes to this crate are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0]

### Added

- Initial workspace release.
- `InverseCdfSampler<S>` for inverse-transform categorical sampling. It is
  generic over CDF storage and provides `from_cdf`, `len`, `cdf`,
  `probability`, `sample_index_from_uniform` and a `Distribution<usize>` impl.
- `WeightedIndex` alias for `InverseCdfSampler<Vec<f64>>`, with
  `from_weights`. Available with the `std` or `alloc` feature.
- `categorical` and `sample_categorical` helpers for one-off weighted draws.
- `ResampleScheme` enum with `Multinomial`, `Systematic` and `Stratified`
  variants.
- `SystematicResampler<S>` for particle resampling. It writes indices into a
  caller-provided buffer through `sample_indices`, with `from_weights` and `new`
  constructors.
- `ReservoirSampler<'a, T>` for streaming uniform reservoir sampling over a
  caller-provided buffer, with `offer`, `sample`, `seen`, `reset` and capacity
  queries.
- `uniform_index` and `shuffle` helpers.
- `Density` trait, `DensityFn` wrapper, and the `Uniform` and `Bernoulli`
  distributions with validated constructors.
- `RejectionSampler<T, P>` with envelope constant `m`, a default cap of 1024
  iterations (adjustable with `max_iterations`), `acceptance_probability` and
  `try_sample`.
- `SamplerError` enum (`#[non_exhaustive]`) with `Display`. It implements
  `std::error::Error` when the `std` feature is enabled.
- Re-exports of `Distribution`, `Rng`, `Sampler`, `SplitMix64` and `Standard`
  from `tpt-math-prob-core`, plus a `prelude` module.
- Features: `std` (default, enables `tpt-math-prob-core/std`) and `alloc`.
- Unit tests and a Criterion benchmark (`sampler_bench`) for categorical
  sampling over 64 outcomes.
