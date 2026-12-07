# tpt-math

Facade for the `tpt-math` numeric substrate. Depend on one crate, turn on the
areas you need by short feature name, and use the `prelude` for the most common
names.

```toml
[dependencies]
tpt-math = { version = "0.2", features = ["linalg", "exact"] }
```

The facade has no numerical code of its own. Each area is an optional
dependency on a sub-crate, re-exported under a module with the same name as its
feature. The sub-crates are released and versioned separately.

## Contents

| Feature | Module path | Re-exports | Area |
|---|---|---|---|
| `numeric` | `tpt_math::numeric` | `tpt-math-numeric` | Scalar trait glue over `num-traits` (`Scalar`, `Float`, `Real`, ...). |
| `units` | `tpt_math::units` | `tpt-math-units` | Compile-time typed units over `uom`. |
| `units-dyn` | `tpt_math::units_dyn` | `tpt-math-units-dyn` | Runtime dimension-checked units for dynamic or configuration data. |
| `linalg` | `tpt_math::linalg` | `tpt-math-linalg` | Dimensionally checked vectors and matrices over the dense storage. |
| `linalg-sparse` | `tpt_math::linalg_sparse` | `tpt-math-linalg-sparse` | Sparse storage, iterative solvers and factorisations. |
| `linalg-complex` | `tpt_math::linalg_complex` | `tpt-math-linalg-complex` | Complex dense matrices, LU, Cholesky and eigenvalues. |
| `linalg-fixed` | `tpt_math::linalg_fixed` | `tpt-math-linalg-fixed` | Const-generic, fixed-size vectors and matrices. |
| `exact` | `tpt_math::exact` | `tpt-math-exact` | Arbitrary-precision rationals and interval arithmetic. |
| `prob` | `tpt_math::prob` | `tpt-math-prob` | Umbrella for the probability crates: distributions, sampling, Bayes, Markov chains and Monte Carlo. |
| `stats` | `tpt_math::stats` | `tpt-math-stats` | Descriptive statistics, hypothesis tests and least-squares regression. |
| `autodiff` | `tpt_math::autodiff` | `tpt-math-autodiff` | Forward mode (`fwd`) and reverse mode (`rev`) automatic differentiation. |
| `optimize` | `tpt_math::optimize` | `tpt-math-optimize` | Umbrella for general and convex optimisation. |
| `signal` | `tpt_math::signal` | `tpt-math-signal` | Umbrella for FFT and filters (`signal::fft`). |
| `symbolic` | `tpt_math::symbolic` | `tpt-math-symbolic` | Symbolic expressions: parsing, differentiation, simplification and evaluation. |
| `geometry` | `tpt_math::geometry` | `tpt-math-geometry` | Points, rotations and isometries, built on `linalg-fixed`. |
| `spatial` | `tpt_math::spatial` | `tpt-math-spatial` | Featherstone 6-D spatial vectors, Plücker transforms, dual quaternions and screw theory. |
| `splat` | `tpt_math::splat` | `tpt-math-splat` | Allocator-free primitives for 3D and 4D Gaussian splatting. |
| `graph` | `tpt_math::graph` | `tpt-math-graph` | Graph mathematics over `petgraph`: Dijkstra, A*, max-flow. |
| `interpolate` | `tpt_math::interpolate` | `tpt-math-interpolate` | Scattered-data and surrogate-modelling routines. |
| `pde-operators` | `tpt_math::pde_operators` | `tpt-math-pde-operators` | Discrete differential operators (gradient, divergence, Laplacian) on structured grids. |

Each area feature enables one sub-crate, with that sub-crate's default features.
The `full` feature enables every area in the table.

## Prelude

`tpt_math::prelude` re-exports the most common names. Each item is gated on
the feature that provides it, so the prelude only contains what you enabled:

| Feature | Names |
|---|---|
| `numeric` | `Float`, `FloatConst`, `Num`, `NumCast`, `One`, `Real`, `Scalar`, `Signed`, `Unsigned`, `Zero` |
| `linalg` | `DMatrix`, `DVector`, `Lu`, `Qr` |
| `exact` | `Interval`, `Rational` |
| `symbolic` | `Expr64`, `Symbolic` |
| `signal` | `Fft` |
| `autodiff` | `Dual`, `GradientTape` |
| `units-dyn` | `DynQuantity` |

## Examples

Each example compiles and runs with only the features it names.

### Dense linear algebra through the prelude

```rust
use tpt_math::prelude::*;

// The norm of a vector.
let v = DVector::from_row_slice(&[3.0_f64, 4.0]);
assert!((v.norm() - 5.0).abs() < 1e-12);

// Solve A x = b with an LU factorisation.
let a = DMatrix::from_row_slice(2, 2, &[2.0_f64, 1.0, 1.0, 3.0]);
let b = DVector::from_row_slice(&[3.0_f64, 5.0]);
let x = Lu::new(&a).unwrap().solve(&b).unwrap();
assert!((x[0] - 0.8).abs() < 1e-12);
assert!((x[1] - 1.4).abs() < 1e-12);
```

Requires `features = ["linalg"]`.

### Exact rationals and symbolic differentiation

```rust
use tpt_math::exact::BigRational;
use tpt_math::prelude::*;

// Exact rational arithmetic.
let half = BigRational::new(1.into(), 2.into());
assert_eq!(&half + &half, BigRational::from_integer(1.into()));

// Symbolic differentiation, checked numerically.
let x = Expr64::var("x");
let d = Expr64::func("sin", x).derivative("x").simplify();
assert!((d.eval_str("x", 0.0).unwrap() - 1.0).abs() < 1e-12);
```

Requires `features = ["exact", "symbolic"]`.

### Fourier transform of a constant signal

```rust
let spectrum = tpt_math::signal::fft::fft(&[1.0, 1.0, 1.0, 1.0]);
assert_eq!(spectrum.len(), 4);
assert!((spectrum[0].re - 4.0).abs() < 1e-12);
assert!(spectrum[1].re.abs() < 1e-12 && spectrum[1].im.abs() < 1e-12);
```

Requires `features = ["signal"]`. The free function `fft` is reached by its module
path, not through the prelude.

## Features

Only the features below exist. None is enabled by default.

| Feature | Effect |
|---|---|
| `numeric`, `units`, `units-dyn`, `linalg`, `linalg-sparse`, `linalg-complex`, `linalg-fixed`, `exact`, `prob`, `stats`, `autodiff`, `optimize`, `signal`, `symbolic`, `geometry`, `spatial`, `splat`, `graph`, `interpolate`, `pde-operators` | Each enables the sub-crate of the same area, as listed in the Contents table. |
| `full` | Enables all twenty area features above. |
| `std` | Passes `std` to the enabled areas `numeric`, `units`, `linalg`, `linalg-sparse`, `linalg-complex`, `linalg-fixed`, `pde-operators` and `splat`. |

Two details about `std`:

* `std` does not reach `exact`, `geometry`, `graph`, `interpolate` or `spatial`.
  Those sub-crates have a `std` feature of their own, but the facade does not
  forward to it. Enable those areas' own `std` feature directly if you need it
  for a `no_std` build (see their crate documentation).
* `geometry` is built with default features off in the workspace, so the facade
  builds it without `std` even when `std` is enabled.

The umbrella areas `prob`, `optimize` and `signal` enable their sub-crates with
their default features. The facade does not expose those sub-features.

## Minimum supported Rust version

Rust 1.85, inherited from the `tpt-math` workspace.

## Part of tpt-math

Part of [tpt-math](https://github.com/tpt-solutions/tpt-math), the numeric
substrate for the TPT science / engineering / formal stack. Each area it
re-exports is a separate crate that can be used on its own.

Licensed under MIT OR Apache-2.0.
