# tpt-math-interpolate

In-house interpolation & approximation for the `tpt-math` substrate, built on
[`tpt-math-linalg-dense`](../tpt-math-linalg-dense) storage and the
[`tpt-math-numeric`](../tpt-math-numeric) `Scalar` trait. **No external
interpolation backend** — everything is implemented from scratch, so there is
no `scipy`/`scirs2` dependency and therefore no license exposure.

The crate is `#![no_std]` and forbids `unsafe` code. Its inputs and outputs use
the `DVector` and `DMatrix` types from `tpt-math-linalg-dense`, so add that crate
as a dependency alongside this one.

## Contents

| Type or function | Data | Purpose |
|---|---|---|
| `RbfKernel` | any | Thin-plate, Gaussian and multiquadric kernels; `eval(r)`. |
| `RbfInterpolator` | 1-D | Radial-basis interpolant of scattered 1-D data. `new`, `eval`, `interpolate`. |
| `RbfInterpolatorNd` | N-D | Radial-basis interpolant of scattered data in any dimension. `new`, `eval`, `dimension`. |
| `Variogram` | any | Spherical, exponential, Gaussian and linear models; `gamma(h)`. |
| `Kriging` | 1-D | Ordinary Kriging of scattered 1-D data. `new`, `predict` (mean and variance). |
| `KrigingNd` | N-D | Ordinary Kriging of scattered data in any dimension. `new`, `predict`, `dimension`. |
| `Pchip<T>` | 1-D | Shape-preserving piecewise cubic Hermite interpolation. `new`, `eval`. |
| `bspline_basis` | 1-D | Value of one B-spline basis function (Cox–de Boor). |
| `BsplineCurve` | 1-D | Weighted sum of B-spline basis functions. `new`, `eval`. |
| `NaturalCubicSpline` | 1-D | Natural cubic spline. `new`, `eval`, `derivative`, `domain`. |
| `MultilinearGrid` | any | Bilinear, trilinear and general multilinear interpolation on a rectilinear grid. `new`, `eval`, `dimension`. |

Constructors that can fail return `Result<_, DenseError>` from
`tpt-math-linalg-dense`. `DenseError` is `#[non_exhaustive]`, so match it with a
wildcard arm. The variants used here are `DimensionMismatch` (inconsistent
sizes, or unsorted or non-finite nodes) and `Singular` (a kernel or Kriging
system that cannot be factored).

## Why in-house? (ADR-0007)

The obvious off-the-shelf choice, `scirs2-interpolate`, is **Apache-2.0-only**.
This substrate is dual-licensed MIT/Apache-2.0 and its policy (ADR-0007)
disqualifies dependencies that do not permit the MIT option. Rather than vendor
or wrap a disqualified crate, the routines are re-implemented in-repo against
the existing dense linear algebra backend.

## Methods

- **RBF interpolation.** `RbfInterpolator` (1-D) and `RbfInterpolatorNd` (N-D).
  The weights solve the dense kernel system. Kernels are thin-plate
  `r² ln r`, Gaussian `exp(-(εr)²)` and multiquadric `sqrt(1 + (εr)²)`. The
  thin-plate interpolant in N-D gets an affine polynomial tail, which makes it
  unique. The Gaussian and multiquadric kernels get no tail. The `epsilon` of the
  thin-plate kernel is unused.
- **Ordinary Kriging.** `Kriging` (1-D) and `KrigingNd` (N-D), with the
  variogram models in `Variogram`. The Kriging matrix is factored once in `new`,
  and each `predict` reuses the factorization. `predict` returns the predicted
  mean and the Kriging variance.
- **PCHIP.** `Pchip<T>` uses the Fritsch–Carlson derivative limiting rule.
- **B-splines.** `bspline_basis` uses the Cox–de Boor recursion. `BsplineCurve`
  is the weighted sum of those basis functions over a knot vector.
- **Natural cubic spline.** `NaturalCubicSpline` solves a tridiagonal system
  for the second derivatives at the nodes.
- **Multilinear grid.** `MultilinearGrid` blends the `2^d` corners of the cell
  that contains the query point.

### Behaviour the tests check

- RBF interpolants reproduce the data exactly at the sample nodes.
- The N-D thin-plate interpolant reproduces an affine function exactly, both
  between the nodes and outside them.
- Kriging with a zero nugget is exact at the sample nodes, and its variance
  there is zero. A linear trend is reproduced in 1-D with the linear variogram.
  In N-D a constant field is reproduced. A linear trend is not reproduced in
  general, since ordinary Kriging has no drift terms.
- Kriging variance is larger far from the samples than near them (N-D test).
- `Kriging::new` returns `Singular` for duplicate samples with a zero nugget.
- PCHIP reproduces its data at the nodes, keeps the data monotone on the tested
  monotone sets, and is linear for two nodes.
- The B-spline basis sums to one over the interior of the knot span.
- The natural spline passes through its nodes, has continuous first and second
  derivatives at interior nodes, and reproduces a straight line exactly.
- `MultilinearGrid` reproduces affine functions exactly on a grid and returns
  `None` outside it.

The tests do not establish convergence orders or error bounds for any method.

## Examples

These examples are checked by the crate's test suite. Each one is written as a
`fn main` that runs with `assert!`s.

### RBF interpolation

```rust
use tpt_math_interpolate::{RbfInterpolator, RbfKernel};
use tpt_math_linalg_dense::DVector;

fn main() {
    let xs = DVector::from_vec(vec![0.0_f64, 1.0, 2.0]);
    let ys = DVector::from_vec(vec![0.0_f64, 1.0, 4.0]);
    let rbf = RbfInterpolator::new(xs, ys, RbfKernel::Gaussian { epsilon: 1.5 }).unwrap();

    // Exact at the sample nodes.
    assert!((rbf.eval(2.0) - 4.0).abs() < 1e-6);
    // Evaluate many points at once.
    let out = rbf.interpolate(&DVector::from_vec(vec![0.0, 1.0, 2.0]));
    assert!((out[1] - 1.0).abs() < 1e-6);
}
```

### Kernel and variogram values

```rust
use tpt_math_interpolate::{RbfKernel, Variogram};

fn main() {
    assert_eq!(RbfKernel::ThinPlate { epsilon: 1.0 }.eval(0.0), 0.0);
    assert_eq!(RbfKernel::Gaussian { epsilon: 1.0 }.eval(0.0), 1.0);
    assert_eq!(RbfKernel::Multiquadric { epsilon: 1.0 }.eval(0.0), 1.0);

    // Every variogram equals the nugget at lag zero.
    let v = Variogram::Spherical { sill: 1.0, range: 5.0, nugget: 0.0 };
    assert_eq!(v.gamma(0.0), 0.0);
    assert!((v.gamma(5.0) - 1.0).abs() < 1e-15);
}
```

### Ordinary Kriging

```rust
use tpt_math_interpolate::{Kriging, Variogram};
use tpt_math_linalg_dense::DVector;

fn main() {
    let xs = DVector::from_vec(vec![0.0_f64, 1.0, 2.0, 3.0]);
    let ys = DVector::from_vec(vec![0.5_f64, 2.0, 1.0, 4.0]);
    let variogram = Variogram::Spherical { sill: 1.0, range: 5.0, nugget: 0.0 };
    let kriging = Kriging::new(xs, ys, variogram).unwrap();

    // At a sample node: the mean is the data and the variance is zero.
    let (mean, variance) = kriging.predict(2.0).unwrap();
    assert!((mean - 1.0).abs() < 1e-6);
    assert!(variance.abs() < 1e-6);
}
```

Duplicate sample locations with a zero nugget make the Kriging matrix
singular, so `Kriging::new` returns `DenseError::Singular`.

### PCHIP

```rust
use tpt_math_interpolate::Pchip;
use tpt_math_linalg_dense::DVector;

fn main() {
    // Data on a line: the interpolant is that line, including outside the nodes.
    let x = DVector::from_vec(vec![0.0_f64, 1.0, 2.0]);
    let y = DVector::from_vec(vec![1.0_f64, 3.0, 5.0]);
    let p = Pchip::new(x, y).unwrap();
    assert!((p.eval(0.5) - 2.0).abs() < 1e-12);
    assert!((p.eval(-1.0) + 1.0).abs() < 1e-12); // linear extrapolation
    assert!((p.eval(3.0) - 7.0).abs() < 1e-12);
}
```

### B-spline basis and curve

```rust
use tpt_math_interpolate::{bspline_basis, BsplineCurve};

fn main() {
    // Open-uniform-style knots, degree 2, so there are 9 - 2 - 1 = 6 basis functions.
    let knots = [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    // Partition of unity inside the knot span.
    let total: f64 = (0..6).map(|i| bspline_basis(2, &knots, i, 3.5)).sum();
    assert!((total - 1.0).abs() < 1e-12);

    // Unit weights give a curve equal to 1 everywhere in the span.
    let curve = BsplineCurve::new(2, &knots, &[1.0; 6]);
    assert!((curve.eval(4.25) - 1.0).abs() < 1e-12);
}
```

`BsplineCurve::new` panics unless `weights.len() == knots.len() - degree - 1`.

### Natural cubic spline

```rust
use tpt_math_interpolate::NaturalCubicSpline;
use tpt_math_linalg_dense::DVector;

fn main() {
    let x = DVector::from_vec(vec![0.0_f64, 1.0, 2.5, 4.0]);
    let y = DVector::from_vec(vec![1.0_f64, -0.5, 2.0, 0.3]);
    let s = NaturalCubicSpline::new(&x, &y).unwrap();

    for i in 0..4 {
        assert!((s.eval(x[i]) - y[i]).abs() < 1e-12);
    }
    assert_eq!(s.domain(), (0.0, 4.0));

    // Beyond the last node the spline continues along the end slope.
    let slope = s.derivative(4.0);
    assert!((s.eval(5.0) - (0.3 + slope)).abs() < 1e-12);
}
```

### Multilinear grid

```rust
use tpt_math_interpolate::MultilinearGrid;
use tpt_math_linalg_dense::DVector;

fn main() {
    // z = 3x - 2y + 1 sampled on a 3 x 4 grid. Values are ordered with the
    // last axis varying fastest.
    let xs = DVector::from_vec(vec![0.0_f64, 1.0, 2.5]);
    let ys = DVector::from_vec(vec![-1.0_f64, 0.0, 1.0, 3.0]);
    let mut values = Vec::new();
    for &x in &[0.0_f64, 1.0, 2.5] {
        for &y in &[-1.0_f64, 0.0, 1.0, 3.0] {
            values.push(3.0 * x - 2.0 * y + 1.0);
        }
    }
    let grid = MultilinearGrid::new(&[xs, ys], &DVector::from_vec(values)).unwrap();
    assert_eq!(grid.dimension(), 2);

    // Exact for the plane, anywhere inside the grid.
    assert!((grid.eval(&[1.7, -0.3]).unwrap() - (3.0 * 1.7 + 0.6 + 1.0)).abs() < 1e-12);

    // Queries outside the grid are None: the grid does not extrapolate.
    assert_eq!(grid.eval(&[3.0, 0.0]), None);
}
```

### Scattered data in two dimensions

Sites are the rows of a `DMatrix`, so the dimension is the number of columns.
Distances are Euclidean.

```rust
use tpt_math_interpolate::{KrigingNd, RbfInterpolatorNd, RbfKernel, Variogram};
use tpt_math_linalg_dense::{DMatrix, DVector, DenseError};

fn main() {
    // Six sites in the unit square; the data is the plane x + 2y.
    let sites = [
        (0.0_f64, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.5), (0.25, 0.75),
    ];
    let coords: Vec<f64> = sites.iter().flat_map(|&(x, y)| [x, y]).collect();
    let points = DMatrix::from_row_slice(6, 2, &coords);
    let values = DVector::from_vec(sites.iter().map(|&(x, y)| x + 2.0 * y).collect());

    // The thin-plate kernel reproduces the plane everywhere, not only at the sites.
    let rbf = RbfInterpolatorNd::new(
        points.clone(),
        values.clone(),
        RbfKernel::ThinPlate { epsilon: 1.0 },
    )
    .unwrap();
    assert_eq!(rbf.dimension(), 2);
    assert!((rbf.eval(&[2.0, -1.0]) - 0.0).abs() < 1e-8);

    // Kriging a constant field reproduces the constant.
    let kriging = KrigingNd::new(
        points,
        DVector::from_vec(vec![7.0; 6]),
        Variogram::Linear { slope: 1.0, nugget: 0.0 },
    )
    .unwrap();
    let (mean, _variance) = kriging.predict(&[0.3, 0.6]).unwrap();
    assert!((mean - 7.0).abs() < 1e-8);

    // A query with the wrong number of coordinates is an error.
    assert!(matches!(
        kriging.predict(&[0.0]),
        Err(DenseError::DimensionMismatch { .. })
    ));
}
```

## Limits

- **Dense systems.** The RBF and Kriging matrices are dense, with one row per
  sample. Memory grows with the square of the sample count, and factorization
  with its cube. These methods suit thousands of samples, not millions.
- **1-D RBF and Kriging use `f64`.** `RbfInterpolator`, `Kriging`, the spline
  types, `BsplineCurve` and `MultilinearGrid` use `f64`. `Pchip` is generic over
  `T: Scalar`.
- **Extrapolation.** RBF and Kriging evaluate their expansion at any point, with
  no bound on the result away from the samples. `NaturalCubicSpline` and `Pchip`
  extend linearly along the end tangent. `MultilinearGrid` returns `None`.
- **Kriging is ordinary Kriging only.** There is no drift or universal term.
- **Variogram.** The linear model's slope should be non-negative.
- **Spatial distance.** N-D routines use Euclidean distance only. There is no
  anisotropy.
- **Splines.** `BsplineCurve` evaluates a given weighted sum. It does not fit
  control weights to data, and it has no knot insertion or derivatives.

## Not in scope

- Universal Kriging, co-Kriging, and anisotropic or non-stationary variograms.
- Fitting or smoothing splines to data, and least-squares B-spline fits.
- Tensor-product spline interpolation on grids beyond the multilinear case.
- Error bounds and convergence orders.

## Features

- `std` (default): enables `alloc`, and the `std` support of
  `tpt-math-linalg-dense` and `tpt-math-numeric`.
- `alloc`: enables the allocating APIs: `RbfInterpolator`, `RbfInterpolatorNd`,
  `Kriging`, `KrigingNd`, `Pchip`, `BsplineCurve`, `NaturalCubicSpline` and
  `MultilinearGrid`. Dynamic vectors and matrices need it. Without it,
  `RbfKernel`, `Variogram` and `bspline_basis` remain available.

## Minimum supported Rust version

Rust 1.85, inherited from the `tpt-math` workspace.

## Part of tpt-math

Part of [tpt-math](https://github.com/tpt-solutions/tpt-math), the numeric
substrate for the TPT science / engineering / formal stack.

## License

Licensed under either of MIT or Apache-2.0 at your option.
