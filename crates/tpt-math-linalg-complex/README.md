# tpt-math-linalg-complex

Complex-valued linear algebra for the `tpt-math` substrate: complex matrices and
vectors with LU / Cholesky decompositions and a shifted-QR eigenvalue solver,
implemented entirely in-house (no `nalgebra` / `faer` dependency, no license
exposure). Built on `tpt-math-linalg-dense`'s storage pattern.

The crate is `#![no_std]` with `alloc`, and forbids `unsafe` code.

## Contents

| Type or method | Purpose |
|---|---|
| `Complex<T>` | A complex scalar `re + i·im` with the usual arithmetic, `conj`, `norm`, `norm_sqr`, `arg`, `inv`, `sqrt` and `from_polar`. |
| `ComplexDVector<T>` | A dynamically sized complex column vector: construction, indexing, `norm`, `dot`, `transpose`, and `+`, `-`, unary `-` and scalar `*`. |
| `ComplexDMatrix<T>` | A dynamically sized complex matrix, stored column-major: construction, indexing by `(row, col)`, `transpose`, `+`, `-`, unary `-`, scalar `*`, and matrix and matrix-vector `*`. |
| `ComplexDMatrix::lu`, `lu_with_tolerance`, `lu_with_relative_tolerance` | Partial-pivot LU factorisation, `P A = L U`, with absolute or relative singularity thresholds. |
| `ComplexDMatrix::solve`, `inverse` | Solve `A x = b` and invert, both through LU. |
| `ComplexDMatrix::det` | The determinant from the LU factors. |
| `ComplexDMatrix::product` | The matrix product, with an optional SIMD path (see Features). |
| `ComplexDMatrix::cholesky`, `Cholesky::solve` | Cholesky factorisation of a Hermitian positive-definite matrix, and solves with it. |
| `ComplexDMatrix::eigenvalues`, `try_eigenvalues` | All eigenvalues of a general square matrix, by Hessenberg reduction and Wilkinson-shifted QR. |
| `ComplexDenseError` | `Singular`, `DimensionMismatch` and `NotConverged`. |

The decompositions, `det`, `product` and the solvers are implemented for
`f64`. The storage types and the arithmetic operators are generic over `T`.

## Design rules

- **Column-major storage.** Entry `(i, j)` lives at `i + j * nrows`.
  `from_real_row_slice` and `from_row_slice` take their input in row-major
  order, so the matrices you write down are the ones you get.
- **Errors, not silent results.** The factorisations and solvers return
  `Result<_, ComplexDenseError>`. A singular matrix is `Singular`; a non-square
  input or mismatched vector length is `DimensionMismatch`.
- **Explicit singularity thresholds.** `lu` and everything built on it treat a
  pivot whose modulus is below `1e-12` as singular. `lu_with_tolerance` takes an
  absolute threshold, and `lu_with_relative_tolerance` takes a threshold relative
  to the largest entry modulus. The relative form does not change its answer when
  the whole matrix is scaled by a non-zero constant.
- **Determinant of a singular matrix is zero.** `det` returns `Ok(0)` when the
  LU factorisation reports a singular matrix, and `Err` only for a non-square
  matrix.
- **Eigenvalues panic or return an error.** `eigenvalues` panics on a non-square
  matrix or on non-convergence. `try_eigenvalues` returns
  `DimensionMismatch` or `NotConverged` instead.
- **Cholesky reads the lower triangle.** `cholesky` uses the entries on and below
  the diagonal. A pivot whose real part is not positive or not finite returns
  `Singular { what: "cholesky" }`.

## Examples

Each example compiles and runs against this crate with the default features.

### Basic arithmetic and inversion

```rust
use tpt_math_linalg_complex::{Complex, ComplexDMatrix};

let a = ComplexDMatrix::from_real_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
let inv = a.inverse().unwrap();
let prod = a.clone() * inv;
assert!((prod[(0, 0)].re - 1.0).abs() < 1e-12);
assert!((prod[(1, 1)].re - 1.0).abs() < 1e-12);

let z = Complex::new(0.0, 1.0);
assert_eq!(z * z, Complex::new(-1.0, 0.0));
```

### Solving a complex system

```rust
use tpt_math_linalg_complex::{Complex, ComplexDMatrix, ComplexDVector};

let c = |re, im| Complex::new(re, im);
let a = ComplexDMatrix::from_row_slice(
    2, 2,
    &[c(2.0, 1.0), c(0.0, -1.0), c(1.0, 0.0), c(3.0, -2.0)],
);
let b = ComplexDVector::from_vec(vec![c(1.0, 0.0), c(0.0, 2.0)]);

let x = a.solve(&b).unwrap();
let residual = a.clone() * x - b;
assert!(residual[0].norm() < 1e-12);
assert!(residual[1].norm() < 1e-12);
```

### Determinant

```rust
use tpt_math_linalg_complex::{Complex, ComplexDMatrix};

let a = ComplexDMatrix::from_real_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
let d = a.det().unwrap();
assert!((d - Complex::new(-2.0, 0.0)).norm() < 1e-12);
```

### Cholesky factorisation of a Hermitian matrix

```rust
use tpt_math_linalg_complex::{Complex, ComplexDMatrix, ComplexDVector};

let c = |re, im| Complex::new(re, im);
// Hermitian: the (1,0) entry is the conjugate of the (0,1) entry.
let a = ComplexDMatrix::from_row_slice(
    2, 2,
    &[c(2.0, 0.0), c(0.0, 1.0), c(0.0, -1.0), c(2.0, 0.0)],
);
let b = ComplexDVector::from_vec(vec![c(1.0, 0.0), c(0.0, 0.0)]);

let chol = a.cholesky().unwrap();
let x = chol.solve(&b).unwrap();
let residual = a.clone() * x - b;
assert!(residual[0].norm() < 1e-12);
assert!(residual[1].norm() < 1e-12);
```

### Eigenvalues

```rust
use tpt_math_linalg_complex::{Complex, ComplexDMatrix};

let c = |re, im| Complex::new(re, im);
let a = ComplexDMatrix::from_row_slice(
    2, 2,
    &[c(1.0, 1.0), c(0.0, 0.0), c(0.0, 0.0), c(2.0, 0.0)],
);
let ev = a.eigenvalues();
assert_eq!(ev.len(), 2);
assert!(ev.iter().any(|e| (*e - c(1.0, 1.0)).norm() < 1e-9));
assert!(ev.iter().any(|e| (*e - c(2.0, 0.0)).norm() < 1e-9));
```

### Tolerances and errors

```rust
use tpt_math_linalg_complex::{ComplexDMatrix, ComplexDenseError};

// Singular: the second row is twice the first.
let singular = ComplexDMatrix::from_real_row_slice(2, 2, &[1.0_f64, 2.0, 2.0, 4.0]);
assert!(matches!(singular.inverse(), Err(ComplexDenseError::Singular { .. })));

// Non-square input to the eigenvalue solver is an error, not a panic.
let rect = ComplexDMatrix::from_real_row_slice(2, 3, &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
assert!(matches!(
    rect.try_eigenvalues(),
    Err(ComplexDenseError::DimensionMismatch { .. })
));

// A matrix of small entries: the absolute 1e-12 threshold reports it as
// singular, while the relative threshold accepts it.
let small = ComplexDMatrix::from_real_row_slice(2, 2, &[1e-20_f64, 2e-20, 3e-20, 4e-20]);
assert!(small.lu().is_err());
assert!(small.lu_with_relative_tolerance(1e-12).is_ok());
```

## Limits

- The decompositions, solvers, `det` and `product` are `f64` only. Other scalar
  types can be stored, indexed and combined with `+`, `-` and `*`.
- `transpose` is the plain transpose. It does not conjugate. Compute the
  conjugate transpose as `transpose()` followed by `conj()` on each entry.

## Features

* `std` (default) — enables `alloc` and the `std` feature of
  `tpt-math-linalg-dense` and `tpt-math-numeric`.
* `alloc` — enables the vector and matrix constructors, operators, decompositions
  and eigenvalue solver. The vector and matrix types store their entries in a
  `Vec`, so they need an allocator. Without `alloc` those methods are not
  compiled.
* `simd` — adds the `tpt-simd-blas` dependency. The dispatch code in this crate
  is compiled only with `simd-runtime`, so on its own `simd` changes nothing in
  the behaviour of this crate.
* `simd-runtime` — `simd`, plus run-time AVX2 detection in `tpt-simd-blas`. For
  matrices of order 64 and above, `lu`, `solve`, `inverse` and `det` use the
  `tpt-simd-blas` LU kernels, and `product` uses its complex GEMM when both
  dimensions are at least 64. Below 64 the scalar code runs. Needs Rust 1.95 or
  later, because `tpt-simd-blas` is edition 2024.

## Minimum supported Rust version

Rust 1.85, inherited from the `tpt-math` workspace. The default build meets it.
The `simd` and `simd-runtime` features need Rust 1.95 or later.

## Part of tpt-math

Part of [tpt-math](https://github.com/tpt-solutions/tpt-math), the numeric
substrate for the TPT science / engineering / formal stack. It is usable on its
own.

## License

Dual-licensed under either of `MIT` or `Apache-2.0` at your option.
