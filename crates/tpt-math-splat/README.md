# tpt-math-splat

`no_std`, allocator-free math primitives for 3D and 4D Gaussian splatting.

The crate provides the numeric building blocks a splatting renderer or
trainer needs: covariance matrices that are positive semi-definite by
construction, factorisations that refuse bad input, time-conditioning of a 4D
Gaussian, EWA screen-space projection, real spherical harmonics for
view-dependent colour, and space-filling-curve keys for spatial ordering. All
floating-point functions are generic over `Scalar` (`f32` and `f64` are both used in tests). The crate
uses `#![no_std]` and `#![forbid(unsafe_code)]`, and it does not allocate.

## Contents

| Module | Contents |
|---|---|
| `sym` | Packed `Sym3` and `Sym4`; Cholesky and LDLᵀ factorisations; SPD inverse and determinant (these return `None` for non-positive-definite input); a cyclic Jacobi eigensolver for 3×3 matrices (`Sym3::eig`, result `Eig3`). |
| `gaussian` | `Σ = R S Sᵀ Rᵀ` in 3D (`cov3_from_rot_scale`) and 4D (`cov4_from_rot_scale`, with the 4D rotation built from two quaternions); conditioning a 4D Gaussian on time (`condition_on_time`, result `ConditionedGaussian`); EWA projection to screen space (`perspective_jacobian`, `project_cov_ewa`, result `Sym2` with `inverse` for the conic and `eigenvalues` for the splat radius). |
| `sh` | Real spherical harmonics of degrees 0 to 3 in the 3D Gaussian Splatting sign convention (`eval_basis`, `eval_radiance`, `eval_color`). |
| `sfc` | Morton keys in 2D, 3D and 4D; Hilbert keys in N dimensions (Skilling's algorithm); float quantisation; `hilbert_key`; `sort_by_hilbert`. |

The crate root re-exports `ConditionedGaussian`, `Sym2`, `Eig3`, `Sym3` and
`Sym4`.

## Conventions

- Quaternions are `[w, x, y, z]`. They are normalised internally, and a zero or
  non-finite quaternion gives `None`.
- 4D vectors are `[x, y, z, t]`. A 4D rotation is `L(q_l) · R(q_r)` for two
  unit quaternions, read as quaternion components in that order (the 4DGS
  parameterisation).
- Full matrices are row-major `[[T; N]; N]` and act on column vectors.
- `Sym3` stores `xx, xy, xz, yy, yz, zz`. `Sym4` stores
  `00, 01, 02, 03, 11, 12, 13, 22, 23, 33`. `from_full` symmetrises its input
  as `(a_ij + a_ji) / 2`.
- Failure is signalled with `None`. A factorisation or conditioning call never
  returns a garbage result for input it cannot handle.

## Correctness

Floating-point results are not claimed to be bit-exact. What is tested:

- Covariances from `cov3_from_rot_scale` and `cov4_from_rot_scale` are
  symmetric and positive definite by construction, and nothing repairs them
  afterwards. Cholesky reconstruction is checked by property tests.
- Cholesky and LDLᵀ return `None` for indefinite and NaN input. The SPD inverse
  and determinant return `None` when the Cholesky factorisation fails.
- The Morton and Hilbert code is pure integer arithmetic. Bijection and
  unit-step adjacency of Hilbert keys are checked exhaustively on small grids
  (2D, 3D, 4D and 1D), and Morton encoding is checked against a naive bit
  interleave.
- 4D conditioning is cross-checked against an independent precision-matrix
  formulation.
- The SH basis is checked for orthonormality by midpoint quadrature (tolerance
  1e-3) and for scale invariance of the direction.

## Examples

### Covariance and factorisation

```rust
use tpt_math_splat::gaussian::cov3_from_rot_scale;

let q = [0.9_f64, 0.1, -0.3, 0.2];
let c = cov3_from_rot_scale(q, [0.5, 1.0, 2.0]).unwrap();
assert!(c.is_spd());
let l = c.cholesky().unwrap();
assert_eq!(l[0][1], 0.0); // lower-triangular factor

// Negative scales are accepted; the result is still SPD.
let neg = cov3_from_rot_scale(q, [-0.5, 1.0, -2.0]).unwrap();
assert!(neg.is_spd());

// A zero quaternion is rejected.
assert!(cov3_from_rot_scale([0.0_f64; 4], [1.0; 3]).is_none());
```

### Conditioning a 4D Gaussian on time

```rust
use tpt_math_splat::gaussian::{condition_on_time, cov4_from_rot_scale};
use tpt_math_splat::sym::Sym4;

let id = [1.0_f64, 0.0, 0.0, 0.0];
let cov = cov4_from_rot_scale(id, id, [1.0, 1.0, 1.0, 1.0]).unwrap();

// One unit of time away from the temporal mean.
let g = condition_on_time([0.0; 4], &cov, 1.0).unwrap();
assert!((g.weight - (-0.5_f64).exp()).abs() < 1e-12);
assert!(g.cov.is_spd());

// Zero temporal variance is rejected.
let flat_t = Sym4::new([1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
assert!(condition_on_time([0.0; 4], &flat_t, 0.0).is_none());
```

`weight` is the temporal marginal `exp(−½ (t − μ_t)² / Σ_tt)`, in `(0, 1]`.
`mean` and `cov` are the spatial mean and covariance after conditioning.

### EWA projection

```rust
use tpt_math_splat::gaussian::{perspective_jacobian, project_cov_ewa};
use tpt_math_splat::sym::Sym3;

let cov = Sym3::<f64>::identity();
let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
let j = perspective_jacobian([0.0, 0.0, 2.0], 1.0, 1.0).unwrap();

let s = project_cov_ewa(&cov, &eye, &j, 0.0);
assert!((s.xx - 0.25).abs() < 1e-12);
let conic = s.inverse().unwrap();
assert!((conic.xx - 4.0).abs() < 1e-12);
let (lambda_max, _) = s.eigenvalues();
assert!((lambda_max - 0.25).abs() < 1e-12);

// Points at or behind the camera (z <= 0) have no Jacobian.
assert!(perspective_jacobian([0.0, 0.0, -1.0], 1.0, 1.0).is_none());

// The 3DGS anti-aliasing term is added to the diagonal.
let lp = project_cov_ewa(&cov, &eye, &j, 0.3);
assert!((lp.xx - 0.55).abs() < 1e-12);
```

The projected splat's 3σ screen radius is `3 √λ_max`, where `λ_max` is the
larger eigenvalue returned by `eigenvalues`.

### Spherical harmonics colour

```rust
use tpt_math_splat::sh::{coeff_count, eval_color, eval_radiance};

assert_eq!(coeff_count(3), 16);

// Degree 0 with only the DC coefficient set: a view-independent colour.
let mut coeffs = [[0.0_f64; 3]; 16];
coeffs[0] = [1.0, 0.0, 0.0];
let col = eval_color(0, &coeffs, [0.0, 0.0, 1.0]).unwrap();
assert!((col[0] - (0.282_094_791_773_878_14 + 0.5)).abs() < 1e-12);

// Negative colour is clamped to zero (there is no upper clamp).
let neg = [[-10.0_f64; 3]; 1];
assert_eq!(eval_color(0, &neg, [0.0, 0.0, 1.0]).unwrap(), [0.0; 3]);

// eval_radiance is the same sum without the +0.5 offset or clamp.
let rad = eval_radiance(3, &coeffs, [0.3, -0.4, 0.8]).unwrap();
assert!((rad[0] - 0.282_094_791_773_878_14).abs() < 1e-12);

// Too few coefficients for the requested degree.
assert!(eval_radiance(3, &coeffs[..4], [0.0_f64, 0.0, 1.0]).is_none());
```

### Space-filling-curve keys

```rust
use tpt_math_splat::sfc::{hilbert_decode, hilbert_encode, morton3_encode, morton2_encode, quantize, sort_by_hilbert};

assert_eq!(morton2_encode(1, 0), 1);
assert_eq!(morton2_encode(0, 1), 2);
assert_eq!(morton3_encode([1, 1, 1]), 7);

let k = hilbert_encode([3u32, 5], 3).unwrap();
assert_eq!(hilbert_decode::<2>(k, 3), Some([3, 5]));

// Quantise floats to integers, then sort points along a Hilbert curve.
assert_eq!(quantize(0.5_f64, 0.0, 1.0, 8), 128);
let mut pts = [[0.9_f64, 0.9], [0.1, 0.1], [0.9, 0.1], [0.1, 0.9]];
assert!(sort_by_hilbert(&mut pts, [0.0; 2], [1.0; 2], 8));
```

### Symmetric matrices

```rust
use tpt_math_splat::sym::Sym3;

let s = Sym3::new(4.0_f64, 1.0, 0.5, 3.0, 0.2, 2.0);
let e = s.eig();
assert!(e.values[0] <= e.values[1] && e.values[1] <= e.values[2]);
assert!((s.det() - s.spd_det().unwrap()).abs() < 1e-12);

// Indefinite input is refused by the factorisations.
let indef = Sym3::new(1.0_f64, 2.0, 0.0, 1.0, 0.0, 1.0);
assert!(indef.cholesky().is_none());
assert!(indef.spd_inverse().is_none());
```

## Limits and not in scope

- Hilbert keys need `1 ≤ bits ≤ 32` and `bits × N ≤ 64`. Outside that range
  `hilbert_encode`, `hilbert_decode`, `hilbert_key` and `sort_by_hilbert` return
  `None` or `false`.
- Morton coordinates are masked to 21 bits in 3D, 16 bits in 4D, and the full
  32 bits in 2D (`MORTON3_MAX` and `MORTON4_MAX` give the 3D and 4D limits).
- `Sym3::get` and `Sym4::get` panic when an index is out of range.
- `sort_by_hilbert` recomputes the key on each comparison and does not allocate.
- Morton and Hilbert keys order points by position. They are not a depth sort.
  Per-frame depth sorting for alpha blending depends on the view and is out of
  scope.
- No rasteriser, no training, no covariance repair of input that is not
  positive definite.

## Features

- `std` (default): enables `tpt-math-numeric/std`.
- `alloc`: enables `tpt-math-numeric/alloc`. This crate does not allocate with
  or without it.

## Minimum supported Rust version

Rust 1.85, inherited from the `tpt-math` workspace.

## Part of tpt-math

Part of [tpt-math](https://github.com/tpt-solutions/tpt-math), the numeric
substrate for the TPT science / engineering / formal stack.

Licensed under MIT OR Apache-2.0.
