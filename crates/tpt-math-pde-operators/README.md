# tpt-math-pde-operators

Discrete differential operators on uniform structured grids: gradient,
divergence, Laplacian and periodic central difference, in 1 to 3 dimensions.
The first building block for a PDE solver in the `tpt-math` substrate.

The crate is `#![no_std]` and forbids `unsafe` code. Its only dependency is
`tpt-math-numeric`, which supplies the `Scalar` trait the operators are generic
over. There is no external numerical backend.

Scalars sit at cell centres and gradients on faces (a staggered, or MAC,
layout). Under this layout the gradient and divergence are negative adjoints
of each other under the grid's quadrature weights, so the discrete Laplacian is
symmetric and non-positive. The crate checks these identities at runtime (see
[Structural contracts](#structural-contracts)).

## Contents

| Type | Purpose |
|---|---|
| `Grid<T, D>` | A uniform grid: cell counts, spacing and a `Boundary` for each axis. Validated by `Grid::new`. |
| `Boundary` | Per-axis treatment: `Periodic`, `Dirichlet0` or `Neumann0`. |
| `Field<T, D>` | A row-major scalar field, stored at cell centres or on the faces normal to one axis. |
| `Centering` | Where a `Field`'s unknowns live: `Cell` or `Face(axis)`. |
| `Operators<T, D>` | The operators: `gradient`, `divergence`, `laplacian`, `central_difference` and `verify`. |
| `ContractReport` | The outcome of one structural check: its name, residual, tolerance and pass flag. |
| `GridError` | Why `Grid::new` refused its input: a zero-cell axis or a bad spacing. |

## Layout

A `Field` is stored row-major, with the last axis varying fastest. Scalars are
cell-centred with shape `grid.shape()`. A gradient has one face-centred field
per axis, and its shape is given by `grid.face_shape(axis)`:

- On a non-periodic axis of `n` cells, there are `n + 1` faces. The first and
  last are on the walls.
- On a periodic axis of `n` cells, there are `n` faces, one per cell.

Walls sit half a cell outside the first and last cell centres. The face weight
used by the contracts is the cross-sectional volume, halved for wall faces.

## Structural contracts

Operators are checked against the identities they must satisfy, not only
against known solutions:

| Contract | Identity |
|---|---|
| Adjointness | `<grad u, F> = -<u, div F>` |
| Discrete conservation | `sum(vol * div F)` equals the net wall flux |
| Skew-symmetry (periodic axes) | `<Dx, y> = -<x, Dy>` |
| Laplacian symmetry | `<u, Lv> = <Lu, v>` |
| Laplacian sign | `<u, Lu> <= 0` |
| Constant kernel (no Dirichlet walls) | `L(1) = 0` |

`Operators::new` verifies these in debug builds, and in any build with the
`contracts` feature. A broken stencil or boundary treatment therefore fails at
construction, with a panic. `Operators::verify` returns the individual
`ContractReport`s at any time, in every build profile.

Each check evaluates its identity on three seeded pseudo-random probe fields
and accepts a residual up to a tolerance scaled by machine epsilon and the
number of cells. A passing report is evidence on the probes, not a proof for
every field.

## Boundary conditions

- `Periodic`: the axis wraps. The last cell is the neighbour of the first.
- `Dirichlet0`: the field is zero on the wall. The wall gradient is the
  half-cell difference against zero. Only homogeneous data is supported.
- `Neumann0`: zero flux and zero normal derivative on the wall. The gradient is
  zero on the wall, and any flux stored on a Neumann wall is ignored by
  `divergence`.

## Examples

### Laplacian with Dirichlet walls

```rust
use tpt_math_pde_operators::{Boundary, Centering, Field, Grid, Operators};

fn main() {
    // 16 cells on the unit interval with homogeneous Dirichlet walls.
    let n = 16;
    let h = 1.0 / n as f64;
    let ops = Operators::new(Grid::new([n], [h], [Boundary::Dirichlet0]).unwrap());

    // u(x) = x(1 - x) vanishes on both walls and has u'' = -2.
    let u = Field::from_fn(Centering::Cell, [n], |c| {
        let x = (c[0] as f64 + 0.5) * h;
        x * (1.0 - x)
    });
    let lap = ops.laplacian(&u);
    assert!((lap.get([n / 2]) + 2.0).abs() < 1e-9);
}
```

### Gradient, divergence and the Laplacian

The gradient of a cell field is a list of face fields, one per axis. The
Laplacian is exactly `divergence(gradient(u))`.

```rust
use tpt_math_pde_operators::{Boundary, Centering, Field, Grid, Operators};

fn main() {
    let (n, h) = (4, 0.25_f64);
    let ops = Operators::new(Grid::new([n], [h], [Boundary::Dirichlet0]).unwrap());
    let u = Field::from_fn(Centering::Cell, [n], |c| c[0] as f64 + 1.0); // 1, 2, 3, 4

    let grad = ops.gradient(&u);
    assert_eq!(grad.len(), 1);
    assert_eq!(grad[0].shape(), [5]);
    assert_eq!(grad[0].get([0]), 8.0); // left wall: 2 * u[0] / h
    assert_eq!(grad[0].get([1]), 4.0); // interior face: (u[1] - u[0]) / h
    assert_eq!(grad[0].get([4]), -32.0); // right wall: -2 * u[3] / h

    assert_eq!(ops.laplacian(&u), ops.divergence(&grad));

    // A constant field has a non-zero Laplacian next to a Dirichlet wall.
    let ones = Field::from_fn(Centering::Cell, [n], |_| 1.0);
    let lap = ops.laplacian(&ones);
    assert_eq!(lap.get([0]), -32.0); // -2 / h^2
    assert_eq!(lap.get([1]), 0.0);
}
```

### Periodic central difference

```rust
use core::f64::consts::PI;
use tpt_math_pde_operators::{Boundary, Centering, Field, Grid, Operators};

fn main() {
    let n = 8;
    let h = 2.0 * PI / n as f64;
    let ops = Operators::new(Grid::new([n], [h], [Boundary::Periodic]).unwrap());

    // A ramp 0, 1, ..., 7. Interior points see slope 1 / h; the wrap-around
    // point 0 sees (1 - 7) / (2h).
    let u = Field::from_fn(Centering::Cell, [n], |c| c[0] as f64);
    let d = ops.central_difference(&u, 0);
    assert!((d.get([3]) - 1.0 / h).abs() < 1e-9);
    assert!((d.get([0]) + 3.0 / h).abs() < 1e-9);
}
```

### Two-dimensional grid with zero-flux walls

```rust
use tpt_math_pde_operators::{Boundary, Centering, Field, Grid, Operators};

fn main() {
    let grid = Grid::new([8, 8], [0.125_f64, 0.125], [Boundary::Neumann0; 2]).unwrap();
    let ops = Operators::new(grid);

    // Zero flux on every wall: constants are in the kernel of the Laplacian.
    let ones = Field::from_fn(Centering::Cell, [8, 8], |_| 1.0);
    assert!(ops.laplacian(&ones).as_slice().iter().all(|x| x.abs() < 1e-12));
}
```

### Neumann walls ignore stored wall flux

```rust
use tpt_math_pde_operators::{Boundary, Centering, Field, Grid, Operators};

fn main() {
    let ops = Operators::new(Grid::new([3], [1.0_f64], [Boundary::Neumann0]).unwrap());

    let mut flux = Field::<f64, 1>::zeros(Centering::Face(0), [4]);
    flux.set([1], 1.0);
    flux.set([2], 2.0);
    let clean = ops.divergence(&[flux.clone()]);

    // Values on the Neumann walls do not change the result.
    flux.set([0], 5.0);
    flux.set([3], -7.0);
    assert_eq!(ops.divergence(&[flux]), clean);
}
```

### Inspecting the contracts

```rust
use tpt_math_pde_operators::{Boundary, Grid, Operators};

fn main() {
    let grid = Grid::new(
        [4, 3, 5],
        [0.5_f64, 0.25, 1.0],
        [Boundary::Periodic, Boundary::Dirichlet0, Boundary::Neumann0],
    )
    .unwrap();
    let reports = Operators::new(grid).verify();
    assert!(reports.iter().all(|r| r.passed));
    for r in &reports {
        println!("{}: residual {:e} <= {:e}", r.name, r.residual, r.tolerance);
    }
}
```

## Limits

- Grids are uniform along each axis. Spacing is one value per axis.
- Boundary data is homogeneous. `Dirichlet0` is zero on the wall; there is no
  way to set a non-zero wall value.
- `central_difference` requires a periodic axis and panics otherwise.
- Shape and centring errors in `gradient`, `divergence` and `central_difference`
  panic. `Grid::new` is the only fallible constructor and returns `GridError`.
- Indexing is by `[usize; D]`. `Field::get` and `Field::set` panic when an index
  is out of range.

## Not in scope

- Curl and other vector operators beyond gradient and divergence.
- Higher-order stencils. The Laplacian and gradient are second order.
- Non-uniform or curvilinear grids.
- Time integration, linear solvers and any PDE solver.

## Features

- `std` (default): enables `alloc` and the `std` support of `tpt-math-numeric`.
- `alloc`: forwards the `alloc` feature to `tpt-math-numeric`. Fields and the
  gradient are `Vec`-backed, so the crate uses the `alloc` crate in every
  configuration.
- `contracts`: keeps the structural contracts active in release builds. Without
  it, `Operators::new` checks them only in debug builds. `verify` always runs.

## Minimum supported Rust version

Rust 1.85, inherited from the `tpt-math` workspace.

## Part of tpt-math

Part of [tpt-math](https://github.com/tpt-solutions/tpt-math), the numeric
substrate for the TPT science / engineering / formal stack. It depends only on
`tpt-math-numeric`, so it can be used on its own.

Licensed under MIT OR Apache-2.0.
