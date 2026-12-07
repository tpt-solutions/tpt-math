# tpt-math-graph

Graph mathematics for the `tpt-math` substrate: adjacency structures,
topological sort, traversal, connectivity, shortest paths, minimum spanning
trees and maximum flow.

The crate is a thin layer over [`petgraph`](https://crates.io/crates/petgraph)
(dual `Apache-2.0 OR MIT`). Graph storage and several algorithms are
re-exported from petgraph unchanged. Shortest paths, max-flow and a few helpers
are implemented here, with error reporting for invalid weights.

The crate is `#![no_std]` with `alloc` and forbids `unsafe` code.

## Contents

| Item | Source | Purpose |
|---|---|---|
| `Graph`, `StableGraph`, `GraphMap`, `NodeIndex`, `EdgeIndex`, `Directed`, `Undirected` | petgraph, re-exported | Graph storage and indices. |
| `toposort` | petgraph, re-exported | Topological order of a directed acyclic graph. |
| `bfs_order`, `dfs_order` | this crate | Reachable nodes in breadth-first or depth-first preorder. |
| `has_path`, `is_cyclic`, `connected_components`, `strongly_connected_components` | this crate, wrapping petgraph | Reachability and connectivity. |
| `minimum_spanning_tree` | this crate, wrapping petgraph | Kruskal's algorithm; returns edges. |
| `dijkstra`, `try_dijkstra` | this crate | Shortest-path distances from one source. |
| `dijkstra_path` | this crate | Shortest path to one target, as cost and node sequence. |
| `astar`, `try_astar` | this crate | A* search to the first node satisfying a goal predicate. |
| `max_flow`, `MaxFlow` | this crate | Maximum flow by Edmonds–Karp. |
| `GraphError` | this crate | Errors for invalid weights and bad arguments. |

`petgraph` is also re-exported as `tpt_math_graph::petgraph`, for anything not
listed here.

## Design rules

- **Weights are checked, not assumed.** Dijkstra, A* and max-flow require
  non-negative weights (and finite capacities for max-flow). The plain
  functions (`dijkstra`, `astar`) panic on a bad weight. The `try_` variants
  and `dijkstra_path` return `GraphError::InvalidWeight` instead.
- **Directed where the algorithm needs it.** Shortest paths, max-flow, `has_path`,
  `is_cyclic` and `strongly_connected_components` take a directed
  `Graph`. `bfs_order`, `dfs_order`, `connected_components` and
  `minimum_spanning_tree` accept either direction type.
- **Where the work runs.** `dijkstra` uses petgraph's implementation when the
  `std` feature is on, and the crate's own heap-based loop otherwise.
  `dijkstra_path`, `astar`, `try_astar` and `max_flow` always run the crate's
  own code, so they behave the same on every feature set.

## Examples

### Shortest path

```rust
use tpt_math_graph::{dijkstra_path, Graph};

let mut g: Graph<(), f64> = Graph::new();
let a = g.add_node(());
let b = g.add_node(());
let c = g.add_node(());
g.add_edge(a, b, 1.0);
g.add_edge(b, c, 1.0);
g.add_edge(a, c, 5.0);

// The cheaper two-hop route beats the direct edge.
let (cost, path) = dijkstra_path(&g, a, c).unwrap().unwrap();
assert_eq!(cost, 2.0);
assert_eq!(path, vec![a, b, c]);
```

`dijkstra_path` returns `Ok(None)` when the target cannot be reached.

### Distances from one source

```rust
use tpt_math_graph::{dijkstra, Graph};

let mut g: Graph<(), f64> = Graph::new();
let a = g.add_node(());
let b = g.add_node(());
let c = g.add_node(());
g.add_edge(a, b, 2.0);
g.add_edge(b, c, 3.0);

// Distances are keyed by node index. Passing `None` as the target computes all of them.
let dist = dijkstra(&g, a, None);
assert_eq!(dist[&a.index()], 0.0);
assert_eq!(dist[&c.index()], 5.0);
```

### A* with a heuristic

```rust
use tpt_math_graph::{astar, Graph};

let mut g: Graph<(), f64> = Graph::new();
let a = g.add_node(());
let b = g.add_node(());
let c = g.add_node(());
g.add_edge(a, b, 1.0);
g.add_edge(b, c, 1.0);

// A zero heuristic is admissible everywhere; it turns A* into Dijkstra.
let (cost, path) = astar(&g, a, |n| n == c, |_| 0.0).unwrap();
assert_eq!(cost, 2.0);
assert_eq!(path, vec![a, b, c]);
```

The heuristic must never overestimate the remaining cost. An overestimate can
return a path that is not the shortest.

### Maximum flow

```rust
use tpt_math_graph::{max_flow, Graph};

let mut g: Graph<&str, f64> = Graph::new();
let s = g.add_node("s");
let a = g.add_node("a");
let t = g.add_node("t");
g.add_edge(s, a, 3.0);
g.add_edge(a, t, 2.0);

// The bottleneck is a -> t, so only 2 units can reach the sink.
let flow = max_flow(&g, s, t).unwrap();
assert_eq!(flow.value, 2.0);
```

`MaxFlow::edge_flow` gives the flow on each edge, indexed by `EdgeIndex::index()`.

### Ordering, reachability and connectivity

```rust
use tpt_math_graph::{has_path, is_cyclic, toposort, Graph};

let mut g: Graph<&str, ()> = Graph::new();
let shirt = g.add_node("shirt");
let tie = g.add_node("tie");
let jacket = g.add_node("jacket");
g.add_edge(shirt, tie, ());
g.add_edge(tie, jacket, ());

assert!(!is_cyclic(&g));
assert!(has_path(&g, shirt, jacket));
assert!(!has_path(&g, jacket, shirt));

let order = toposort(&g, None).unwrap();
assert_eq!(order, vec![shirt, tie, jacket]);
```

`toposort` is petgraph's function. On a cyclic graph it returns petgraph's
`Cycle` error, not `GraphError::Cycle`. See [Errors](#errors).

### Minimum spanning tree

```rust
use tpt_math_graph::{minimum_spanning_tree, Graph};

let mut g: Graph<(), f64> = Graph::new();
let a = g.add_node(());
let b = g.add_node(());
let c = g.add_node(());
g.add_edge(a, b, 1.0);
g.add_edge(b, c, 2.0);
g.add_edge(a, c, 5.0);

let edges = minimum_spanning_tree(&g);
let total: f64 = edges.iter().map(|&(_, _, w)| w).sum();
assert_eq!(total, 3.0);
```

## Errors

`GraphError` is `#[non_exhaustive]`, so match it with a wildcard arm.

| Variant | Returned by | Meaning |
|---|---|---|
| `InvalidWeight` | `try_dijkstra`, `try_astar`, `dijkstra_path`, `max_flow` | An edge weight is negative or NaN. For `max_flow`, a capacity is also rejected if it is infinite. |
| `SourceEqualsSink` | `max_flow` | The source and sink are the same node. |
| `Cycle` | not returned by any function in this crate | Reserved. `toposort` reports cycles with petgraph's own `Cycle` error type. |

The panicking helpers `dijkstra` and `astar` panic with the same condition
that `try_dijkstra` and `try_astar` report as `InvalidWeight`.

## Limits

- Shortest-path and max-flow functions use `f64` weights. Results are subject to
  ordinary floating-point rounding.
- Max-flow uses Edmonds–Karp. It runs in O(V·E²) time, which is adequate for
  moderate graphs but is not the fastest known method for large ones.
- `StableGraph` and `GraphMap` are re-exported only. The algorithms in this crate
  take petgraph's `Graph` type, not these two.

## Features

| Feature | Default | Enables |
|---|---|---|
| `std` | yes | `std` for `petgraph` and `tpt-math-numeric`, and `alloc`. It also switches `dijkstra` to petgraph's implementation. |
| `alloc` | no | Forwards to `tpt-math-numeric/alloc`. The crate always links `alloc`, so a `no_std` build still needs a global allocator. |

For a `no_std` build, use `default-features = false`. Add `features = ["alloc"]`
when the numeric dependency also needs its allocator-backed items.

## Minimum supported Rust version

Rust 1.85, inherited from the `tpt-math` workspace.

## Part of tpt-math

Part of [tpt-math](https://github.com/tpt-solutions/tpt-math), the numeric
substrate for the TPT science / engineering / formal stack.

Licensed under MIT OR Apache-2.0.
