# Design Notes

This document explains the current implementation at a high level. The project is intentionally compact, but the internals are split into several conceptual parts.

## Operation Model

The engine receives a sequence of operations:

- `ADD id vector`: insert or register a vector id with integer coordinates.
- `DELETE id`: remove an active vector id.
- `QUERY type k vector`: return the Top-K matching ids.

Two query types are supported:

- `type = 0`: squared L2 distance. Smaller distance ranks higher.
- `type = 1`: inner product. Larger inner product ranks higher.

When two vectors have the same score, the smaller id ranks first. This keeps output deterministic.

## FlatVDB

`FlatVDB` stores vectors in contiguous memory and scans all active vectors for each query. It is exact and simple. To keep it fast, the implementation:

- stores coordinates as `int16_t`
- caches vector norms for L2 distance
- uses a fixed-size heap for Top-K selection
- computes dot products with SSE2 or AVX2 when available
- batches consecutive queries in high-dimensional workloads

This path is useful for dense, high-dimensional, or heavily batched query patterns where linear memory access can be efficient.

## KDTree

`KDTree` is used for lower-dimensional workloads. It supports dynamic insertion and deletion with periodic subtree rebuilding. Each node stores bounding boxes for its subtree, which are used to prune search:

- L2 queries use lower bounds from the query point to a subtree bounding box.
- Inner-product queries use an optimistic upper bound from coordinate ranges.

The implementation keeps deleted nodes as inactive until rebuilds clean them up, which avoids expensive full-tree restructuring on every deletion.

## Current Limitations

- The project is currently a single-file implementation.
- Vectors are integer-valued and limited by `int16_t` storage.
- Top-K heap buffers are sized for small K values.
- There is no stable library API yet; the command-line format is the primary interface.

## Planned Improvements

- Split `FlatVDB`, `KDTree`, and I/O into separate modules.
- Add unit tests for ranking, deletion, empty database behavior, and tie-breaking.
- Add benchmark generation tools.
- Add examples that connect the engine to embedding-based retrieval and simple RAG workflows.
