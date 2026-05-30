# VectorTopK

A small C++ vector search engine for dynamic Top-K nearest-neighbor queries.

[??? README](README.zh-CN.md)

This project started as a freshman Data Structures and Algorithms final project, then was cleaned up as an open-source learning repository for classmates and other beginners interested in vector search. It implements a lightweight in-memory vector database that supports inserting vectors, deleting vectors, and querying the Top-K most similar vectors by either squared L2 distance or inner product.

The current goal is educational: make vector search, embeddings, and retrieval-augmented generation infrastructure easier to study from a compact C++ codebase.

## Quick Start

```bash
g++ -O2 -std=c++11 -march=native src/main.cpp -o vector_topk
./vector_topk examples/sample.in examples/sample.out
cat examples/sample.out
```

Expected output:

```text
1 2
3 1
2 3
```

On Windows with the Dev-C++ bundled compiler:

```powershell
& 'C:\Program Files (x86)\Dev-Cpp\MinGW64\bin\g++.exe' -O2 -std=c++11 -march=native .\src\main.cpp -o .\vector_topk.exe
.\vector_topk.exe .\examples\sample.in .\examples\sample.out
Get-Content .\examples\sample.out
```

## Features

- Dynamic vector operations: `ADD`, `DELETE`, and `QUERY`
- Top-K retrieval with deterministic tie-breaking by smaller id
- Two query engines:
  - `FlatVDB`: exact linear scan, optimized for high-dimensional or batched queries
  - `KDTree`: dynamically rebuilt KD-tree for lower-dimensional workloads
- Supports two similarity modes:
  - `QUERY 0`: squared L2 distance, smaller is better
  - `QUERY 1`: inner product, larger is better
- SIMD-accelerated dot product when SSE2 or AVX2 is available
- Fast buffered input/output for large benchmark files

## Input Format

The first line contains:

```text
d q
```

Where `d` is the vector dimension and `q` is the number of operations.

Each operation is one of:

```text
ADD id v1 v2 ... vd
DELETE id
QUERY type k v1 v2 ... vd
```

`type = 0` means L2 distance search. `type = 1` means maximum inner product search.

For each query, the program prints the ids of the Top-K vectors in ranked order. If the database is empty, it prints `EMPTY`.

## Example

```text
2 7
ADD 1 1 0
ADD 2 0 1
ADD 3 2 2
QUERY 0 2 1 1
QUERY 1 2 1 0
DELETE 1
QUERY 0 2 1 1
```

Expected output:

```text
1 2
3 1
2 3
```

## Build

With a C++11 compiler:

```bash
g++ -O2 -std=c++11 -march=native src/main.cpp -o vector_topk
```

Or with CMake:

```bash
cmake -S . -B build
cmake --build build --config Release
```

## Run

```bash
./vector_topk examples/sample.in examples/sample.out
cat examples/sample.out
```

On Windows PowerShell, using the Dev-C++ bundled MinGW compiler:

```powershell
& 'C:\Program Files (x86)\Dev-Cpp\MinGW64\bin\g++.exe' -O2 -std=c++11 -march=native .\src\main.cpp -o .\vector_topk.exe
.\vector_topk.exe .\examples\sample.in .\examples\sample.out
Get-Content .\examples\sample.out
```

On Windows PowerShell, after building with CMake:

```powershell
.\build\Release\vector_topk.exe .\examples\sample.in .\examples\sample.out
Get-Content .\examples\sample.out
```

The program also writes a small timing file next to the output path, for example `examples/sample.out.time`.

## Test

Run the sample and basic query regression tests with PowerShell:

```powershell
.\scripts\run_tests.ps1
```

The test runner builds `src/main.cpp`, executes the checked-in fixtures, and compares outputs against the expected files.

## Roadmap

- Split the current single-file implementation into reusable headers and source files
- Add automated tests for L2, inner-product, deletion, and empty-database behavior
- Add a small benchmark generator
- Add documentation that connects the vector search engine to embeddings and simple RAG demos
- Explore optional integrations with common vector formats

## Documentation

- [Design notes](docs/design.md) explain the current FlatVDB and KD-tree query engines.

## Project Status

This is an early-stage open-source learning project. The implementation is usable as a compact vector-search demo, but the public API and file layout may change as the project is cleaned up.

## License

MIT License.

