# VectorTopK

一个用于动态 Top-K 向量检索的轻量级 C++ 搜索引擎。

这个项目最初来自我的《数据结构与算法》课程期末大作业，之后我把它整理成一个开源学习仓库，希望能帮助同学和其他初学者理解向量检索、动态数据结构和 AI 检索基础设施。它实现了一个小型内存向量数据库，可以插入向量、删除向量，并按照 L2 距离或内积相似度查询最相近的 Top-K 向量。

项目目前的主要目标是学习和教学：用一个尽量紧凑的 C++ 代码库，帮助理解向量检索、embedding、向量数据库和 RAG 检索增强生成的基础流程。

[English README](README.md)

## 快速开始

如果已经配置好 `g++`：

```bash
g++ -O2 -std=c++11 -march=native src/main.cpp -o vector_topk
./vector_topk examples/sample.in examples/sample.out
cat examples/sample.out
```

预期输出：

```text
1 2
3 1
2 3
```

如果使用 Dev-C++ 自带的 MinGW 编译器，可以在 PowerShell 中运行：

```powershell
& 'C:\Program Files (x86)\Dev-Cpp\MinGW64\bin\g++.exe' -O2 -std=c++11 -march=native .\src\main.cpp -o .\vector_topk.exe
.\vector_topk.exe .\examples\sample.in .\examples\sample.out
Get-Content .\examples\sample.out
```

## 功能特点

- 支持动态操作：`ADD`、`DELETE`、`QUERY`
- 支持 Top-K 检索，并在分数相同时按更小的 id 排在前面
- 内置两种查询路径：
  - `FlatVDB`：精确线性扫描，适合高维或批量查询场景
  - `KDTree`：动态重建 KD 树，适合较低维度的查询场景
- 支持两种相似度模式：
  - `QUERY 0`：平方 L2 距离，越小越相似
  - `QUERY 1`：内积相似度，越大越相似
- 在支持 SSE2 或 AVX2 的机器上使用 SIMD 加速点积计算
- 使用快速缓冲输入输出，适合较大的测试文件

## 输入格式

第一行包含：

```text
d q
```

其中 `d` 是向量维度，`q` 是操作数量。

之后每一行是一个操作：

```text
ADD id v1 v2 ... vd
DELETE id
QUERY type k v1 v2 ... vd
```

`type = 0` 表示按照 L2 距离查询；`type = 1` 表示按照最大内积查询。

每次查询会输出排名前 K 的向量 id。如果数据库为空，则输出 `EMPTY`。

## 示例

输入：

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

输出：

```text
1 2
3 1
2 3
```

解释：

- 第一次查询使用 L2 距离，向量 `1` 和 `2` 距离相同，所以 id 更小的 `1` 排在前面。
- 第二次查询使用内积相似度，向量 `3` 的内积最大。
- 删除 id 为 `1` 的向量后，最后一次查询只会在剩余向量中查找。

## 编译

使用 C++11 编译器即可。

Linux/macOS 或配置好环境变量的 Windows：

```bash
g++ -O2 -std=c++11 -march=native src/main.cpp -o vector_topk
```

如果使用 Dev-C++ 自带的 MinGW 编译器，可以在 PowerShell 中运行：

```powershell
& 'C:\Program Files (x86)\Dev-Cpp\MinGW64\bin\g++.exe' -O2 -std=c++11 -march=native .\src\main.cpp -o .\vector_topk.exe
```

也可以使用 CMake：

```bash
cmake -S . -B build
cmake --build build --config Release
```

## 运行

Linux/macOS：

```bash
./vector_topk examples/sample.in examples/sample.out
cat examples/sample.out
```

Windows PowerShell：

```powershell
.\vector_topk.exe .\examples\sample.in .\examples\sample.out
Get-Content .\examples\sample.out
```

程序还会在输出文件旁边生成一个简单的耗时文件，例如 `examples/sample.out.time`。

## 设计思路

项目中主要有两套查询引擎：

- `FlatVDB` 会把向量连续存储在内存中，每次查询扫描全部向量。它简单、精确，并且配合 SIMD 和批量查询在高维场景中表现更稳定。
- `KDTree` 会维护一个支持动态插入和删除的 KD 树，并用子树边界框做剪枝。它更适合低维向量场景。

更详细的设计说明可以看：[docs/design.md](docs/design.md)。

## 路线图

- 把当前单文件实现拆分为更清晰的头文件和源文件
- 添加 L2、内积、删除、空数据库、分数相同等场景的自动化测试
- 添加小型 benchmark 数据生成器
- 添加 embedding 和简单 RAG 示例
- 探索和常见向量数据格式的集成

## 当前状态

这是一个早期开源学习项目。它已经可以作为一个紧凑的向量检索 demo 使用，但项目结构、公共接口和文档还会继续改进。

## 许可证

MIT License.
