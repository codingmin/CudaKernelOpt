# C++ 编码规范（初版）

> 参考：[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html)、[C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)
>
> 适用范围：本项目全部 C++/CUDA 代码。规范与 CVModelDeploy 保持一致（基于 Google 风格裁剪），结合本项目（CUDA kernel 优化练习）的实际做了明确偏离，偏离项见第 1 节。
>
> 状态：初版（v0.1）；对规范本身的修改需先改本文件再改代码。

## 1. 与 Google 规范的偏离项（本项目明确不采纳的部分）

| # | Google 规范 | 本项目约定 | 原因 |
|---|---|---|---|
| D1 | 禁止异常 | **允许异常**，不可恢复错误用 `throw` | 代码统一用 `std::runtime_error`/`std::invalid_argument` 表达失败，`main` 捕获后打印并返回非零 |
| D2 | 行宽 80 列 | **行宽上限 100 列** | CUDA 长签名下 80 过于局促 |
| D3 | 成员变量尾下划线 `name_` | **`m_` 前缀**（如 `m_handle`） | 一眼区分成员/局部 |
| D4 | 文件名 snake_case（`my_class.cc`） | **文件名与主类同名 PascalCase**（`GemmCommon.h`/`GemmCommon.cpp`）；头文件扩展名 `.h`，声明在 `.h`、实现在 `.cpp`；只有头文件的小工具（`Bench.h`）例外，实现直接写在头文件里；device 代码只能放 `.cu`；单测目录按 `src/` 子目录一一对应，文件名 `test_` + 被测文件名（`test/gemm/test_GemmCommon.cpp`） | 文件即类 |
| D5 | 局部变量 snake_case，禁匈牙利前缀 | **局部变量 snake_case，不使用匈牙利前缀** | 与 Google 规范一致 |
| D6 | 缩进 2 空格 | **2 空格、禁止 Tab** | 与 Google 规范一致 |
| D7 | 函数 PascalCase | **`__global__` kernel 用 `<op>_v<N>_<variant>`**（`relu_v2_float4`、`softmax_v7_warp_float4`、`conv2d_v3_implicit_gemm`），N 是优化步骤序号，variant 是手法；对应启动函数用 PascalCase `Launch` + kernel 名（`LaunchReluV2Float4`）。GEMM 沿用最早的 `g<N>_<variant>`（`g0_naive` → `LaunchG0Naive`） | kernel 名是优化序列的标识，直接出现在 benchmark 表格、ncu 报告和 `docs/` 里，一眼看出版本演进；多个算子共用 `docs/`、`ncuFile/` 和测试可执行文件，名字必须带算子前缀 |

除上表外，一律遵循 Google 规范。

## 2. 总原则

1. **可读性第一**：代码首先给人读，其次给编译器。禁止炫技式写法。
2. **一致性高于个人偏好**：与存量文件风格冲突时，改该文件内的代码遵循存量风格；新文件遵循本规范。
3. **RAII 管理一切资源**：设备内存、cuBLAS 句柄一律用对象生命周期管理（`GemmCase`、`CublasHandle`），禁止裸 `new`/`delete` 管理所有权。
4. **先测量后优化**：性能相关修改必须附 ncu 数据（报告放 `ncuFile/`），优化后必须复测正确性和性能。

## 3. 命名规范

| 元素 | 规则 | 正例 | 反例 |
|---|---|---|---|
| 类型/类/结构体/枚举 | PascalCase | `GemmCase`, `CublasHandle`, `KernelDef` | `gemm_case` |
| 函数/方法 | PascalCase | `LaunchG0Naive()`, `SelectKernels()`, `RelErr()` | `launch_g0_naive()` |
| `__global__` kernel | `<op>_v<N>_<variant>`（偏离项 D7） | `relu_v0_naive`, `conv2d_v7_kcontig` | `NaiveKernel` |
| 局部变量/参数 | snake_case，不用匈牙利前缀 | `block_dim`, `rel_err` | `szBlockDim` |
| 成员变量 | `m_` + snake_case（偏离项 D3） | `m_handle`, `m_rel_err` | `handle_` |
| 常量（含 enum 值） | `k` + PascalCase | `kFixedMnk`, `kTileRows` | `MAX_MNK` |
| 宏 | 尽量不用；必须时全大写+项目前缀 | `CUDAKERNELOPTEXERCISE_CUDA_CHECK` | `CHECK`（易冲突） |
| CMake 选项 / 变量 | 项目前缀 + 全大写 | `CUDAKERNELOPTEXERCISE_BUILD_TESTS` | `BUILD_TESTS` |
| CMake 目标 / 函数 | snake_case；第三方库别名 `CudaKernelOptExercise::<lib>` | `relu_kernels`、`relu_common`、`cudnn_handle`、`reference_rpath()`、`CudaKernelOptExercise::cudnn` | `ReluKernels` |
| 命名空间 | snake_case（只用匿名命名空间） | `namespace {}` | `namespace Gemm {}` |
| 布尔量 | 语义化 is/has/can 前缀 | `is_initialized`, `has_cached` | `flag1`, `bResult` |

## 4. 头文件

### 4.1 #define 保护宏

格式 `<项目>_<文件名大写>_H_`，**禁止下划线开头**（`_XXX_H_` 中的前导下划线是保留标识符）：

```cpp
#ifndef CUDAKERNELOPTEXERCISE_GEMM_COMMON_H_   // ✅
#define CUDAKERNELOPTEXERCISE_GEMM_COMMON_H_
...
#endif

#ifndef _GEMM_COMMON_H_                       // ❌ 前导下划线是保留的
```

### 4.2 include 顺序

本文件对应的头文件 → CUDA/第三方库头 → C++ 标准库 → 测试框架 → 本项目头，各组间空行（`.clang-format` 设 `SortIncludes: Never`，顺序靠人工维护）：

```cpp
#include "gemm/GemmCommon.h"        // ① 对应头文件（验证自包含）
#include <cuda_runtime.h>           // ② CUDA / 第三方
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>                   // ③ C++ 标准库
#include <gtest/gtest.h>            // ④ 测试框架（仅测试文件）
#include "GpuTest.h"                // ⑤ 本项目头
#include "common/CudaCheck.h"
```

- 测试文件没有一一对应的头文件时，被测组件的头文件放在"对应头文件"位置。
- 项目内头文件一律带 `src/` 下的相对路径（`"common/Bench.h"`、`"gemm/GemmKernels.h"`），include 路径只加 `src/` 根。

### 4.3 其他规则

- 头文件必须自包含（单独编译它应通过）。
- 禁止在头文件中 `using namespace`；`.cpp` 中也避免。
- 内联函数只在小型工具（`Bench.h`）里使用；`.cu` 文件里 `__global__` 之外的辅助函数放匿名命名空间，不暴露到头文件。
- 前向声明可用但不要滥用（能用 include 就 include，除非明确为了减编译依赖）。

## 5. 类与结构体

```cpp
class CublasHandle {
 public:
  CublasHandle();
  ~CublasHandle();

  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;

  cublasHandle_t Get() const { return m_handle; }

 private:
  cublasHandle_t m_handle = nullptr;
};
```

- 单参数构造函数必须 `explicit`。
- 类内声明顺序：`public` → `protected` → `private`；每组内：类型别名 → 常量 → 构造/析构 → 方法 → 数据成员。
- 初始化列表顺序必须与成员声明顺序一致（编译器 `-Wreorder` 会查）。
- 需要析构/拷贝/移动中任意一个时，五者全部显式定义（或 delete）。
- 继承默认 `public`，虚函数一律 `override` 关键字标注。

## 6. 函数

- 参数顺序：**输入在前，输出在后**（`VerifyKernels(gemm, selected, results)`）。
- 大对象传 `const&`；小对象按值传；需要修改的输出用指针或非const引用。
- 单个函数不超过 ~60 行；嵌套不超过 4 层，超过就拆分。
- 谨慎使用函数重载，避免仅参数为引用/值之别的重载。

## 7. 现代 C++（C++20）使用规则

- 裸指针只表示"不拥有"（观察者/出参，如 `const float* A() const`），禁止 `delete` 别人给你的指针；设备内存由 `GemmCase::Destroy()` 释放，析构函数兜底。
- `auto`：类型显然（迭代器、`make_unique` 结果）时用；接口边界和数值类型慎用。
- `const`/`constexpr` 能加则加；编译期常量用 `constexpr` 不用 `#define`。
- 遍历用 range-for；需要下标参与逻辑时才用下标循环。
- 强制转换只用 `static_cast`/`reinterpret_cast`（尽量不用），**禁止 C 风格 `(T)x`**。

## 8. 错误处理（偏离 Google：允许异常）

- **不可恢复/违反契约**：抛异常，消息带上下文：

```cpp
if (m_n <= 0 || m_m <= 0 || m_k <= 0) {
  throw std::invalid_argument("GemmCase::Init: dims must be positive");
}
```

- 参数错误用 `std::invalid_argument`，状态错误（重复 `Init`）用 `std::logic_error`，运行时错误（CUDA/cuBLAS 失败）用 `std::runtime_error`。
- 析构函数、`noexcept` 函数内**禁止抛异常**（`GemmCase::Destroy() noexcept`）。
- 不吞异常：`Init` 中途失败时先 `Destroy()` 再 `throw;`，不留半初始化状态。

## 9. CUDA 专项规范（本项目核心）

### 9.1 CUDA 错误检查

每次 CUDA Runtime API 调用必须检查返回值，统一用检查宏（`common/CudaCheck.h`）：

```cpp
CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, gemm.OutputBytes()));
```

cuBLAS 调用用 `CheckCublas(status, "cublasSgemm")`。kernel 启动后用 `cudaGetLastError()` 捕获配置错误，再 `cudaDeviceSynchronize()` 捕获运行时错误（`TimeLaunch` 内部已包含同步与检查）。

### 9.2 GPU 资源生命周期

- 设备内存、cuBLAS 句柄**初始化一次、全程复用**：`GemmCase::Init` 分配 A/B/C/ref 四块缓冲并上传输入，`Destroy` 释放。
- **禁止在计时区间内** `cudaMalloc`/`cudaFree`/`cudaMemcpy`（隐式同步 + 毫秒级开销会污染数据）。
- 结果回传只在 `Verify` 里做，benchmark 循环中不回传。

### 9.3 Kernel

- 文件：每个 kernel 一个 `src/<op>/<Op>V<N><Variant>.cu`（常量、`__global__` kernel、启动函数；GEMM 为 `src/gemm/GemmG<N><Variant>.cu`），kernel 间共用的 inline device 代码放 `<Op>Detail.cuh`（GEMM 为 `GemmCpAsync.cuh`），声明统一在 `<Op>Kernels.h`，一起编译成静态库 `<op>_kernels`；对标库 kernel 放 `<Op>Ref.cu`，用 `CUDAKERNELOPTEXERCISE_HAS_<LIB>` 宏保护；`.cpp` 由 g++ 编译，不能出现 `__global__` 或 `<<<>>>`。
- 命名：`<op>_v<N>_<variant>`（偏离项 D7），启动函数 `Launch` + PascalCase kernel 名。
- 多个版本共用的常量、`__host__` 辅助函数（如 `ReluGridBlocks256`、`LaunchReluScalar` 回退路径）放独立的 `.cu`，在 `<Op>Kernels.h` 声明；后一版只能依赖前一版的文件，不能反过来。
- 入口指针加 `const` 和 `__restrict__`，边界检查必须存在（`if (row >= m || col >= n) return;`）。
- 启动配置常量（tile 尺寸）用 `constexpr` 放匿名命名空间。
- 新增 kernel：`<Op>Kernels.h` 加一行声明，新建 `<Op>V<N><Variant>.cu` 放 kernel 和启动函数并加进所在目录的 `CMakeLists.txt`，`<Op>Case::Kernels()` 注册一项并给出容差，`test/<op>/test_<Op>Kernels.cpp` 的 `kKernels` 加一项。

### 9.4 正确性校验

- 以 `cublasSgemm` 为参考（`CUBLAS_DEFAULT_MATH` 关闭 TF32）；输入四舍五入到 FP16 可表示的值，使误差只来自乘加顺序。
- 相对误差 = 最大绝对误差 / max(|参考|最大值, 1e-9)；容差写在 `KernelDef::tol`，`Verify` 用严格 `<` 比较。
- 每个 kernel 至少覆盖 block 边界、非方阵、单行/单列、1024、4096 这些形状（见 `test/gemm/test_GemmKernels.cpp` 的 `kShapes`）。

### 9.5 性能修改流程

1. `ncu --profile` 取基线 → 2. 单变量修改 → 3. 复测对比（同一指标）→ 4. 报告存 `ncuFile/`，结论写进 `docs/` 和 commit message。
- Release 构建带 `-lineinfo`，ncu 能把 SASS 对应回 `GemmG<N><Variant>.cu` 的源码行。

## 10. 注释

- **代码零注释**（2026-12-21 起全库执行）。
- 说明性内容一律放 README 目录树与 `docs/`；命名自解释；决策过程写进 commit message，不落代码。
- 新代码默认不添加任何注释。

## 11. 格式

- 缩进：新代码 **2 空格**，禁止 Tab（偏离项 D6）。
- 行宽 100 列。
- 所有 `if/for/while` **必须带大括号**（即使单行）：

```cpp
if (row >= m || col >= n) {
  return;
}
```

- `{` 与语句同行，`else` 与 `}` 同行（遵循 Google 风格）。
- switch 的每个 case 必须有 `break`；default 必须存在。
- 指针/引用贴合类型（`float* a`），同一文件内保持一致。

## 12. 测试

- 框架 GoogleTest（`find_package(GTest REQUIRED)`，不依赖 gmock），测试全部放根目录 `test/`，按 `src/` 子目录一一对应。
- 一个测试可执行 `CudaKernelOptExerciseTests`（`test/main.cpp` 提供 `main`），`add_test` 注册给 ctest；`CUDAKERNELOPTEXERCISE_BUILD_TESTS` 默认 ON。
- 测试命名 `TestedClassTest.Method`：类名 + `Test` 后缀，方法名描述被测行为（`GemmCaseTest.InitTwiceThrows`）。
- 每个 public 接口都要有测试，至少覆盖：初始状态（`DefaultStateIsEmpty`）、全部会改状态的 public 接口、参数边界（`InitRejectsNonPositiveShapeAndStaysEmpty`、`VerifyReportsMismatchAtToleranceBoundary`）。
- 需要 GPU 的测试继承 `GpuTest`（`test/GpuTest.h`）：没有 CUDA 设备时 `GTEST_SKIP()`，CI 无显卡也能通过；`Handle()` 返回已建好的 cuBLAS 句柄。
- 形状覆盖用参数化测试（`INSTANTIATE_TEST_SUITE_P`），每个形状一个有意义的名字；fixture 类名和套件前缀带算子名（`ReluLaunchTest` / `ReluKernels`），gtest 用「套件名 + 测试名」全局唯一标识测试，不同算子重名会在启动时报错。

## 13. 工具链

- **clang-format**：仓库提供 `.clang-format`（Google 基础 + 行宽 100 + `SortIncludes: Never` + `FixNamespaceComments: false`），提交前 `clang-format -i` 格式化；`.cu` 文件同样格式化。
- 构建：`src/<op>/CMakeLists.txt` 定义静态库 `<op>_kernels`（device 代码）、`<op>_common`（host 代码，链接 `<op>_kernels`、`CUDA::cudart`）、可执行 `<op>`（固定形状回归）和 `<op>_bench`（可配置 benchmark），可执行文件放 `build/` 根目录；`test/CMakeLists.txt` 定义 `CudaKernelOptExerciseTests`。可执行目标名用小写 snake_case（它们是命令行命令，和 CVModelDeploy 的 PascalCase 示例程序不同）。
- 对标库：`cmake/References.cmake` 在 `third_party/<lib>`（symlink，已 gitignore）或 `CUDAKERNELOPTEXERCISE_<LIB>_ROOT` 下找 cuDNN（`include/cudnn.h` + `lib/libcudnn.so*`）和 CUTLASS（header-only），用 `check_source_compiles` 探测 `cub::DeviceTransform`；找到的库成为目标 `CudaKernelOptExercise::<lib>`，算子目录用 `if(CUDAKERNELOPTEXERCISE_HAS_<LIB>)` 加 `target_compile_definitions(... PUBLIC CUDAKERNELOPTEXERCISE_HAS_<LIB>)` 并链接，源码里用同名宏保护对标代码，CI（无 cuDNN / CUTLASS）自动只编译手写 kernel 和 memcpy。链接了 cuDNN 的可执行文件调用 `reference_rpath(<targets>)` 把 `BUILD_RPATH` 指向库目录。
- 多算子共用的 harness：`common/OpBench.h`（`OpKernelDef` 注册项、`SelectOpKernels` / `VerifyOpKernels` / `BenchOpKernels` / `RunOpCase`，Case 需要提供 `Kernels()`、`ClearOutput()`、`Verify(name, tol)`、`RelErr()`、`Metric()`）、`common/DeviceBuffer.h`（RAII 设备缓冲）、`common/CudnnHandle.h`（cuDNN 句柄与描述符 RAII）。
- nvcc 不识别 `-Wall`，告警统一用 `-Xcompiler -Wall,-Wextra`（根 `CMakeLists.txt`，CXX 和 CUDA 各用一条 genex，不能用 `;` 合并）。
- 默认 `CMAKE_CUDA_ARCHITECTURES=native`；无显卡的机器（如 CI）用 `-DCMAKE_CUDA_ARCHITECTURES=89` 指定。
- `scripts/run_all.sh`：配置 + 构建 + ctest + 跑一次 `gemm` / `relu` / `softmax`；CI（`.github/workflows/ci.yml`）用 CUDA 12.8 apt 包在 ubuntu-24.04 上做同样的事。
- 新源文件加进所在目录的 `CMakeLists.txt`；根 `CMakeLists.txt` 已声明 `project(... CXX CUDA)`。

## 14. Code Review 自检清单

- [ ] 每个 CUDA/cuBLAS 调用是否检查了错误？kernel 启动后是否检查 `cudaGetLastError`？
- [ ] 计时区间内有无 malloc/free/memcpy？
- [ ] 新 kernel 是否对 block 边界、非方阵、单行/单列形状校验过？容差是否写明？
- [ ] 异常消息是否带上下文？析构/noexcept 内是否无抛出？
- [ ] 命名是否符合第 3 节？kernel 是否 `g<N>_<variant>`？头文件保护宏是否无前导下划线？
- [ ] 性能修改是否附了 ncu 数据（`ncuFile/`）？
- [ ] 新代码是否零注释、2 空格、100 列内、大括号齐全、`clang-format` 干净？
- [ ] 每个 public 接口是否有测试？无 GPU 时是否 `GTEST_SKIP()`？

## 15. 参考

- Google C++ Style Guide: https://google.github.io/styleguide/cppguide.html
- C++ Core Guidelines: https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines
- CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
