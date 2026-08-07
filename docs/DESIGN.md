# ztensor 设计文档

> 一个简洁的 C++17 CPU + CUDA tensor 库（不含 autograd）。
>
> 设计原则：**PyTorch 的脸（公共 API），Open3D 的骨架（C++ 实现架构）**。

---

## 0. 文档目的与读者

本文档是 ztensor 的**唯一权威设计依据**，后续所有实现均以此为准。如实现与本文档冲突，以本文档为准（除非显式更新本文档）。

读者：ztensor 的设计与实现者。

---

## 1. 项目定位

| 项 | 取值 |
|---|---|
| 语言标准 | C++17（`CMAKE_CXX_EXTENSIONS OFF`） |
| 后端 | CPU（OpenMP）+ CUDA（NVRTC/cuBLAS 暂不引入） |
| 自动微分 | **不支持** |
| 命名空间 | `zt`（`zt::Tensor`、`zt::empty`） |
| 公共 API 形态 | 仿 PyTorch（`TensorBase.h` + `TensorBody.h` 去除 SymInt/autograd） |
| 内部架构 | 仿 Open3D（Tensor = 视图 + 共享 `Blob`，无 `TensorImpl` 间接层） |
| 分发机制 | 设备 if-else + dtype 宏（**不**引入 PyTorch op dispatcher） |
| 日志 | **spdlog**（系统安装 + `find_package` + compiled 静态库） |

**首期范围**：逐元素四则 + fill/zero/copy；形状操作 view/reshape/permute/transpose/contiguous；规约 sum/mean/max/min。**不含 matmul**（二期）。

---

## 2. 已确认的技术决策

### 2.1 工具链（已验证可用）

| 工具 | 版本 | 用途 |
|---|---|---|
| CMake | 4.3.0 | 构建 |
| CUDA | 13.3 | GPU 后端（nvcc 主机编译器钉到 g++-15：CUDA 13.x 不接受 GCC ≥ 16 的 libstdc++） |
| clang-format | 系统自带 | 代码格式（Google style） |
| clang-tidy | 系统自带 | 静态检查 |
| git-cliff | 2.13.1 | changelog |
| spdlog | 1.15.3 | 内部日志（系统安装） |

### 2.2 工程决策

| 决策 | 选定 | 理由 |
|---|---|---|
| 命名空间 | `zt` | 短名，调用简洁 |
| CPU 并行 | **OpenMP** | `#pragma omp parallel for`，`-fopenmp` |
| 首期算子 | 逐元素四则 + 形状操作 + 规约（无 matmul） | 零第三方依赖，覆盖核心范式 |
| CUDA 默认 | **OFF**（`-DBUILD_CUDA_MODULE=ON` 开启） | 无 GPU 也能编译，CI 友好 |
| spdlog 引入 | **系统安装 + `find_package(spdlog CONFIG)`** | 已装 1.15.3，最轻量 |
| spdlog 模式 | **compiled 静态库** | 链接 `spdlog::spdlog`，编译产物小 |

---

## 3. 参考仓库映射

| 关注点 | 参考来源 | 关键文件 |
|---|---|---|
| Tensor 公共方法签名 | PyTorch | `/home/thetu/git/pytorch/aten/src/ATen/core/TensorBase.h`（手写查询方法） |
| Tensor 运算符形态 | PyTorch | `/home/thetu/git/pytorch/aten/src/ATen/TensorOperators.h`（自由运算符三重载宏） |
| 工厂函数签名 | PyTorch | `/home/thetu/git/pytorch/aten/src/ATen/native/native_functions.yaml` |
| `ScalarType` 枚举 | PyTorch | `/home/thetu/git/pytorch/c10/core/ScalarType.h` |
| `Device`/`DeviceType` | PyTorch | `/home/thetu/git/pytorch/c10/core/Device.h`、`DeviceType.h` |
| `TensorOptions` | PyTorch | `/home/thetu/git/pytorch/c10/core/TensorOptions.h` |
| `ArrayRef`/`SmallVector` | PyTorch | `/home/thetu/git/pytorch/c10/util/ArrayRef.h`、`DimVector.h` |
| **Tensor 内部实现** | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/Tensor.{h,cpp}` |
| `Blob`（内存所有者） | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/Blob.h` |
| `MemoryManager` 分发 | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/MemoryManager.{h,cpp}` |
| `ParallelFor` 并行原语 | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/ParallelFor.h` |
| `Dispatch.h` dtype 宏 | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/Dispatch.h` |
| `Indexer`/`TensorRef` | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/Indexer.h` |
| 算子四件套模式 | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/kernel/BinaryEW{.h,.cpp,CPU.cpp,CUDA.cu}` |
| CUDA 宏（host/device） | Open3D | `/home/thetu/git/Open3D/cpp/open3d/core/CUDAUtils.h` |
| CMake / `-Werror` | Open3D | `/home/thetu/git/Open3D/CMakeLists.txt`、`cmake/Open3DShowAndAbortOnWarning.cmake` |
| spdlog 日志封装 | Open3D | `/home/thetu/git/Open3D/cpp/open3d/utility/Logging.h`（`LogInfo/LogWarning/LogError` 宏） |
| 架构思想 | Open3D | `/home/thetu/git/Open3D/docs/tensor_design_summary.md` |

---

## 4. 架构设计

### 4.1 分层（4 层）

```
┌─────────────────────────────────────────────────────┐
│ 用户 API 层  zt::Tensor + 自由函数(empty/zeros/…)    │  ← PyTorch 形态
├─────────────────────────────────────────────────────┤
│ 算子层  zt::kernel::Op（设备分发 + dtype dispatch）   │  ← Open3D 模式
├─────────────────────────────────────────────────────┤
│ 后端层  OpCPU.cpp / OpCUDA.cu（共享 OpImpl.h）        │
│         + ParallelFor(CPU=OpenMP / CUDA=grid-stride) │
├─────────────────────────────────────────────────────┤
│ 核心层  Tensor / Blob / MemoryManager /              │
│         ScalarType / Device / TensorOptions / Log    │
└─────────────────────────────────────────────────────┘
```

### 4.2 Tensor 核心成员（Open3D 五元组，**不**引入 TensorImpl）

```cpp
namespace zt {

class Tensor {
public:
    // ── 查询（仿 PyTorch TensorBase.h）──────────────
    int64_t dim() const;
    int64_t ndimension() const;            // = dim()
    IntArrayRef sizes() const;
    IntArrayRef strides() const;
    int64_t size(int64_t dim) const;
    int64_t stride(int64_t dim) const;
    int64_t numel() const;
    int64_t nbytes() const;
    int64_t element_size() const;
    bool is_contiguous() const;
    bool defined() const;                  // blob_ != nullptr

    // ── dtype / device ─────────────────────────────
    ScalarType scalar_type() const;
    Device device() const;                 // = blob_->GetDevice()
    bool is_cpu() const;
    bool is_cuda() const;
    TensorOptions options() const;

    // ── 数据访问 ───────────────────────────────────
    void* data_ptr() const;
    template <typename T> T* data_ptr() const;
    template <typename T> T item() const;  // 仅 0-d 张量

    // ── 形状操作（零拷贝视图） ────────────────────
    Tensor contiguous() const;
    Tensor view(IntArrayRef sizes) const;
    Tensor reshape(IntArrayRef sizes) const;
    Tensor permute(IntArrayRef dims) const;
    Tensor transpose(int64_t dim0, int64_t dim1) const;
    Tensor transpose() const;              // 2-D 转置
    Tensor squeeze() const;
    Tensor squeeze(int64_t dim) const;
    Tensor unsqueeze(int64_t dim) const;
    Tensor expand(IntArrayRef sizes) const;
    Tensor broadcast_to(IntArrayRef sizes) const;
    Tensor flatten(int64_t start = 0, int64_t end = -1) const;
    Tensor slice(int64_t dim, int64_t start, int64_t end, int64_t step = 1) const;
    Tensor clone() const;

    // ── 转换 ──────────────────────────────────────
    Tensor to(TensorOptions options, bool copy = false) const;
    Tensor to(ScalarType dtype, bool copy = false) const;
    Tensor to(Device device, ScalarType dtype, bool copy = false) const;
    Tensor cpu() const;
    Tensor cuda() const;

    // ── inplace ───────────────────────────────────
    Tensor& fill_(Scalar v);
    Tensor& zero_();
    Tensor& copy_(const Tensor& src, bool non_blocking = false);
    // `non_blocking` 当前被忽略（H2D/D2H 始终返回前同步，对齐 PyTorch 默认）。
    // `non_blocking=true` 的异步路径为后续增强，见 §8.5.E 验收「非阻塞拷贝接口」。

    // ── 算术（成员 + 自由运算符三重载） ──────────
    Tensor add(const Tensor& other, Scalar alpha = 1) const;
    Tensor sub(const Tensor& other, Scalar alpha = 1) const;
    Tensor mul(const Tensor& other) const;
    Tensor div(const Tensor& other) const;
    Tensor neg() const;
    Tensor& add_(const Tensor& other, Scalar alpha = 1);
    Tensor& sub_(const Tensor& other, Scalar alpha = 1);
    // …（Scalar 重载）

    Tensor operator-() const;              // → neg()
    Tensor& operator+=(const Tensor& o);
    Tensor& operator-=(const Tensor& o);
    Tensor& operator*=(const Tensor& o);
    Tensor& operator/=(const Tensor& o);

    // ── 规约 ──────────────────────────────────────
    Tensor sum(std::optional<ScalarType> dtype = std::nullopt) const;
    Tensor sum(IntArrayRef dims, bool keepdim = false,
               std::optional<ScalarType> dtype = std::nullopt) const;
    Tensor mean(...) const;
    Tensor max(...) const;
    Tensor min(...) const;

private:
    SmallVector<int64_t, 4> shape_;
    SmallVector<int64_t, 4> strides_;      // 以"元素数"计（非字节），支持负 stride
    void* data_ptr_ = nullptr;             // 指向 blob 内起始（可能 ≠ blob 头）
    ScalarType dtype_ = ScalarType::Undefined;
    std::shared_ptr<Blob> blob_;           // 唯一内存所有者，view/slice 共享
};

}  // namespace zt
```

**关键语义**（仿 Open3D）：
- 切片/转置/view 不碰数据，只新建 Tensor 复用同一 `blob_`。
- `blob_->GetDevice()` 提供 device（Tensor 不重复存储）。
- strides 单位是**元素数**（非字节），与 Open3D 一致、与 PyTorch 不同（PyTorch 字节计）。这是有意的，便于 stride 算术。

### 4.3 Blob（唯一内存所有者）

```cpp
namespace zt {

class Blob {
public:
    // 1) 内部分配
    Blob(int64_t byte_size, const Device& device);
    // 2) 包裹外部内存（from_blob / 外部 buffer），析构调 deleter
    Blob(const Device& device, void* data_ptr, std::function<void(void*)> deleter);
    ~Blob();

    void* GetDataPtr() const { return data_ptr_; }
    const Device& GetDevice() const { return device_; }

private:
    void* data_ptr_ = nullptr;
    Device device_;
    std::function<void(void*)> deleter_;   // 为空则 MemoryManager::Free
    // 注：与 Open3D 一致，**不存 byte_size**（兼容负 stride 指向起始前）
};

}  // namespace zt
```

### 4.4 MemoryManager（按设备分发）

仿 Open3D 三层结构：

```
MemoryManager（静态门面）
   └─ GetMemoryManagerDevice(device)  ← unordered_map<DeviceType, impl> 查表
         ├─ MemoryManagerCPU      (std::malloc / std::free / std::memcpy)
         └─ MemoryManagerCUDA     (cudaMalloc / cudaFree / cudaMemcpy)  [BUILD_CUDA_MODULE]
```

统一接口：`Malloc(byte_size, device) / Free(ptr, device) / Memcpy(dst, src, bytes)` + 便捷 `MemcpyFromHost / MemcpyToHost`。`Memcpy` 手动枚举 `(src,dst) ∈ {CPU,CUDA}²` 决定用哪端管理器。

> §8.5.E 在 CUDA 后端插入一层 **`CudaMemoryPool`** 缓存装饰器，位于 `MemoryManagerCUDA` 与驱动之间：
>
> ```
> MemoryManager::Malloc/Free(device=cuda)
>   └─ CUDA_Malloc / CUDA_Free         (src/core/cuda/MemoryManagerCUDA.cpp, thin shim)
>        └─ CudaMemoryPool::allocate/deallocate(bytes, stream)   [§8.5.E]
>              ├─ ≤256KB  → GPUSlabAllocator       (11 个 power-of-2 size class, slab+per-stream free-list)
>              ├─ ≤16GB   → SizeBucketedPool       (128 个对数桶, stream-tagged LIFO cache)
>              ├─ >16GB / miss → cudaMallocAsync   (驱动级 stream-ordered 池, ReleaseThreshold=64MB)
>              └─ 兜底    → cudaMalloc             (直接分配)
> ```
>
> CPU 的 `malloc/free` 已快，**不**池化。`CudaMemoryPool` 对 `MemoryManager` 门面与 `Blob`/`Tensor` **完全透明**——`CUDA_Malloc`/`CUDA_Free` 仍是 `MemoryManager.cpp` 里唯一的 CUDA 入口符号，仅内部实现换成查池。开关 `ZT_DISABLE_CUDA_CACHE=1`（env）退回直 `cudaMalloc`/`cudaFree`。

### 4.5 ScalarType / Device / TensorOptions

```cpp
namespace zt {

// 首期支持的类型子集（仿 PyTorch c10/core/ScalarType.h）
enum class ScalarType : int8_t {
    Undefined, Byte, Char, Short, Int, Long,
    Half, BFloat16, Float, Double, Bool,
};
constexpr ScalarType kByte, kChar, ..., kBool;   // 每个值一个常量

// 仿 PyTorch c10/core/DeviceType.h（仅 CPU/CUDA）
enum class DeviceType : int8_t { CPU = 0, CUDA = 1 };
constexpr DeviceType kCPU, kCUDA;

struct Device {
    DeviceType type_ = kCPU;
    int8_t index_ = -1;                   // -1 = 当前默认设备
    // type() / index() / is_cpu() / is_cuda()
    // 隐式构造 Device(string)，解析 "cuda:0" / "cpu"
};

enum class Layout : int8_t { Strided };   // 仅 Strided
enum class MemoryFormat : int8_t { Contiguous };

// 仿 PyTorch c10/core/TensorOptions.h
struct TensorOptions {
    Device device_ = kCPU;
    ScalarType dtype_ = ScalarType::Float;
    Layout layout_ = Layout::Strided;
    // 链式 builder，返回新对象：
    TensorOptions device(Device) const;
    TensorOptions dtype(ScalarType) const;
    template <typename T> TensorOptions dtype() const;
    TensorOptions layout(Layout) const;
    // getter
    Device device() const;
    ScalarType dtype() const;
    Layout layout() const;
};

}  // namespace zt
```

### 4.6 跨设备分发机制（Open3D 模式，**不**用 PyTorch dispatcher）

#### 4.6.1 dtype → C++ 模板（宏，仿 Open3D `Dispatch.h` / PyTorch `ATen/Dispatch.h`）

```cpp
// 用法：DISPATCH_SCALARTYPE_TO_TEMPLATE(dtype, [&](){ ... using scalar_t = ...; });
#define DISPATCH_SCALARTYPE_TO_TEMPLATE(dtype, ...) \
    [&] {                                           \
        using scalar_t = ...;                       \
        return __VA_ARGS__();                       \
    }()
// 变体：_WITH_BOOL、_FLOAT_ONLY、_INT_ONLY
```

#### 4.6.2 设备 → 后端（算子入口 if-else）

```cpp
// kernel/BinaryEW.cpp
void BinaryEW(const Tensor& lhs, const Tensor& rhs, Tensor& dst, BinaryEWOpCode op) {
    ZT_CHECK_DEVICE_SAME(lhs, rhs, dst);
    // ... shape/broadcast 校验 ...
    if (lhs.IsCPU())        BinaryEWCPU(...);
    else if (lhs.IsCUDA())  BinaryEWCUDA(...);   // #ifdef BUILD_CUDA_MODULE
    else                    ZT_LOG_ERROR("unsupported device");
}
```

#### 4.6.3 算子四件套（Open3D `*Impl.h` 模式）

每个算子按 **操作 × 后端** 拆文件：

```
kernel/
├── BinaryEW.h          # 统一入口声明：BinaryEW / BinaryEWCPU / BinaryEWCUDA
├── BinaryEW.cpp        # 设备分发（if-else）
├── cpu/
│   └── BinaryEWCPU.cpp # OpenMP 实现
├── cuda/
│   └── BinaryEWCUDA.cu # CUDA 实现（仅 BUILD_CUDA_MODULE 编译）
└── BinaryEWImpl.h      # 共享：element-wise functor + ParallelFor 调用
                        # #if defined(__CUDACC__) 选签名（仿 Open3D）
```

CUDA/CPU 共享逻辑的方式：**element-wise functor 模板参数化**，CPU/CUDA 各写一份（差异仅在 functor 的 `host/device` 标注、`ParallelFor` 后端），`Indexer`/`TensorRef`/`OffsetCalculator` 这些 POD 结构两边共享。

### 4.7 ParallelFor（统一并行原语）

仿 Open3D，所有 element-wise / 规约算子的底座：

```cpp
// ParallelFor.h
template <typename func_t>
void ParallelFor(const Device& device, int64_t n, const func_t& func);

// CPU 路径：#pragma omp parallel for（grid-stride）
// CUDA 路径：
//   CUDAScopedDevice scoped(device);          // RAII cudaSetDevice
//   ElementWiseKernel_<128, 4><<<grid, block, 0, cuda::GetStream()>>>(n, func);
//     // grid-stride loop kernel，单全局流
```

- 跨设备 lambda 标注宏：`ZT_HOST_DEVICE`（`__host__ __device__`，非 CUDA 退化为空）。
- 设备切换：`CUDAScopedDevice` RAII（仿 `CUDAScopedDevice`）。
- 错误检查：`ZT_CUDA_CHECK` / `ZT_CUDA_GET_LAST_ERROR`（仿 `OPEN3D_GET_LAST_CUDA_ERROR`）。

### 4.8 Indexer / TensorRef（POD 传参，仿 Open3D）

为避免在 kernel 里传 `shared_ptr`/`Tensor`，定义可拷贝到 GPU 的定长 POD：

```cpp
constexpr int MAX_DIMS = 8;

struct TensorRef {
    void* data_ptr;
    int ndims;
    int dtype_byte_size;
    int64_t shape[MAX_DIMS];
    int64_t strides[MAX_DIMS];
};

template <int NARGS>
struct OffsetCalculator {
    // 线性 index → 各 input/output 字节偏移，标注 ZT_HOST_DEVICE
};

class Indexer {
    // 持有 ≤5 input / ≤2 output 的 TensorRef
    // GetInputPtr<T>(i, idx) / GetOutputPtr<T>(idx)
    // 处理广播 + 多维下标
};
```

### 4.9 日志（spdlog 封装）

仿 Open3D `Logging.h`，封装成宏，避免散落 spdlog 调用：

```cpp
// utility/Log.h
namespace zt {

class Logger {
public:
    static void Init();                              // 首次调用时配置 sink/level/pattern
    template <typename... Args>
    static void LogInfo_(const char* file, int line, const char* fn, fmt::format_string<Args...>, Args&&...);
    template <typename... Args>
    static void LogWarning_(...);
    template <typename... Args>
    [[noreturn]] static void LogError_(...);         // 抛 std::runtime_error
    static void SetLevel(spdlog::level::level_enum);
};

}  // namespace zt

#define ZT_LOG_INFO(...)    ::zt::Logger::LogInfo_(__FILE__, __LINE__, ZT_FUNCTION, __VA_ARGS__)
#define ZT_LOG_WARNING(...) ::zt::Logger::LogWarning_(__FILE__, __LINE__, ZT_FUNCTION, __VA_ARGS__)
#define ZT_LOG_ERROR(...)   ::zt::Logger::LogError_(__FILE__, __LINE__, ZT_FUNCTION, __VA_ARGS__)
#define ZT_CHECK(cond, ...) do { if (!(cond)) ZT_LOG_ERROR(__VA_ARGS__); } while (0)
#define ZT_CHECK_EQ(a, b) ZT_CHECK((a) == (b), "check failed: {} == {}", (a), (b))
// ... NE/LT/LE/GT/GE ...
```

**约定**：
- `ZT_LOG_ERROR` 用于不可恢复错误（校验失败、非法 shape/device），抛 `std::runtime_error`。
- `ZT_LOG_WARNING` 用于可恢复的异常状态。
- `ZT_LOG_INFO` / `ZT_LOG_DEBUG` 用于调试输出。
- 默认 level 在 Release 为 `warn`，Debug 为 `debug`；可通过 `Logger::SetLevel` 运行时调整。
- 算子内部用 `ZT_CHECK_*` 做前置条件校验（device 一致、shape 可广播、dtype 合法等）。

---

## 5. 公共 API 规范（首期实现范围）

### 5.1 工厂函数（自由函数）

```cpp
namespace zt {

Tensor empty(IntArrayRef size, TensorOptions options = {});
Tensor zeros(IntArrayRef size, TensorOptions options = {});
Tensor ones(IntArrayRef size, TensorOptions options = {});
Tensor full(IntArrayRef size, Scalar fill_value, TensorOptions options = {});
Tensor arange(Scalar end, TensorOptions options = {});
Tensor arange(Scalar start, Scalar end, Scalar step = 1, TensorOptions options = {});
Tensor eye(int64_t n, TensorOptions options = {});

Tensor empty_like(const Tensor& self, TensorOptions options = {});
Tensor zeros_like(const Tensor& self, TensorOptions options = {});
Tensor ones_like(const Tensor& self, TensorOptions options = {});
Tensor full_like(const Tensor& self, Scalar fill_value, TensorOptions options = {});

// 包裹外部内存（零拷贝，用户管生命周期 / 提供 deleter）
Tensor from_blob(void* data, IntArrayRef sizes, TensorOptions options = {});
Tensor from_blob(void* data, IntArrayRef sizes, IntArrayRef strides, TensorOptions options = {});
Tensor from_blob(void* data, IntArrayRef sizes, IntArrayRef strides,
                 std::function<void(void*)> deleter, TensorOptions options = {});

}  // namespace zt
```

### 5.2 自由算术运算符（三重载宏，仿 PyTorch `TensorOperators.h`）

```cpp
// 每个 op 三个重载：(Tensor,Tensor) / (Tensor,Scalar) / (Scalar,Tensor)
inline Tensor operator+(const Tensor& x, const Tensor& y) { return x.add(y); }
inline Tensor operator+(const Tensor& x, const Scalar& y) { return x.add(y); }
inline Tensor operator+(const Scalar& x, const Tensor& y) { return y.add(x); }
// 同理：- * / == != < <= > >=  （宏展开，避免手写）
```

### 5.3 首期算子清单

| 类别 | 算子 | 后端 |
|---|---|---|
| 逐元素 | `add sub mul div neg`（+ inplace `_` + Scalar 重载） | CPU + CUDA |
| 填充/拷贝 | `fill_ zero_ copy_` | CPU + CUDA |
| 形状操作 | `contiguous view reshape permute transpose transpose() squeeze unsqueeze expand broadcast_to flatten slice clone` | 仅 shape 计算（不碰数据），CPU/CUDA 通用 |
| 规约 | `sum mean max min`（含 `IntArrayRef dims, bool keepdim`） | CPU + CUDA |

**已实现（期 5）**：indexing（高级索引）、Half/BFloat16（§8.5.B ✅）、matmul/mm/bmm/addmm（§8.5.A ✅）、rand/随机数引擎（§8.5.C ✅）、DLPack（§8.5.D ✅）、CUDA 缓存分配器（§8.5.E ✅）。**期 6（见 §8.6）进行中**：一元/二元数学算子扩展（§8.6.A ✅）、规约/累积扩展（§8.6.B ✅）、构造/拼接（§8.6.C ✅）、索引增强（§8.6.D ✅）已完成；**仍未实现**：BFloat16 matmul（§8.6.E）、Python 绑定（§8.6.F pybind11）。

---

## 6. 目录结构（规划）

```
ztensor/
├── docs/
│   └── DESIGN.md                      # ← 本文档
├── include/
│   └── ztensor/
│       └── zt/                        # 公共头
│           ├── Tensor.h
│           ├── ScalarType.h
│           ├── Scalar.h
│           ├── Device.h
│           ├── TensorOptions.h
│           ├── Layout.h
│           ├── MemoryFormat.h
│           ├── ArrayRef.h             # IntArrayRef
│           ├── SmallVector.h
│           ├── Macros.h               # ZT_HOST_DEVICE
│           ├── utility/
│           │   └── Log.h
│           └── cuda/                  # 公共 CUDA host helpers（#ifdef BUILD_CUDA_MODULE）
│               ├── Exception.h        # ZT_CUDA_CHECK / ZT_CUDA_GET_LAST_ERROR
│               ├── Guard.h            # CUDAScopedDevice + cuda 设备辅助
│               └── Stream.h           # per-thread stream + CUDAStreamGuard + GetStream
├── src/
│   ├── core/
│   │   ├── Tensor.cpp
│   │   ├── Blob.cpp
│   │   ├── Dtype.cpp
│   │   ├── Device.cpp
│   │   ├── TensorOptions.cpp
│   │   ├── MemoryManager.h            # 内部头
│   │   ├── MemoryManager.cpp
│   │   ├── MemoryManagerCPU.cpp
│   │   ├── ParallelFor.h              # 内部头（ZT_HOST_DEVICE lambda）
│   │   ├── ParallelFor.cpp
│   │   ├── ParallelForCUDA.cu         # [BUILD_CUDA_MODULE]
│   │   ├── Dispatch.h                 # DISPATCH_SCALARTYPE_TO_TEMPLATE
│   │   ├── Indexer.h                  # TensorRef / OffsetCalculator / Indexer
│   │   ├── AdvancedIndexing.{h,cpp}   # 高级索引预处理
│   │   ├── Scalar.cpp
│   │   ├── cuda/                      # CUDA 后端（仅 BUILD_CUDA_MODULE 编译）
│   │   │   ├── CUDAUtils.cpp          # zt/cuda/{Exception,Guard}.h 的实现
│   │   │   ├── CUDAStreamContext.cpp  # zt/cuda/Stream.h 的实现（thread-local stream）
│   │   │   ├── CUDAEventPool.{h,.cpp}   # pooled cudaEvent + bridgeStreams
│   │   │   ├── CudaMemoryPool.{h,.cpp}  # 四层缓存分配器
│   │   │   ├── MemoryManagerCUDA.cpp   # thin shim → CudaMemoryPool
│   │   │   └── TensorCUDA.cpp          # CUDA Tensor 方法
│   │   └── tensor/
│   │       └── cuda/internal/         # CUDA 缓存内部实现（header-only）
│   │           ├── GPUSlabAllocator.hpp
│   │           ├── SizeBucketedPool.hpp
│   │           └── DeferredFreeQueue.hpp
│   ├── kernel/                        # 算子四件套
│   │   ├── BinaryEW.{h,cpp}
│   │   ├── UnaryEW.{h,cpp}
│   │   ├── Fill.{h,cpp}
│   │   ├── Copy.{h,cpp}
│   │   ├── Reduction.{h,cpp}
│   │   ├── Index.{h,cpp}
│   │   ├── NonZero.{h,cpp}
│   │   ├── MatMul.{h,cpp}             # BLAS 例外（Eigen CPU + cuBLAS CUDA）
│   │   ├── Rand.{h,cpp}
│   │   ├── cpu/                       # CPU 实现（OpenMP）
│   │   │   ├── BinaryEWCPU.cpp
│   │   │   ├── UnaryEWCPU.cpp
│   │   │   ├── FillCPU.cpp
│   │   │   ├── CopyCPU.cpp
│   │   │   ├── ReductionCPU.cpp
│   │   │   ├── IndexCPU.cpp
│   │   │   ├── NonZeroCPU.cpp
│   │   │   ├── MatMulCPU.cpp
│   │   │   └── RandCPU.cpp
│   │   └── cuda/                      # CUDA 实现（仅 BUILD_CUDA_MODULE 编译）
│   │       ├── BinaryEWCUDA.cu
│   │       ├── UnaryEWCUDA.cu
│   │       ├── FillCUDA.cu
│   │       ├── CopyCUDA.cu
│   │       ├── ReductionCUDA.cu
│   │       ├── IndexCUDA.cu
│   │       ├── NonZeroCUDA.cu
│   │       ├── MatMulCUDA.cu
│   │       └── RandCUDA.cu
│   ├── factory/
│   │   └── TensorFactories.cpp        # empty/zeros/ones/full/arange/eye/like/from_blob
│   └── utility/
│       └── Log.cpp                    # Logger 实现
├── tests/                             # GoogleTest（223 个用例，按模块拆分 12 个 .cpp）
│   ├── test_main.cpp                # 共享入口点（Logger::Init + RUN_ALL_TESTS）
│   ├── test_core_types.cpp          # ScalarType / Device / SmallVector / ArrayRef / Scalar / TensorKey / TensorOptions
│   ├── test_tensor_creation.cpp     # 工厂：empty/zeros/ones/full/eye/arange/from_blob/*_like
│   ├── test_tensor_views.cpp        # 形状操作：view/reshape/transpose/squeeze/unsqueeze/permute/flatten/slice/expand
│   ├── test_tensor_copy.cpp         # 拷贝/转换：clone/copy_/to()
│   ├── test_tensor_assignment.cpp   # 赋值语义：浅拷贝/移动/右值深拷贝
│   ├── test_element_wise.cpp        # 逐元素：加减乘除/取反/比较/广播/类型提升/原地操作
│   ├── test_reduction.cpp           # 规约：sum/mean/max/min（全规约+逐轴+keepdim）
│   ├── test_index.cpp               # 索引：基础(int+slice)+高级(tensor+bool)+index_put_+operator[]
│   ├── test_half.cpp                # Half（float16）：转换/算术/张量操作/规约
│   ├── test_bfloat16.cpp            # BFloat16：转换/算术/张量操作/规约
│   └── test_cuda.cpp                # CUDA 后端（仅 BUILD_CUDA_MODULE 时编译）
├── examples/
│   └── basic.cpp
├── cmake/
│   ├── ZtSetGlobalProperties.cmake    # C++17 / -fPIC / 编译开关传播
│   ├── ZtWarnings.cmake              # -Wall -Wextra -Werror（含 NVCC）
│   └── ZtSetupCUDA.cmake             # CUDA arch 探测、NVCC flags
├── CMakeLists.txt
├── .clang-format
├── .clang-tidy
├── .gitignore
├── cliff.toml                         # git-cliff 配置
└── README.md
```

---

## 7. 工程配置规范

### 7.1 CMake 顶层

```cmake
cmake_minimum_required(VERSION 3.18)
project(ztensor LANGUAGES CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ── 选项 ──────────────────────────────────────────
option(BUILD_CUDA_MODULE  "Build CUDA backend"   OFF)
option(BUILD_TESTS        "Build unit tests"     ON)
option(BUILD_EXAMPLES     "Build examples"        ON)
option(ZT_ENABLE_SANITIZER "Enable ASan/UBSan"   OFF)

# ── CUDA（仅 BUILD_CUDA_MODULE=ON 时启用）─────────
if(BUILD_CUDA_MODULE)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    # arch 探测：用户 CMAKE_CUDA_ARCHITECTURES > native(nvidia-smi)
    include(cmake/ZtSetupCUDA.cmake)
endif()

# ── 警告（-Wall -Wextra -Werror，含 NVCC）────────
include(cmake/ZtWarnings.cmake)

# ── spdlog（系统安装）─────────────────────────────
find_package(spdlog CONFIG REQUIRED)

# ── 子目录 ───────────────────────────────────────
add_subdirectory(src)
if(BUILD_TESTS)    add_subdirectory(tests)    endif()
if(BUILD_EXAMPLES) add_subdirectory(examples) endif()
```

### 7.2 警告（`cmake/ZtWarnings.cmake`，仿 Open3D）

```cmake
# GCC/Clang
add_compile_options(
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wall -Wextra -Werror -Wno-unused-parameter>
)
# NVCC：host compiler 走 -Xcompiler；NVCC 自身关键警告当错误
add_compile_options(
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:
        -Xcompiler=-Wall,-Wextra,-Werror
        --expt-relaxed-constexpr
        --expt-extended-lambda        # ZT_HOST_DEVICE lambda 必需
        --Werror=cross-execution-space-call   # 强制 host/device 标注正确
    >
)
```

> **`--expt-extended-lambda` 是硬依赖**：CUDA 路径的 `ParallelFor(..., [ZT_HOST_DEVICE](int64_t){})` 要求设备 lambda，必须开此 flag。

### 7.3 clang-format（Google style）

```yaml
# .clang-format
BasedOnStyle: Google
Language: Cpp
Standard: c++17
IndentWidth: 4
ColumnLimit: 80
DerivePointerAlignment: false
PointerAlignment: Left
```

### 7.4 clang-tidy

```yaml
# .clang-tidy
Checks: >
  -*,
  bugprone-*,
  performance-*,
  modernize-*,
  readability-*,
  -modernize-use-trailing-return-type,
  -readability-named-parameter
WarningsAsErrors: ''
HeaderFilterRegex: '.*/ztensor/.*'
```

CMake 挂钩（可选，首期可手跑）：
```cmake
set(CMAKE_CXX_CLANG_TIDY "clang-tidy;-p=${CMAKE_BINARY_DIR}")
```

### 7.5 git-cliff（Conventional Commits → changelog）

```toml
# cliff.toml（git-cliff 2.x）
[git]
conventional_commits = true
filter_unconventional = true

[changelog]
header = "# Changelog\n\n"
body = """
{% for group, commits in commits | group_by(attribute="group") %}
### {{ group | upper_first }}
{% for commit in commits %}
- {{ commit.message | upper_first }}
{% endfor %}
{% endfor %}"""
trim = true

[commit_groups]
group_order = ["feat", "fix", "perf", "refactor", "docs", "test", "chore"]
```

约定：commit 用 `feat:` / `fix:` / `refactor:` / `docs:` / `test:` / `chore:` 前缀。发布时 `git-cliff -o CHANGELOG.md`。

### 7.6 编译开关一致性（Open3D 铁律）

`BUILD_CUDA_MODULE` 必须**同时**控制三处，保持一致：
1. `target_sources(... FooCUDA.cu)` —— 仅编译 CUDA 源
2. `target_compile_definitions(... PUBLIC BUILD_CUDA_MODULE)` —— 传播给头文件
3. 头文件内 `#ifdef BUILD_CUDA_MODULE` —— 控制 `IsCUDA()` 路径

### 7.7 HIP/ROCm 后端（复用 CUDA 源树）

除 NVIDIA CUDA（`BUILD_CUDA_MODULE`）外，ztensor 还支持 AMD HIP/ROCm（`BUILD_HIP_MODULE`）。两者在顶层 CMake 中**互斥**（同时开启直接 `FATAL_ERROR`）。HIP 后端**不新增源码**，而是整树复用 CUDA 源 + 一个 vendor shim，仿 ggml 的 ggml-hip 方案（不引入 hipify 工具）：

- **Vendor shim**（`include/ztensor/zt/cuda/Vendor.h`）：所有原本 `#include <cuda_runtime.h>` / `<cublas_v2.h>` 的 TU 改 include 此头。在 `BUILD_HIP_MODULE` 分支下 include `<hip/hip_runtime.h>` + `<hipblas/hipblas.h>`，并把 `cuda*` / `cublas*` 符号宏映射到 `hip*` / `hipblas*`，使现有 CUDA 源零改动即可作 HIP 编译。
- **源树复用**（`src/CMakeLists.txt`）：同一批 runtime `.cpp` 与 kernel `.cu` 文件在两种后端下都编译；HIP 下仅对 kernel `.cu` 集合 `set_source_files_properties(... LANGUAGE HIP)`，由 hip-clang 编为 HIP 语言（三尖括号 `<<<>>>` launch 与 `__global__` 原生支持）。
- **架构决策——HIP 构建也定义 `BUILD_CUDA_MODULE`**：为了让既有 `#ifdef BUILD_CUDA_MODULE` 分派 shim、`MemoryManager`、公共头零改动编过，HIP 构建在 `target_compile_definitions` 里**同时**定义 `BUILD_CUDA_MODULE` 与 `BUILD_HIP_MODULE`；`Vendor.h` 内部再由 `BUILD_HIP_MODULE` 选中 HIP vendor 路径。镜像 ggml 为其 HIP 后端 re-export `GGML_USE_CUDA` 的做法。
- **版本对齐**：HIP 无 `CUDART_VERSION` 宏，`Vendor.h` 合成一个 12000（CUDA-12 era），使 `#if CUDART_VERSION >= 11020`（async 内存池）等守卫全部点亮；matmul 走 int64 索引的 `_64` GEMM（`hipblasGemmEx_64` / `hipblasGemmStridedBatchedEx_64`），与 CUDA ≥ 12 对齐。
- **已知限制（已解决）**：ROCm 容器的 host 编译器是 g++（非 clang），其 `-Wall` 含 `-Wint-in-bool-context`，会命中 `ScanCPU.cpp` / `ReductionCPU.cpp` 的 bool 乘积路径——已用 `if constexpr` 的**显式 `else` 分支**规避（g++-11 否则会分析丢弃语句并照样报警，裸 `if constexpr` + fallback 无效）。HIP 构建在 `ZT_WARNINGS_AS_ERRORS=ON`（默认）下零警告、666/666 ctest 通过；未来若新工具链引入新警告，可临时退回 `-DZT_WARNINGS_AS_ERRORS=OFF`（详见 `AGENTS.md`「HIP/ROCm 后端」一节，含 podman 构建/运行命令）。

---

## 8. 实施分期（从易到难，每期可独立编译验证）

### 期 1：基建（无 CUDA 也能编）✅

**产出**：空库能构建，工具链就位。

- [x] `CMakeLists.txt`（顶层 + `src/CMakeLists.txt`）
- [x] `cmake/ZtWarnings.cmake`（`-Wall -Wextra -Werror`）
- [x] `.clang-format` / `.clang-tidy`
- [x] `cliff.toml` + `CHANGELOG.md` 初始
- [x] `.gitignore`（`build/`、`*.o`、`compile_commands.json` 等）
- [x] `README.md`（构建说明）
- [x] 公共头骨架：`ScalarType.h`、`Device.h`、`TensorOptions.h`、`Layout.h`、`MemoryFormat.h`、`ArrayRef.h`、`SmallVector.h`
- [x] `utility/Log.{h,cpp}`（spdlog 封装 + `Logger::Init`）
- [x] 验证：一个 `examples/basic.cpp` 打印日志 + 构造空 `TensorOptions`，`cmake -B build && cmake --build build` 通过且 `-Werror` 无报错。

### 期 2：Tensor 语义（CPU 单后端）✅

**产出**：CPU 上能创建、切片、拷贝 tensor。

- [x] `Blob.{h,cpp}` + `MemoryManager{.h,.cpp,CPU.cpp}`（CPU 路径）
- [x] `Tensor.{h,cpp}` 五元组 + 构造/赋值（含 Open3D 的 `&`/`&&` ref-qualifier 深/浅拷贝区分）
- [x] 工厂：`empty/zeros/ones/full/eye/arange/from_blob/empty_like`
- [x] 形状操作：`contiguous/view/reshape/permute/transpose/slice/clone`（纯 shape，复用 blob）
- [x] `copy_` / `to`（CPU 内）
- [x] 验证：`examples/basic.cpp` 做 `auto t = zt::ones({2,3}); auto v = t.view({6});` 打印 sizes/data。

### 期 3：CPU 算子 ✅

**产出**：完整 CPU 库。

- [x] `Dispatch.h`（`DISPATCH_SCALARTYPE_TO_TEMPLATE`）
- [x] `Indexer.h`（`TensorRef` / `OffsetCalculator` / `Indexer`）
- [x] `ParallelFor.{h,cpp}`（CPU 路径，OpenMP grid-stride）
- [x] 算子四件套：`BinaryEW`（add/sub/mul/div）、`UnaryEW`（neg）、`Fill`（fill_/zero_）、`Copy`（contiguous）、`Reduction`（sum/mean/max/min）
- [x] `Tensor` 成员方法 + 自由运算符三重载挂接算子
- [x] 单元测试（GoogleTest 已在期 3 提前落地，见 `tests/sanity_test.cpp`）
- [x] 验证：`zt::ones({4,4}).add(zt::ones({4,4})).sum()` 等价 NumPy 结果（`Acceptance.Phase3OnesAddOnesSum`）。

### 期 4：CUDA 后端 ✅

**产出**：双后端跑通。

- [x] `MemoryManagerCUDA.cpp`（cudaMalloc/cudaFree/cudaMemcpyAsync，H2D/D2H/D2D）
- [x] CUDA host helpers：`include/ztensor/zt/cuda/{Exception,Guard,Stream}.h`（`ZT_CUDA_CHECK` / `ZT_CUDA_GET_LAST_ERROR` / `CUDAScopedDevice` / `cuda::GetStream()`；`#ifdef BUILD_CUDA_MODULE` 守卫）+ `src/core/cuda/CUDAUtils.cpp` / `CUDAStreamContext.cpp` 实现
- [x] `ParallelFor` CUDA 路径（grid-stride `ElementWiseKernel_`，block=128/thread=4，置于 `ParallelFor.h` `#ifdef __CUDACC__` 下）
- [x] 每个算子加 `OpCUDA.cu`：`FillCUDA` / `BinaryEWCUDA` / `UnaryEWCUDA` / `CopyCUDA`（跨 dtype + 跨设备 staging）/ `ReductionCUDA`（atomic + 8/16 位 serial 回退）
- [x] `Tensor::cuda()` / `to(Device)` / `to(Device, dtype)`
- [x] 验证：`-DBUILD_CUDA_MODULE=ON`，`ones({4,4}).to(cuda).add(...).sum() == 32`（见 `CudaAcceptance.Phase4OnesAddOnesSum`，41/41 测试通过）。

**实现偏差（相对原计划）**：
- `ParallelForCUDA_` 与 `ElementWiseKernel_` 直接放在 `ParallelFor.h` 的 `#ifdef __CUDACC__` 段（模板需在使用点可见），而非独立 `.cu`。
- 算子不共享 `OpImpl.h`：CPU/CUDA 各写一份 element functor（避免跨 TU 的 ODR 冲突——同一模板在 `.cpp` 与 `.cu` 里会实例化出不同的 `ParallelFor`）。
- `ReductionCUDA` 用 atomic（Sum/Mean/Min/Max over float/double/int32/int64）+ 单线程 serial 回退（8/16 位整数、bool），而非 PyTorch 式多级 `ReduceConfig`（留作后续优化）。
- `Tensor::copy_` 重写：同 dtype 同设备连续走 `MemoryManager::Memcpy` 快路径，其余（dtype cast / 非连续 / 跨设备）走新增的 `kernel::Copy`；跨设备经 contiguous staging 以避免 GPU kernel 解引用 host 指针。
- nvcc 主机编译器钉到 `g++-15`（CUDA 13.x 不接受 GCC ≥ 16 的 libstdc++）；`-Xcompiler` 主机 flag 必须用带短横线的形式（`-Wall` 而非 `Wall`）。

### 期 5：完善（可选 / 后续）

> 期 5 是"完善"阶段，由若干**相互独立**的子项组成（无前后依赖）。每个子项可单独交付。下面把每个子项拆成可执行的微计划：依赖、范围、API、实现要点、风险、验收。打勾的为已完成。

- [x] 索引（`operator[]`、高级索引、`TensorKey`）—— 见本节"索引子项实现说明"
- [x] matmul / mm / addmm / bmm —— 见 §8.5.A（✅ 已实现）
- [x] Half / BFloat16 —— 见 §8.5.B（✅ 已实现）
- [x] `rand` / 随机数引擎 —— 见 §8.5.C（✅ 已实现）
- [x] DLPack 互操作 —— 见 §8.5.D（✅ 已实现）
- [x] `MemoryManagerCached`（CUDA 内存池，四层缓存分配器 + 多流基础设施）—— 见 §8.5.E（✅ 已实现）
- [x] Python 绑定（pybind11，可选）—— 见 §8.6.F（✅ 期 6 已完成，`-DBUILD_PYTHON_MODULE=ON`）
- [x] GoogleTest（期 3 已提前落地）+ sanitizers（`-DZT_ENABLE_SANITIZER=address` 选项已就位）

**索引子项实现说明（相对 Open3D 的偏差）**：
- **TensorKey 用 `std::variant`**（int64 / `SliceSpec` / `shared_ptr<Tensor>`）而非 Open3D 的 pimpl-with-virtual（无 vtable、无堆分配的 `shared_ptr<Impl>`）。Tensor 替代项通过 `shared_ptr<Tensor>` 持有，从而打破 `TensorKey.h` ↔ `Tensor.h` 的头文件循环（前者只前向声明 `Tensor`，构造/访问器实现在 `TensorKey.cpp`）。
- **`None` 是隐式可转 `std::optional<int64_t>` 的 `NoneTag`**，让 `Slice(None, 3)` 读起来自然；不引入独立 `Optional.h`。
- **基础索引（int+slice）走纯视图路径**（`Tensor::index` 内部新增 `IndexExtract(dim,idx)`，复用 `Tensor::slice`），零拷贝；**高级索引（含 Tensor 键）走 Open3D 两步法**（先全切片预处理得视图，再 `kernel::IndexGet/Set` gather/scatter）。
- **布尔掩码经 `kernel::NonZero` 转 int64** 后进入高级路径（CPU 两遍扫描；CUDA 用 `atomicAdd` 计数 + 写位，未用 CUB prefix-sum，留作优化）。
- **`AdvancedIndexer` 用 mode 条件指针算术统一 gather(GET)/scatter(SET)**（Open3D 同款设计），`GetInputPtr/GetOutputPtr/GetIndexedOffset` 标 `ZT_HOST_DEVICE` 且 inline 在头里，CPU `ParallelFor` 与 CUDA `ElementWiseKernel_` 共用同一 indexer。
- **IndexSet 非 atomic**：重复索引 → last-writer-wins（匹配 PyTorch `index_put_`）；`index_add_` 留后续。
- **`t[i] = v` 仅对基础索引正确**（视图同 blob，经 rvalue `operator=` 深拷贝回写）；高级索引/bool 掩码须显式用 `index_put_`。
- **非目标**：`Ellipsis`/`NewAxis`/`None`（独立键）、公共 `nonzero()`、`scatter_`/`gather_`、`index_fill_` —— 留后续。

#### §8.5.A — matmul / mm / addmm

| 项 | 决策 |
|---|---|
| **依赖** | **混合后端**：CPU 走 **Eigen**（系统已装 `/usr/include/eigen3`，无新运行时依赖，CMake `find_package(Eigen3)` header-only）；CUDA 走 **cuBLAS**（系统已装 `/usr/local/cuda/include/cublas_v2.h`，`find_package(CUDAToolkit)` 带 `CUDA::cublas` 目标）。**不**自写 BLAS。 |
| **范围** | `mm`（2D·2D→2D）、`matmul`（支持 batch + 广播，内部调 mm）、`addmm`（`beta·C + alpha·A·B`）、`bmm`（batch mm）。仅 Float/Double/Half（Half 经 cuBLAS compute-type 半精度或转 Float 计算）；不支持 int matmul（cuBLAS `cublasLtMatmul` int 路径复杂，留后续）。 |
| **API** | `Tensor mm(const Tensor& self, const Tensor& other)`；`Tensor matmul(const Tensor& other)` 成员；`Tensor addmm(const Tensor& C, const Tensor& A, const Tensor& B, Scalar beta=1, Scalar alpha=1)`。shape 校验：`A:{m,k}` × `B:{k,n}` → `{m,n}`；batched `matmul` 广播 batch 维。 |
| **实现要点** | ① 新增 `kernel/MatMul.{h,cpp}` + `kernel/cpu/MatMulCPU.cpp` + `kernel/cuda/MatMulCUDA.cu` 四件套，但**不**走 element-wise `ParallelFor`（BLAS 路径独立）。② CPU：`MatMulCPU` 用 `Eigen::Map<Eigen::Matrix<T,Dynamic,Dynamic,RowMajor>>` 包裹连续内存调 `.noalias() = A*B`；非连续输入先 `contiguous()`。③ CUDA：`MatMulCUDA` 建 `cublasHandle_t`（单例 + `CUDAScopedDevice`），按 `CUBLAS_OP_N`/列主序转换（ztensor 行主序 ↔ cuBLAS 列主序：`C = A@B` ⟺ `C^T = B^T@A^T`，故调 `cublasGemmEx` 时传 `(B, A)` 反序 + no-op）。④ `addmm`：先 `C *= beta`，再 `cublasGemmEx(alpha, A, B, beta, C)`。⑤ Half：cuBLAS `CUBLAS_COMPUTE_16F` 或 `CUBLAS_COMPUTE_32F_FAST_16F`（输入半精度、内部 Float 累加）。 |
| **CMake** | `find_package(Eigen3 CONFIG REQUIRED)`（CPU 目标 `PRIVATE` 链 `Eigen3::Eigen`）；`if(BUILD_CUDA_MODULE) enable_language + find_package(CUDAToolkit) + target_link_libraries(ztensor PRIVATE CUDA::cublas) endif()`。Eigen header-only 不影响 CPU-only 构建；cuBLAS 仅 CUDA 构建链接。 |
| **风险** | ① cuBLAS 列主序 ↔ 行主序转换易错（需用 `(m,n)`→`(n,m)` 反序 + transpose 标志，写测试交叉验证 NumPy）。② `cublasHandle_t` 生命周期（per-device 单例 + stream 绑定，与 `cuda::GetStream()` 对齐）。③ Eigen 3.x 与 ztensor `-Werror` 的某些 `-Wconversion` 警告需 `target_include_directories SYSTEM`。④ Half GEMM 数值精度（半精度累加误差大，默认走 Float 累加）。 |
| **验收** | `tests/sanity_test.cpp` 新增 `MatMul.*`（CPU）/ `CudaMatMul.*`（CUDA）：`a=arange(6).reshape(2,3)`、`b=arange(12).reshape(3,4)`，`a@b` 与 NumPy 逐元素一致；batched `matmul` {b,2,3}@{b,3,4}；`addmm`；数值 cross-check。CPU/CUDA/GCC 全绿。 |
| **实现偏差** | ① **Half 累加两端不同**：CPU 半精度无 Eigen GEMM 支持，Half 输入转 Float 计算、写回 Half；CUDA 走 `CUBLAS_COMPUTE_32F_FAST_16F`（Half 输入、Float 累加），不使用 `CUBLAS_COMPUTE_16F`（其要求 alpha/beta 也是 `__half`，且精度差）。② **BFloat16 matmul 暂不支持**（DESIGN 列了但本轮按用户决策 deferred，`ZT_LOG_ERROR` 拒绝）。整数 matmul 同样拒绝。③ **batch 广播**：`matmul` 把 batch 维广播后 `expand().contiguous()` 物化成 {B,m,k}/{B,k,n}，调一次 strided batched GEMM（cuBLAS）/逐 batch GEMM（Eigen 循环）；未做融合广播 kernel。④ **cuBLAS handle 单例**：`handle_cache()` 是 `unordered_map<device_id, HandleEntry>` 的 Meyers 单例，每次调用 `cublasSetStream` 对齐 `cuda::GetStream()`。⑤ `addmm` 实现：CUDA 端先 `out.copy_(C)`（含 dtype cast），再以 `beta` 作 `GemmEx` 的 beta 参数原位累加（而非 DESIGN 描述的 "C*=beta 再 Gemm"——结果等价但少一次 kernel）。⑥ **API 扩展**：除 `mm/matmul/addmm` 外另实现 `bmm`（3D 批乘、无广播）与同名自由函数 `zt::mm/bmm/matmul/addmm`（PyTorch 双形态）。⑦ Tensor 写入经 `const_cast<void*>(dst.data_ptr())`（与 Indexer 同款，因 kernel 签名按 const& 传 dst）。 |

#### §8.5.B — Half / BFloat16

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**。纯位运算实现 IEEE 754 半精度（Half）与 Google BFloat16。参考 `pytorch/c10/util/Half.h`、`BFloat16.h`。 |
| **范围** | 两个 16-bit C++ 类型 `zt::Half`、`zt::BFloat16`：完整算术（`+ - * /`、比较）、与 float 的无损互转、`std::numeric_limits` 特化、`ScalarType` 枚举接入（`Half` 已占位；新增 `BFloat16` 枚举值）、`ScalarTypeToCppType`/`CppTypeToScalarType` 特化、`Dispatch.h` 宏扩展（Half/BFloat16 进入 `_TO_TEMPLATE`）、`elementSize`/`canCast`/`promoteTypes` 覆盖、`Scalar` 接受 Half/BFloat16。CPU `ParallelFor` 元素算子覆盖 Half/BFloat16；CUDA kernel 同（Half 用 `__half`/`__nv_bfloat16` 内建，BFloat16 同）。 |
| **API** | 新增 `include/ztensor/zt/Half.h`、`include/ztensor/zt/BFloat16.h`。`Half`/`BFloat16` 是 16-bit POD（隐式可构造自 float、显式转 float）。`Tensor` 无新方法（dtype 自动经现有算子工作）。`ScalarType::BFloat16` 新增；`kHalf`/`kBFloat16` 常量。 |
| **实现要点** | ① Half：5 位指数 + 10 位尾数 + 1 符号；float→half 用 FPU round-to-nearest-even（或位截断）；参考 PyTorch `Half::from_bits`/`to_bits` + 软浮点回退（CUDA 用 `__half` 原生）。② BFloat16：8 位指数 + 7 位尾数（截断 float 的尾数）；转换即 float 字节的取上 16 位 + round。③ **不**做完整软浮点运算：CPU 上 `a+b` 实际是 `(float)a + (float)b` 再 round 回（与 PyTorch 一致，简单且够用；CUDA 用原生 `__half` 算术走硬件）。④ `promoteTypes(Half, Float)=Float`，`promoteTypes(Half, BFloat16)=Float`（NumPy 式避免歧义）。⑤ `-Werror` 下注意 `__attribute__((packed))`/匿名 struct 的窄化，clang 优先验证。 |
| **CMake** | 无新增（纯头文件类型，编入现有 TU）。`_zt_public_headers` 加 `Half.h`、`BFloat16.h`。 |
| **风险** | ① 位运算精度 bug（round-to-nearest-even 实现），需对照 NumPy `float16`/`bfloat16`（`tensorflow`/`jax`）逐值测。② CUDA `__half` 与自研 `Half` 的二进制兼容（必须同为 16-bit little-endian 位布局，`memcpy` 可互转）。③ `-Wswitch` 下的 `ScalarType` 全覆盖（`elementSize`/`canCast`/`promoteTypes`/`scalarTypeCode` 所有 `switch` 都要加 Half/BFloat16 case，否则 `-Werror`）。④ UBSan 下 union/位 reinterpret 要用 `memcpy` 而非 `*reinterpret_cast`。 |
| **验收** | `tests/test_half.cpp`（`HalfTest.*`，19 项）与 `tests/test_bfloat16.cpp`（`BFloat16Test.*`，12 项）：float↔half 往返精度（1.0、0.5、0.1、1e-3 的相对误差 < 1e-3）；`ones({4},kHalf).add(...)` dtype 推断；`Half→Float` 升格算术；`fill_`/`neg`/`sum`/`min`/`max` 覆盖；CUDA 上 `__half`/`__nv_bfloat16` kernel 跑通（见 `test_cuda.cpp` `CudaHalf.*`/`CudaBFloat16.*`）。CPU/CUDA/GCC + UBSan 全绿。 |
| **实现偏差** | ① CPU `Half`/`BFloat16` 算术走 `(float)a OP (float)b` 再 round 回（与 PyTorch 一致，无完整软浮点库）。② CUDA 路径用原生 `__half`/`__nv_bfloat16` 内建类型和硬件算术。③ `Half.h`/`BFloat16.h` 各自实现 `std::numeric_limits` 特化、完整的比较运算符（`==`/`!=`/`<`/`<=`/`>`/`>=`）及复合赋值（`+=`/`-=`/`*=`/`/=`）。④ 已集成进 `ScalarType`、`Scalar`、`Dispatch.h`、`BinaryEW`、`UnaryEW`、`Fill`、`Copy`（含跨 dtype cast）、`Reduction` 全链路。⑤ CUDA `Half` 的 `fill_`/`sum`/`min`/`max`/`copy_`（含跨设备 Half→Float/Float→Half cast）均通过测试。 |

#### §8.5.C — rand / 随机数引擎

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**。自实现 **Philox 4×32-10** counter-based RNG（PyTorch/Open3D 同款，`pytorch/aten/src/ATen/core/PhiloxRNGEngine.h` 参考）。counter-based 的好处：CPU/CUDA **可复现**（同种子同序列），无锁可并行。 |
| **范围** | `rand`（均匀 [0,1) Float/Double/Half）、`randn`（标准正态，Box-Muller）、`randint`（整数区间）、`uniform_`/`normal_`（inplace）、`manual_seed`（全局种子）。**仅 Float 类 dtype**（int 随机用 `randint`）。 |
| **API** | `Tensor rand(IntArrayRef size, TensorOptions={}, std::optional<Generator> gen={})`；`Tensor randn(...)`；`Tensor randint(int64_t low, int64_t high, IntArrayRef size, ...)`；`Tensor& uniform_(double from, double to)`；`Tensor& normal_(double mean, double std)`；`Tensor& random_(int64_t from, int64_t to)`；`void manual_seed(uint64_t seed)`。`Generator` 类（持有 Philox 状态，可显式传以可复现）。 |
| **实现要点** | ① 新增 `include/ztensor/zt/Generator.h`（`PhiloxEngine`：key+counter，`operator()` 产 4×uint32）+ `src/core/Generator.cpp`。② CPU：`ParallelFor` 每个 workload 取 Philox 子序列（按 `workload_idx` 偏移 counter，避免锁）→ 均匀/正态变换。③ CUDA：Philox 是 `__device__` 友好（纯位运算），grid-stride kernel 内每线程算自己的 counter 偏移（`thread_idx + blockIdx*blockDim`），与 CPU 同种子同序列**逐元素一致**。④ 正态用 Box-Muller（两个均匀→两个正态）。⑤ 全局 generator 单例 + `manual_seed` 设种子。 |
| **实现要点（设计抉择）** | 不用 `std::mt19937`（非 counter-based，CUDA 不能并行、不可跨设备复现）。 |
| **CMake** | 无新增依赖。`_zt_sources` 加 `core/Generator.cpp`；CUDA 路径的 Philox kernel 在 `kernel/cuda/RandCUDA.cu`（或并入 element-wise 填充）。 |
| **风险** | ① CPU/CUDA 序列一致性（Philox 是确定的，但必须保证两边 counter/key 推进规则完全一致——这是本子项的核心难点，逐元素断言）。② 并行下的子序列划分（每个 workload 独立 counter 偏移 vs. 顺序推进——前者更易并行，后者更接近串行语义；选前者并文档化）。③ Box-Muller 的尾部精度。④ 大张量（>2^64 元素）counter 溢出——文档化上限。 |
| **验收** | `tests/Rand.*`（CPU）/ `CudaRand.*`（CUDA）：① `manual_seed(42); rand({1000})` 的均值/方差在 [0,1) 区间内（卡方或 K-S 检验的简化版——检查直方图分桶近似均匀）；② **可复现**：同种子两次 `rand` 完全相等；③ `randn` 均值≈0、std≈1；④ **CPU/CUDA 一致**：`manual_seed(42)` 下 `rand({100}).cpu()` == CPU `rand({100})`（核心跨设备断言）。 |

#### §8.5.D — DLPack 互操作

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**。Vendored 单头 `dlpack/dlpack.h`（v1.2，Open3D 同款，从 dmlc/dlpack 拷贝到 `include/ztensor/zt/dlpack.h` 或 `include/dlpack/dlpack.h`）。 |
| **范围** | `Tensor::ToDLPack()` / `Tensor::FromDLPack(DLManagedTensorVersioned*)`：零拷贝双向转换。DLPack 是跨框架张量交换的 C ABI（PyTorch/NumPy/JAX/TensorFlow 通用）。Blob 的 deleter 模式（§架构不变式 3）天然适配 DLPack 的 `deleter` 回调。 |
| **API** | `DLManagedTensorVersioned* ToDLPack() const;`（返回的对象由调用者管理，deleter 释放 Blob）；`static Tensor FromDLPack(const DLManagedTensorVersioned*);`（用 deleter 包装的 Blob 包裹外部内存，零拷贝）。支持 v0.x（`DLManagedTensor`）作为兼容重载。dtype 映射：ztensor `ScalarType` ↔ DLPack `DLDataTypeCode`（kDLFloat/kDLInt/kDLUInt/kDLBool）。device 映射：`kDLCPU`/`kDLCUDA` + index。 |
| **实现要点** | ① `ToDLPack`：分配 `DLManagedTensorVersioned`，填 shape/strides（**注意 DLPack strides 是字节，ztensor 是元素——必须乘 element_size**）/dtype/device，`data` 指向 `data_ptr_`，`deleter` 持有 `shared_ptr<Blob>` 保活（lambda 捕获 + delete this）。② `FromDLPack`：构造 Blob（device + data_ptr + deleter=lambda 调 `dlmt->deleter(dlmt)`），用 5-元组 Tensor 构造器建视图（strides 从字节转回元素）。③ shape 校验：DLPack 的 `ndim` ≤ MAX_DIMS。④ v1.x 带 `version`/`byte_offset`，v0.x 无——两套接口。 |
| **CMake** | `_zt_public_headers` 加 vendored `dlpack.h`。无链接。 |
| **风险** | ① strides 单位（元素 vs 字节）——这是与 PyTorch 互操作最易错点（PyTorch 字节、ztensor 元素），测试必须覆盖带 stride 的 transpose 视图。② deleter 双重释放（Blob 析构 + DLPack deleter 各一次）——用 `shared_ptr<Blob>` 在 deleter lambda 里捕获，确保单一所有权链。③ DLPack v0.x vs v1.x ABI 差异。④ 负 stride / 非连续视图在 DLPack 中的表达（DLPack 允许任意 stride）。 |
| **验收** | `tests/DLPack.*`：① `to_dlpack`→`from_dlpack` 往返数据一致、shape/strides/dtype/device 一致；② transpose 视图经 DLPack 往返仍非连续、strides 正确（字节↔元素转换）；③ deleter 仅调用一次（用计数器 lambda 断言）；④ CPU + CUDA 两个 device 路径。**不**做真 PyTorch 跨进程测试（CI 无 Python），仅 ABI 自洽。 |

#### §8.5.E — MemoryManagerCached（CUDA 内存池）

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**（纯优化）。设计参考：**LichtFeld-Studio `CudaMemoryPool`**（四层 dispatch）+ **PyTorch `CUDACachingAllocator`**（stream-tag + 事件边延迟回收 + `Stat` 结构）+ **Open3D `MemoryManagerCached`**（装饰器形态）。CUDA 11.2+ 的 `cudaMallocAsync`/`cudaMemPool*` 驱动级池作中块底层（项目已验证 CUDA 13.3 OK）。 |
| **范围** | 仅 **CUDA 后端**（CPU 的 malloc/free 已快，无池化）。**四层 dispatch**：`CudaMemoryPool::allocate/deallocate(bytes, stream)` 作唯一公共入口，按尺寸路由——① ≤256KB → `GPUSlabAllocator`（11 个 power-of-2 size class 的 slab + per-stream free-list）；② ≤16GB → `SizeBucketedPool`（128 个对数桶的 stream-tagged LIFO cache）；③ >16GB 或 miss → `cudaMallocAsync`（驱动级 stream-ordered 池）；④ 兜底 `cudaMalloc`。**多流基础设施**：per-thread current stream（`cuda::GetCurrentStream` + `CUDAStreamGuard`）+ `CudaEventPool` + `bridgeStreams`（跨流复用走 GPU 事件边，无 host sync）。`Tensor`/`Blob` 零改动（透明）。 |
| **API** | 新增（均 CUDA-only，`#ifdef BUILD_CUDA_MODULE` 守卫，与公开头 `zt/cuda/{Exception,Guard,Stream}.h` 同套约束；host compiler 通过 `-I/usr/local/cuda/include` 可见 `cudaStream_t`/`cudaEvent_t`）：<br>• `include/ztensor/zt/cuda/Stream.h`（公开头）+ `src/core/cuda/CUDAStreamContext.cpp`（实现）— `cuda::GetCurrentStream/SetCurrentStream/GetDefaultStream/GetStream`、`class CUDAStreamGuard`、`cuda::WaitForStream`。<br>• `src/core/cuda/CUDAEventPool.{h,.cpp}` — `class CudaEventPool`（Meyers 单例，`acquire/release/shutdown`，`cudaEventDisableTiming`）、`zt::cuda::bridgeStreams(from, to)`。<br>• `src/core/tensor/cuda/internal/SizeBucketedPool.hpp` — 128 桶 cache，per-bucket mutex，stream-tagged free-list。<br>• `src/core/tensor/cuda/internal/GPUSlabAllocator.hpp` — 11 size class slab，per-class mutex，lazy commit。<br>• `src/core/tensor/cuda/internal/DeferredFreeQueue.hpp` — 周期性事件轮询回收（**辅助**，非主路径）。<br>• `src/core/cuda/CudaMemoryPool.{h,.cpp}` — 顶层 dispatcher，`allocation_map_` + `record_stream/rehome_stream/release_stream` + `Stats`/`PrintStats()`。<br>**改**：`src/core/cuda/MemoryManagerCUDA.cpp` 把 `CUDA_Malloc/CUDA_Free` 改为 thin shim 调 `CudaMemoryPool`（`Memcpy` 三函数不变）；`zt/cuda/Stream.h` 的 `cuda::GetStream/GetDefaultStream` 改为转发到 thread-local（`GetStream` 作兼容别名保留，4 个现有调用点零改动）；`Tensor.{h,cpp}` 加 `static PrintMemoryPoolStats/TrimMemoryPool/ShutdownMemoryPool` + `record_stream/set_stream`（`#ifdef BUILD_CUDA_MODULE`）。 |
| **实现要点** | **多流**：① per-thread `thread_local cudaStream_t tl_current_stream`（默认 0 = legacy default stream，零行为变化）；② 跨流块复用走 `bridgeStreams(home, requesting)` = acquire pooled event → `cudaEventRecord(edge, from)` → `cudaStreamWaitEvent(to, edge)` → release event；失败兜底 `cudaStreamSynchronize(from)` + `ZT_LOG_WARNING`；`from==nullptr`（legacy）仍桥接。**缓存**：③ SizeBucketedPool 非 uniform 对数桶（≤256KB 用 256KB；≤1MB 步 256KB；≤16MB 步 1MB；≤256MB 步 16MB；≤1GB 步 64MB；≤8GB 步 256MB；>8GB 步 1GB）；④ cache budget 按 VRAM/96 clamp `[64MB,256MB]`；per-bucket 条目上限按桶大小分档（≤16MB→4、≤64MB→3、≤256MB→2、以上→1）；⑤ large probationary（新入池超大块 hits==0 && misses<2 立即释放，避免撑爆预算）；⑥ GPUSlabAllocator slab 尺寸 `clamp(block×1024, 256KB, 8MB)` 向下取整到 block 倍数，lazy commit（首次 touch 才分配，double-check 后再锁）；⑦ `CudaMemoryPool::configure()` 用 `call_once`：取默认 driver mempool，`cudaMemPoolSetAttribute(ReleaseThreshold=64MB)`（**不**用 `UINT64_MAX`——试过会膨胀）；⑧ `free_routed`：free 前把每个 extra_stream 桥接回 home_stream，再 stream-ordered free。**生命周期**：⑨ `release_stream(s)` 在 `cudaStreamDestroy` 前必须调（sync + retag 所有引用该流的活块，避免悬垂句柄）；⑩ `suspend_deallocations_for_process_exit` 标志位（进程退出跳过 free，交 OS/CUDA context 清理）。 |
| **CMake** | `src/CMakeLists.txt` 的 `if(BUILD_CUDA_MODULE)` 块加 `core/cuda/CUDAStreamContext.cpp`、`core/cuda/CUDAEventPool.cpp`、`core/cuda/CudaMemoryPool.cpp`（三个 `.hpp` header-only，不加 sources）。无新依赖。 |
| **风险** | ① 内存碎片/池膨胀——cache budget + per-bucket 上限 + probationary + 周期 `DeferredFreeQueue::process()`（每 100 次 bucket/async alloc 触发）。② `cudaStreamDestroy` 悬垂句柄——`release_stream` 强制先 sync+retag，测试覆盖。③ 跨流正确性——`bridgeStreams` 的 host-sync 兜底是安全网；测试覆盖 `from==nullptr`（legacy）与真跨流。④ 进程退出 late-shutdown CUDA 报错——`suspend_deallocations_for_process_exit` 跳过 free。⑤ ASan 下池块复用的 use-after-free 误报——文档化：ASan/对照基准时设 `ZT_DISABLE_CUDA_CACHE=1` 退回直路径（不在代码加 ASan 注解，保持简单）。⑥ 回归透明性——现有 CUDA 测试零改动即验收。⑦ NVCC host-flag 解析（已记录坑）——新 `.cu` 走既有 `zt_target_set_warnings`，复用 `-Xcompiler=-...` dashed 形式，不加新 host flag。 |
| **验收** | ① 现有 35 项 `CudaBackend/CudaAcceptance/CudaHalf/CudaBFloat16/CudaIndex/CudaMatMul` CUDA 测试全绿（透明性回归，零源码改动——所有张量分配现走池）；② 新增 8 项 `CudaMemPool.*` 全绿（`tests/test_cuda_memory_pool.cpp`，NVCC 编译）：`TransparentAllocate`（门面经池）、`BucketHitRate`（free+realloc 命中 `bucket_cache_hits`）、`SlabReuse`（小块经 slab free-list 复用、无新 miss）、`RoutingSlabVsBucket`（256B→slab 计数、1MB→bucket 计数）、`MultiStreamReuse`（跨流命中 `cross_stream_reuse` 递增）、`ReleaseStreamLifecycle`（`release_stream` 后 `cudaStreamDestroy` 无 CUDA 错误）、`EnvDisable`（`ZT_DISABLE_CUDA_CACHE=1` → `direct_allocs` 递增、slab/bucket 计数不变；清空恢复缓存路径）、`PrintStatsNoThrow`（`Tensor::PrintMemoryPoolStats`/`TrimMemoryPool` 不抛）；③ `MultiStreamReuse` 末尾对每个临时流调 `release_stream`——文档化的契约：**任何接触过池内存的流在 `cudaStreamDestroy` 前必须先 `release_stream`**，否则缓存 free-list 仍引用已销毁的流句柄，后续 `bridgeStreams` 会在死流上 `cudaEventRecord`（UB）；④ `tests/test_cuda_stream.cpp` 的 6 项 `CudaStream.*`/`CudaEventPool.*`（E-1/E-2）。**非目标**（列未来增强）：slab 跨流偷窃、`AllocationProfiler`（backtrace+demangle）、CUDA graph capture 兼容、pinned host 缓存、`expandable_segments`（PyTorch 的 `cuMemMap` 虚拟地址预留）、**非阻塞拷贝接口**（见下）。 |

> **后续：非阻塞拷贝接口（`non_blocking=true`）**。当前 H2D/D2H 拷贝在返回前同步（`MemoryManagerCUDA.cpp`：`cudaMemcpyAsync` + `cudaStreamSynchronize`），对齐 PyTorch 的 `memcpy_and_sync` 默认（`non_blocking=false`）——这是工厂路径 `t.to(dst_device)`（`arange`/`linspace`/`eye`/… 中 CPU 源 `t` 在 return 处即析构）正确性的承重保证，**不要**回退。D2D 为异步流序（无 host sync），跨流复用经 allocator 的 `bridgeStreams`/`record_stream`。`Tensor::copy_(src, non_blocking)` 已在 §4.2 声明该参数但**目前忽略**。未来增强需：(1) 将 `non_blocking` 经 `MemoryManager::Memcpy` 门面下传到 `CUDA_Memcpy{H2D,D2H}`，`true` 时跳过 `cudaStreamSynchronize`；(2) 该路径要求 host 源为 pinned/托管内存，并仿 PyTorch `CachingHostAllocator` 用 `recordEvent` + 事件延迟 free（即上面「pinned host 缓存」非目标）保证 host 源存活——否则 `non_blocking=true` 对短命 host 缓冲不安全。参考：PyTorch `aten/src/ATen/native/cuda/Copy.cu:402-425` + `c10/cuda/CUDAFunctions.h:95-96`、LichtFeld-Studio `Tensor::to(Device)`。 |

#### §8.5.F — Python 绑定（pybind11，可选）

> **已移至期 6 §8.6.F**：期 5 聚焦核心 C++ 库，Python 绑定连同算子扩展一并归入期 6。下表为原始草案，**以 §8.6.F 为准**（补充了对 §8.6.A-E 新算子的暴露）。

| 项 | 决策 |
|---|---|
| **依赖** | **pybind11**（`pip install pybind11` 或系统包，CMake `find_package(pybind11 CONFIG)`）。仅当 `BUILD_PYTHON_MODULE=ON` 时启用，默认 **OFF**（不污染纯 C++ 库构建）。 |
| **范围** | `import ztensor`，包装 `Tensor`（构造、算术、shape 查询、`__getitem__`/`__setitem__` 走 Python slice/int/ellipsis 协议→`TensorKey`）、工厂函数（`empty/zeros/ones/arange/...`）、`to/contiguous/clone`、DLPack 互操作（`__dlpack__`/`__dlpack_device__`，与 NumPy/PyTorch 零拷贝）。**不**做 autograd、不做完整 NumPy 兼容（`__array_interface__` 可选）。 |
| **API** | 新增 `python/CMakeLists.txt` + `python/ztensor_python.cpp`（pybind11 `PYBIND11_MODULE(ztensor, m)`）。`Tensor` 用 `py::class_`；`__getitem__` 把 Python key（int/slice/None/Ellipsis/tuple）翻译成 `std::vector<TensorKey>`。返回的 Tensor 支持 `__dlpack__` 导出。 |
| **实现要点** | ① pybind11 的 `py::class_<Tensor>` 持有 Tensor **by value**（Tensor 是视图，浅拷贝 cheap）。② Python `slice` → `SliceSpec`（start/stop/step 可为 None）；`None`→`zt::None`；`Ellipsis`/`np.newaxis` 留后续（与索引子项非目标一致）。③ GIL：所有 C++ 调用持 GIL（ztensor 无后台线程）；`ParallelFor` 在 GIL 内（Python 端不感知）。④ 链接 `ztensor` 静态库 + pybind11::module。⑤ DLPack：实现 `__dlpack__` 调 `ToDLPack()`，让 `numpy.from_dlpack(zt_tensor)` 零拷贝。 |
| **CMake** | 顶层 `option(BUILD_PYTHON_MODULE "Build pybind11 python module" OFF)`；`if(BUILD_PYTHON_MODULE) find_package(pybind11 CONFIG REQUIRED) add_subdirectory(python) endif()`。`python/CMakeLists.txt` 用 `pybind11_add_module(ztensor src)`。 |
| **风险** | ① Python 引用计数与 Blob 生命周期（Tensor 被 GC 时 Blob 释放——pybind11 默认持有 by value，Blob 在 Python 持有 Tensor 期间存活，正确）。② GIL 与 OpenMP `parallel for` 的交互（OpenMP worker 线程在 GIL 内 OK，但不能回调 Python）。③ ABI：pybind11 编译用的 Python 版本要与运行时一致（CMake `find_package(Python3 COMPONENTS Development)`）。④ CI 无 Python 时默认 OFF 不破坏纯 C++ 构建。 |
| **验收** | `python/tests/test_basic.py`（pytest）：`import ztensor; zt.ones((2,3))`；`t[1, :]` 切片；`t @ t.T`（依赖 matmul 子项）；`numpy.from_dlpack(t)` 往返。CI 仅在 `BUILD_PYTHON_MODULE=ON` 时跑。 |

---

### 期 6：扩展算子与 Python 绑定（可选 / 后续）

> 期 6 汇总期 5 各子项里显式「留后续」的增强（见 §8.5.A/B/E 与「索引子项实现说明」的非目标清单）以及 §5.3 首期算子清单之外、PyTorch/NumPy 用户预期可用的常规算子。与期 5 同样**各子项相互独立、可单独交付**。打勾的为已完成（源码核对，2026-07）。
>
> **进度**：6 项全部完成（**§8.6.A ✅ / §8.6.B ✅ / §8.6.C ✅ / §8.6.D ✅ / §8.6.E ✅ / §8.6.F ✅**）。期 6 已闭合。
>
> 子项优先级（依赖序）：**§8.6.A 数学算子**（无新依赖，是其余算子的基础）→ **§8.6.C 构造/拼接**（依赖现有 view/expand 机制）→ **§8.6.B 规约/累积**（依赖 §8.6.A 的 `where`/`maximum`）→ **§8.6.D 索引增强**（独立）→ **§8.6.E matmul 扩展**（独立）→ **§8.6.F Python 绑定**（依赖前面所有子项的算子都暴露成 C++ API）。

- [x] 一元/二元数学算子扩展（§8.6.A）✅ —— `abs/sqrt/exp/log/rsqrt/sin/cos/tanh/sigmoid/reciprocal/floor/ceil/round`、`pow/fmod/remainder/maximum/minimum/clamp/where/logical_*/bitwise_*`
- [x] 规约与累积扩展（§8.6.B）✅ —— `prod/argmin/argmax/cumsum/cumprod/var/std/norm/all/any/count_nonzero`
- [x] 张量构造与拼接（§8.6.C）✅ —— `cat/stack/split/chunk/repeat/tile/linspace/logspace`
- [x] 索引增强（§8.6.D）✅ —— `Ellipsis`（`...`）/`NewAxis`（`None` 独立键）、`index_add_`（原子累积）、`scatter_`/`scatter_add_`/`gather`/`index_fill_`/`index_copy_`/`masked_fill_`/`masked_select`、公共 `nonzero()`/`argwhere`
- [x] matmul 扩展（§8.6.E）—— BFloat16 matmul（cuBLAS `CUBLAS_COMPUTE_32F_FAST_16BF` 或转 Float 累加）
- [x] Python 绑定（§8.6.F，从 §8.5.F 移入）✅ —— pybind11，`import ztensor` + DLPack 互操作

> **非目标（仍留更后续，不在期 6 范围）**：整数 matmul（cuBLASLt int 路径复杂）、autograd、完整 NumPy 兼容（`__array_interface__`）、CUDA 内存池的 slab 跨流偷窃 / `AllocationProfiler` / CUDA graph capture 兼容 / pinned host 缓存 / `expandable_segments`（见 §8.5.E「非目标」）、CUDA 融合广播 matmul kernel。

#### §8.6.A — 一元/二元数学算子扩展

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**。复用现有 `ParallelFor` + `Indexer` + `Dispatch.h` 宏。CUDA 数学函数走 `<cuda_runtime>` 的 `__device__` 内建（`sqrtf`/`expf`/`__sinf`/...）；CPU 走 `<cmath>`。 |
| **范围** | ① **一元**：`abs`、`sqrt`、`rsqrt`、`exp`、`expm1`、`log`、`log2`、`log10`、`log1p`、`sin`/`cos`/`tan`、`sinh`/`cosh`/`tanh`、`asin`/`acos`/`atan`、`sigmoid`、`reciprocal`、`frac`、`floor`/`ceil`/`round`/`trunc`、`sign`、`logical_not`、`bitwise_not`。② **二元**：`pow`、`fmod`/`remainder`、`maximum`/`minimum`（逐元素，**非**规约的 max/min）、`clamp`（min/max 三态重载）、`atan2`、`hypot`、`logical_and`/`logical_or`/`logical_xor`、`bitwise_and`/`or`/`xor`/`lshift`/`rshift`、`where(cond, a, b)`（三元，条件广播）。仅逐元素：走 `UnaryEW`/新增 `TernaryEW`（where）扩展 op-code 表，**不**新增 kernel 框架。 |
| **API** | 扩展 `enum class UnaryEWOpCode`（现仅 `Neg`）成完整枚举；`BinaryEWOpCode` 加 `Pow/Mod/Maximum/Minimum/...`；新增 `enum class TernaryEWOpCode { Where }` + `TernaryEW(cond, a, b, dst, op)`。`Tensor` 加对应成员方法（`abs()/sqrt()/...`、`pow(other)/clamp(min,max)/...`、静态 `Tensor::where(cond,a,b)`）+ 自由运算符 `pow`。所有走现有四件套 `Op{.h,.cpp,CPU.cpp,CUDA.cu}`。 |
| **实现要点** | ① `UnaryEWOpCode` 从 1 项扩到 ~20 项，dispatch 用 switch（`-Wswitch` 全覆盖，缺 case 即 `-Werror`）。② CPU/CUDA 各写 element functor（沿用现有「不共享 `OpImpl.h` 防 ODR」约定，见 AGENTS.md 坑）：CPU 是 host lambda，CUDA 是 `__device__` lambda。③ `where` 是首个三元算子：新增 `TernaryEW` 四件套，`Indexer` 支持 3 输入（现有 `DtypePolicy` 扩 `INPUT0_SAME_INPUT1_SAME_OUTPUT_*`）。④ `clamp`/`where` 的输入广播：复用 `BinaryEW` 的 broadcast 形状推导（多输入版本）。⑤ 整数 dtype 的超越函数（`sqrt`/`exp`/...）：`ZT_LOG_ERROR` 拒绝或自动转 Float（与 PyTorch 一致——拒绝更安全）。 |
| **CMake** | 无新增。算子并入现有 `kernel/cpu/UnaryEWCPU.cpp`、`kernel/cuda/UnaryEWCUDA.cu`；新增 `kernel/TernaryEW.{h,cpp}` + `cpu/TernaryEWCPU.cpp` + `cuda/TernaryEWCUDA.cu`（走同一 `ParallelFor`）。 |
| **风险** | ① CUDA `__device__` 数学函数的精度与 CPU `<cmath>` 不完全一致（逐元素容差断言用 `EXPECT_NEAR` 而非 `EXPECT_FLOAT_EQ`）。② `where` 引入三元广播——形状推导与 dtype 提升规则要明确（cond 必为 Bool；a/b 走 `promoteTypes`）。③ 逐元素 op-code 表膨胀后 dispatch switch 的可读性（可考虑 `static constexpr` 函数指针表，但首版 switch 够用）。 |
| **验收** | `tests/test_unary_math.cpp` 新增（每算子一例，CPU+CUDA cross-check NumPy 参考值，含 NaN/Inf 输入如 `log(0)=-inf`、`sqrt(-1)=nan`）；`tests/test_binary_math.cpp`（pow/clamp/maximum/where 广播）；`tests/test_cuda.cpp` 加 `CudaUnary.*`/`CudaWhere.*`。CPU-only / CUDA 构建全绿。 |

#### §8.6.B — 规约与累积扩展

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**。复用 `Reduction` 的 `Indexer` + `ReductionOpCode`。`argmin`/`argmax` 需返回索引（int64 输出 + 值，两步规约）；`cumsum`/`cumprod` 是**沿轴累积**（非全规约），走独立 `ParallelFor`（CPU）+ `cub::DeviceScan::ExclusiveSum`（CUDA，`find_package(CUDAToolkit)` 已带 CUB header-only）。`var`/`std` 走两遍 `mean`（Welford 单遍留优化）。 |
| **范围** | ① **规约**：`prod`（连乘）、`argmin`/`argmax`（返回沿轴极值**索引**，可 keepdim）、`nanmin`/`nanmax`（跳 NaN）、`all`/`any`（Bool 张量规约）、`count_nonzero`。② **累积**：`cumsum`/`cumprod`（沿指定轴，保留形状）、`cummax`/`cummin`（返回值+索引）。③ **统计**：`var`/`std`（可选 `unbiased=true` Bessel 校正）、`norm`（p-范数，p=0/1/2/inf）。 |
| **API** | 扩展 `enum class ReductionOpCode { Sum, Mean, Min, Max }` 加 `Prod/ArgMin/ArgMax/NanMin/NanMax/All/Any`；`Tensor` 加 `prod/argmin/argmax/all/any/var/std/norm`（含 `dims/keepdim` 重载）。累积独立：`Tensor cumsum(dim)/cumprod(dim)/cummax(dim)/cummin(dim)`（返回值张量或 `(value, index)` 对）。`count_nonzero` 作为成员（全规约，返回 int64 标量）。 |
| **实现要点** | ① `argmin`/`argmax`：现有 `Reduction` kernel 返回值，需扩展返回 `(value, index)`——CUDA 用两条 atomic 链（值 + 索引）或比较交换，CPU 单线程 serial 回退直接记索引。② `cumsum`/`cumprod`：CPU 沿轴串行扫描（外层并行、内层串行，按行分片）；CUDA 用 CUB（`#include <cub/cub.cuh>`，`cub::DeviceScan::InclusiveSum`），首版可仅支持 `dim=-1`（最内轴）走 CUB 高效路径，其余轴 fall back CPU 式串行。③ `var`/`std`：`mean(x²)-mean(x)²`（两遍，数值稳定性可接受；Welford 留优化），`unbiased` 时分母 `n-1`。④ `norm(p)`：`p=0` → 非零元素数；`p=inf` → `abs().max()`；其余 → `(abs()^p).sum()^(1/p)`。⑤ 整数 `var`/`std`：`mean` 已是 Float，链路自动 Float。 |
| **CMake** | 无新增（CUB 是 CUDAToolkit 自带 header-only，`target_link_libraries(... PRIVATE CUDA::cudart)` 已传递 include）。`kernel/Reduction.{h,cpp}` 扩展 op-code；新增 `kernel/Scan.{h,cpp}` + `cpu/ScanCPU.cpp` + `cuda/ScanCUDA.cu`（累积独立四件套）。 |
| **风险** | ① CUB 版本与 CUDA 13.3 的 ABI（CUB 已并入 cccl，`<cub/cub.cuh>` 路径在 `/usr/local/cuda/include/cccl/cub/`，CMake 已 `-isystem .../cccl`）。② `argmin`/`argmax` 的多线程索引竞争（CUDA atomic 要同时比值与比索引——tie-break 规则需文档化，最小索引胜）。③ `cumsum` 沿非内轴的 CUDA 实现（首版 fall back 避免复杂）。④ NaN 语义：`nanmin`/`nanmax` 必须跳 NaN，与 `min`/`max`（NaN 传播）区分。 |
| **验收** | `tests/test_reduction.cpp` 加 `prod/argmin/argmax/all/any/var/std/norm` 用例（CPU，cross-check NumPy）；新增 `tests/test_scan.cpp`（cumsum/cumprod 沿各轴、含 dim=-1 CUB 路径）；`tests/test_cuda.cpp` 加 `CudaReduction.*` 扩展 + `CudaScan.*`。CPU/CUDA 全绿。 |

#### §8.6.C — 张量构造与拼接

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**。`cat`/`stack`/`split`/`chunk` 走 `copy_` + 新建张量；`repeat`/`tile` 走 `expand`（仅 size-1 广播）+ `contiguous()` 物化的扩展版；`linspace`/`logspace` 走 `arange` 同款填充 kernel。 |
| **范围** | ① **拼接**：`cat(tensors, dim)`（沿现有维拼接）、`stack(tensors, dim)`（沿新维堆叠）、`hstack`/`vstack`/`dstack`（语法糖）。② **切分**：`split(size_or_sections, dim)`（按块大小或块大小列表）、`chunk(n, dim)`（切成 n 份近似等大）、`tensor_split`（返回列表）。③ **重复**：`repeat(repeats)`（按各维重复次数，**非** broadcast——会真实复制）、`tile(reps)`（NumPy `tile` 语义，可加维）。④ **数值序列**：`linspace(start, end, steps, dtype)`（含 `endpoint`）、`logspace(start, end, steps, base)`。 |
| **API** | 自由函数 `zt::cat/stack/split/chunk/hstack/vstack/dstack`、`linspace/logspace`（加进 `TensorFactories.h`）；成员 `Tensor::repeat(IntArrayRef)/tile(IntArrayRef)`、`Tensor::split/chunk`（返回 `std::vector<Tensor>`）。 |
| **实现要点** | ① `cat`：算输出 shape + 各输入沿 dim 的偏移，逐输入 `copy_` 到输出视图的对应切片（CPU `memcpy` 区段 / CUDA `cudaMemcpyAsync` Device-to-Device）。② `stack`：`unsqueeze(dim)` 各输入后 `cat`。③ `split`/`chunk`：返回共享 blob 的视图列表（零拷贝，除非跨设备）。④ `repeat`：与 `expand` 关键区别——`expand` 仅 size-1 维零拷贝，`repeat` 任意维都复制（输出必然新 blob）。实现 = 构造输出 + 沿每维 `copy_` 循环填充。⑤ `linspace`：等差填充，复用 `arange` 的 `Fill` 路径但公式为 `start + i*(end-start)/(steps-1)`（`endpoint=false` 时分母 `steps`）。 |
| **CMake** | 无新增。`cat`/`stack` 走 `kernel/Copy`（已存在）；`linspace`/`logspace` 加进 `TensorFactories.cpp`（复用 `Fill`）。 |
| **风险** | ① `cat` 的 dtype/device 一致性校验（所有输入同 dtype 同设备，否则 `ZT_LOG_ERROR`）。② `cat` 空列表（返回 0-d 还是抛？PyTorch 抛 `RuntimeError`——跟齐）。③ `repeat` 的内存放大（大 `reps` 导致 OOM——文档化，不做预检）。④ `split` 返回视图的 blob 生命周期（shared_ptr 保活，与 slice 一致）。 |
| **验收** | `tests/test_construct.cpp` 新增（cat 沿各维 + 非连续输入、stack、split/chunk 等分、repeat vs expand 区别、linspace endpoint）；`tests/test_cuda.cpp` 加 `CudaConstruct.*`（跨设备 cat）。CPU/CUDA 全绿。 |

#### §8.6.D — 索引增强 ✅

> **状态（2026-07）**：已实现。`TensorKey` 加 `Ellipsis`/`NewAxis` 模式（`TensorKey.cpp` 预处理：`...` 展开为隐式满 slice 填未列维；`NewAxis` 在键位插入 size-1 维）；新增 `kernel/Scatter` 四元组（`Scatter.h`/`Scatter.cpp`/`cpu/ScatterCPU.cpp`/`cuda/ScatterCUDA.cu`）实现 `gather(dim,index)`/`scatter_(dim,index,src)`/`scatter_add_(dim,index,src)`（dim+index 形式，按 index 的 row-major 线性序逐元素解码坐标，不依赖 `AdvancedIndexer`）；`index_add_` 走 `kernel::IndexAdd`（CUDA `atomicAdd`），`index_fill_`/`index_copy_` 复用 `index_put_`，`masked_fill_`/`masked_select` 经广播 bool 掩码走高级索引 bool 分支，`nonzero()`/`argwhere` 经 `stack(kernel::NonZero(mask),dim=1)` 拼成 `{num_true,ndim}`。**累积 dtype 限制**：`index_add_`/`scatter_add_` 仅支持 Float/Double/Int32/Int64（CUDA 经 `atomicAdd` 原生路径），Half/BFloat16 报错（与 `ReductionCUDA` 的 `atomic_supported` 一致）。**修复**：`NonZeroCUDA` 对 `ndim>=2` 掩码误把 stride 值数组当作 `empty()` 形状、生成错误形状缓冲导致 `copy_` 形状不匹配——已改为按 `{ndim}` 分配 1-D Long 缓冲再填值（此前仅 1-D bool 掩码因巧合通过）。

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**。复用 `TensorKey` variant + `AdvancedIndexer`。`index_add_`/`scatter_` 需原子（CUDA `atomicAdd`，CPU 可串行段或 `#pragma omp atomic`）。`nonzero` 公共 API 复用现有内部 `kernel::NonZero`。 |
| **范围** | ① **键类型**：`Ellipsis`（`...`，占位任意未列维）、`NewAxis`/`None`（独立键——插入新 size-1 维，区别于 slice 的 `None`）。② **原子写**：`index_add_(keys, value, accum)`（累积语义，CUDA 原子 `atomicAdd`）、`scatter_(dim, index, value)`、`scatter_add_(dim, index, value)`（原子累积）。③ **gather 系**：`gather(dim, index)`、`index_fill_(keys, value)`、`index_copy_(keys, value)`、`masked_fill_(mask, value)`、`masked_select(mask)`。④ **查询**：公共 `nonzero()`（返回 `{num_true, ndim}` int64 张量）、`argwhere(mask)`。 |
| **API** | `TensorKey` 加 `Ellipsis`/`NewAxis` 模式（variant 再加两型）；`Tensor` 加 `index_add_`/`scatter_`/`scatter_add_`/`gather`/`index_fill_`/`index_copy_`/`masked_fill_`/`masked_select`/`nonzero`/`argwhere` 成员。`AdvancedIndexer` 扩 mode 表加 `Add`（累积）。 |
| **实现要点** | ① `Ellipsis`：`AdvancedIndexPreprocessor` 先定位 `...` 展开成「隐式 slice(`None`,`None`)」填满未列维（NumPy 语义）。② `NewAxis`：在预处理阶段插入 size-1 维（与 `unsqueeze` 等价，但作用在索引位置）。③ `index_add_`/`scatter_add_`：CUDA kernel 用 `atomicAdd`（仅 Float/Double/Half 原生支持，整数需 `atomicCAS` 循环——首版可拒绝整数或 fall back 串行）；CPU `#pragma omp critical` 或单线程。④ `gather`：与现有 `IndexGet` 的 `AdvancedIndexer` 同构，仅 index 张量沿 `dim` 而非第 0 维——泛化 `AdvancedIndexer` 的索引轴。⑤ `nonzero` 公共 API 把现有内部 `NonZero(mask) -> vector<Tensor>` 拼成 `{num_true, ndim}` 单张量（`stack`，依赖 §8.6.C）。 |
| **CMake** | 无新增。`src/core/AdvancedIndexing.{cpp,h}` 扩展键类型与 mode；`src/kernel/Index.{h,cpp}` 加 `IndexAdd`/`Scatter`（复用 `AdvancedIndexer`）；`src/kernel/NonZero.{h,cpp}` 已有，仅暴露公共入口。 |
| **风险** | ① `Ellipsis` 展开与混合基础/高级索引的顺序（NumPy 的「advanced indices split the tensor」规则——首版可仅支持单一连续高级索引块以简化，文档化）。② 原子整数累积的 `atomicCAS` 正确性（首版限浮点）。③ `scatter_` 的越界索引（PyTorch 默认抛，跟齐）。④ CUDA `atomicAdd` 对 Half/BFloat16 的支持（CUDA 13 原生 `atomicAdd(__half*, __half)`，BFloat16 需 `atomicCAS` 包一层）。 |
| **验收** | `tests/test_index.cpp` 加 Ellipsis/NewAxis/混合索引、`index_add_`（累积 vs `index_put_` 的 last-writer-wins）、`scatter_/gather_`、`masked_fill_`、`nonzero()`；`tests/test_cuda.cpp` 加 `CudaIndex.*` 扩展（含原子累积）。CPU/CUDA 全绿。 |

#### §8.6.E — matmul 扩展（BFloat16）

| 项 | 决策 |
|---|---|
| **依赖** | **无新依赖**（cuBLAS 已链接）。`CUBLAS_COMPUTE_32F_FAST_16BF`（CUDA 11.8+）或转 Float 累加。 |
| **范围** | `mm`/`bmm`/`matmul`/`addmm` 接受 BFloat16 操作数。整数 matmul **仍非目标**（cuBLASLt int 路径复杂，留更后续）。 |
| **API** | 解除现有 `check_matmul_dtype` 对 BFloat16 的 `ZT_LOG_ERROR` 拒绝。 |
| **实现要点** | ① CPU：BFloat16 无 Eigen GEMM，转 Float 计算后写回 BFloat16（与现有 Half CPU 路径同款，复用 `matmul_2d_typed<Half>` 的 float 中转模板——泛化成 `compute_type<BFloat16> = float`）。② CUDA：`cublasGemmEx` 用 `CUDA_R_16BF` 输入 + `CUBLAS_COMPUTE_32F_FAST_16BF` compute type（alpha/beta 仍 float，半精度内部累加），`CUBLAS_COMPUTE_16F` 拒绝（要求 half alpha/beta，与现有 Half 坑同源）。③ dtype 提升链 `matmul_out_dtype` 加 BFloat16（与 Half 同级，BFloat16+BFloat16=BFloat16）。 |
| **CMake** | 无新增。`src/kernel/cpu/MatMulCPU.cpp`、`src/kernel/cuda/MatMulCUDA.cu` 的 dispatch 加 BFloat16 case。 |
| **风险** | ① cuBLAS `CUBLAS_COMPUTE_32F_FAST_16BF` 在某些 sm_120（RTX 5060 Ti）上的精度/性能（写容忍度断言 `EXPECT_NEAR`）。② `atomicAdd` BFloat16（若未来加 `baddbmm`）的 `atomicCAS` 包装——本期不涉及。③ BFloat16 matmul 与现有 Half matmul 的代码路径分叉（尽量共用 float 中转模板）。 |
| **验收** | `tests/test_matmul.cpp` 加 BFloat16 GEMM/batch/1D 用例（CPU 转浮点参考、CUDA 原生 BF16）；`tests/test_cuda.cpp` 加 `CudaMatMul.BFloat16`。CPU/CUDA 全绿，数值容忍 BF16 的 ~2 位精度。 |

#### §8.6.F — Python 绑定（pybind11，从 §8.5.F 移入）

| 项 | 决策 |
|---|---|
| **依赖** | **pybind11**（`pip install pybind11` 或系统包，CMake `find_package(pybind11 CONFIG)`）。仅当 `BUILD_PYTHON_MODULE=ON` 时启用，默认 **OFF**（不污染纯 C++ 库构建）。 |
| **范围** | `import ztensor`，包装 `Tensor`（构造、算术、shape 查询、`__getitem__`/`__setitem__` 走 Python slice/int/ellipsis 协议→`TensorKey`、含 §8.6.A-E 新算子）、工厂函数（`empty/zeros/ones/arange/linspace/cat/stack/...`）、`to/contiguous/clone`、DLPack 互操作（`__dlpack__`/`__dlpack_device__`，与 NumPy/PyTorch 零拷贝）。**不**做 autograd、不做完整 NumPy 兼容（`__array_interface__` 可选）。 |
| **API** | 新增 `python/CMakeLists.txt` + `python/ztensor_python.cpp`（pybind11 `PYBIND11_MODULE(ztensor, m)`）。`Tensor` 用 `py::class_`；`__getitem__` 把 Python key（int/slice/None/Ellipsis/tuple）翻译成 `std::vector<TensorKey>`（依赖 §8.6.D 的 Ellipsis/NewAxis）。返回的 Tensor 支持 `__dlpack__` 导出。 |
| **实现要点** | ① pybind11 的 `py::class_<Tensor>` 持有 Tensor **by value**（Tensor 是视图，浅拷贝 cheap）。② Python `slice` → `SliceSpec`（start/stop/step 可为 None）；`None`→`zt::None` 或 `NewAxis`（按位置）；`Ellipsis`→§8.6.D 的 Ellipsis 键。③ GIL：所有 C++ 调用持 GIL（ztensor 无后台线程）；`ParallelFor` 在 GIL 内（Python 端不感知）。④ 链接 `ztensor` 静态库 + pybind11::module。⑤ DLPack：实现 `__dlpack__` 调 `ToDLPack()`，让 `numpy.from_dlpack(zt_tensor)` 零拷贝。 |
| **CMake** | 顶层 `option(BUILD_PYTHON_MODULE "Build pybind11 python module" OFF)`；`if(BUILD_PYTHON_MODULE) find_package(pybind11 CONFIG REQUIRED) add_subdirectory(python) endif()`。`python/CMakeLists.txt` 用 `pybind11_add_module(ztensor src)`。 |
| **风险** | ① Python 引用计数与 Blob 生命周期（Tensor 被 GC 时 Blob 释放——pybind11 默认持有 by value，Blob 在 Python 持有 Tensor 期间存活，正确）。② GIL 与 OpenMP `parallel for` 的交互（OpenMP worker 线程在 GIL 内 OK，但不能回调 Python）。③ ABI：pybind11 编译用的 Python 版本要与运行时一致（CMake `find_package(Python3 COMPONENTS Development)`）。④ CI 无 Python 时默认 OFF 不破坏纯 C++ 构建。 |
| **验收** | `python/tests/test_basic.py`（pytest）：`import ztensor; zt.ones((2,3))`；`t[1, :]` 切片；`t @ t.T`（依赖 matmul 子项）；`numpy.from_dlpack(t)` 往返；§8.6.A-E 新算子的 Python 侧 smoke test。CI 仅在 `BUILD_PYTHON_MODULE=ON` 时跑。 |

#### §8.7 — Eigen 互操作（可选 opt-in 模块，期 6 并行追加）

为点云等场景提供 `std::vector<Eigen::VectorN*>` ↔ `zt::Tensor` 互转，且**不污染 core 公共 API**。

| 项 | 说明 |
|---|---|
| **范围** | 头文件 `include/ztensor/zt/eigen/EigenConvert.h`（header-only）：① 向量别名 `Vec2f/Vec3f/Vec2d/Vec3d`；② 矩阵别名 `Matrix2/3/4{f,d}` + 动态 `MatrixXf/MatrixXd`；③ `from_vector(const std::vector<E>&)`（零拷贝视图）、`from_vector(std::vector<E>&&)`（move 入 Blob，拥有式）、`to_vector<E>(const Tensor&)`（深拷贝出），`E` 为任意固定大小 Eigen 型——列向量元素得 2-D `{N,Rows}`、矩阵元素得 3-D `{N,Rows,Cols}`，同一模板按元素自适应秩；④ `from_matrix(const MatrixBase&)`（单个矩阵零拷贝 strided 视图，支持 plain `Matrix`/`Map`/`Block`/`Transpose` 等任意 direct-access 表达式）、`to_matrix<MatrixType>(const Tensor&)`（深拷贝出，定/动态皆可）。全部委托给 `zt::from_blob` + `Tensor` 访问器，不触及 ztensor 内部。 |
| **依赖/构建** | Eigen 本就是 hard 依赖（§8.5.A）。新增独立 INTERFACE 目标 `zt::ztensor_eigen`（`zt::` 别名），`target_link_libraries(... INTERFACE zt::ztensor Eigen3::Eigen)`；core `ztensor` 目标仍 `PRIVATE` 链 Eigen。消费者按需链 `zt::ztensor_eigen` 才在头文件里看到 Eigen，子目录嵌入不强制父项目暴露 Eigen。无新 `.cpp`、无新构建选项。 |
| **对齐安全（核心不变式）** | per-element stride 由 `sizeof(Vec)` 推导，**绝不**假设等于 `Rows*sizeof(Scalar)`。`std::vector<Vec>` 元素间距恒为 `sizeof(Vec)` 字节（`alignas` padding 已折进 `sizeof`），故张量精确描述真实布局：`Vec3f/3d/2f` 密集（连续）；过度对齐型（如 AVX 下 `Vector2d`，`sizeof` 可达 32）则张量自然非连续且 stride 正确。无需 `Eigen::aligned_allocator`（C++17 `std::allocator` 对 over-aligned 类型走 aligned `operator new`）。 |
| **实现要点** | ① `from_vector`：`from_blob(v.data(), {n,Rows} 或 {n,Rows,Cols}, {sizeof(E)/sizeof(Scalar), …}, dtype<Scalar>())`（stride 单位是元素，不变式 6；矩阵元素的 row/col stride 由 `E::IsRowMajor` 推导，ColMajor 得 `{1,Rows}`、RowMajor 得 `{Cols,1}`）；move 重载把 vector 堆分配后用 deleter 持有（不变式 3 的 "moved std::vector" 模式）。② `to_vector`：先 `ZT_CHECK` dtype/shape，必要时 `contiguous()`；向量元素密集型走 `memcpy` 标量载荷（经 `Scalar*` 避 `-Wnontrivial-memcall`）、过度对齐带 padding 型逐元素拷贝活跃分量；矩阵元素逐块以 row-major `Eigen::Map` 赋值（Eigen 自动转存储序）。③ `from_matrix`：零拷贝 strided 视图，直接取 Eigen 自身的 `e.rowStride()`/`e.colStride()`（已含存储序，无需外加 outer/inner→row/col 推导）。**Transpose 机制（实测确认）**：`.data()` 指向同一缓冲、`outerStride()`/`innerStride()` **数值不变**（缓冲物理布局未变），仅 `RowMajorBit` 翻转；`rowStride`/`colStride` 由翻转后的存储序位推导——转置时原 leading-dimension（=rows）自动重映射为 row stride，故 `{rows,cols}` 视图读出即转置。`.data()`/`rowStride()`/`colStride()` 均在 `m.derived()`（具体 CRTP DirectAccess 叶）上调，`MatrixBase` 基类无这些方法。④ `to_matrix`：`contiguous()` 后以 row-major map 赋值入目标型，定尺寸校验行/列数。 |
| **风险/约束** | ① 唯一对齐陷阱（第三方向，本模块不提供）：对 **ztensor 自己 malloc 的内存**（`MemoryManager` 仅 16 字节对齐）构造固定大小可向量化 `Eigen::Map<Aligned>`（如 `Map<Vector4d>`，AVX 要 32 字节）会 UB。规避：用 `Eigen::Unaligned` 或 Dynamic map（即 §8.5.A matmul 的做法）。② **设备语义**：`to_vector`/`to_matrix` 是 **host-only**——它们把 `data_ptr()` 直接喂给 host 侧 `memcpy`/`Eigen::Map`；对 CUDA tensor 会读到设备指针而崩。两函数入口 `ZT_CHECK(t.is_cpu(), …)` 显式拒绝（与 MatMul/Scatter 入口检查同款），调用方需先 `.cpu()`；不隐式触发昂贵的 D2H。`from_vector`/`from_matrix` 恒产出 CPU tensor（`from_blob` 默认 CPU），无此问题。 |
| **验收** | `tests/test_eigen_convert.cpp` 的 `EigenConvert.*`（26 项）：向量往返数值一致、视图零拷贝（`data_ptr == v.data()`）、owning-move 在源 vector 销毁后仍有效、`Vec2d` stride 随 AVX padding 自适应、dtype/shape 不匹配抛异常；矩阵 `from_matrix` 覆盖 ColMajor/RowMajor/Dynamic/Transpose/**Block/带 stride Map**（strided 视图正确）、`to_matrix` 定/动态往返 + 尺寸/维度校验、`std::vector<Matrix>` 批量 ↔ 3-D 往返（含 `Matrix4f` stride 自适应与 **RowMajor 元素** `{9,3,1}` 连续布局）；**`to_vector`/`to_matrix` 拒绝 CUDA tensor**（GPU-less：`from_blob` 仅打设备标签不碰 GPU）；`static_assert(sizeof(Vec3d)==24 && sizeof(Vec3f)==12 && sizeof(Matrix3d)==72 && sizeof(Matrix4d)==128)`。CPU/clang `-Werror` 全绿，全套 577 项通过。 |

---

## 9. 关键设计取舍小结

| 取舍 | 理由 |
|---|---|
| Tensor = 视图 + 共享 `Blob` | 切片/转置零拷贝；与 PyTorch/NumPy 语义一致 |
| 无 `TensorImpl` 间接层（五元组平铺） | Open3D 已验证，代码更简；PyTorch 的 TensorImpl 主要服务 autograd/dispatcher，不需要 |
| `&`/`&&` ref-qualifier 区分深/浅拷贝 | 让 `a=b`（视图）与 `a[i]=b`（写回）自然区分（Open3D 模式） |
| Blob 不存 size | 兼容负 stride 指向起始前（Open3D 同款） |
| `SmallVector<int64_t,4>` 存 shape/strides | 常见 ≤4 维，栈上存避免堆分配 |
| strides 单位是元素数（非字节） | 便于 stride 算术，与 Open3D 一致 |
| 设备用 if-else，dtype 用宏 | 避免引入 PyTorch dispatcher 的复杂度；Open3D 已验证够用 |
| `ParallelFor` + `ZT_HOST_DEVICE` 宏 | 单一并行入口屏蔽 CPU/CUDA 差异，算法主体写一次 |
| `*Impl.h` 三/四件套 | 算法主体只写一次，CPU/CUDA 共享，避免重复实现 |
| spdlog 系统安装 + compiled | 已装 1.15.3，零引入成本；静态库编译产物小 |
| `BUILD_CUDA_MODULE` 默认 OFF | 无 GPU 环境/CI 也能编译验证 |
| `--Werror=cross-execution-space-call` | 强制 host/device 标注正确，CUDA 代码质量关键约束 |
| 首期不含 matmul | 避免引入 cuBLAS/Eigen，保持零第三方依赖；matmul 模式（BLAS）与逐元素不同，留二期单独处理 |
| §8.5.E：四层 dispatch（slab/bucketed/async/direct）而非 Open3D 单层装饰器 | 小块（≤256KB）slab 避免碎片、中块 bucketed 命中率高、大块直接走驱动池避免缓存病态尺寸——LichtFeld-Studio 已验证四层在多模态训练负载下收益最大化 |
| §8.5.E：驱动池 `cudaMallocAsync` 作中块底层 | CUDA 11.2+ 内建 stream-ordered 池，省去手写 split/merge（PyTorch `CUDACachingAllocator` 的重活）；`ReleaseThreshold=64MB` 平衡常驻与回收（`UINT64_MAX` 试过会膨胀） |
| §8.5.E：stream-tag + `bridgeStreams`（非 DeferredFreeQueue 轮询） | 主路径无 host sync、无轮询；事件边纯 GPU 侧；`DeferredFreeQueue` 仅周期回收驱动内存（每 100 次 alloc） |
| §8.5.E：per-thread current stream | 4 个现有 `cuda::GetStream()` 调用点零改动即升级；多流基础设施解锁未来 CUDA graph / kernel overlap |
| §8.5.E：env 开关 `ZT_DISABLE_CUDA_CACHE` | ASan / 诊断 / 对照基准时退回直 `cudaMalloc`/`cudaFree`，透明性可证 |
| §8.7：Eigen 互转放独立 opt-in 目标 `zt::ztensor_eigen` | core `ztensor` 保持 `PRIVATE` 链 Eigen，子目录嵌入不强制父项目暴露 Eigen；按需 `from_vector`/`to_vector`（`std::vector<E>` 批量，向量→2-D、矩阵→3-D，`sizeof(E)`-stride 不变式保证 over-aligned 安全，无需 `Eigen::aligned_allocator`）与 `from_matrix`/`to_matrix`（单个矩阵零拷贝 strided 视图，ColMajor/RowMajor/Transpose 经 stride 表达、绝不转置数据） |

---

## 10. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| NVCC 对 host/device lambda 的约束（不能是 static、不能捕获某些对象） | CUDA 算子编不过 | 严格遵循 Open3D 约定：kernel 函数非 static、用 POD `TensorRef`/`Indexer` 传参、`--expt-extended-lambda` |
| `-Werror` 在不同编译器/版本下警告差异 | CI/local 编不过 | `cmake/ZtWarnings.cmake` 用 `COMPILE_LANG_AND_ID` generator-expression 分工具链配置；必要时局部 `-Wno-xxx` |
| CMake 4.x 移除了若干兼容策略 | 配置失败 | 不使用已废弃的 `cmake_minimum_required < 3.5` 策略；本项目目标 3.18+ |
| strides 元素数 vs 字节差异 | 与 PyTorch 混用时易混淆 | 文档显式说明；提供 `nbytes()`/`element_size()` 明确查询；测试覆盖 |
| CUDA 13.x + clang-tidy 对 `.cu` 支持 | tidy 报错 | 首期 clang-tidy 仅作用于 `.cpp/.h`，`.cu` 后期再加 |

---

## 11. 验收标准（Definition of Done）

期 1 完成：
- [x] `cmake -B build && cmake --build build` 在无 CUDA 下成功，零警告。
- [x] `clang-format --dry-run -Werror` 全仓库通过（覆盖 `.h`/`.cpp`/`.cu`）。
- [x] `git-cliff --unreleased` 能输出 changelog 片段。

期 4 完成（首期交付）：
- [x] CPU + CUDA 双后端，下列全部通过且数值与 NumPy 一致：
      `empty/zeros/ones/full/eye/arange`、`add/sub/mul/div/neg`、`fill_/zero_/copy_`、
      `contiguous/view/reshape/permute/transpose/slice/clone`、`sum/mean/max/min`。
      （`tests/test_cuda.cpp` 的 `CudaBackend.*` 与 `CudaAcceptance.*` 共 12 项。）
- [x] CPU↔CUDA `to()`/`copy_()` 正确（含 dtype cast + 跨设备 staging）。
- [x] `-DBUILD_CUDA_MODULE=OFF` 与 `=ON` 均能编译（clang CXX + g++-15 nvcc 主机编译器）。

期 5 索引完成：
- [x] `operator[](int64_t|SliceSpec|Tensor)`、`index({TensorKey...})`、`index_put_({TensorKey...}, Tensor|Scalar)` 在 CPU + CUDA 双后端正确，数值与 NumPy 一致。覆盖基础索引（int/slice，零拷贝视图）、高级索引（int64 张量 + 广播 + 与 slice 混合）、布尔掩码（经 NonZero 转 int64）。
- [x] `tests/test_index.cpp` 的 `IndexTest.*`（CPU，20 项）与 `tests/test_cuda.cpp` 的 `CudaIndex.*`（CUDA，6 项）全绿。
- [x] `clang-format --dry-run -Werror` 通过。

期 5 Half/BFloat16 完成：
- [x] `zt::Half` 与 `zt::BFloat16` 类型：float↔half 往返精度、`std::numeric_limits` 特化、完整算术/比较/复合赋值。
- [x] 集成进全链路：`ScalarType`、`Scalar`、`Dispatch.h`、`BinaryEW`、`UnaryEW`、`Fill`、`Copy`（含跨 dtype cast）、`Reduction`。
- [x] `tests/test_half.cpp`（19 项）与 `tests/test_bfloat16.cpp`（12 项）全绿。
- [x] CUDA 路径：`tests/test_cuda.cpp` 的 `CudaHalf.*`（4 项）与 `CudaBFloat16.*`（2 项），`__half`/`__nv_bfloat16` 原生类型 + copy with cast 跨设备全绿。

期 5 matmul 完成（§8.5.A）：
- [x] `mm`（2D·2D→2D）、`bmm`（3D·3D→3D）、`matmul`（N-d batched + batch 广播 + 1D 操作数）、`addmm`（`beta·C + alpha·A·B`）在 CPU + CUDA 双后端正确。
- [x] dtype 限定 Float/Double/Half；BFloat16/整数 matmul 经 `ZT_LOG_ERROR` 拒绝。CPU Half 走 Float 累加；CUDA Half 走 `CUBLAS_COMPUTE_32F_FAST_16F`。
- [x] 非连续输入（如 `a.transpose()`）经 `contiguous()` 自动处理。
- [x] `tests/test_matmul.cpp` 的 `MatMul.*`（CPU，22 项）与 `tests/test_cuda.cpp` 的 `CudaMatMul.*`（CUDA，11 项）全绿，数值与 NumPy 参考一致。
- [x] CPU/clang、GCC、CUDA 全绿。

期 6 各子项的验收见 §8.6.A-F 的「验收」行（逐项落地时勾选下面）：

期 6 完成（§8.6.A 数学算子）：
- [ ] 一元/二元/三元数学算子在 CPU + CUDA 双后端正确，数值与 NumPy 参考一致（容忍 `EXPECT_NEAR`）。
- [ ] `tests/test_unary_math.cpp`、`tests/test_binary_math.cpp`（CPU）与 `tests/test_cuda.cpp` 的 `CudaUnary.*`/`CudaWhere.*`（CUDA）全绿。

期 6 完成（§8.6.B 规约/累积）：
- [ ] `prod/argmin/argmax/all/any/var/std/norm/cumsum/cumprod` 在 CPU + CUDA 双后端正确，数值与 NumPy 参考一致。
- [ ] `tests/test_reduction.cpp` 扩展 + 新增 `tests/test_scan.cpp`（CPU）与 `tests/test_cuda.cpp` 的 `CudaScan.*`（CUDA）全绿。

期 6 完成（§8.6.C 构造/拼接）：
- [ ] `cat/stack/split/chunk/repeat/tile/linspace/logspace` 在 CPU + CUDA 双后端正确，形状/strides/blob 共享语义与 PyTorch 一致。
- [ ] 新增 `tests/test_construct.cpp`（CPU）与 `tests/test_cuda.cpp` 的 `CudaConstruct.*`（CUDA）全绿。

期 6 完成（§8.6.D 索引增强）：
- [x] `Ellipsis`/`NewAxis`/`index_add_`（原子累积）/`scatter_`/`scatter_add_`/`gather`/`index_fill_`/`index_copy_`/`masked_fill_`/`masked_select`/`nonzero()`/`argwhere` 在 CPU + CUDA 双后端正确。
- [x] `tests/test_index.cpp` 扩展（`IndexEnh.*`，39 例）+ `tests/test_cuda.cpp` 的 `CudaIndex.*` 扩展（含原子累积，14 例）全绿（CPU 525/525、CUDA 611/611）。

期 6 完成（§8.6.E BFloat16 matmul）：
- [x] `mm`/`bmm`/`matmul`/`addmm` 接受 BFloat16 操作数（CPU 转 Float 累加、CUDA 走 `CUBLAS_COMPUTE_32F_FAST_16BF`），数值容忍 BF16 精度。
- [x] `tests/test_matmul.cpp` 扩展 + `tests/test_cuda.cpp` 的 `CudaMatMul.BFloat16` 全绿（CPU 527/527、CUDA 614/614）。

期 6 完成（§8.6.F Python 绑定）：
- [x] `-DBUILD_PYTHON_MODULE=ON` 产出可 `import ztensor` 的模块；`BUILD_PYTHON_MODULE=OFF`（默认）不破坏纯 C++ 构建。
- [x] `python/tests/test_basic.py`（pytest）：`zt.ones((2,3))`、`t[1,:]`、`t @ t.T`、`numpy.from_dlpack(t)` 往返、§8.6.A-E 新算子 smoke test 全绿。

当前测试总计：346 项（CPU-only 构建）、402 项（CUDA 构建，含 8 项 `CudaMemPool.*` 缓存分配器验收 + 14 项 `CudaStream/CudaEventPool/CudaMemPool` 项）。

---

## 附录 A：术语

- **Blob**：底层内存块，Tensor 的唯一内存所有者。
- **视图（view）**：与原 Tensor 共享 Blob 的 Tensor（如 slice/transpose/reshape 的非拷贝路径）。
- **连续（contiguous）**：strides 满足行主序递减规则；非连续张量调用 `contiguous()` 触发真实拷贝。
- **广播（broadcast）**：二元算子按 NumPy 规则扩展 shape。
- **四件套**：指算子的 `Op{.h,.cpp,CPU.cpp,CUDA.cu}` 文件组织（CUDA 路径可选 +1 个共享 `Impl.h`）。

## 附录 B：参考速查

- PyTorch Tensor 类壳（生成）：`/home/thetu/git/pytorch/build/aten/src/ATen/core/TensorBody.h`
- PyTorch 手写核心：`/home/thetu/git/pytorch/aten/src/ATen/core/TensorBase.h`
- PyTorch 自由运算符：`/home/thetu/git/pytorch/aten/src/ATen/TensorOperators.h`
- Open3D Tensor：`/home/thetu/git/Open3D/cpp/open3d/core/Tensor.{h,cpp}`
- Open3D Blob：`/home/thetu/git/Open3D/cpp/open3d/core/Blob.h`
- Open3D MemoryManager：`/home/thetu/git/Open3D/cpp/open3d/core/MemoryManager.{h,cpp}`
- Open3D ParallelFor：`/home/thetu/git/Open3D/cpp/open3d/core/ParallelFor.h`
- Open3D Dispatch：`/home/thetu/git/Open3D/cpp/open3d/core/Dispatch.h`
- Open3D 算子范例：`/home/thetu/git/Open3D/cpp/open3d/core/kernel/BinaryEW{.h,.cpp,CPU.cpp,CUDA.cu}`
- Open3D CUDA 工具：`/home/thetu/git/Open3D/cpp/open3d/core/CUDAUtils.h`
- Open3D 日志封装：`/home/thetu/git/Open3D/cpp/open3d/utility/Logging.h`
- Open3D 架构总结：`/home/thetu/git/Open3D/docs/tensor_design_summary.md`
