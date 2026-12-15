# SEP-SPLASH

**只针对 NVIDIA GeForce RTX 4090 D 48 GB 优化的机器码版模型引擎。**

> 我在 **GTP 6.3 Astra 持续模式** 里许了个愿，希望能有一款专门为我的 RTX 4090 D 48 GB 优化的机器码版模型引擎。它真的给我做出来了！
>
> **特别感谢 GTP 6.3 Astra！**
>
> —— linjian-ufo

Windows x64 · SM 8.9 · Rust · CUDA 13.5 Update 1 · DFlash2 · 512K 上下文 · 视觉输入

[观看测速视频（MP4，24.6 秒）](media/benchmark-4090d.mp4)　·　[下载原视频](https://raw.githubusercontent.com/linjian-ufo/SEP-SPLASH/main/media/benchmark-4090d.mp4)　·　[构建与运行](#构建与运行)　·　[来源和许可](NOTICE.md)

SEP-SPLASH 在单张 RTX 4090 D 48 GB 上运行 Qwen4-35B-A3B。Rust 管理请求队列、显存释放和投机验证预算，C++ 与 CUDA 处理模型推理。对部分高频 GPU 计算，项目直接编码 SM89 的 128 位 SASS 指令，用 NVIDIA 的 `nvdisasm` 逐条核验，再把生成的模块嵌入推理库。

> 本仓库公开源代码。Seppia 及其衍生部分适用 [Business Source License 1.1](vendor/seppia/LICENSE)，请在生产使用前阅读其中的 Additional Use Grant。Splash 相关部分见 [Apache License 2.0](LICENSE-Splash)。

## Python 代码补全实录

录像中连续两次提交同一个 `has_close_elements` 函数补全问题。要求判断一组浮点数里是否存在两个不同位置的值，其差的绝对值小于指定阈值。两次回答都采用排序后检查相邻元素的方法。

| 录像位置 | 页面显示的生成速度 |
| --- | ---: |
| 约 00:10，第一次回答 | **749.8 tok/s** |
| 约 00:20，第二次回答 | **844.6 tok/s** |

界面显示 512K 上下文、视觉和 DFlash2 已启用。512K 指可用的上下文窗口，这道题是短文本。表中记录单次回答的页面读数，其他题目、量化格式、思考设置、上下文长度和后台负载都会影响速度。

## 构建与运行

### 1. 准备 Windows 构建环境

需要 PowerShell 7、Rust MSVC 工具链（支持 Edition 2024）、Visual Studio 2022 的 C++ x64 工具和 Windows SDK、CMake 3.28+、Ninja、Python 3.11+ 以及支持 CUDA 13.5 的 NVIDIA 驱动。建议使用较短的本地路径。

```powershell
git clone https://github.com/linjian-ufo/SEP-SPLASH.git
Set-Location SEP-SPLASH
pwsh -NoProfile -File .\tools\build.ps1 -Jobs 6
```

首次构建会将指定版本的 NVIDIA 工具链下载到本地 `.cuda/` 并验证 SHA-256。构建会执行 Rust 测试，编译 CUDA 库，在 SM89 显卡上执行内核检查，并将运行文件放入 `dist/`。已缓存 SDK 和 Rust 依赖时可以增加 `-Offline`。手工指令依赖 NVCC 13.5.79 的指令布局，更换编译器前需要重新核验。

### 2. 配置本地模型

使用自己的 GGUF 主模型、兼容的 DFlash2 草稿目录和视觉投影。编辑构建生成的 `dist/models.json`，只保留实际使用的条目。以下是一个示例。分片 GGUF 填第一片路径，其余分片放在同一目录。

```json
[
  {
    "key": "8",
    "id": "qwen4-local-8",
    "label": "Qwen4-35B-A3B · AD-IQ4_XS",
    "model": "D:/Models/profile-8/model.gguf",
    "draft": "D:/Models/DFlash2",
    "vision": "D:/Models/profile-8/mmproj.gguf"
  }
]
```

`key` 是模型编号。草稿目录需包含 `config.json` 和 `model.safetensors`。不使用草稿或视觉时可将对应字段设为 `null`。使用自定义路径时，依赖预设路径匹配的显存估算和词表筛选会保守回退。需要指定预填充批次时使用 `--prefill-chunk`。

### 3. 设置本机认证并运行

下面的 PowerShell 命令只在文件不存在时创建随机密钥，保存在当前用户的应用数据目录。也可通过 `serve --api-key-file` 指定自己的单行 ASCII 密钥文件。

```powershell
$keyDir = Join-Path $env:APPDATA 'SEP-SPLASH'
$keyFile = Join-Path $keyDir 'api-key.txt'
[System.IO.Directory]::CreateDirectory($keyDir) | Out-Null
if (-not (Test-Path -LiteralPath $keyFile)) {
    $bytes = [byte[]]::new(32)
    [System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
    [System.IO.File]::WriteAllText($keyFile, [Convert]::ToBase64String($bytes))
}
.\dist\splash.exe doctor
.\dist\splash.exe serve --model 8 --host 127.0.0.1 --max-context 512K
```

模型就绪后自动打开[本机对话页](http://127.0.0.1:8080/)。可添加图片、切换模型、调整思考强度和温度。命令行按 Ctrl+C 退出。程序一次加载一套模型，默认空闲 10 分钟后释放权重，下一次请求会重新加载。512K 共 524,288 个 token，包含输入、模板、图像与输出。

### 4. 通过 API 验证

在另一窗口中运行以下示例。模型名可以使用当前编号或 `/v1/models` 返回的 ID。

```powershell
$base = 'http://127.0.0.1:8080'
$keyFile = Join-Path $env:APPDATA 'SEP-SPLASH/api-key.txt'
$auth = @{ Authorization = 'Bearer ' + [System.IO.File]::ReadAllText($keyFile).Trim() }
$id = (Invoke-RestMethod "$base/v1/models" -Headers $auth).data[0].id
$payload = @{
    model = $id
    messages = @(@{
        role = 'user'
        content = '只回答 17 加 25 的结果。'
    })
    reasoning_effort = 'none'
    temperature = 0
    max_tokens = 64
} | ConvertTo-Json -Depth 8
$result = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Headers $auth -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($payload))
$result.choices[0].message.content
$stats = Invoke-RestMethod "$base/v1/stats" -Headers $auth
$stats.splash.machine
$stats.splash.verify_budget
```

`status=loaded` 表示 SM89 模块已载入。发送实际请求后查看 `up_exec`、`iq_exec`、`gate_exec`、`route_exec` 等计数。命中的路径取决于权重格式、张量形状和输入长度。可用 `--machine off` 关闭专用模块做同条件对照。服务还提供 `/v1/responses`、`/v1/messages`、`/tokenize` 和 `/metrics` 等接口，具体字段见 [HTTP 实现](src/server.rs)。

## 引擎设计

| 组件 | 工作方式 |
| --- | --- |
| [调度与卸载](src/scheduler.rs) | 单卡按请求调度。支持前台、普通、后台优先级，等待高优先级任务时每累计 10 秒提升一级 |
| [VerifyBudget 和 StepCosts](src/budget.rs) | 按历史接受率校准草稿候选，估算增加验证行的边际耗时，选择验证规模 |
| [DFlash2](vendor/seppia/src/models/qwen4/spec.cpp) | 结合草稿树、候选概率与主模型反馈，按每轮预算执行验证 |
| [机器码组装器](machine/assemble.py) | 在 CUDA 编译器分配的指令槽上编码指定操作，复核物理寄存器、调度与反汇编结果 |
| [原生计算分派](machine/native89.cpp) | 根据架构、权重格式和输入形状选择计算路径，记录调用情况 |
| [进程内接口](native/bridge.cpp) | Rust 通过版本化接口调用 C++ 与 CUDA，处理模型、图像、分词及流式输出 |

<details>
<summary>展开查看 SM89 计算路径</summary>

| 文件 | 作用 |
| --- | --- |
| [tiles.cu](machine/tiles.cu) 和 [convert.sass](machine/convert.sass) | 只重排显存中的 Q8_0 专家行，使用 PRMT 取字节，保留原始比例、数值和符号。加载后的字节数保持不变 |
| [dense.cuh](machine/dense.cuh)、[hc.cuh](machine/hc.cuh) 和 [dot.sass](machine/dot.sass) | 对合适的整数矩阵形状启用有符号 IMMA，融合部分 HC 投影、归约和量化 |
| [qsa.cuh](machine/qsa.cuh) 和 [query.sass](machine/query.sass) | 对满足形状的树验证做索引评分。小批量保留浮点累加次序，较大批量用 BF16 HMMA |
| [prefill.cuh](machine/prefill.cuh) | Q8_0 专家预填充，输入和权重双缓冲，成对读取缩放系数，BF16 乘加和 FP32 累积 |
| [iq4.cuh](machine/iq4.cuh) 和 [gate.cuh](machine/gate.cuh) | 按混合量化中每一层的实际格式分派，调整激活数据的排列并复用共享门控输入 |
| [e4m3.cuh](machine/e4m3.cuh) 和 [e4m3.sass](machine/e4m3.sass) | 融合 FP8 门控投影和激活，手工设置字节选择器并使用 BF16 矩阵乘 |
| [route.cuh](machine/route.cuh) 和 [route.sass](machine/route.sass) | 4、6、8 行验证时对 256 个专家执行前八项筛选，使用 REDUX.MAX 分别归约分数和编号 |
| [scan.cuh](machine/scan.cuh)、[scan_top.cuh](machine/scan_top.cuh) 和 [tree_top.cuh](machine/tree_top.cuh) | 长文预填充和树解码分块评分，分桶筛选后按原顺序处理同分项，超出临时空间时回退 |
| [attention.cuh](machine/attention.cuh) 和 [attention.sass](machine/attention.sass) | 稀疏注意力同时搬运 FP8 键和值，使用 BF16 矩阵乘，保留原计算的舍入次序 |
| [recurrent.cuh](machine/recurrent.cuh) | 在整块输入上将下一块的查询、键和值预读到寄存器中，复用 Seppia 的 GDN 状态计算。非对齐数据和尾块走原路径 |
| [fold.cuh](machine/fold.cuh) | 长输入预填充时把 HC 的行列缩放与四路混合合为一次读写，保留原有 BF16 舍入和旁路结果 |
| [bounds.cuh](machine/bounds.cuh) | 逐块计算贪心输出分数上界，保留所有可能胜出的词和并列项，通过完整 Q8_0 计算最终分数 |
| [native89.cpp](machine/native89.cpp) | 检查当前 CUDA 上下文、架构、权重和形状，加载、调用和卸载二进制模块。条件不符时保留适配该权重的常规路径 |

</details>

## 许可与致谢

项目参考 [Splash](https://github.com/incoai/splash) 并集成了修改后的 [Seppia](https://github.com/sfumato-ai/seppia)。感谢上游作者。组件版本、改动、授权条款和第三方通知见 [NOTICE.md](NOTICE.md)。仓库不含模型权重、私有配置或预编译运行包。
