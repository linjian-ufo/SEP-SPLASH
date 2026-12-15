# SEP-SPLASH 来源与变更

SEP-SPLASH 是面向 Windows x64 和 RTX 4090 D 48 GB 的独立移植。各组件保留原作者的版权和许可。使用、修改或分发前请阅读下列原文，尤其是 Seppia 的 **Business Source License 1.1** 和 Additional Use Grant。

## Seppia

- [Seppia 源码](https://github.com/sfumato-ai/seppia/tree/932d2f6de92dc2c5eeebd982a2b8afccfe14d6eb) · [Business Source License 1.1 全文](vendor/seppia/LICENSE) · [第三方通知](vendor/seppia/THIRD_PARTY_NOTICES.txt)
- Seppia Copyright © 2026 ScrapeGraphAI Inc. (d/b/a Sfumato AI).
- `vendor/seppia` 是基于上列版本的修改副本。修改涉及 Qwen4 加载、前向计算、稀疏注意力与索引、MoE、路由、稠密计算、预填充、解量化、DFlash2 验证树、成本反馈和构建配置。加入 Q8_0 与 Q5_1 PLE 支持、草稿输出层重排、热点尾表、动态行数和全词表验证。
- Windows 版本保留库及采样默认值，省略独立的 Seppia 命令行程序和上游测试目标。Inkling2 的 token ID 排序表改为 `shortlist.cpp` 中的整型常量，顺序保持不变。
- `machine/` 中的专用计算使用部分 Seppia 格式解码、路由、归约和卷积辅助代码。Seppia 及其衍生部分适用随附的 Seppia 许可，生产使用条件见该许可的 Additional Use Grant。

## Splash

- [Splash 源码](https://github.com/incoai/splash/tree/2589261feaeb32d6b50e64ae95ca90ea1c9f4e4d) · [Apache License 2.0](LICENSE-Splash) · [第三方通知](NOTICE-Splash.txt)
- `src/budget.rs` 移植 VerifyBudget 和 StepCosts 的成本估算，加入贪心验证与在线校准。`src/scheduler.rs` 将调度、优先级和空闲释放策略改为单卡请求队列。
- `assets/` 的浏览器客户端与图标源自 Splash。此版本提供中文界面，增加模型切换、采样设置、显存和 SM89 调用统计。markdown-it、Highlight.js 等许可见第三方通知。

## 工具链与权重

- 构建使用 Rust、MSVC、NVIDIA CUDA Toolkit 13.5 Update 1 和 cuBLASLt。构建时根据 [NVIDIA 发布清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.5.1.json) 下载并校验所需组件。Rust 依赖版本见 [Cargo.lock](Cargo.lock)。构建脚本在本地生成 `dist/licenses/`。
- 模型、草稿和视觉投影需另行准备，各自适用其原始许可。NVIDIA、CUDA 等名称及商标归相应权利人所有。
