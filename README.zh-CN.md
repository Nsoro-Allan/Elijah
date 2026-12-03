<h1 align="center">ELIJAH-1.5M</h1>

<p align="center">
  用 HolyC 编写、在原版 TempleOS V5.03（Ring 0）上从零训练的 151 万参数 Transformer。<br/>
  不需要外部运行时，也不需要给内核打补丁。
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="CHANGELOG.md">更新日志</a> · <a href="https://veriepicc.github.io/Elijah/">在线体验 TempleOS 版 Elijah</a>
</p>

<p align="center"><img src="assets/talking.png" height="380" alt="在 TempleOS 中运行的 Elijah" /></p>

## 模型

| 项目 | 说明 |
| --- | --- |
| 架构 | 7 层、隐藏维度 128，4 个查询头 / 2 个 KV 头（GQA），QK-Norm、SwiGLU、共享输入和输出嵌入 |
| 权重 | 1,509,696 个 F64 参数；推理时将矩阵权重量化为 Q8 |
| 上下文 | 预训练为 128 token，经 YaRN 扩展至 2,048 token |
| 分词器 | 字节级 BPE，词表大小 1,024 |
| 优化器 | Terry v2.2：二维权重使用 5 步 Newton–Schulz 与 Nesterov，一维权重使用符号动量 |

## 原生推理

支持 SSE2 的 CPU 默认使用 **HolyQuant Q8 KV 缓存**，否则使用 **F64 注意力参考实现**。输入 `/kv` 查看当前模式，用 `/kv q8` 或 `/kv f64` 切换。切换会重置上下文，两种模式使用同一个模型检查点。旧命令 `/fast on` 和 `/fast off` 仍然可用。HolyQuant 采用近似计算，有可能生成不同的文本；它不是 TurboQuant 的实现。

在 i7-11800H 上使用 QEMU/KVM、8 个虚拟 CPU 和原版 TempleOS V5.03 测得以下中位数（单位：**实际采样的 token/s**）：

| 测试 | 显示输出 | 关闭输出 |
| --- | ---: | ---: |
| 短提示词 | **10,442** | **10,607** |
| 预填充 1,920 token | **5,801** | **5,828** |

每次采样 50 个 token，不计预填充时间。这是原生续写速度，不是在线演示或交互聊天的速度。详情见 [原生推理与测试说明](NATIVE.md)。

`/simd` 显示当前后端，可选择 `auto`、`scalar`、`sse2`、`avx2` 或 `avx512`，具体取决于 CPU。SIMD 指令的助记符和 `DU8` 字节在 [`src/x86/SIMD.HC`](src/x86/SIMD.HC) 中并排标注；运行时不需要外部汇编器。

## 快速开始

1. 准备 TempleOS V5.03 ISO，创建并安装虚拟磁盘：

   ```sh
   qemu-img create -f qcow2 templeos.qcow2 2G
   qemu-system-x86_64 -enable-kvm -m 2048 -smp 8 -hda templeos.qcow2 -cdrom TempleOS.ISO -boot d
   ```

2. 在仓库根目录创建 FAT32 镜像。把源码复制到虚拟磁盘的根目录，方便 HolyC 找到包含文件：

   ```sh
   truncate -s 128M elijah_fat.img
   echo '2048,,0c,*' | sfdisk -q elijah_fat.img
   mformat -i elijah_fat.img@@1M -F -c 8 -v ELIJAH ::
   mcopy -i elijah_fat.img@@1M src/holyllama.HC src/core/* src/inference/* \
     src/x86/* src/ui/* train/* weights/* data/* ::
   ```

3. 启动虚拟机：

   ```sh
   qemu-system-x86_64 -enable-kvm -cpu host -m 2048 -smp 8 \
     -drive file=templeos.qcow2,if=ide,index=0,media=disk \
     -drive file=elijah_fat.img,format=raw,if=ide,index=1,media=disk \
     -boot c
   ```

4. 在启动菜单按 `1`。用 `Mount;` 挂载 `E:/`（依次输入 `E`、回车、`p`、`2`、回车），然后执行：

   ```c
   Cd("E:/");
   #include "holyllama.HC";
   ```

| 命令 | 用途 |
| --- | --- |
| `/kv [q8\|f64]` | 查看当前 KV 模式，或切换模式并重置上下文 |
| `/bench` / `/bench quiet` | 短提示词测试，分别显示或关闭 token 输出 |
| `/bench long` / `/bench longquiet` | 预填充 1,920 token 后测试 |
| `/raw` / `/reset` | 切换聊天模板与原始续写 / 清空当前上下文 |
| `/god` / `/help` / `/quit` | 输出神谕 / 查看完整命令 / 退出 |

## 训练与源码

预训练、YaRN 上下文扩展、监督微调（SFT）这三个阶段均在 TempleOS 中原生运行，并通过 `Spawn()` 使用多个 CPU 核心。完整步骤见 [TRAINING.md](TRAINING.md)。Linux 的 `hcc` 移植版在 [linux 分支](https://github.com/veriepicc/Elijah/tree/linux)。

- `src/holyllama.HC`：聊天入口。`src/core/`、`src/inference/`、`src/x86/`、`src/ui/` 分别存放共享代码、推理、SIMD 和启动横幅。
- `train/`：训练源码；`weights/`：分词器与模型权重。

## 支持

Elijah 没有官方加密货币、代币或迷因币。唯一官方捐助渠道是 [GitHub Sponsors](https://github.com/sponsors/veriepicc)。代码许可见 [Unlicense](LICENSE)。
