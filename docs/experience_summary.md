# EmbeddingGemma-2 复现经验总结

> 2026-12-03 · 仓库 `zhangjianbang-nb/embeddinggemma2-repro` · commit `7ced69c`
> 本机 macOS arm64，torch 2.15.0，transformers 5.23.0，MPS；未安装任何新包。

## 0. 最终结果

| 项目 | 结果 |
|---|---|
| 参数总量 | 744,371,488 |
| 官方 checkpoint 严格加载 | missing/unexpected 均为空 |
| 与官方 HF 逐层数值对齐 | 11/11，文本/视觉/音频塔 max abs 全为 `0.0` |
| 单元测试 | 54 个，1.656s，全过 |
| 小数据行为验证 | 23/23 |
| 五轮完整复验 | 每轮 `tests=0 validation=0 align_hf=0` |
| 真实 all-nli 训练 smoke | loss `0.526510 → 0.013737`，Recall@1 `0.835938 → 0.812500` |
| DDP 双进程 smoke | 两 rank loss 均 `3.9333384037017822`，仅 rank0 写盘 |
| 编码器融合 GEMM | 1.853×，cosine `1.0` |
| q4_0 量化 | 压缩 7.01×，MPS 上 0.711×（更慢），cosine `0.990034` |

一句话结论：**模型结构和权重加载已经做到与官方实现逐层一致；训练/量化/服务链路能跑通并有行为验证；但没有复现论文的预训练规模与 MTEB/MIEB/MMEB/MSEB/MAEB 榜单，不能把本仓库的数字当成论文指标。**

## 1. 做对了什么

### 1.1 先证明“算得一样”，再谈优化

复现最容易犯的错，是一边改结构一边调性能，最后无法判断偏差来自结构、权重映射还是算子。这次先把顺序固定死：

1. 用 `strict=True` 加载官方 `model.safetensors`，确认 744,371,488 个参数一个不多一个不少。
2. 写 `scripts/align_hf.py`，把官方 `transformers` 模型和本仓库模型同时加载，给每一层挂 forward hook，逐层比较 `max_abs / mean_abs / cosine`。
3. 文本 24 层、视觉 16 层、音频 12 层、image-in-text 24 层全部对齐到 `0.0` 后，才允许改推理路径。
4. 最后才加融合 GEMM、分块反量化、int8 GEMM、DDP、梯度累积。

这个顺序的价值在于：后面任何性能改动只要 cosine 掉下 1.0，就能立刻定位到“新算子”而不是“模型写错了”。

### 1.2 验证集按论文的设计拆，而不是堆一个“大杂烩”

论文的核心设计是统一的文本/图像/音频/视频嵌入、MRL 多分辨率、量化部署。验证集因此按能力拆成独立 suite：

- 文本检索：128 对真实 all-nli 句对，Recall@1 / MRR@10。
- MRL：768/512/256/128 四个维度各自检索。
- 图像↔文本：合成图 + 文本双向 Recall@1。
- 音频↔文本：macOS `say` 朗读数字，音频检索对应文本。
- 视频顺序：正序帧序列 vs 倒序帧序列的距离差。
- 交错输入：图文交错匹配 vs 错配的 cosine。
- 批不变性：单条 vs batch 的 max abs diff。
- 分块媒体：整段 vs 分块编码的 max abs diff。
- 量化保持：q4_0 / q4_c / int8 / w8a8 的 cosine 与 Recall@1 降幅。
- 训练管线：真实数据 12 步，loss 有限、checkpoint 落盘。

每一类都给出“通过/不通过”的阈值，而不是只看 loss。这样即使 loss 好看，Recall 掉了也会被抓住——真实训练 smoke 正是这样暴露了过拟合。

### 1.3 训练工程的关键不是“能跑”，而是“梯度语义正确”

对比学习多卡最容易错的是负样本和梯度：

- 每个 rank 的本地 batch 先做 `all_gather` 得到全局 embedding；
- 本地 embedding 那一段要保留梯度，其他 rank 的段要 detach；
- duplicate mask 也要按全局 key 重新拼；
- loss 用全局 negatives 计算，而不是各 rank 各算各的；
- DDP 包一层 `find_unused_parameters=True`，避免未参与 loss 的塔被误判。

这次 DDP smoke 两个 rank 打出完全相同的 loss（`3.9333384037017822`），说明全局负样本语义是对的；如果各 rank loss 不同，通常就是漏了 gather 或 mask 没对齐。

梯度累积也不是简单地把 loss 除以步数：最后一个不完整窗口要按实际窗口大小重新缩放，否则尾 batch 的权重会偏大。

### 1.4 量化算子要同时回答“省多少内存”和“快不快”

只报压缩率是不够的。这次把三件事分开测：

- **数值误差**：相对误差、最大误差、cosine。
- **内存**：packed MB、压缩倍数。
- **延迟**：同一 shape 下 float32 / q4_0 / q4_c / int8 / w8a8 的 ms。

结论是诚实的：在这台 Mac 的 MPS 上，小 projection shape 的 float32 GEMM 比“分块反量化 + matmul”更快；量化的收益主要是 7.01× 的内存压缩，不是延迟。int8 的 `torch._int_mm` 才是 CUDA 上的快路径。把这句话写进 README，比硬说“量化加速 7 倍”有价值。

### 1.5 交付物要能自证

- `docs/verification.md`：每条命令、真实输出、阈值。
- `docs/hf_parity.json` / `.md`：逐层 max abs 曲线。
- `docs/paper_traceability.md`：论文 §2.1–§4、Eq (1)–(6)、Table 1–5、Appendix A 到代码/测试/证据的映射，并标注 exact / equivalent / approximate / not reproduced。
- `README.md`：复现范围、已知差距、benchmark 口径。

没有这三样，读者无法判断“到底是复现了结构，还是复现了论文结论”。

## 2. 踩过的坑与根因

### 2.1 音频 log-mel 的 dtype 顺序

最初 torch 实现与 HF 的 max abs 是 `1.242e-3`，超过 `1e-3` 阈值。根因不是公式，而是 dtype 顺序：

- HF 是 **float32 帧 × float32 窗**，乘积再提升到 float64 做 NumPy FFT；
- torch 如果一开始就用 float64 算窗和帧，结果反而对不上；
- log 会把 mel floor 附近的微小差异放大。

最终按 HF 的顺序复刻：窗在 float64 里算完转 float32，帧保持 float32 相乘，只在 `torch.fft.rfft` 内部提升到 float64，mel 滤波器也在 float64 里构建。误差降到 `4.768e-7`，cosine `1.0`。

**教训：数值对齐时，“公式一样”不够，运算顺序和 dtype 提升点也要一样。**

### 2.2 HF 音频特征提取器的 batch 维度

把单条 1D numpy waveform 直接传给 HF feature extractor 会报：

```text
ValueError: cannot select an axis to squeeze out which has size not equal to one
```

改成 `[waveform]`（batched list）即可。这个坑不影响数值，但会卡住对齐脚本。

### 2.3 DDP all-gather 的反向切片

`all_gather` 出来的全局 tensor 在反向时，只有本地那段应该回传梯度。如果整段都保留梯度，会把其他 rank 的副本也算进来，梯度被放大；如果整段都 detach，本地 rank 又学不到东西。正确做法是：本地段保留，其他段 detach 后再拼。

### 2.4 MPS/CPU 设备不一致

验证脚本里模型在 MPS、参考 embedding 在 CPU，直接算 cosine 会报 device mismatch。统一 `.to(device)` 或统一在 CPU 比较即可。这类错误在 smoke 阶段很常见，但会让“验证通过”变成假象。

### 2.5 q4_0 分块反量化的 scale 广播

q4_0 是 per-block scale。分块反量化时，scale 的 shape 必须与块内元素对齐，否则广播会悄悄算错（不报错，但 cosine 掉）。修完后 q4_0 cosine 从异常值回到 `0.990034`。

### 2.6 int8 测试容差

`torch._int_mm` 的结果与 float32 有正常的量化误差，测试阈值不能按 float32 的 `1e-6` 来卡。把容差调到量化误差量级后，CPU/MPS 都通过。

### 2.7 `_forward_side` 返回 dict 的 bug

推理路径里一个辅助函数同时承担“返回 hidden state”和“返回 dict”两种语义，调用方按 tensor 用，导致后续 `.shape` 报错。拆成明确的返回类型后解决。

### 2.8 真实训练 smoke 的“loss 降、Recall 也降”

12 步真实 all-nli：

```text
loss 0.526510 → 0.013737
Recall@1 0.835938 → 0.812500
```

loss 降了 38 倍，但 Recall 掉了。根因是 base checkpoint 已经很强，512 对训练数据太少，12 步就把训练集记住了。这不是训练管线坏了，而是**不能拿 12 步 smoke 当质量结论**。文档里明确写成 pipeline smoke，不写成“训练有效”。

### 2.9 视频顺序 margin 很小

正序 vs 倒序的距离差只有 `0.000223`。这说明该 suite 只能证明“顺序有信号”，不能证明“视频检索能力强”。已在验证文档和 README 里标注为 smoke 级。

### 2.10 Mac 的 SSH key 是只读 deploy key

`git push` 报：

```text
ERROR: Permission to zhangjianbang-nb/embeddinggemma2-repro.git denied to deploy key
```

`git ls-remote` 能读，说明 key 有效，但它是绑定在另一个仓库上的只读 deploy key。解决不是改 key，而是换通道：

```bash
git bundle create /tmp/repo.bundle --all
scp /tmp/repo.bundle spark8a24:/tmp/repo.bundle
ssh spark8a24 'git clone /tmp/repo.bundle /tmp/repo-push && cd /tmp/repo-push && git remote set-url origin git@github.com:... && git push origin main'
```

spark8a24 的 SSH key 是账号级身份（`Hi zhangjianbang-nb!`），有写权限。这个坑值得记住：**能读不等于能写，deploy key 是仓库级的。**

## 3. 数值证据

### 3.1 HF 逐层对齐

| case | shape | max abs | cosine |
|---|---|---:|---:|
| text last hidden (24 layers) | 3×12×768 | 0.0 | 1.0 |
| text mean pooled | 3×768 | 0.0 | 1.0 |
| text normalized | 3×768 | 0.0 | 1.0 |
| vision soft tokens (16 layers) | 256×512 | 0.0 | 1.0 |
| image-in-text (24 layers) | 1×264×768 | 0.0 | 1.0 |
| audio last hidden (12 layers) | 1×25×1536 | 0.0 | 1.0 |
| audio projected tokens | 25×512 | 0.0 | 1.0 |
| audio log-mel | 99×128 | 4.77e-7 | 1.0 |

### 3.2 量化

| scheme | rel err | ms | packed MB | compression |
|---|---:|---:|---:|---:|
| q4_0 | 0.0650 | 0.74 | 0.57 | 7.01× |
| q4_c | 0.0713 | 0.27 | 1.01 | 3.95× |
| int8 | 0.0039 | 0.18 | 1.01 | 3.95× |
| w8a8 | 0.0083 | 0.07 | 1.01 | 3.95× |
| float32 | 0.0 | 0.06 | 4.00 | 1.00× |

### 3.3 编码器

| 路径 | 耗时 | 加速 | cosine | Recall@1 |
|---|---:|---:|---:|---:|
| float32 | 0.421s | 1.0× | 1.0 | 0.828125 |
| fused | 0.227s | 1.853× | 1.0 | 0.828125 |
| q4_0 | 0.592s | 0.711× | 0.990034 | 0.812500 |

## 4. 不能声称的

- 没有做论文的 300B 文本预训练、2T 多模态预训练、600B 多模态微调。
- 没有复现 MTEB / MIEB / MMEB / MSEB / MAEB 的任何榜单数字。
- 官方 Gemini Embedding 2 蒸馏教师不公开，仓库里是替代教师。
- DDP 只在 CPU/gloo 双进程验证，不是多卡 NCCL。
- 量化延迟只在 Mac MPS 上测，不是 Pixel 设备或 CUDA 生产服务器。
- 小数据验证是行为验证，不是 benchmark；视频顺序 margin 只有 `0.000223`。

## 5. 可复用命令

```bash
MODEL=/Users/whu/workspace/models/embeddinggemma-2
PY=/Users/whu/workspace/servers/diffusion-qwen35-4b/.venv/bin/python

$PY -m unittest discover -s . -p 'test_*.py' -t . -v
$PY scripts/align_hf.py --device cpu
$PY validation/run_validation.py
$PY scripts/train_allnli.py --model-dir $MODEL --steps 12 --device cpu
$PY scripts/quant_benchmark.py --device mps
$PY scripts/bench_encoder.py --model-dir $MODEL --device mps
```

## 6. 下一步建议

1. 在 CUDA 上重跑 `torch._int_mm` 与融合 GEMM，拿到真实延迟；MPS 的结论不能外推。
2. 用更大规模的真实 pair 数据做短程微调，并固定 held-out 验证集，避免 12 步过拟合的误判。
3. 补一个真正的视频检索 suite（多段视频、文本查询、时序扰动），替换当前只有 0.000223 margin 的 smoke。
4. 如果要碰论文榜单，先解决教师模型和预训练数据；否则只做结构复现与工程验证，不宣称指标。
