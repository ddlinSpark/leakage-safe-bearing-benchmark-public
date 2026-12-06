# Leakage-Safe Bearing Benchmark

本目录用于在带有 NVIDIA GPU 的 Windows 或 Ubuntu 电脑上，从零复现本次轴承故障诊断实验。

仓库只保留一个 Markdown 文档，即本 `README.md`。GitHub 仓库只包含实验前源代码、配置、测试和运行入口。

GitHub 仓库不包含原始数据、预处理缓存、划分或实验结果。`data/`、`results/`、`reports/` 和 `splits/` 均由运行脚本在本地生成；原始数据由代码从 Paderborn 官方来源下载。

## 1. 运行前确认

- Windows 10/11，或 Ubuntu 22.04/24.04
- 64 位 NVIDIA GPU
- 支持 CUDA 13.0 的 NVIDIA 驱动
- 至少 35 GB 可用磁盘空间
- 可联网安装依赖；如果公开包已经包含 `data/`，运行阶段不需要重新下载数据

确认驱动。Windows 和 Ubuntu 都执行：

```text
nvidia-smi
```

如果该命令不存在，请先安装 NVIDIA 驱动并重启。

本实验固定使用以下数值环境。不要自行升级这些包：

```text
Python       3.13
PyTorch      2.11.0+cu130
CUDA         13.0
NumPy        2.1.3
Pandas       2.2.3
SciPy        1.15.3
scikit-learn 1.6.1
PyWavelets   1.8.0
```

## 2. Windows 运行方案

在 PowerShell 中进入项目根目录：

```powershell
cd "D:\path\to\leakage-safe-bearing-benchmark-public"
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

`setup_windows.ps1` 会安装或检查 `uv` 和 Python 3.13，按照 `uv.lock` 安装 CUDA 13.0 版 PyTorch，执行 GPU 矩阵乘法检查，并运行冒烟测试。

首次运行会下载数据并执行完整实验：

```powershell
uv run python scripts/reproduce_public.py --download-data
```

## 3. Ubuntu 运行方案

在终端中进入项目根目录：

```bash
cd /path/to/leakage-safe-bearing-benchmark-public
bash scripts/setup_ubuntu.sh
```

脚本会安装或检查 `uv`、Python 3.13、`bsdtar` 和 CUDA 13.0 版 PyTorch，并执行 GPU 计算测试和冒烟测试。

首次运行会下载数据并执行完整实验：

```bash
uv run python scripts/reproduce_public.py --download-data
```

## 4. 实验内容

默认完整运行以下实验组，共 `820` 条评估：

| 实验组 | 评估数 |
| --- | ---: |
| 主方法、消融、标签效率、阈值敏感性 | 320 |
| DRSN、TFN 同协议外部模型 | 40 |
| CWT 预处理敏感性 | 120 |
| 训练分区归一化敏感性 | 60 |
| 覆盖控制自训练敏感性 | 40 |
| 30 轮训练机会敏感性 | 80 |
| 学习率基线调参 | 80 |
| 校准重检 | 80 |

固定协议：

```text
种子       42, 123, 2024, 2025, 3407
工况折     0, 1, 2, 3
测试轴承   K005, KA15, KI14, KB27
窗口长度   8192
窗口步长   8192
CWT        Morlet, 48 scales, 96 x 96
```

默认输出目录：

```text
results_public_reproduction/
```

关键文件：

```text
results_public_reproduction/
├── raw_runs.csv
├── summary.csv
├── statistical_tests.csv
├── hierarchical_statistics.csv
├── experiment_registry.csv
├── reproduction_summary.json
├── reproduction.log
├── runs/
├── sota/
├── cwt_sensitivity/
├── normalization_sensitivity/
├── training_budget_30/
├── baseline_tuning/
└── calibration_recheck/
```

## 5. 断点续跑

完整实验耗时较长。若中断后继续，使用同一个结果目录并加 `--resume`：

```powershell
uv run python scripts/reproduce_public.py --resume
```

续跑只复用 `run_id`、`config_hash` 和状态完全匹配的记录。

## 6. 快速模式与结果验证

只运行 320 条 canonical 和 40 条外部模型评估：

```powershell
uv run python scripts/reproduce_public.py --canonical-only
```

实验已经完成，仅重新生成统计并验证保存的 logits：

```powershell
uv run python scripts/reproduce_public.py --results-dir results --reuse-results
```

脚本结束时会检查：

- 数据文件 SHA-256 为 `a898abcb63e17ee68f2014d19b4d0f675b6c4d19a9abc89376031a78c3a23df4`
- 所有评估状态为 `success`
- 结果行数与所选模式一致
- 从保存的测试 logits 重新计算的指标与登记值误差不超过 `1e-8`

成功时终端最后显示：

```text
Reproduction complete in <hours> hours.
Results: <absolute path>/results_public_reproduction
```

## 7. 数据下载与校验

原始数据来源：

<https://groups.uni-paderborn.de/kat/BearingDataCenter/>

`--download-data` 会下载 16 个官方轴承压缩包，按 `configs/data_manifests/paderborn_archives_sha256.csv` 逐个校验文件大小和 SHA-256，解压 measurement 1-2，然后生成 canonical NPZ。

已知官方文件 `N15_M01_F10_KA08_2.mat` 损坏；脚本会跳过该文件，这与原始实验处理一致。

## 8. 常见问题

### CUDA 不可用

执行：

```text
uv run spindle-check-gpu
```

若显示 `CUDA 可用: False`，检查 NVIDIA 驱动，并重新执行：

```text
uv sync --frozen --extra dev
```

不要从默认 PyPI 索引手动安装 CPU 版 PyTorch。`pyproject.toml` 已固定 CUDA 13.0 索引。

### 数据哈希不一致

删除 `data/public/paderborn/pu_4class_w8192.npz`，重新执行：

```text
uv run python scripts/prepare_data.py --skip-download
```

如果 `data/public/paderborn/extracted/` 不存在，则去掉 `--skip-download`。

### 继续已有结果

使用：

```text
uv run python scripts/reproduce_public.py --resume
```

不要手工修改 `raw_runs.csv`、`config.json` 或 `predictions.npz`。
