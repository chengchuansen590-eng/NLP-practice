# 大语言模型数学推理能力增强实验

本项目用于课程大作业，主题为“基于 Chain-of-Thought 和 Self-Consistency 的小规模大语言模型数学推理能力增强研究”。实验只做本地 Hugging Face 模型推理，不做 SFT 训练，不使用 OpenAI API。

默认本地模型路径：

```text
models/Qwen2.5-0.5B-Instruct
```

## 1. 项目简介

本项目使用 `Qwen/Qwen2.5-0.5B-Instruct` 的本地下载版本，在 `openai/gsm8k` 的 `main` 配置 test 集上抽样评测。默认从 test 集随机抽取 300 条样本，随机种子固定为 42。

比较方法包括：

- `direct`：直接作答，只要求输出最终数值答案。
- `cot`：Chain-of-Thought Prompting，要求逐步推理，并以 `Final Answer: number` 结尾。
- `self_consistency`：对同一道题使用 CoT prompt 采样多次，再对抽取到的最终答案做多数投票。

## 2. 项目结构

```text
reasoning_project/
├── data/
├── results/
├── figures/
├── models/
│   └── Qwen2.5-0.5B-Instruct/
├── scripts/
│   ├── prepare_data.py
│   ├── run_experiment.py
│   ├── evaluate.py
│   ├── plot_results.py
│   └── analyze_errors.py
├── requirements.txt
├── README.md
└── report_notes.md
```

## 3. GPU 环境安装

建议创建干净 conda 环境：

```bash
conda create -n reasoning_exp python=3.10 -y
conda activate reasoning_exp
```

先单独安装 CUDA 版 PyTorch。不要直接从普通 `requirements.txt` 安装 torch，否则可能装到 CPU 版。

CUDA 12.1：

```bash
pip uninstall -y torch torchvision torchaudio
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

如果 CUDA 12.1 安装失败，可以改用 CUDA 11.8：

```bash
pip uninstall -y torch torchvision torchaudio
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
```

然后安装其他依赖：

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install transformers==4.46.3 accelerate==1.1.1 safetensors==0.4.5 tokenizers==0.20.3 datasets pandas matplotlib tqdm scikit-learn
```

## 4. 检查 GPU

在项目根目录运行：

```bash
nvidia-smi
```

继续检查 PyTorch CUDA：

```bash
python -c "import torch; print('torch:', torch.__version__); print('cuda version:', torch.version.cuda); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

如果 `torch.cuda.is_available()` 是 `False`，不要跑完整实验。请重新安装 CUDA 版 PyTorch，或检查 NVIDIA 驱动。

## 5. 数据准备

首次准备数据需要联网访问 Hugging Face 数据集：

```bash
python scripts/prepare_data.py --sample_size 300 --seed 42 --output data/gsm8k_sample.jsonl
```

快速调试可以只准备 10 条：

```bash
python scripts/prepare_data.py --sample_size 10
```

输出文件为 `data/gsm8k_sample.jsonl`，每条样本包含：

- `id`
- `question`
- `raw_answer`
- `gold_answer`

其中 `gold_answer` 来自 GSM8K 标准答案中 `####` 后面的数值。

## 6. 快速 GPU 调试

先跑 direct 2 条，确认模型能从本地路径加载并在 GPU 上生成：

```bash
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method direct --max_samples 2
```

如果 direct 成功，再跑三种方法各 10 条：

```bash
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method all --max_samples 10
python scripts/evaluate.py
python scripts/plot_results.py
python scripts/analyze_errors.py
```

脚本默认不允许在未检测到 CUDA 时静默降级到 CPU。仅调试 CPU 时才使用：

```bash
python scripts/run_experiment.py --device cpu --allow_cpu --method direct --max_samples 2
```

## 7. 正式实验命令

```bash
python scripts/prepare_data.py --sample_size 300
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method direct
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method cot
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method self_consistency --sample_num 5
python scripts/evaluate.py
python scripts/plot_results.py
python scripts/analyze_errors.py
```

## 8. Self-Consistency 消融实验

可以比较不同采样次数对准确率和计算代价的影响：

```bash
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method self_consistency --sample_num 1
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method self_consistency --sample_num 3
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method self_consistency --sample_num 5
python scripts/run_experiment.py --model_name ".\models\Qwen2.5-0.5B-Instruct" --device cuda --method self_consistency --sample_num 7
python scripts/evaluate.py
```

## 9. 输出文件说明

结果文件：

- `results/direct_results.jsonl`
- `results/cot_results.jsonl`
- `results/self_consistency_5_results.jsonl`

评估与分析文件：

- `results/evaluation_summary.csv`：各方法总体指标。
- `results/error_samples.csv`：错误样本，便于人工标注错误类型。

图表文件：

- `figures/accuracy_comparison.png`
- `figures/time_comparison.png`
- `figures/token_comparison.png`
- `figures/answer_extract_rate.png`

## 10. 实验指标

报告中建议写以下指标：

- `total`：评测样本数。
- `correct`：预测正确数量。
- `accuracy`：准确率。
- `avg_time`：平均每题推理时间。
- `avg_output_tokens`：平均每题生成 token 数。
- `answer_extract_rate`：答案抽取成功率。

这些指标可以同时体现推理性能、输出可解析性和计算代价。

## 11. 错误分析

运行：

```bash
python scripts/analyze_errors.py
```

会生成 `results/error_samples.csv`。其中 `error_type` 和 `comment` 默认留空，方便人工补充。建议错误类型包括：

- 题意理解错误
- 计算错误
- 逻辑步骤错误
- 输出格式错误
- 答案抽取失败
- 多路径投票错误

## 12. 常见问题

### 没有 GPU 怎么办？

正式实验要求 GPU。`run_experiment.py` 默认会优先选择 CUDA；如果没有检测到 CUDA，会直接报错，不会静默改用 CPU。若只是调试流程，可以加 `--allow_cpu`。

### Hugging Face 下载慢怎么办？

本实验模型已经要求放在本地路径 `models/Qwen2.5-0.5B-Instruct`。数据集仍需首次下载 `openai/gsm8k`，可以配置 Hugging Face 镜像或提前缓存数据集。

### 显存不足怎么办？

可以尝试：

- 减小 `--max_samples` 先调试。
- 只运行 `--method direct` 或 `--method cot`。
- 减小 Self-Consistency 的 `--sample_num`。
- 关闭其他占用显存的软件。

### 为什么 Self-Consistency 更慢？

Self-Consistency 对每道题会采样多条 CoT 推理路径。默认 `sample_num=5`，因此理论上推理次数约为 CoT 的 5 倍，生成 token 数和运行时间也会显著增加。

### 为什么模型输出无法抽取答案？

脚本会优先抽取 `Final Answer:` 后面的数字；如果没有该格式，则抽取全文最后一个数字。若模型没有输出数字、输出多个混乱数字，或格式严重偏离要求，可能导致 `pred_answer=null`。这类错误可在 `error_samples.csv` 中标注为“输出格式错误”或“答案抽取失败”。
