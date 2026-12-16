# MIRAGE: Benchmarking and Aligning Multi-Instance Image Editing

[Ziqian Liu](https://scholar.google.com/citations?view_op=list_works&hl=en&user=_1FGL3UAAAAJ) and [Stephan Alaniz](https://scholar.google.com/citations?user=mzZa_yQAAAAJ&hl=en&oi=ao)

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.05180)
[![MIRA-Bench](https://img.shields.io/badge/Hugging%20Face-MIRA--Bench-yellow)](https://huggingface.co/datasets/ziqiangoodgood/MIRA-Bench-v1.1)

[Benchmark](#benchmark-access) · [Quick Start](#quick-start) · [Inference](#2-inference) · [Evaluation](#3-evaluation)

> **Abstract:** *Instruction-guided image editing models such as FLUX.2 and Qwen-Image-Edit exhibit severe over-editing and spatial misalignment in scenes containing multiple similar instances paired with compositional instructions. To systematically diagnose these failures, we introduce \bench, a benchmark of 200 real-world images featuring 3--5 similar instances and five simultaneous, instance-aligned editing instructions with ground-truth target masks. To address these limitations, we propose \methodlong (\method), a training-free framework that leverages a vision-language model to decompose complex instructions into regional sub-tasks. \method performs parallel regional denoising during early timesteps, injects target latents into the global latent space, and preserves unedited background integrity via a forward-diffusion reference trajectory. Extensive experiments on \bench and RefEdit-Bench show that \method consistently improves prompt following as well as target and background consistency across diverse backbones while reducing inference latency on FLUX.2 [Klein]. In a blinded human study, participants prefer \method over the base editors in 74.3\% of comparisons, and cross-instance leakage drops from 24.9\% to 5.6\%.*

![overview](jpg/mybench_qualitative.png)
**Fig. 1: Example images and instructions involving multiple similar instances and compositional edits.** Such scenarios are challenging for state-of-the-art models, which often introduce unintended modifications. In contrast, MIRAGE achieves precise instance-level editing while preserving background consistency.

## Benchmark Access

We release **MIRA-Bench**, a benchmark designed to evaluate image editing models in complex multi-instance scenarios involving referring expressions. Each sample consists of an image, a composite editing instruction combining five sub-instructions, and corresponding ground-truth masks.

### Benchmark Versions

| Version | Images | Bundled crop annotations | Paper |
| --- | --- | --- | --- |
| [MIRA-Bench v1.1](https://huggingface.co/datasets/ziqiangoodgood/MIRA-Bench-v1.1) | 200 real-world images | `crops_gemma4_vlm/` (main results), `crops_human/` (Oracle & eval) | [arXiv v2](https://arxiv.org/abs/2604.05180v2) |
| [MIRA-Bench v1.0](https://huggingface.co/datasets/ziqiangoodgood/MIRA-Bench-v1.0) | 100 synthetic images | `crops/` | [arXiv v1](https://arxiv.org/abs/2604.05180v1) |

![MIRA-Bench examples](jpg/benchmark_example.png)
**Fig. 2: MIRA-Bench examples.** Examples containing 3, 4, and 5 similar instances. The colors in the instructions correspond to the respective editing regions.

## 1. Requirements
Install the required dependencies:
```bash
conda create -n mirage python=3.12 -y
conda activate mirage
pip install -r requirements.txt
```

Don't forget to log in to your Hugging Face account to get model access:
```bash
echo 'export HF_TOKEN=xxx' >> ~/.bashrc
source ~/.bashrc
```

### Quick Start

`quick_start.py` downloads MIRA-Bench v1.1 from Hugging Face and uses the bundled Gemma 4 12B boxes (`crops_gemma4_vlm/`) by default to reproduce the main paper results. Choose one model to get started.

```bash
# FLUX.2 [klein]-9B + MIRAGE
python quick_start.py --model flux2_klein9b --output-dir results/flux2_klein9b

# FLUX.2 [dev] + MIRAGE
python quick_start.py --model flux2_dev --output-dir results/flux2_dev

# Qwen-Image-Edit-2511 + MIRAGE
python quick_start.py --model qwen2511 --output-dir results/qwen2511
```

Pass `--oracle` to use the human-annotated boxes (`crops_human/`, Oracle setting in the supplement), or `--dataset ziqiangoodgood/MIRA-Bench-v1.0` to use the v1.0 benchmark.

If GPU memory is insufficient, you can enable CPU offloading by adding `--cpu-offload model` or even `--cpu-offload sequential`.
`--patch-ratio` is the fraction of the denoising steps handled by the region branches, i.e. 1 - ρ in the paper. The default of 0.4 is the setting we use on MIRA-Bench; for single-instruction benchmarks such as RefEdit-Bench we use 0.2.

## 2. Inference

The examples below assume you have downloaded MIRA-Bench v1.1 and its `benchmark/` directory is in the project root.

### 2.1 Target Localization

Use a VLM to decompose instructions and localize targets.

`--vlm` accepts `qwen35` (Qwen3.5-9B) or `gemma4` (Gemma 4 12B).

```bash
python crop_image.py \
  --image-root benchmark \
  --instruction-jsonl benchmark/annotations.jsonl \
  --output-dir benchmark/crops \
  --out-jsonl benchmark/crops/crop_instruction.jsonl \
  --batch-size 2 \
  --vlm gemma4
```

Choose `flux2_klein9b`, `flux2_dev`, or `qwen2511` for `--model`. To skip step 2.1, pass the bundled `benchmark/crops_gemma4_vlm/crop_instruction.jsonl` (main results) or `benchmark/crops_human/crop_instruction.jsonl` (Oracle) instead.
### 2.2 Base Model + MIRAGE

Choose `flux2_klein9b`, `flux2_dev`, or `qwen2511` for `--model`.

```bash
python inference.py \
  --model flux2_klein9b \
  --image-root benchmark \
  --instruction-jsonl benchmark/annotations.jsonl \
  --crop-instruction-jsonl benchmark/crops/crop_instruction.jsonl \
  --output-dir results/flux2_klein9b
```

## 3. Evaluation

Use the same benchmark version, crop annotations, and output directory as in your inference run.

For MIRA-Bench v1.1, pass the ground-truth sub-instructions in `benchmark/crops_human/crop_instruction.jsonl` (for v1.0, use `benchmark/crops/crop_instruction.jsonl`).

### LLM-based Metrics

GPT models score prompt following (**PF**), consistency (**Cons**), and perceptual quality (**PQ**). 

```bash
export OPENAI_API_KEY="your_api_key"

python metrics/evaluate_gpt.py \
  --annotations-jsonl benchmark/annotations.jsonl \
  --crop-instruction-jsonl benchmark/crops_human/crop_instruction.jsonl \
  --input-image-root benchmark \
  --edited-image-root results/flux2_klein9b \
  --result-dir metrics/results/gpt/flux2_klein9b \
  --mask-alignment-policy full-frame
```

### Traditional Metrics

Compute similarity metrics such as MSE, LPIPS, and PSNR.

```bash
python metrics/evaluate_traditional.py \
  --annotations-jsonl benchmark/annotations.jsonl \
  --crop-instruction-jsonl benchmark/crops_human/crop_instruction.jsonl \
  --input-image-root benchmark \
  --edited-image-root results/flux2_klein9b \
  --result-csv metrics/results/traditional/metric_summary.csv
```

## Citation
If you use this code or the benchmark in your research, please cite our paper:
```
@misc{liu2026miragebenchmarkingaligningmultiinstance,
      title={MIRAGE: Benchmarking and Aligning Multi-Instance Image Editing}, 
      author={Ziqian Liu and Stephan Alaniz},
      year={2026},
      eprint={2604.05180},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2604.05180}, 
}
```

## License
This code is released under the [MIT License](LICENSE). The files in `metrics/editscore` are adapted from [EditScore](https://github.com/VectorSpaceLab/EditScore) and remain under the [Apache License 2.0](metrics/editscore/LICENSE).
