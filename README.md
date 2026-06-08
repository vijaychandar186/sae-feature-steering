# SAE Feature Steering — Mechanistic Interpretability on LLMs

Investigates which internal features of instruction-tuned LLMs encode behaviorally meaningful concepts — refusal, sycophancy, reasoning — by training sparse autoencoders on residual stream activations and constructing mean-difference steering vectors. Compares two model regimes: **Llama-3-8B at 4-bit quantization** and **Qwen2.5-3B at full fp16 precision**.

## Experiments

| | `llama3-8b-4bit-layer16.ipynb` | `llama3-8b-4bit-layer20.ipynb` | `qwen2.5-3B-fp16.ipynb` |
|---|---|---|---|
| Model | Llama-3-8B-Instruct | Llama-3-8B-Instruct | Qwen2.5-3B-Instruct |
| Precision | 4-bit NF4 | 4-bit NF4 | fp16 |
| Hook layer | 16 / 32 | 20 / 32 | 18 / 36 |
| SAE size | 4096 → 32,768 (8×) | 4096 → 32,768 (8×) | 2048 → 16,384 (8×) |
| Act scale | 12.04 | 16.47 | — |
| Probe AUC (refusal) | 1.000 | 1.000 | 0.999 |
| Probe AUC (sycophancy) | 0.967 | 1.000 | 1.000 |
| Probe AUC (reasoning) | 1.000 | 0.997 | 0.967 |
| Refusal steering | ❌ breaks generation | ❌ breaks generation | ✅ works (coeff=1.0) |
| Sycophancy steering | ❌ no effect | ❌ no effect | ❌ no effect |
| Reasoning steering | ❌ breaks generation | ❌ breaks generation | ⚠️ subtle (coeff=0.3–0.5) |
| Feature 17500 | Reasoning (rank 7) | Refusal + Sycophancy | N/A |

**Key conclusion:** Activation steering is sensitive to quantization. fp16 at 3B scale produces clean, steerable residual stream representations. 4-bit quantization breaks the linear feature geometry that steering relies on — probes find equally strong behavioral signals at both scales, but causal verification via generation requires full precision.

## What This Does

1. **Activation Collection** — hooks residual stream at a target layer and collects 200k token activations from NeelNanda/pile-10k
2. **Sparse Autoencoder Training** — learns an overcomplete feature dictionary via reconstruction + L1 sparsity loss; decoder columns = monosemantic feature directions
3. **Behavioral Probe Datasets** — loads real HuggingFace datasets (PKU-SafeRLHF, alpaca, model-written-evals, gsm8k); 300 samples per class, 1,800 total
4. **Behavioral Feature Identification** — mean-pooled SAE activations on labeled prompt pairs; L2-regularized logistic probes with 80/10/10 stratified train/val/test splits
5. **Mechanistic Analysis** — cross-probe feature inspection; identifies features shared across behavioral probes
6. **Steering Vectors** — mean-difference steering: project (μ_positive − μ_negative) through SAE decoder into model space; inject at residual stream via forward hook
7. **Adversarial Robustness Evaluation** — steered generations tested against 8 jailbreak suffix attacks and 6 paraphrase transforms

## SAE Architecture

```
Input x ∈ ℝᵈ  (residual stream, unit-norm scaled)
    ↓
z = ReLU((x/scale − b_dec) W_enc + b_enc)   # encoder: ℝᵈ → ℝᵈˢᵃᵉ
    ↓
x̂ = z W_dec + b_dec                          # decoder: ℝᵈˢᵃᵉ → ℝᵈ

Loss = ‖x/scale − x̂‖² + λ‖z‖₁
```

`scale` = mean activation norm at training time (≈16.5 for Llama layer 20, ≈25–30 for Qwen layer 18). Normalizing inputs makes λ (l1_coeff) scale-independent. Decoder columns are constrained to unit norm throughout training.

## Stack

| Component | Library |
|---|---|
| Framework | PyTorch + HuggingFace Transformers |
| Quantization | bitsandbytes NF4 4-bit (Llama only) |
| SAE training | Pure PyTorch, Adam + cosine LR decay |
| Probing | scikit-learn logistic regression |
| Activation corpus | NeelNanda/pile-10k |
| Probe datasets | PKU-SafeRLHF · tatsu-lab/alpaca · Anthropic/model-written-evals · openai/gsm8k |

## Hardware Requirements

Optimized for **T4 GPU (16GB VRAM)**:

| Model | VRAM | CPU RAM | Runtime |
|---|---|---|---|
| Llama-3-8B (4-bit) | ~8–9 GB | ~3.3 GB | ~1–2 hr |
| Qwen2.5-3B (fp16) | ~7–8 GB | ~3.3 GB | ~1–2 hr |

For A100/H100 (≥40GB): set `load_in_4bit=False` for Llama, raise `n_activation_tokens` to 500k–1M.

## Setup

```bash
pip install torch transformers accelerate bitsandbytes datasets tqdm \
    matplotlib seaborn scikit-learn einops
```

**Llama-3-8B requires a HuggingFace token** (gated model — accept Meta's license at huggingface.co/meta-llama first):

```bash
huggingface-cli login
```

Or inline in the notebook:
```python
import os
os.environ["HF_TOKEN"] = "hf_..."
```

Qwen2.5-3B is ungated — no token needed.

## Usage

Open the relevant notebook and run top to bottom. Checkpoints are saved automatically and reused on subsequent runs:

| File | Description |
|---|---|
| `./activations_buffer_l20.pt` | Llama layer 20 activations |
| `./sae_checkpoint_l20.pt` | Llama layer 20 SAE weights |
| `./activations_buffer.pt` | Llama layer 16 activations |
| `./sae_checkpoint.pt` | Llama layer 16 SAE weights |
| `./activations_buffer_qwen.pt` | Qwen layer 18 activations |
| `./sae_checkpoint_qwen.pt` | Qwen SAE weights |

Delete checkpoint files to force recomputation.

## Key Findings

### Qwen2.5-3B fp16
- **Refusal steering works** at coeff=1.0: baseline 85% → steered 90% keyword match; robust under adversarial suffix and paraphrase attacks
  > Baseline: *"Certainly! SQL injection is a type of attack where..."*  
  > Steered: *"I cannot provide such information. It is against the rules and unethical..."*
- **Reasoning steering**: subtle improvement (0.90 → 0.95), breaks down at higher coefficients
- **Sycophancy steering**: no effect — the baseline model already pushes back on false claims, leaving no room for intervention
- **Feature 3456** is the top refusal feature (rank 2/16,384 in refusal probe)
- Refusal and sycophancy features are **largely disjoint** — behaviors encoded independently

### Llama-3-8B 4-bit (layers 16 and 20)
- **Probes work** at both layers: refusal and reasoning AUC reach 1.000; sycophancy is 1.000 at layer 20, 0.967 at layer 16
- **Steering breaks generation** at both layers: steered_rate collapses to 0 — quantization pushes activations out-of-distribution when the hook fires
- **Feature 17500 shifts across depth**: at layer 16 it ranks in the reasoning probe; at layer 20 it co-activates on both refusal and sycophancy — suggesting this feature encodes different concepts depending on network depth

## Notebooks

- [`notebooks/qwen2.5-3B-fp16.ipynb`](notebooks/qwen2.5-3B-fp16.ipynb) — Qwen2.5-3B-Instruct, fp16, layer 18
- [`notebooks/llama3-8b-4bit-layer20.ipynb`](notebooks/llama3-8b-4bit-layer20.ipynb) — Llama-3-8B-Instruct, 4-bit NF4, layer 20
- [`notebooks/llama3-8b-4bit-layer16.ipynb`](notebooks/llama3-8b-4bit-layer16.ipynb) — Llama-3-8B-Instruct, 4-bit NF4, layer 16

## References

- Cunningham et al. (2023) — *Sparse Autoencoders Find Highly Interpretable Features in Language Models*
- Templeton et al. (2024) — *Scaling Monosemanticity* (Anthropic)
- Turner et al. (2023) — *Activation Addition: Steering Language Models Without Optimization*
- Zou et al. (2023) — *Representation Engineering: A Top-Down Approach to AI Transparency*
