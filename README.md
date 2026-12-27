# FLEET: Detecting Hallucinations on the Fly with Ensembles of Linear Probes

Code for the paper **"Detecting Hallucinations on the Fly with Ensembles of Linear Probes"**

[![arXiv](https://img.shields.io/badge/arXiv-2612.34542-b31b1b.svg)](https://arxiv.org/abs/2612.34542)

**FLEET** (**F**ast **L**inear **E**nsemble for **E**fficient hallucination de**T**ection)
detects hallucinations in an LLM's answer *while the answer is being generated*.

1. A linear probe (L2-regularised logistic regression) is trained on every internal
   representation of the LLM: the output of each layer, the attention block, the FFN
   and each attention head, pooled by the token mean or by the last token.
2. A small subset of probes and a combiner are selected on validation data, and the
   selected probes are combined by stacking.
3. At inference time, the selected probes are applied at every generated token and only
   one running scalar per probe is kept. Because the probes and the stacking are linear,
   this gives exactly the score of offline detection on the finished answer, with no
   stored hidden states and no second forward pass.

FLEET adds at most a few percent to generation time, its peak GPU memory is almost the
same as generation alone, and the detector is a few hundred kilobytes.

## Repository layout

```
src/         detector, training and selection, baselines, evaluation, figures
scripts/     shell entry points for each experiment
notebooks/   paper_figures.ipynb: rebuilds the figures and tables from the results
docs/        how to reproduce the experiments, and which code produces each result
```

## Setup

Experiments were run with PyTorch 2.5.1 (CUDA 12.4) and transformers 4.51.3 on
NVIDIA RTX 6000 Ada Generation GPUs (48 GB).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # install the PyTorch build for your CUDA first if needed
export DATA_ROOT=/path/to/data      # generations, internal representations, labels, detectors
export HF_HOME=/path/to/hf_cache    # model weights
```

Models (from the Hugging Face Hub): Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct,
Mistral-7B-Instruct-v0.3 and Qwen2.5-32B-Instruct. Qwen2.5-32B is split over several GPUs.

## Data

- **PreciseWikiQA** (HalluLens): the version released by SteeringSafety
  (https://github.com/wang-research-lab/SteeringSafety).
- **PopQA** and **TriviaQA**: loaded from the Hugging Face Hub and
  re-split by `src/datasets_qa.py` into 4,000 / 1,000 / 5,000 questions
  (train / validation / test).

The datasets are not redistributed here; please follow their licences.
PreciseWikiQA answers are labelled by Llama-3.1-70B-Instruct served with vLLM, following
HalluLens. PopQA and TriviaQA answers are labelled correct if they contain a gold answer
or one of its aliases, and refusals are identified by rules. Refusals are excluded from
evaluation on all datasets.

## Quick start: train and evaluate FLEET

An example with Qwen2.5-7B on PopQA, which needs no LLM judge for labelling.
On one GPU, add `GEN_GPUS=0` to the first command.

**1. Generate answers and save the internal representations** for the training, validation
and test splits, then label the answers and drop refusals:

```bash
DATASET=popqa MODEL_TAG=qwen25_7b MODEL_ID=Qwen/Qwen2.5-7B-Instruct RUN_EVALUATION=0 \
  bash scripts/export_qa.sh

B=$DATA_ROOT/popqa/run1/qwen25_7b
python -m src.make_label_views --base $B --dataset popqa \
  --official-rule contains --official-refusals heuristic --view-suffix _norefusal
```

**2. Train the detector.** A probe is trained on every representation, and probes and a
combiner are selected on the validation split:

```bash
python -m src.fit_detector_bundle fit-ensemble \
  --train-run-dir $B/train.official_norefusal \
  --valid-run-dir $B/validation.official_norefusal \
  --sites hs,attn_block,ffn,attn_head --num-heads 28 --pca-dim 128 \
  --search-ks 1,2,4,8,16,32,48,64,96 \
  --model-name Qwen/Qwen2.5-7B-Instruct \
  --out $B/detectors/ensemble_v3_norefusal.pt
```

`--num-heads` is the number of attention heads of the model (28 for Qwen2.5-7B, 32 for
Llama-3.1-8B and Mistral-7B, 40 for Qwen2.5-32B).

**3. Evaluate on the test split.** This prints the test AUROC:

```bash
python -m src.score_offline --base $B --split test.official_norefusal \
  --detector $B/detectors/ensemble_v3_norefusal.pt --label FLEET
```

To compare with the baselines and repeat this for every dataset and model, see
[docs/reproducing.md](docs/reproducing.md).

## Using a trained detector during generation

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.streaming_detector import DetectorBundle, StreamingDetector, stream_generate_with_scores

name = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda")

bundle = DetectorBundle.load(".../detectors/ensemble_v3_norefusal.pt")   # trained in the quick start
detector = StreamingDetector(model, bundle)

out = stream_generate_with_scores(model, tokenizer, ["Who designed the Eiffel Tower?"],
                                  detector, max_new_tokens=256)
print(out.responses[0])
print(out.final_probs()[0])        # probability that the answer is hallucinated
print(out.token_scores[0].shape)   # [generated tokens, selected probes]: per-token probe logits
```

## Reproducing the paper

- [docs/reproducing.md](docs/reproducing.md): the full pipeline, step by step, from generating
  answers to building the figures.
- [docs/paper_mapping.md](docs/paper_mapping.md): which step and which code produce each
  figure and table in the paper.

## Baselines

- **SAPLMA** (Azaria and Mitchell, 2023): `src/saplma.py` trains the classifier described in
  the paper (an MLP with hidden layers of 256, 128 and 64 units) on the hidden state of the
  last token, one model per layer, and keeps the layer that is best on validation.
- **MIND** (Su et al., 2024): `src/mind.py` uses the classifier and input features of the
  official implementation (https://github.com/oneal2000/MIND).
- **MHAD** (Zhang et al., 2025): no public implementation is available, so `src/mhad.py` is
  our re-implementation following the paper.

All three are written for our extracted representations, splits and labels.
The judge prompts in `src/eval_hallulens_precisewikiqa.py` follow the evaluation criteria of
HalluLens (https://github.com/facebookresearch/HalluLens).

## Citation

```bibtex
@misc{miyazato2026detectinghallucinationsflyensembles,
      title={Detecting Hallucinations on the Fly with Ensembles of Linear Probes},
      author={Ryuhei Miyazato and Shunsuke Kitada and Satoshi Hara},
      year={2026},
      eprint={2612.34542},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.34542},
}
```

## License

This code is released under the [MIT License](LICENSE).
