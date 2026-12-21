# LexCore-LIFT: Back to the Roots

This repository accompanies the anonymous submission *Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary*. It contains LexCore and the code for the tokenizer, lexical-retrieval, and LIFT experiments.

## Contents

- `LexCore/`: 105 English-target learner-vocabulary lexicons, the 53-language experimental catalog, and learner-resource validation files.
- `tokenizer_evaluation/`: Single-Token Retention Rate (STRR), token-length distributions, and Tokenizer Efficiency (TE).
- `subword_composition/`: embedding-only bilingual retrieval with SUM, MEAN, MAX, and PROD composition.
- `LIFT_injection/`: LIFT vocabulary selection, embedding initialization, corpus preparation, and tokenizer evaluation on FLORES+ and FineWeb2.
- `results/`: compact CSV and JSON results used to check the reported aggregate values.

Scripts write new files under `outputs/` unless an output path is supplied.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Some Hugging Face repositories require account approval. The scripts read access credentials from the environment:

```bash
export HF_TOKEN=hf_your_token_here
```

## Tokenizer evaluation

The default command evaluates the ten tokenizers reported in the paper over the 53-language study subset:

```bash
python tokenizer_evaluation/evaluate_strr.py
```

A small public-tokenizer run is useful for checking the installation:

```bash
python tokenizer_evaluation/evaluate_strr.py \
  --tokenizers tiktoken:gpt-4 tiktoken:o200k_base
```

Target words are lowercased before tokenization, matching the paper's evaluation. The Hugging Face tokenizer revisions are pinned in the script. The main outputs are `strr_by_language.csv`, with one row per tokenizer-language pair, `strr_summary.csv`, with macro STRR and TE, and `evaluation_metadata.json`, with the library versions and model revisions.

## Subword composition

The retrieval script uses input embeddings only. It removes exact English-target string matches, composes subword embeddings, and evaluates cosine-similarity retrieval over each language's full candidate set.

```bash
python subword_composition/run_retrieval.py \
  --models google/gemma-3-1b-pt \
  --device cuda
```

Omit `--models` to run the full model list. Each model is processed separately and released from memory before the next model is loaded.

## LIFT

The following command runs maximin LIFT for the three intrinsic-evaluation models and the paper's vocabulary budgets:

```bash
python LIFT_injection/run_lift.py \
  --models google/gemma-3-1b-pt CohereLabs/aya-expanse-8b Qwen/Qwen3-4B \
  --budgets 5000 10000 20000 30000 \
  --init_modes subword_mean \
  --selection_mode milp
```

The unconstrained comparison is available with `--selection_mode greedy`. New embeddings can be initialized with `subword_mean`, `subword_sum`, `hf_mean`, or `random`.

## FLORES+ and FineWeb2

Prepare the aligned FLORES+ dev/devtest data and the 40,000-document-per-language FineWeb2 sample with:

```bash
python LIFT_injection/prepare_datasets.py --dataset both --max-fineweb-docs 40000
```

Then evaluate base and injected tokenizers:

```bash
python LIFT_injection/evaluate_tokenizers.py \
  --datasets flores,fineweb \
  --max_docs_per_language 40000
```

FLORES+ is aligned by the intersection of `(split, id)` across the available study languages. FineWeb2 uses the first 40,000 streamed training documents for each available language; the paper reports 48 FineWeb2 languages. Japanese, Thai, and Burmese use language-specific word segmentation for word-level fertility and fragmentation metrics.

## Expected scale

Tokenizer-only experiments run on CPU. Retrieval and LIFT model expansion require enough memory for the selected model; the full model list includes checkpoints up to 32B parameters. The compact results are included so individual models and metrics can be checked without rerunning every large checkpoint.
