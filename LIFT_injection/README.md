# LIFT: choosing words under a vocabulary budget

[LexCore + LIFT](../README.md) · [Interactive budget comparison](https://tafseer-nayeem.github.io/LexCore/#lift)

A word that takes four pieces contributes three extra tokens. LIFT totals these extra tokens for each language and estimates what fraction each candidate would remove. A shared word can help several languages while taking only one slot. The maximin objective maximizes the smallest fraction removed across languages with fragmented words.

## What changes on real text?

| Gemma-3 1B vocabulary | FLORES+ tokens per language | FLORES+ fairness Gini | FineWeb2 tokens per word |
| --- | ---: | ---: | ---: |
| Original | 87.08K | 0.112 | 2.283 |
| LIFT-5K | 87.35K | 0.107 | 2.256 |
| LIFT-10K | 87.45K | 0.103 | 2.231 |
| LIFT-20K | 88.91K | 0.094 | 2.176 |
| All eligible words (34,809) | 92.25K | 0.086 | 2.085 |

[Source CSV](../results/LIFT_injection/main_combined_table.csv). A lower fairness Gini indicates more even token costs across languages. Adding every candidate gives the lowest Gini here, but also the highest FLORES+ token count. LIFT-5K uses far fewer slots and keeps that count close to the original.

## 1. Select and initialize tokens

Run from the repository root after [setup](../README.md#quick-start). Begin with a single checkpoint and budget:

```bash
python LIFT_injection/run_lift.py \
  --models google/gemma-3-1b-pt \
  --budgets 5000 --init_modes subword_mean --selection_mode milp
```

The [selection script](run_lift.py) uses PuLP with CBC. The full intrinsic evaluation uses:

```bash
python LIFT_injection/run_lift.py \
  --models google/gemma-3-1b-pt CohereLabs/aya-expanse-8b Qwen/Qwen3-4B \
  --budgets 5000 10000 20000 30000 \
  --init_modes subword_mean --selection_mode milp
```

Each variant saves a full checkpoint. Check disk space before running multiple budgets. Use `--selection_mode greedy` for the all-candidate comparison; it ignores the budget. Initialization choices are `subword_mean`, `subword_sum`, `hf_mean` and `random`. The released intrinsic results use `subword_mean`.

Inspect `selected_tokens.json`, `language_results.csv` and `run_metadata.json` inside each variant under `outputs/LIFT_injection/`. The metadata distinguishes the solver’s selection from the tokens the tokenizer actually added.

## 2. Prepare the evaluation corpora

```bash
python LIFT_injection/prepare_datasets.py --dataset both --max-fineweb-docs 40000
```

[Corpus preparation](prepare_datasets.py) uses the [language mappings](../data/). FLORES+ keeps shared split and sentence IDs across available languages. FineWeb2 streams up to 40,000 training documents per available language. The paper evaluates 48 FineWeb2 languages. The outputs go to `data/flores_plus/` and `data/fineweb2/`.

## 3. Compare original and expanded tokenizers

```bash
python LIFT_injection/evaluate_tokenizers.py \
  --datasets flores,fineweb --max_docs_per_language 40000
```

The [evaluator](evaluate_tokenizers.py) discovers expanded checkpoints under `outputs/LIFT_injection/` and writes reports to `outputs/LIFT_tokenizer_evaluation/`. Check the language-loading reports before comparing averages. Japanese, Thai and Burmese use language-specific segmentation for word-level metrics.
