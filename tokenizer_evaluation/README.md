# Which learner words stay whole?

[LexCore + LIFT](../README.md) · [Interactive comparison](https://tafseer-nayeem.github.io/LexCore/#coverage)

**Single-token retention rate (STRR)** is the percentage of eligible learner words represented by exactly one token. The [evaluation script](evaluate_strr.py) reads the [53-language catalog](../LexCore/evaluation_languages.csv), excludes target forms containing spaces and lowercases each target before counting tokens.

## Tokenizer comparison

| Tokenizer | Mean STRR | Two tokens | Three or more | Efficiency |
| --- | ---: | ---: | ---: | ---: |
| gemma-3-27b-pt | 19.62% | 46.57% | 33.80% | 3.621 |
| aya-expanse-32b | 16.96% | 37.04% | 45.99% | 3.136 |
| gpt-oss-120b | 15.72% | 45.47% | 38.81% | 2.965 |
| o200k_base | 15.72% | 45.47% | 38.81% | 2.965 |
| Ministral-3-14B-Base-2512 | 12.60% | 40.03% | 47.37% | 2.462 |
| Qwen3-32B | 11.91% | 32.87% | 55.21% | 2.298 |
| DeepSeek-V3.2 | 11.46% | 36.40% | 52.13% | 2.243 |
| Llama-3.1-70B | 11.22% | 35.51% | 53.26% | 2.197 |
| Olmo-3-1125-32B | 8.59% | 27.15% | 64.26% | 1.717 |
| gpt-4 | 8.59% | 27.15% | 64.26% | 1.717 |

[Source CSV](../results/tokenizer_evaluation/strr_summary.csv). The script averages language-level STRR after rounding each value to one decimal place. Tokenizer efficiency divides mean STRR by the base-10 logarithm of vocabulary size. The other columns use unrounded rates, so displayed percentages can differ slightly from 100% in total.

## Run from the repository root

Follow the [setup instructions](../README.md#quick-start). To evaluate the two public encodings on CPU:

```bash
python tokenizer_evaluation/evaluate_strr.py \
  --tokenizers tiktoken:gpt-4 tiktoken:o200k_base
```

For all ten tokenizers, including the eight pinned Hugging Face revisions:

```bash
python tokenizer_evaluation/evaluate_strr.py
```

## Outputs

The default directory is `outputs/tokenizer_evaluation/`. Pass `--output-dir` to keep separate runs.

- `strr_by_language.csv`: word counts and token-length distribution for each language and tokenizer.
- `strr_summary.csv`: averages across languages.
- `evaluation_metadata.json`: versions and tokenizer revisions.
- `failures.csv`: check for missing tokenizers before comparing results with [Table 1](../results/).
