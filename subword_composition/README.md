# Can a model recover a translation from word pieces?

[LexCore + LIFT](../README.md) · [Lexical grounding results](https://tafseer-nayeem.github.io/LexCore/#grounding)

The [retrieval experiment](run_retrieval.py) asks how closely a model connects words across languages using its input embeddings. For example, given the English query *house*, where does *maison* rank among the French candidates? We combine the pieces of each word by summing, averaging, taking the elementwise maximum or multiplying. We then rank target-language candidates by cosine similarity to the English query.

We exclude multiword forms and target words that exactly match any word in the English list. Each English query is compared with the full set of eligible target-language candidates before results are grouped by token count.

## Example: Gemma-3 1B

| Composition | Top-1 accuracy | Mean reciprocal rank |
| --- | ---: | ---: |
| Sum | 12.96% | 0.1769 |
| Mean | 12.96% | 0.1770 |
| Maximum | 10.83% | 0.1489 |
| Product | 7.10% | 0.0893 |

[Source: 53-language averages](../results/subword_composition/gemma-3-1b-pt/overall_languages_avg_by_op.csv). Top-1 accuracy counts queries whose translation ranks first. Reciprocal rank also gives credit when the correct translation appears further down the list.

## Run from the repository root

After [setup](../README.md#quick-start), start with one model:

```bash
python subword_composition/run_retrieval.py \
  --models google/gemma-3-1b-pt --device auto
```

For multiple checkpoints, pass comma-separated model IDs to `--models`. Omit it to run the full list. The script loads one model at a time. The largest checkpoints have 32 billion parameters.

## Outputs

Each model gets a directory under `outputs/subword_composition/`. Inspect `per_language_scores_long.csv` for individual languages, `per_language_xx_tok_bucket_scores_long.csv` for fragmentation groups and `run_metadata.json` for the configuration. The [released results](../results/subword_composition/) cover 18 models.
