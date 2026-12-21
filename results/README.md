# Results guide

[LexCore + LIFT](../README.md) · [Interactive project website](https://tafseer-nayeem.github.io/LexCore/)

These are the compact results distributed with the paper. New experiments write to `outputs/` by default, leaving the released values available for comparison.

## From paper tables to files

| Paper | Question | Released results |
| --- | --- | --- |
| Table 1 | Which tokenizers keep learner words intact? | [Tokenizer averages](tokenizer_evaluation/strr_summary.csv) · [All language scores](tokenizer_evaluation/strr_by_language.csv) |
| Table 2 | How does expansion affect token costs? | [FLORES+ and FineWeb2](LIFT_injection/main_combined_table.csv) |
| Table 3 | How often are added tokens used? | [Vocabulary adoption](LIFT_injection/appendix_adoption_table.csv) |
| Table 6 | How well do the English counterparts align with learner resources? | [Aggregate coverage](tokenizer_evaluation/lexcore_learner_resource_compact_summary.json) · [Language breakdown](tokenizer_evaluation/lexcore_learner_resource_per_language_validation_summary.csv) |
| Table 14 | How does retention vary by language? | [Language and tokenizer pairs](tokenizer_evaluation/strr_by_language.csv) |

For the resource-level breakdowns, see [FLORES+](LIFT_injection/appendix_resource_flores_four_metrics.csv) and [FineWeb2](LIFT_injection/appendix_resource_fineweb_four_metrics.csv). In the combined table, use `plain_display_name` for human-readable labels and `variant` to identify the selection and initialization settings.

## Bilingual retrieval

The [18 model directories](subword_composition/) follow a common layout. These links open Gemma-3 1B as an example.

| File | Unit of analysis |
| --- | --- |
| [Average by operation](subword_composition/gemma-3-1b-pt/overall_languages_avg_by_op.csv) | Composition method |
| [Language scores](subword_composition/gemma-3-1b-pt/per_language_scores_long.csv) | Language, operation and tokenization regime |
| [Token-count scores](subword_composition/gemma-3-1b-pt/per_language_xx_tok_bucket_scores_long.csv) | Language, operation and target token count |
| [Run metadata](subword_composition/gemma-3-1b-pt/run_metadata.json) | Checkpoint, filtering and similarity settings |

Retrieval accuracy is stored as a fraction; multiply by 100 to express it as a percentage. STRR is already a percentage. For the continued-pretraining study, see [downstream results](https://tafseer-nayeem.github.io/LexCore/#results) on the project website.
