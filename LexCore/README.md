# LexCore

LexCore is a learner-oriented bilingual lexicon covering 105 languages. Each language directory contains one JSON file with approximately 1,000 English-target pairs.

Each record has a rank, a target-language word, and its English counterpart. For example:

```json
{
  "number": 1,
  "arabic": "كما",
  "english": "as"
}
```

The target-language key is the normalized lowercase language name, with spaces replaced by underscores. UTF-8 encoding is used throughout.

`evaluation_languages.csv` lists the 53 languages used in the tokenizer, retrieval, and LIFT experiments, together with ISO 639-3 code, language family, script, and resource class. The remaining LexCore languages are part of the released resource but were not included in the main model experiments.

The lexicons were collected from the learner-vocabulary lists at [1000 Most Common Words](https://1000mostcommonwords.com/). The source presents language-specific lists of common words and English translations intended for language learners. LexCore preserves the bilingual pair structure and rank order used in the experiments.

`validation_resources/` contains the NGSL and CEFR-J resources used for the learner-vocabulary coverage check. The corresponding per-language and aggregate results are in `../results/tokenizer_evaluation/`.

## A concept across languages

| English | [Arabic](Arabic/) | [Bengali](Bengali/) | [French](French/) | [Hindi](Hindi/) | [Japanese](Japanese/) | [Spanish](Spanish/) |
| --- | --- | --- | --- | --- | --- | --- |
| house | منزل | ঘর | maison | घर | 家 | casa |
| water | ماء | জল | eau | पानी | 水 | agua |
| book | كتاب | বই | livre | किताब | ブック | libro |

These examples preserve the forms in the released lists. [Compare more languages on the project website](https://tafseer-nayeem.github.io/LexCore/#lexicon).

## Learner vocabulary coverage

We checked how often the English counterparts in LexCore appear in two independent learning resources. Each language contributes equally to the mean.

| Resource | Mean coverage across 105 languages |
| --- | ---: |
| [CEFR-J Vocabulary Profile](validation_resources/cefrj-vocabulary-profile-1.5.csv) | 94.52% |
| [New General Service List](validation_resources/ngsl_headwords_frequency_order.txt) | 87.10% |
| **Average across both lists** | **90.81%** |

[Per-language results](../results/tokenizer_evaluation/lexcore_learner_resource_per_language_validation_summary.csv) · [Summary](../results/tokenizer_evaluation/lexcore_learner_resource_compact_summary.json)

When using LexCore, please cite [Nayeem and Rafiei, ICLR 2027](https://arxiv.org/abs/2612.33806) ([BibTeX](../README.md#citation)) and credit [1000 Most Common Words](https://1000mostcommonwords.com/).
