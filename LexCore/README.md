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

When using LexCore, please cite the accompanying anonymous paper and the original learner-vocabulary source.
