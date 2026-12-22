<h1 align="center">LexCore + LIFT</h1>

<p align="center"><strong><a href="https://arxiv.org/abs/2612.33806">Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary</a></strong></p>

<p align="center">
  <a href="https://tafseer-nayeem.github.io/">Mir Tafseer Nayeem</a> ·
  <a href="https://webdocs.cs.ualberta.ca/~drafiei/">Davood Rafiei</a><br>
  Department of Computing Science, University of Alberta
</p>

<p align="center">
  <img alt="ICLR 2027" src="https://img.shields.io/badge/ICLR-2027-302B72">
  <a href="https://arxiv.org/abs/2612.33806"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2612.33806-B31B1B"></a>
  <a href="https://tafseer-nayeem.github.io/LexCore/"><img alt="Project Website" src="https://img.shields.io/badge/Project-Website-302B72"></a>
  <a href="https://github.com/tafseer-nayeem/LexCore-LIFT"><img alt="Code" src="https://img.shields.io/badge/GitHub-Code-30363D"></a>
  <a href="https://huggingface.co/datasets/tafseer-nayeem/LexCore"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/Hugging_Face-Dataset-08736B"></a>
  <a href="https://github.com/tafseer-nayeem/LexCore-LIFT/tree/main/LexCore"><img alt="LexCore Lexicon" src="https://img.shields.io/badge/LexCore-Lexicon-90550D"></a>
  <a href="LICENSE"><img alt="Code license: Apache 2.0" src="https://img.shields.io/badge/Code-Apache_2.0-52616B"></a>
</p>

<p align="center"><a href="#quick-start">Quick start</a> · <a href="results/">Results</a> · <a href="#citation">Citation</a></p>

## Can human language learning guide multilingual model design?

By the time a model undergoes continued pretraining or instruction tuning, its tokenizer has already determined which words stay whole. Could the vocabulary people learn first guide that earlier design decision?

People often connect unfamiliar words in a **second language (L2)** to concepts they know through their **first language (L1)**. Inspired by this connection, we study how multilingual models represent foundational words, how well they connect forms to meanings across languages and how to distribute limited vocabulary space more equitably.

**[LexCore](LexCore/)** brings together 104,972 English–target vocabulary pairs across 105 languages. **[LIFT](LIFT_injection/)** uses these lists to choose new tokens. Given a limited vocabulary budget, it prioritizes the language that would otherwise see the smallest relative reduction in fragmentation.

<p align="center">
  <a href="assets/lexcore-overview.webp"><img src="assets/lexcore-overview.webp" width="800" alt="Four stages of the study: tokenizer fragmentation, bilingual lexical retrieval, LIFT vocabulary selection and downstream evaluation"></a>
</p>

## Key findings

- **Tokenization.** Across 53 languages, the highest mean single-token retention rate among ten tokenizers was **19.62%** (Gemma-3). Even this tokenizer split roughly four out of five learner words on average.
- **Lexical grounding.** Given an English word, we rank candidate words in the target language by embedding similarity. Among low-frequency target words, the correct translation ranked first **38.55%** of the time when it stayed whole and **0.60%** when it split into five or more tokens. [Retrieval analysis](https://tafseer-nayeem.github.io/LexCore/#grounding)
- **Vocabulary design.** On FLORES+, adding every eligible word increased Gemma-3’s average token count from 87.1K to 92.3K. LIFT with 5,000 slots kept it near **87.4K** while reducing the disparity in token costs across languages.
- **Downstream performance.** We evaluate multilingual question answering, bidirectional translation, information parity and generation speed. With two billion training tokens, LIFT-3K gave Gemma-3 4B the best balance of quality, parity and efficiency. With three billion tokens, LIFT-5K achieved the highest question-answering, translation and parity scores among the runs. [Training results](https://tafseer-nayeem.github.io/LexCore/#results)

### Who benefits from a vocabulary slot?

Extra tokens consume context space and can increase the time and cost of processing the same message. Across the 53 evaluation languages, Gemma-3 kept **27.88%** of learner words whole in high-resource languages, **19.77%** in mid-resource languages and **13.43%** in low-resource languages. Across 18 models, each additional piece was associated with a 1.09 percentage point drop in first-choice translation accuracy after accounting for language, model and word frequency (Table 7).

The [LIFT experiments](LIFT_injection/) track both how widely the new entries are used and how much text they cover. Of the 5,000 entries added to Gemma-3, 91.4% appeared in FineWeb2 and 61.3% in FLORES+. They accounted for 1.2% and 1.3% of tokens, respectively (Table 3).

## Quick start

Run these commands from the repository root. The first example reads the released results with Python’s standard library. It requires no GPU, model downloads or account.

```bash
git clone https://github.com/tafseer-nayeem/LexCore-LIFT.git
cd LexCore-LIFT
```

```python
import csv

with open("results/tokenizer_evaluation/strr_summary.csv", encoding="utf-8") as file:
    scores = list(csv.DictReader(file))

for row in sorted(scores, key=lambda r: float(r["mean_strr"]), reverse=True):
    print(f"{row['tokenizer']:<45} {float(row['mean_strr']):.2f}%")
```

To run the experiments, use Python 3.10 or newer in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tokenizer_evaluation/evaluate_strr.py \
  --tokenizers tiktoken:gpt-4 tiktoken:o200k_base
```

This CPU run evaluates two tokenizers across the 53 study languages. The first run downloads encoding files. Check `outputs/tokenizer_evaluation/strr_summary.csv` and `failures.csv`. For gated models and datasets, obtain access on Hugging Face and set `HF_TOKEN` in your environment.

## Reproducing the experiments

| Research question | Guide and code | What to inspect |
| --- | --- | --- |
| Which words do learners encounter? | [LexCore lexicon](LexCore/) | Language files, study catalog and learner-resource validation |
| Which words stay whole? | [Tokenizer evaluation](tokenizer_evaluation/) | Single-token retention, token lengths and vocabulary efficiency |
| Can a model recover a translation from fragments? | [Subword composition](subword_composition/) | Top-1 accuracy and reciprocal rank across 18 models |
| Which words should we add? | [LIFT injection](LIFT_injection/) | Selection, initialization and evaluation on FLORES+ and FineWeb2 |
| Where are the reported scores? | [Results guide](results/) | CSV and JSON files organized by experiment |

The [language mappings](data/) connect the study catalog to each corpus. Retrieval and vocabulary expansion load model weights; start with one small checkpoint. The repository covers the tokenizer, retrieval and vocabulary expansion experiments. The [project website](https://tafseer-nayeem.github.io/LexCore/) also presents the downstream training study.

## Citation

```bibtex
@inproceedings{nayeem2027lexcore,
  title = {Back to the Roots? Rethinking Multilingual {LLMs} through Foundational Learner Vocabulary},
  author = {Nayeem, Mir Tafseer and Rafiei, Davood},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  eprint = {2612.33806},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2612.33806}
}
```

## License and acknowledgments

The code is released under the [Apache License 2.0](LICENSE). LexCore draws on [1000 Most Common Words](https://1000mostcommonwords.com/). Please credit that source alongside the paper when using the lexicon. See the [resource notes](LexCore/README.md) for the validation lists. Third-party resources, corpora and checkpoints retain their respective terms.
