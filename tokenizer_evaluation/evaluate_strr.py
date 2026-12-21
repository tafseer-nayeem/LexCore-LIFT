#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd
import tiktoken
import transformers
from transformers import AutoTokenizer


DEFAULT_TOKENIZERS = [
    "tiktoken:gpt-4",
    "tiktoken:o200k_base",
    "hf:openai/gpt-oss-120b",
    "hf:CohereLabs/aya-expanse-32b",
    "hf:mistralai/Ministral-3-14B-Base-2512",
    "hf:meta-llama/Llama-3.1-70B",
    "hf:Qwen/Qwen3-32B",
    "hf:google/gemma-3-27b-pt",
    "hf:allenai/Olmo-3-1125-32B",
    "hf:deepseek-ai/DeepSeek-V3.2",
]

HF_REVISIONS = {
    "openai/gpt-oss-120b": "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
    "CohereLabs/aya-expanse-32b": "b306ea27e360683b50c005d7fcbad6a242317910",
    "mistralai/Ministral-3-14B-Base-2512": "5b0ceedbb42dff466ae60b258ba296f32da51384",
    "meta-llama/Llama-3.1-70B": "349b2ddb53ce8f2849a6c168a81980ab25258dac",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "google/gemma-3-27b-pt": "9fe3c4ebc93fbadb14913801536d022054ef11cc",
    "allenai/Olmo-3-1125-32B": "c2b61dae89a1ad10e4ad5653d0e46b590902607b",
    "deepseek-ai/DeepSeek-V3.2": "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6",
}


def language_key(name: str) -> str:
    text = unicodedata.normalize("NFKC", name.strip().lower())
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text)).strip("_")


def load_entries(root: Path, language: str) -> list[dict]:
    paths = sorted((root / language).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No LexCore file for {language}")
    data = json.loads(paths[0].read_text(encoding="utf-8"))
    key = language_key(language)
    return [
        row for row in data
        if isinstance(row, dict)
        and isinstance(row.get(key), str)
        and isinstance(row.get("english"), str)
        and " " not in row[key].strip()
    ]


class Tokenizer:
    def __init__(self, spec: str, hf_token: str | None):
        backend, model = spec.split(":", 1)
        self.spec = spec
        self.backend = backend
        self.model = model
        if backend == "hf":
            self.tokenizer = AutoTokenizer.from_pretrained(
                model,
                revision=HF_REVISIONS.get(model),
                use_fast=True,
                token=hf_token,
            )
            self.vocab_size = len(self.tokenizer)
        elif backend == "tiktoken":
            try:
                self.tokenizer = tiktoken.encoding_for_model(model)
            except KeyError:
                self.tokenizer = tiktoken.get_encoding(model)
            self.vocab_size = self.tokenizer.n_vocab
        else:
            raise ValueError(f"Unknown tokenizer backend: {backend}")

    def count(self, text: str) -> int:
        if self.backend == "hf":
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return len(self.tokenizer.encode(text))


def evaluate(tokenizer: Tokenizer, lexcore: Path, catalog: pd.DataFrame) -> list[dict]:
    rows = []
    for item in catalog.itertuples(index=False):
        entries = load_entries(lexcore, item.language)
        key = language_key(item.language)
        lengths = [tokenizer.count(entry[key].strip().lower()) for entry in entries]
        n = len(lengths)
        rows.append({
            "tokenizer": tokenizer.spec,
            "vocab_size": tokenizer.vocab_size,
            "iso3": item.iso3,
            "language": item.language,
            "family": item.family,
            "script": item.script,
            "resource": item.resource,
            "num_words": n,
            "strr": 100.0 * sum(x == 1 for x in lengths) / n,
            "p_eq_2": 100.0 * sum(x == 2 for x in lengths) / n,
            "p_ge_3": 100.0 * sum(x >= 3 for x in lengths) / n,
        })
    return rows


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate tokenizer coverage of LexCore.")
    parser.add_argument("--lexcore", type=Path, default=root / "LexCore")
    parser.add_argument(
        "--catalog", type=Path, default=root / "LexCore" / "evaluation_languages.csv"
    )
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / "tokenizer_evaluation")
    parser.add_argument("--tokenizers", nargs="+", default=DEFAULT_TOKENIZERS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_csv(args.catalog)
    hf_token = os.environ.get("HF_TOKEN")
    rows = []
    failures = []

    for spec in args.tokenizers:
        print(f"Evaluating {spec}")
        try:
            rows.extend(evaluate(Tokenizer(spec, hf_token), args.lexcore, catalog))
        except Exception as exc:
            failures.append({"tokenizer": spec, "error": f"{type(exc).__name__}: {exc}"})

    if not rows:
        raise RuntimeError("No tokenizer completed successfully")

    per_language = pd.DataFrame(rows)
    per_language.to_csv(args.output_dir / "strr_by_language.csv", index=False)
    per_language["reported_strr"] = per_language["strr"].round(1)
    summary = (
        per_language.groupby(["tokenizer", "vocab_size"], as_index=False)
        .agg(mean_strr=("reported_strr", "mean"), p_eq_2=("p_eq_2", "mean"), p_ge_3=("p_ge_3", "mean"))
    )
    summary["tokenizer_efficiency"] = summary["mean_strr"] / summary["vocab_size"].map(math.log10)
    summary.to_csv(args.output_dir / "strr_summary.csv", index=False)

    metadata = {
        "transformers_version": transformers.__version__,
        "tiktoken_version": tiktoken.__version__,
        "normalization": "strip_then_lowercase",
        "macro_average": "mean_of_per_language_strr_rounded_to_one_decimal",
        "hf_revisions": {spec: HF_REVISIONS[spec] for spec in HF_REVISIONS},
    }
    (args.output_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    with (args.output_dir / "failures.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["tokenizer", "error"])
        writer.writeheader()
        writer.writerows(failures)


if __name__ == "__main__":
    main()
