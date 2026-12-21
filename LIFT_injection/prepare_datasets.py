#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm


def safe_name(name: str) -> str:
    return re.sub(r"[^\w .()-]+", "", name).strip().replace(" ", "_")


def evaluation_names(catalog_path: Path) -> set[str]:
    return set(pd.read_csv(catalog_path)["language"].astype(str))


def prepare_flores(root: Path, catalog_path: Path, metadata_path: Path, token: str | None) -> None:
    names = evaluation_names(catalog_path) | {"English"}
    metadata = pd.read_csv(metadata_path)
    metadata = metadata[metadata["Name"].isin(names)].sort_values("Name")
    payloads = {}

    for row in tqdm(metadata.itertuples(index=False), total=len(metadata), desc="FLORES+"):
        config = f"{row.Code}_{row.Script}"
        records = {}
        for split in ("dev", "devtest"):
            dataset = load_dataset(
                "openlanguagedata/flores_plus", config, split=split, token=token
            )
            for item in dataset:
                record = dict(item)
                record["split"] = split
                records[(split, int(record["id"]))] = record
        payloads[row.Name] = records

    if not payloads:
        raise RuntimeError("No FLORES+ language was downloaded")
    common = set.intersection(*(set(records) for records in payloads.values()))
    order = sorted(common, key=lambda key: (key[0] != "dev", key[1]))
    root.mkdir(parents=True, exist_ok=True)

    for language, records in payloads.items():
        folder = root / safe_name(language)
        folder.mkdir(parents=True, exist_ok=True)
        aligned = []
        for new_id, key in enumerate(order):
            record = dict(records[key])
            record["id"] = new_id
            aligned.append(record)
        path = folder / f"{safe_name(language)}_data.json"
        path.write_text(json.dumps(aligned, ensure_ascii=False), encoding="utf-8")


def prepare_fineweb(
    root: Path,
    catalog_path: Path,
    metadata_path: Path,
    token: str | None,
    max_docs: int,
) -> None:
    excluded = {"ceb", "hau", "mal", "tam", "tel"}
    catalog = pd.read_csv(catalog_path)
    metadata = pd.read_csv(metadata_path)
    metadata = metadata[(metadata["split"] == "train") & ~metadata["subset"].str.endswith("_removed")]
    root.mkdir(parents=True, exist_ok=True)

    for row in tqdm(catalog.itertuples(index=False), total=len(catalog), desc="FineWeb2"):
        if row.iso3 in excluded:
            continue
        matches = metadata[metadata["code"].astype(str) == row.iso3]
        if matches.empty:
            continue
        subset = str(matches.sort_values("subset").iloc[0]["subset"])
        stream = load_dataset(
            "HuggingFaceFW/fineweb-2", name=subset, split="train", streaming=True, token=token
        )
        folder = root / row.language / "train"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "data.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for index, item in enumerate(stream):
                if index >= max_docs:
                    break
                handle.write(json.dumps(dict(item), ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    release_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Download corpora used for tokenizer evaluation.")
    parser.add_argument("--dataset", choices=["flores", "fineweb", "both"], default="both")
    parser.add_argument("--max-fineweb-docs", type=int, default=40000)
    parser.add_argument("--output-root", type=Path, default=release_root / "data")
    parser.add_argument("--catalog", type=Path, default=release_root / "LexCore" / "evaluation_languages.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    release_root = Path(__file__).resolve().parents[1]
    token = os.environ.get("HF_TOKEN")
    if args.dataset in {"flores", "both"}:
        prepare_flores(
            args.output_root / "flores_plus",
            args.catalog,
            release_root / "data" / "flores_languages.csv",
            token,
        )
    if args.dataset in {"fineweb", "both"}:
        prepare_fineweb(
            args.output_root / "fineweb2",
            args.catalog,
            release_root / "data" / "fineweb2_languages.csv",
            token,
            args.max_fineweb_docs,
        )


if __name__ == "__main__":
    main()
