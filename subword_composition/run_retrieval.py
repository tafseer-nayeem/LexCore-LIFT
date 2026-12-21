#!/usr/bin/env python3
"""Run embedding-only bilingual lexical retrieval."""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

def _cleanup_memory(*objs: Any, device: Optional[torch.device]=None) -> None:
    for o in objs:
        try:
            if isinstance(o, dict):
                o.clear()
            elif isinstance(o, list):
                o.clear()
            elif isinstance(o, set):
                o.clear()
        except Exception:
            pass
    gc.collect()
    use_cuda = torch.cuda.is_available()
    if device is not None:
        use_cuda = use_cuda and device.type == 'cuda'
    if use_cuda:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
ISO3_LANGS = {'arb', 'ben', 'ceb', 'dan', 'deu', 'ell', 'eus', 'fas', 'fil', 'fin', 'fra', 'gle', 'guj', 'hat', 'hau', 'hin', 'hun', 'ibo', 'ind', 'ita', 'jav', 'jpn', 'kan', 'kir', 'kor', 'lit', 'mal', 'mar', 'mya', 'nld', 'nya', 'pan', 'pol', 'por', 'rus', 'sin', 'sna', 'snd', 'som', 'spa', 'srp', 'sun', 'swe', 'tam', 'tel', 'tha', 'tur', 'ukr', 'urd', 'vie', 'xho', 'yor', 'zul'}
CATALOG_ALL: List[Dict[str, Any]] = [{'iso3': 'arb', 'name': 'Arabic', 'variety': 'Standard (MSA)', 'family_path': 'Afro-Asiatic > Semitic > Central Semitic', 'scripts': ['Arab'], 'resources': 'High'}, {'iso3': 'ben', 'name': 'Bengali', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Beng'], 'resources': 'Mid'}, {'iso3': 'guj', 'name': 'Gujarati', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Gujr'], 'resources': 'Low'}, {'iso3': 'hin', 'name': 'Hindi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Deva'], 'resources': 'High'}, {'iso3': 'mar', 'name': 'Marathi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Deva'], 'resources': 'Low'}, {'iso3': 'pan', 'name': 'Punjabi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Guru'], 'resources': 'Low'}, {'iso3': 'sin', 'name': 'Sinhala', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Sinh'], 'resources': 'Low'}, {'iso3': 'snd', 'name': 'Sindhi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Arab'], 'resources': 'Low'}, {'iso3': 'urd', 'name': 'Urdu', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Arab'], 'resources': 'Mid'}, {'iso3': 'fas', 'name': 'Persian', 'variety': 'Western Persian (Farsi)', 'family_path': 'Indo-European > Indo-Iranian > Iranian', 'scripts': ['Arab'], 'resources': 'High'}, {'iso3': 'pol', 'name': 'Polish', 'family_path': 'Indo-European > Balto-Slavic > Slavic > West Slavic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'rus', 'name': 'Russian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > East Slavic', 'scripts': ['Cyrl'], 'resources': 'High'}, {'iso3': 'srp', 'name': 'Serbian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > South Slavic', 'scripts': ['Cyrl'], 'resources': 'Mid'}, {'iso3': 'ukr', 'name': 'Ukrainian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > East Slavic', 'scripts': ['Cyrl'], 'resources': 'Mid'}, {'iso3': 'lit', 'name': 'Lithuanian', 'family_path': 'Indo-European > Balto-Slavic > Baltic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'dan', 'name': 'Danish', 'family_path': 'Indo-European > Germanic > North Germanic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'deu', 'name': 'German', 'family_path': 'Indo-European > Germanic > West Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'nld', 'name': 'Dutch', 'family_path': 'Indo-European > Germanic > West Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'swe', 'name': 'Swedish', 'family_path': 'Indo-European > Germanic > North Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'fra', 'name': 'French', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'ita', 'name': 'Italian', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'por', 'name': 'Portuguese', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'spa', 'name': 'Spanish', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'ell', 'name': 'Greek', 'family_path': 'Indo-European > Hellenic', 'scripts': ['Grek'], 'resources': 'Mid'}, {'iso3': 'fin', 'name': 'Finnish', 'family_path': 'Uralic > Finnic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'hun', 'name': 'Hungarian', 'family_path': 'Uralic > Ugric', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'jpn', 'name': 'Japanese', 'family_path': 'Japonic', 'scripts': ['Jpan'], 'resources': 'High'}, {'iso3': 'kor', 'name': 'Korean', 'family_path': 'Koreanic', 'scripts': ['Kore'], 'resources': 'Mid'}, {'iso3': 'kan', 'name': 'Kannada', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Knda'], 'resources': 'Low'}, {'iso3': 'mal', 'name': 'Malayalam', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Mlym'], 'resources': 'Low'}, {'iso3': 'tam', 'name': 'Tamil', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Taml'], 'resources': 'Mid'}, {'iso3': 'tel', 'name': 'Telugu', 'family_path': 'Dravidian > South Central Dravidian', 'scripts': ['Telu'], 'resources': 'Low'}, {'iso3': 'ceb', 'name': 'Cebuano', 'family_path': 'Austronesian > Malayo-Polynesian > Philippine', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'fil', 'name': 'Filipino', 'aliases': ['Tagalog'], 'family_path': 'Austronesian > Malayo-Polynesian > Philippine', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'ind', 'name': 'Indonesian', 'family_path': 'Austronesian > Malayo-Polynesian > Western Malayo-Polynesian', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'jav', 'name': 'Javanese', 'family_path': 'Austronesian > Malayo-Polynesian > Javanese', 'scripts': ['Java'], 'resources': 'Low'}, {'iso3': 'sun', 'name': 'Sundanese', 'family_path': 'Austronesian > Malayo-Polynesian > Sundanese', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'tha', 'name': 'Thai', 'family_path': 'Tai–Kadai > Kam–Tai > Tai', 'scripts': ['Thai'], 'resources': 'Mid'}, {'iso3': 'mya', 'name': 'Burmese', 'family_path': 'Sino-Tibetan > Lolo-Burmese > Burmese', 'scripts': ['Mymr'], 'resources': 'Low'}, {'iso3': 'kir', 'name': 'Kyrgyz', 'family_path': 'Turkic > Common Turkic > Kipchak', 'scripts': ['Cyrl'], 'resources': 'Low'}, {'iso3': 'tur', 'name': 'Turkish', 'family_path': 'Turkic > Oghuz', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'nya', 'name': 'Chichewa', 'aliases': ['Nyanja'], 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'sna', 'name': 'Shona', 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'xho', 'name': 'Xhosa', 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'zul', 'name': 'Zulu', 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'yor', 'name': 'Yoruba', 'family_path': 'Niger–Congo > Atlantic–Congo > Volta–Niger', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'ibo', 'name': 'Igbo', 'family_path': 'Niger–Congo > Atlantic–Congo > Volta–Niger', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'hau', 'name': 'Hausa', 'family_path': 'Afro-Asiatic > Chadic > West Chadic', 'scripts': ['Arab'], 'resources': 'Low'}, {'iso3': 'som', 'name': 'Somali', 'family_path': 'Afro-Asiatic > Cushitic > Lowland East Cushitic', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'gle', 'name': 'Irish', 'family_path': 'Indo-European > Celtic > Goidelic', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'vie', 'name': 'Vietnamese', 'family_path': 'Austroasiatic > Vietic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'eus', 'name': 'Basque', 'family_path': 'Isolate', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'hat', 'name': 'Haitian Creole', 'family_path': 'Creole > French-based', 'scripts': ['Latn'], 'resources': 'Low'}]
CATALOG_SUBSET: List[Dict[str, Any]] = [row for row in CATALOG_ALL if row['iso3'] in ISO3_LANGS]
LANGUAGES_ROOT_DEFAULT = str(Path(__file__).resolve().parents[1] / 'LexCore')
COMPOSITION_ORDER = ['sum', 'mean', 'max', 'prod']
REGIME_ORDER = ['one_to_one', 'one_to_many', 'many_to_one', 'many_to_many']
XX_TOK_BUCKET_ORDER = ['xx_tok_1', 'xx_tok_2', 'xx_tok_3_4', 'xx_tok_5_plus']
RESOURCE_ORDER = ['High', 'Mid', 'Low']
FAMILY_KEEP = {'Indo-European', 'Niger–Congo', 'Austronesian', 'Dravidian'}
FAMILY_BUCKET_ORDER = ['Indo-European', 'Niger–Congo', 'Austronesian', 'Dravidian', 'Others']
SCRIPT_KEEP = {'Latn', 'Arab', 'Cyrl'}
SCRIPT_BUCKET_ORDER = ['Latn', 'Arab', 'Cyrl', 'Others']
MODEL_SPECS = [{'repo': 'google/gemma-3-1b-pt', 'dir_name': 'gemma-3-1b-pt'}, {'repo': 'google/gemma-3-4b-pt', 'dir_name': 'gemma-3-4b-pt'}, {'repo': 'google/gemma-3-12b-pt', 'dir_name': 'gemma-3-12b-pt'}, {'repo': 'google/gemma-3-27b-pt', 'dir_name': 'gemma-3-27b-pt'}, {'repo': 'CohereLabs/aya-expanse-8b', 'dir_name': 'aya-expanse-8b'}, {'repo': 'CohereLabs/aya-expanse-32b', 'dir_name': 'aya-expanse-32b'}, {'repo': 'mistralai/Ministral-3-3B-Base-2512', 'dir_name': 'ministral-3-3b-base-2512'}, {'repo': 'mistralai/Ministral-3-8B-Base-2512', 'dir_name': 'ministral-3-8b-base-2512'}, {'repo': 'mistralai/Ministral-3-14B-Base-2512', 'dir_name': 'ministral-3-14b-base-2512'}, {'repo': 'Qwen/Qwen3-4B', 'dir_name': 'qwen3-4b'}, {'repo': 'Qwen/Qwen3-8B', 'dir_name': 'qwen3-8b'}, {'repo': 'Qwen/Qwen3-14B', 'dir_name': 'qwen3-14b'}, {'repo': 'Qwen/Qwen3-32B', 'dir_name': 'qwen3-32b'}, {'repo': 'allenai/Olmo-3-1025-7B', 'dir_name': 'olmo-3-1025-7b'}, {'repo': 'allenai/Olmo-3-1125-32B', 'dir_name': 'olmo-3-1125-32b'}, {'repo': 'microsoft/phi-4', 'dir_name': 'phi-4'}, {'repo': 'openai/gpt-oss-20b', 'dir_name': 'gpt-oss-20b'}, {'repo': 'meta-llama/Llama-3.1-8B', 'dir_name': 'llama-3.1-8b'}]

def normalize_lang_key(language_name: str) -> str:
    s = unicodedata.normalize('NFKC', language_name.strip().lower())
    s = re.sub('[^a-z0-9]+', '_', s)
    s = re.sub('_+', '_', s).strip('_')
    return s

def normalize_family(path: str) -> str:
    parts = [p.strip() for p in (path or '').split('>')]
    return parts[0] if parts else ''

def family_bucket(top_family: str) -> str:
    if top_family in FAMILY_KEEP:
        return top_family
    return 'Others'

def script_primary(scripts: List[str]) -> str:
    if not scripts:
        return ''
    if isinstance(scripts[0], str):
        return scripts[0]
    return ''

def script_bucket(script: str) -> str:
    if script in SCRIPT_KEEP:
        return script
    return 'Others'

def load_wordlist_json(lang_dir: Path) -> List[dict]:
    json_files = sorted([p for p in lang_dir.iterdir() if p.is_file() and p.suffix.lower() == '.json'])
    if len(json_files) != 1:
        raise FileNotFoundError(f'Expected exactly 1 JSON file in {lang_dir}, found {len(json_files)}: {[p.name for p in json_files]}')
    with json_files[0].open('r', encoding='utf-8') as f:
        return json.load(f)

def filter_single_word_entries(entries: List[dict], lang_key: str) -> List[dict]:
    out: List[dict] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        if 'english' not in e or lang_key not in e:
            continue
        if not isinstance(e['english'], str) or not isinstance(e[lang_key], str):
            continue
        en = e['english'].strip()
        xx = e[lang_key].strip()
        if not en or not xx:
            continue
        if ' ' in en or ' ' in xx:
            continue
        out.append(e)
    return out

def remove_identity_overlap_pairs(entries: List[dict], lang_key: str) -> Tuple[List[dict], int]:
    english_candidates = {e['english'].strip() for e in entries}
    kept: List[dict] = []
    removed = 0
    for e in entries:
        xx = e[lang_key].strip()
        if xx in english_candidates:
            removed += 1
            continue
        kept.append(e)
    return (kept, removed)

def classify_regime(en_tokens: int, xx_tokens: int) -> str:
    en_one = en_tokens == 1
    xx_one = xx_tokens == 1
    if en_one and xx_one:
        return 'one_to_one'
    if en_one and (not xx_one):
        return 'one_to_many'
    if not en_one and xx_one:
        return 'many_to_one'
    return 'many_to_many'

def xx_token_bucket(xx_tokens: int) -> str:
    if xx_tokens <= 1:
        return 'xx_tok_1'
    if xx_tokens == 2:
        return 'xx_tok_2'
    if 3 <= xx_tokens <= 4:
        return 'xx_tok_3_4'
    return 'xx_tok_5_plus'

@dataclass(frozen=True)
class CoverageIssue:
    language_name: str
    issue: str
    path: str

def build_catalog_df(catalog: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for row in catalog:
        iso3 = row.get('iso3', '')
        name = row.get('name', '')
        fam_top = normalize_family(row.get('family_path', ''))
        scr_primary = script_primary(row.get('scripts', []))
        rows.append({'iso3': iso3, 'name': name, 'lang_key': normalize_lang_key(name), 'resources': row.get('resources', 'Low'), 'family_top': fam_top, 'family_bucket': family_bucket(fam_top), 'script_primary': scr_primary, 'script_bucket': script_bucket(scr_primary)})
    df = pd.DataFrame(rows)
    df['resources'] = pd.Categorical(df['resources'], categories=RESOURCE_ORDER, ordered=True)
    df['family_bucket'] = pd.Categorical(df['family_bucket'], categories=FAMILY_BUCKET_ORDER, ordered=True)
    df['script_bucket'] = pd.Categorical(df['script_bucket'], categories=SCRIPT_BUCKET_ORDER, ordered=True)
    return df

def mean_center_rows(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0, keepdims=False)
    return (X - mu[None, :], mu)

def rowwise_l2_normalize(X: np.ndarray, eps: float=1e-12) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Y = X / np.maximum(norms, eps)
    return np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

def _ranks_from_score_matrix(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = int(scores.shape[0])
    if n == 0:
        return (np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64))
    nn = scores.argmax(axis=1)
    order = np.argsort(-scores, axis=1)
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        ranks[i] = int(np.where(order[i] == i)[0][0]) + 1
    return (nn.astype(np.int64), ranks.astype(np.int64))

def retrieval_full_and_by_labels(queries: np.ndarray, cands: np.ndarray, labels: np.ndarray, label_order: List[str]) -> Tuple[Dict[str, Tuple[float, float, int]], np.ndarray, np.ndarray]:
    n = int(queries.shape[0])
    if n == 0:
        out: Dict[str, Tuple[float, float, int]] = {'overall': (float('nan'), float('nan'), 0)}
        for r in label_order:
            out[r] = (float('nan'), float('nan'), 0)
        return (out, np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64))
    Q = rowwise_l2_normalize(queries)
    C = rowwise_l2_normalize(cands)
    scores = Q @ C.T
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    nn, ranks = _ranks_from_score_matrix(scores)

    def agg(mask: np.ndarray) -> Tuple[float, float, int]:
        m = int(mask.sum())
        if m == 0:
            return (float('nan'), float('nan'), 0)
        idx = np.where(mask)[0]
        p_at_1 = float((nn[idx] == idx).mean())
        mrr = float((1.0 / ranks[idx]).mean())
        return (p_at_1, mrr, m)
    metrics: Dict[str, Tuple[float, float, int]] = {'overall': agg(np.ones(n, dtype=bool))}
    for r in label_order:
        metrics[r] = agg(labels == r)
    return (metrics, nn, ranks)

@torch.no_grad()
def batch_token_lengths(words: List[str], tokenizer: AutoTokenizer, *, max_batch_words: int=4096) -> np.ndarray:
    all_lens: List[np.ndarray] = []
    N = len(words)
    if N == 0:
        return np.zeros((0,), dtype=np.int32)
    for start in range(0, N, max_batch_words):
        batch_words = words[start:start + max_batch_words]
        enc = tokenizer(batch_words, add_special_tokens=False, padding=True, truncation=False, return_tensors='pt')
        attn = enc['attention_mask']
        lens = attn.sum(dim=1).to(torch.int32)
        all_lens.append(lens.numpy().astype(np.int32))
    return np.concatenate(all_lens, axis=0)

@torch.no_grad()
def batch_compose_vectors_multiops(words: List[str], tokenizer: AutoTokenizer, emb_weight: torch.Tensor, ops: List[str], device: torch.device, *, max_batch_words: int=4096) -> Dict[str, np.ndarray]:
    op_to_chunks: Dict[str, List[np.ndarray]] = {op: [] for op in ops}
    N = len(words)
    if N == 0:
        d = int(emb_weight.shape[1])
        return {op: np.zeros((0, d), dtype=np.float32) for op in ops}
    for start in range(0, N, max_batch_words):
        batch_words = words[start:start + max_batch_words]
        enc = tokenizer(batch_words, add_special_tokens=False, padding=True, truncation=False, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attn = enc['attention_mask'].to(device)
        lens = attn.sum(dim=1).to(torch.int32)
        tok_embs = emb_weight.index_select(0, input_ids.reshape(-1)).reshape(input_ids.shape[0], input_ids.shape[1], emb_weight.shape[1])
        tok_embs = tok_embs.to(torch.float32)
        mask_f = attn.unsqueeze(-1).to(torch.float32)
        if 'sum' in ops or 'mean' in ops:
            s = (tok_embs * mask_f).sum(dim=1)
            if 'sum' in ops:
                op_to_chunks['sum'].append(s.detach().cpu().numpy().astype(np.float32))
            if 'mean' in ops:
                denom = lens.clamp(min=1).unsqueeze(-1).to(torch.float32)
                m = s / denom
                op_to_chunks['mean'].append(m.detach().cpu().numpy().astype(np.float32))
        if 'max' in ops:
            neg_inf = torch.finfo(torch.float32).min
            tok_masked = tok_embs.masked_fill(mask_f.eq(0.0), neg_inf)
            v_max = tok_masked.max(dim=1).values
            empty = lens.eq(0)
            if empty.any():
                v_max[empty] = 0.0
            op_to_chunks['max'].append(v_max.detach().cpu().numpy().astype(np.float32))
        if 'prod' in ops:
            tok_neutral = tok_embs * mask_f + (1.0 - mask_f) * 1.0
            sign_prod = torch.sign(tok_neutral).prod(dim=1)
            log_abs_sum = torch.log(tok_neutral.abs().clamp(min=1e-30)).sum(dim=1)
            v_prod = sign_prod * torch.exp(log_abs_sum.clamp(max=80.0))
            empty = lens.eq(0)
            if empty.any():
                v_prod[empty] = 0.0
            op_to_chunks['prod'].append(v_prod.detach().cpu().numpy().astype(np.float32))
    op_to_V: Dict[str, np.ndarray] = {}
    for op in ops:
        if op_to_chunks[op]:
            op_to_V[op] = np.concatenate(op_to_chunks[op], axis=0)
        else:
            op_to_V[op] = np.zeros((0, int(emb_weight.shape[1])), dtype=np.float32)
    return op_to_V

@dataclass(frozen=True)
class LoadedModel:
    repo: str
    dir_name: str
    tokenizer: AutoTokenizer
    emb_weight: torch.Tensor
    d_model: int
    device: torch.device

def load_model_embedding_only(repo: str, dir_name: str, device: torch.device, *, local_files_only: bool=False, trust_remote_code: bool=False) -> LoadedModel:
    hf_token = os.environ.get('HF_TOKEN')
    tok = AutoTokenizer.from_pretrained(repo, use_fast=True, local_files_only=local_files_only, trust_remote_code=trust_remote_code, token=hf_token)
    added_pad_token = False
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({'pad_token': '[PAD]'})
            added_pad_token = True
    dtype_to_use = torch.float16 if device.type == 'cuda' else torch.float32
    try:
        model = AutoModel.from_pretrained(repo, local_files_only=local_files_only, trust_remote_code=trust_remote_code, dtype=dtype_to_use, token=hf_token)
    except TypeError:
        model = AutoModel.from_pretrained(repo, local_files_only=local_files_only, trust_remote_code=trust_remote_code, torch_dtype=dtype_to_use, token=hf_token)
    if added_pad_token:
        try:
            model.resize_token_embeddings(len(tok))
        except Exception:
            pass
    model.to(device)
    model.eval()
    emb = model.get_input_embeddings().weight.detach()
    d_model = int(emb.shape[1])
    _cleanup_memory(model, device=device)
    return LoadedModel(repo=repo, dir_name=dir_name, tokenizer=tok, emb_weight=emb, d_model=d_model, device=device)

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)
CACHE_FORMAT_VERSION = 1

def _pairs_signature(en_words: List[str], xx_words: List[str], en_tokens: np.ndarray, xx_tokens: np.ndarray, regimes: np.ndarray) -> str:
    h = hashlib.sha256()
    n = len(en_words)
    h.update(str(n).encode('utf-8'))
    h.update(b'\x00')
    for i in range(n):
        h.update(en_words[i].encode('utf-8'))
        h.update(b'\t')
        h.update(xx_words[i].encode('utf-8'))
        h.update(b'\t')
        h.update(str(int(en_tokens[i])).encode('ascii'))
        h.update(b'\t')
        h.update(str(int(xx_tokens[i])).encode('ascii'))
        h.update(b'\t')
        h.update(str(regimes[i]).encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()

def _npz_scalar_to_py(x: Any) -> Any:
    try:
        arr = np.asarray(x)
        if arr.shape == ():
            return arr.item()
    except Exception:
        pass
    return x

def cache_path_for(out_embed_dir: Path, iso3: str, lang_key: str, op: str) -> Path:
    return out_embed_dir / f'{iso3}__{lang_key}__{op}.npz'

def save_language_embeddings_npz(out_path: Path, *, language: str, iso3: str, lang_key: str, op: str, A_raw: np.ndarray, B_raw: np.ndarray, regimes: np.ndarray, en_tokens: np.ndarray, xx_tokens: np.ndarray, en_words: List[str], xx_words: List[str], pair_signature: str) -> None:
    if A_raw.shape[0]:
        _, mu_A = mean_center_rows(A_raw)
        _, mu_B = mean_center_rows(B_raw)
    else:
        mu_A = np.zeros((A_raw.shape[1],), dtype=np.float32)
        mu_B = np.zeros((B_raw.shape[1],), dtype=np.float32)
    store_dtype = np.float32 if op == 'prod' else np.float16
    payload: Dict[str, Any] = {'cache_format_version': np.array(CACHE_FORMAT_VERSION, dtype=np.int32), 'language': language, 'iso3': iso3, 'lang_key': lang_key, 'op': op, 'pair_signature': np.array(pair_signature, dtype='U'), 'A_raw': A_raw.astype(store_dtype), 'B_raw': B_raw.astype(store_dtype), 'mu_A': mu_A.astype(np.float32), 'mu_B': mu_B.astype(np.float32), 'regimes': regimes.astype('U'), 'en_tokens': en_tokens.astype(np.int32), 'xx_tokens': xx_tokens.astype(np.int32), 'en_words': np.array(en_words, dtype='U'), 'xx_words': np.array(xx_words, dtype='U')}
    np.savez_compressed(out_path, **payload)

def load_language_embeddings_npz(path: Path) -> Dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    out: Dict[str, Any] = {}
    for k in data.files:
        out[k] = data[k]
    return out

def cache_payload_matches_current(payload: Dict[str, Any], *, iso3: str, lang_key: str, op: str, n_pairs: int, pair_signature: str) -> bool:
    try:
        cache_ver = int(_npz_scalar_to_py(payload.get('cache_format_version')))
    except Exception:
        return False
    if cache_ver != CACHE_FORMAT_VERSION:
        return False
    if str(_npz_scalar_to_py(payload.get('iso3'))) != iso3:
        return False
    if str(_npz_scalar_to_py(payload.get('lang_key'))) != lang_key:
        return False
    if str(_npz_scalar_to_py(payload.get('op'))) != op:
        return False
    if str(_npz_scalar_to_py(payload.get('pair_signature', ''))) != pair_signature:
        return False
    A_raw = payload.get('A_raw')
    B_raw = payload.get('B_raw')
    if not isinstance(A_raw, np.ndarray) or not isinstance(B_raw, np.ndarray):
        return False
    if int(A_raw.shape[0]) != n_pairs or int(B_raw.shape[0]) != n_pairs:
        return False
    if A_raw.ndim != 2 or B_raw.ndim != 2 or A_raw.shape[1] != B_raw.shape[1]:
        return False
    return True

def run_one_language(lm: LoadedModel, catalog_row: pd.Series, languages_root: str | Path, out_embed_dir: Path, *, max_batch_words: int, op_pbar: Optional[tqdm]=None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[CoverageIssue], int, int, Dict[str, Any]]:
    issues: List[CoverageIssue] = []
    records_regime: List[Dict[str, Any]] = []
    records_xx_bucket: List[Dict[str, Any]] = []
    newly_computed_ops = 0
    valid_cached_ops = 0
    lang_name = str(catalog_row['name'])
    iso3 = str(catalog_row['iso3'])
    lang_key = str(catalog_row['lang_key'])
    filter_stats: Dict[str, Any] = {'language': lang_name, 'iso3': iso3, 'lang_key': lang_key, 'n_entries_raw': 0, 'n_pairs_after_single_word_filter': 0, 'identity_pairs_removed': 0, 'n_pairs_after_identity_filter': 0, 'identity_pairs_removed_pct_of_single_word': float('nan')}
    lang_dir = Path(languages_root) / lang_name
    if not lang_dir.exists() or not lang_dir.is_dir():
        issues.append(CoverageIssue(lang_name, 'missing_language_folder', str(lang_dir)))
        return (records_regime, records_xx_bucket, issues, newly_computed_ops, valid_cached_ops, filter_stats)
    try:
        data = load_wordlist_json(lang_dir)
    except Exception as e:
        issues.append(CoverageIssue(lang_name, f'json_load_failed:{type(e).__name__}', str(lang_dir)))
        return (records_regime, records_xx_bucket, issues, newly_computed_ops, valid_cached_ops, filter_stats)
    filter_stats['n_entries_raw'] = int(len(data))
    invalid_schema_rows = 0
    for x in data:
        if not isinstance(x, dict) or 'english' not in x or lang_key not in x:
            invalid_schema_rows += 1
    if len(data) > 0 and invalid_schema_rows == len(data):
        issues.append(CoverageIssue(lang_name, f"missing_expected_keys: expected '{lang_key}' and 'english'", str(lang_dir)))
        return (records_regime, records_xx_bucket, issues, newly_computed_ops, valid_cached_ops, filter_stats)
    if invalid_schema_rows > 0:
        issues.append(CoverageIssue(lang_name, f'partial_missing_keys:{invalid_schema_rows}', str(lang_dir)))
    filtered = filter_single_word_entries(data, lang_key)
    filter_stats['n_pairs_after_single_word_filter'] = int(len(filtered))
    if not filtered:
        issues.append(CoverageIssue(lang_name, 'no_filtered_pairs', str(lang_dir)))
        return (records_regime, records_xx_bucket, issues, newly_computed_ops, valid_cached_ops, filter_stats)
    filtered, removed_identity = remove_identity_overlap_pairs(filtered, lang_key)
    filter_stats['identity_pairs_removed'] = int(removed_identity)
    filter_stats['n_pairs_after_identity_filter'] = int(len(filtered))
    denom = int(filter_stats['n_pairs_after_single_word_filter'])
    if denom > 0:
        filter_stats['identity_pairs_removed_pct_of_single_word'] = float(removed_identity / denom)
    if not filtered:
        issues.append(CoverageIssue(lang_name, 'no_pairs_after_identity_filter', str(lang_dir)))
        return (records_regime, records_xx_bucket, issues, newly_computed_ops, valid_cached_ops, filter_stats)
    en_words = [e['english'].strip() for e in filtered]
    xx_words = [e[lang_key].strip() for e in filtered]
    en_lens = batch_token_lengths(en_words, lm.tokenizer, max_batch_words=max_batch_words)
    xx_lens = batch_token_lengths(xx_words, lm.tokenizer, max_batch_words=max_batch_words)
    regimes = np.array([classify_regime(int(m), int(n)) for m, n in zip(en_lens, xx_lens)], dtype='U')
    en_tok_arr = en_lens.astype(np.int32)
    xx_tok_arr = xx_lens.astype(np.int32)
    pair_sig = _pairs_signature(en_words, xx_words, en_tok_arr, xx_tok_arr, regimes)
    missing_ops: List[str] = []
    cached_payloads: Dict[str, Dict[str, Any]] = {}
    for op in COMPOSITION_ORDER:
        npz_path = cache_path_for(out_embed_dir, iso3, lang_key, op)
        if npz_path.exists():
            try:
                payload = load_language_embeddings_npz(npz_path)
            except Exception as e:
                missing_ops.append(op)
                issues.append(CoverageIssue(lang_name, f'cache_load_failed:{op}:{type(e).__name__}', str(npz_path)))
                if op_pbar is not None:
                    op_pbar.set_postfix_str(f'op={op} (cache load failed -> recompute)')
                continue
            if cache_payload_matches_current(payload, iso3=iso3, lang_key=lang_key, op=op, n_pairs=len(filtered), pair_signature=pair_sig):
                cached_payloads[op] = payload
                valid_cached_ops += 1
                if op_pbar is not None:
                    op_pbar.set_postfix_str(f'op={op} (cached)')
                    op_pbar.update(1)
            else:
                missing_ops.append(op)
                if op_pbar is not None:
                    op_pbar.set_postfix_str(f'op={op} (stale cache -> recompute)')
        else:
            missing_ops.append(op)
    if missing_ops:
        en_op_to_A = batch_compose_vectors_multiops(en_words, lm.tokenizer, lm.emb_weight, ops=missing_ops, device=lm.device, max_batch_words=max_batch_words)
        xx_op_to_B = batch_compose_vectors_multiops(xx_words, lm.tokenizer, lm.emb_weight, ops=missing_ops, device=lm.device, max_batch_words=max_batch_words)
        for op in missing_ops:
            A_raw = en_op_to_A[op]
            B_raw = xx_op_to_B[op]
            npz_path = cache_path_for(out_embed_dir, iso3, lang_key, op)
            save_language_embeddings_npz(out_path=npz_path, language=lang_name, iso3=iso3, lang_key=lang_key, op=op, A_raw=A_raw, B_raw=B_raw, regimes=regimes, en_tokens=en_tok_arr, xx_tokens=xx_tok_arr, en_words=en_words, xx_words=xx_words, pair_signature=pair_sig)
            newly_computed_ops += 1
            try:
                cached_payloads[op] = load_language_embeddings_npz(npz_path)
            except Exception as e:
                issues.append(CoverageIssue(lang_name, f'cache_reload_failed_after_save:{op}:{type(e).__name__}', str(npz_path)))
                if A_raw.shape[0]:
                    _, mu_A_fallback = mean_center_rows(A_raw)
                    _, mu_B_fallback = mean_center_rows(B_raw)
                else:
                    mu_A_fallback = np.zeros((A_raw.shape[1],), dtype=np.float32)
                    mu_B_fallback = np.zeros((B_raw.shape[1],), dtype=np.float32)
                cached_payloads[op] = {'A_raw': A_raw.astype(np.float32), 'B_raw': B_raw.astype(np.float32), 'mu_A': mu_A_fallback.astype(np.float32), 'mu_B': mu_B_fallback.astype(np.float32), 'regimes': regimes.astype('U'), 'xx_tokens': xx_tok_arr.astype(np.int32)}
            if op_pbar is not None:
                op_pbar.set_postfix_str(f'op={op} (computed)')
                op_pbar.update(1)
        _cleanup_memory(en_op_to_A, xx_op_to_B, device=lm.device)
    missing_payload_ops = [op for op in COMPOSITION_ORDER if op not in cached_payloads]
    if missing_payload_ops:
        issues.append(CoverageIssue(lang_name, f"missing_payload_after_cache_and_compute:{','.join(missing_payload_ops)}", str(lang_dir)))
        return (records_regime, records_xx_bucket, issues, newly_computed_ops, valid_cached_ops, filter_stats)
    for op in COMPOSITION_ORDER:
        payload = cached_payloads[op]
        A_raw = payload['A_raw'].astype(np.float32)
        B_raw = payload['B_raw'].astype(np.float32)
        regimes_arr = payload['regimes'].astype('U')
        xx_tokens_arr = payload['xx_tokens'].astype(np.int32)
        xx_bucket_arr = np.array([xx_token_bucket(int(t)) for t in xx_tokens_arr], dtype='U')
        metrics_reg, _, _ = retrieval_full_and_by_labels(A_raw, B_raw, labels=regimes_arr, label_order=REGIME_ORDER)
        for slice_name, (p_at_1, mrr, n_q) in metrics_reg.items():
            records_regime.append({'model_dir': lm.dir_name, 'model_repo': lm.repo, 'language': lang_name, 'iso3': iso3, 'resources': str(catalog_row['resources']), 'family_bucket': str(catalog_row['family_bucket']), 'script_bucket': str(catalog_row['script_bucket']), 'op': op, 'regime': slice_name, 'n_pairs_total': int(A_raw.shape[0]), 'n_entries_raw': int(filter_stats['n_entries_raw']), 'n_pairs_after_single_word_filter': int(filter_stats['n_pairs_after_single_word_filter']), 'identity_pairs_removed': int(filter_stats['identity_pairs_removed']), 'n_pairs_after_identity_filter': int(filter_stats['n_pairs_after_identity_filter']), 'identity_pairs_removed_pct_of_single_word': float(filter_stats['identity_pairs_removed_pct_of_single_word']), 'n_queries_in_slice': int(n_q), 'P_at_1': float(p_at_1), 'MRR': float(mrr)})
        metrics_bkt, _, _ = retrieval_full_and_by_labels(A_raw, B_raw, labels=xx_bucket_arr, label_order=XX_TOK_BUCKET_ORDER)
        for slice_name, (p_at_1, mrr, n_q) in metrics_bkt.items():
            records_xx_bucket.append({'model_dir': lm.dir_name, 'model_repo': lm.repo, 'language': lang_name, 'iso3': iso3, 'resources': str(catalog_row['resources']), 'family_bucket': str(catalog_row['family_bucket']), 'script_bucket': str(catalog_row['script_bucket']), 'op': op, 'xx_tok_bucket': slice_name, 'n_pairs_total': int(A_raw.shape[0]), 'n_entries_raw': int(filter_stats['n_entries_raw']), 'n_pairs_after_single_word_filter': int(filter_stats['n_pairs_after_single_word_filter']), 'identity_pairs_removed': int(filter_stats['identity_pairs_removed']), 'n_pairs_after_identity_filter': int(filter_stats['n_pairs_after_identity_filter']), 'identity_pairs_removed_pct_of_single_word': float(filter_stats['identity_pairs_removed_pct_of_single_word']), 'n_queries_in_slice': int(n_q), 'P_at_1': float(p_at_1), 'MRR': float(mrr)})
    return (records_regime, records_xx_bucket, issues, newly_computed_ops, valid_cached_ops, filter_stats)

def _ordered_groupby(df: pd.DataFrame, keys: List[str], **agg_kwargs: Any) -> pd.DataFrame:
    return df.groupby(keys, dropna=False, observed=False).agg(**agg_kwargs).reset_index().sort_values(keys).reset_index(drop=True)

def summarize_regime_outputs(df_scores: pd.DataFrame, out_dir: Path) -> None:
    df = df_scores.copy()
    df['P_at_1'] = pd.to_numeric(df['P_at_1'], errors='coerce')
    df['MRR'] = pd.to_numeric(df['MRR'], errors='coerce')
    df.to_csv(out_dir / 'per_language_scores_long.csv', index=False)
    df_overall = df[df['regime'] == 'overall'].copy()
    overall_avg = _ordered_groupby(df_overall, ['op'], avg_P_at_1=('P_at_1', 'mean'), avg_MRR=('MRR', 'mean'), n_langs=('language', 'nunique'), avg_pairs=('n_pairs_total', 'mean'))
    overall_avg.to_csv(out_dir / 'overall_languages_avg_by_op.csv', index=False)
    overall_by_regime = _ordered_groupby(df, ['op', 'regime'], avg_P_at_1=('P_at_1', 'mean'), avg_MRR=('MRR', 'mean'), n_langs=('language', 'nunique'), avg_n_queries=('n_queries_in_slice', 'mean'))
    overall_by_regime.to_csv(out_dir / 'overall_languages_avg_by_op_and_regime.csv', index=False)

def summarize_xx_bucket_outputs(df_scores: pd.DataFrame, out_dir: Path) -> None:
    df = df_scores.copy()
    df['P_at_1'] = pd.to_numeric(df['P_at_1'], errors='coerce')
    df['MRR'] = pd.to_numeric(df['MRR'], errors='coerce')
    df.to_csv(out_dir / 'per_language_xx_tok_bucket_scores_long.csv', index=False)
    df_overall = df[df['xx_tok_bucket'] == 'overall'].copy()
    overall_avg = _ordered_groupby(df_overall, ['op'], avg_P_at_1=('P_at_1', 'mean'), avg_MRR=('MRR', 'mean'), n_langs=('language', 'nunique'), avg_pairs=('n_pairs_total', 'mean'))
    overall_avg.to_csv(out_dir / 'xx_tok_overall_languages_avg_by_op.csv', index=False)
    overall_by_bucket = _ordered_groupby(df, ['op', 'xx_tok_bucket'], avg_P_at_1=('P_at_1', 'mean'), avg_MRR=('MRR', 'mean'), n_langs=('language', 'nunique'), avg_n_queries=('n_queries_in_slice', 'mean'))
    overall_by_bucket.to_csv(out_dir / 'xx_tok_overall_languages_avg_by_op_and_bucket.csv', index=False)

def run_for_model(repo: str, dir_name: str, *, languages_root: str | Path, catalog_df: pd.DataFrame, device: torch.device, local_files_only: bool, max_batch_words: int, output_root: Path) -> None:
    print('\n=== Loading model ===')
    print('repo:', repo)
    print('dir_name:', dir_name)
    lm = load_model_embedding_only(repo=repo, dir_name=dir_name, device=device, local_files_only=local_files_only, trust_remote_code=False)
    out_dir = output_root / lm.dir_name
    out_embed_dir = out_dir / 'embeddings'
    ensure_dir(out_dir)
    ensure_dir(out_embed_dir)
    meta = {'repo': lm.repo, 'dir_name': lm.dir_name, 'd_model': lm.d_model, 'device': str(lm.device), 'composition_ops': COMPOSITION_ORDER, 'retrieval_similarity': 'cosine', 'representation_mode': 'raw', 'regimes': REGIME_ORDER, 'xx_tok_buckets': XX_TOK_BUCKET_ORDER, 'languages_root': languages_root.name, 'local_files_only': bool(local_files_only), 'max_batch_words': int(max_batch_words), 'language_catalog': '53-language LIFT catalog', 'notes': 'Retrieval is computed on the full candidate pool once per (language, op), then query slicing is done by regime and by XX-token bucket.', 'filtering_policy': {'single_word_filter': 'keeps only non-empty single-token surface forms for english and target language', 'identity_overlap_filter': 'drops pairs where target-language word is an exact string match in the per-language English candidate set', 'report_file': 'language_pair_filtering_summary.csv'}, 'csv_policy': {'source_of_truth': ['per_language_scores_long.csv', 'per_language_xx_tok_bucket_scores_long.csv', 'language_pair_filtering_summary.csv'], 'trimmed_outputs': ['overall_languages_avg_by_op.csv', 'overall_languages_avg_by_op_and_regime.csv', 'xx_tok_overall_languages_avg_by_op.csv', 'xx_tok_overall_languages_avg_by_op_and_bucket.csv']}}
    (out_dir / 'run_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    total_langs = int(catalog_df.shape[0])
    total_ops = total_langs * len(COMPOSITION_ORDER)
    all_records_regime: List[Dict[str, Any]] = []
    all_records_xx_bucket: List[Dict[str, Any]] = []
    all_issues: List[CoverageIssue] = []
    all_filter_stats: List[Dict[str, Any]] = []
    lang_pbar = tqdm(total=total_langs, initial=0, desc='Languages', dynamic_ncols=True, leave=True)
    done_ops_so_far = 0
    for _, row in catalog_df.iterrows():
        lang_name = str(row['name'])
        iso3 = str(row['iso3'])
        op_pbar = tqdm(total=len(COMPOSITION_ORDER), initial=0, desc=f'{lang_name} ({iso3}) ops', dynamic_ncols=True, leave=False)
        recs_reg, recs_bkt, issues, newly, valid_cached_ops, filter_stats = run_one_language(lm=lm, catalog_row=row, languages_root=languages_root, out_embed_dir=out_embed_dir, max_batch_words=max_batch_words, op_pbar=op_pbar)
        op_pbar.close()
        all_records_regime.extend(recs_reg)
        all_records_xx_bucket.extend(recs_bkt)
        all_issues.extend(issues)
        all_filter_stats.append(filter_stats)
        done_ops_so_far += newly + valid_cached_ops
        lang_pbar.update(1)
        lang_pbar.set_postfix({'ops_done': f'{done_ops_so_far}/{total_ops}', 'this_lang_valid_cached_ops': f'{valid_cached_ops}/{len(COMPOSITION_ORDER)}', 'new_ops': newly})
        _cleanup_memory(recs_reg, recs_bkt, issues, device=lm.device)
    lang_pbar.close()
    if all_issues:
        issues_path = out_dir / 'coverage_issues.csv'
        pd.DataFrame([i.__dict__ for i in all_issues]).to_csv(issues_path, index=False)
        print('\nCoverage issues saved to:', str(issues_path.resolve()))
    else:
        print('\nNo coverage issues detected.')
    if all_filter_stats:
        df_filter = pd.DataFrame(all_filter_stats)
        for col in ['n_entries_raw', 'n_pairs_after_single_word_filter', 'identity_pairs_removed', 'n_pairs_after_identity_filter']:
            df_filter[col] = pd.to_numeric(df_filter[col], errors='coerce').fillna(0).astype(int)
        df_filter['identity_pairs_removed_pct_of_single_word'] = pd.to_numeric(df_filter['identity_pairs_removed_pct_of_single_word'], errors='coerce')
        df_filter.to_csv(out_dir / 'language_pair_filtering_summary.csv', index=False)
        total_single = int(df_filter['n_pairs_after_single_word_filter'].sum())
        total_removed = int(df_filter['identity_pairs_removed'].sum())
        meta['filtering_summary'] = {'n_languages': int(df_filter.shape[0]), 'total_pairs_after_single_word_filter': total_single, 'total_identity_pairs_removed': total_removed, 'identity_pairs_removed_rate_overall': float(total_removed / total_single) if total_single > 0 else None}
        (out_dir / 'run_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    df_regime = pd.DataFrame(all_records_regime)
    df_bucket = pd.DataFrame(all_records_xx_bucket)
    if df_regime.empty or df_bucket.empty:
        raise RuntimeError('No records produced. Check language folders, JSON keys, and filtering rules.')
    df_regime['op'] = pd.Categorical(df_regime['op'], categories=COMPOSITION_ORDER, ordered=True)
    df_regime['regime'] = pd.Categorical(df_regime['regime'], categories=['overall'] + REGIME_ORDER, ordered=True)
    df_regime['resources'] = pd.Categorical(df_regime['resources'], categories=RESOURCE_ORDER, ordered=True)
    df_regime['family_bucket'] = pd.Categorical(df_regime['family_bucket'], categories=FAMILY_BUCKET_ORDER, ordered=True)
    df_regime['script_bucket'] = pd.Categorical(df_regime['script_bucket'], categories=SCRIPT_BUCKET_ORDER, ordered=True)
    df_bucket['op'] = pd.Categorical(df_bucket['op'], categories=COMPOSITION_ORDER, ordered=True)
    df_bucket['xx_tok_bucket'] = pd.Categorical(df_bucket['xx_tok_bucket'], categories=['overall'] + XX_TOK_BUCKET_ORDER, ordered=True)
    df_bucket['resources'] = pd.Categorical(df_bucket['resources'], categories=RESOURCE_ORDER, ordered=True)
    df_bucket['family_bucket'] = pd.Categorical(df_bucket['family_bucket'], categories=FAMILY_BUCKET_ORDER, ordered=True)
    df_bucket['script_bucket'] = pd.Categorical(df_bucket['script_bucket'], categories=SCRIPT_BUCKET_ORDER, ordered=True)
    summarize_regime_outputs(df_scores=df_regime, out_dir=out_dir)
    summarize_xx_bucket_outputs(df_scores=df_bucket, out_dir=out_dir)
    _cleanup_memory(all_records_regime, all_records_xx_bucket, all_filter_stats, all_issues, df_regime, df_bucket, lm, device=device)

def parse_args() -> argparse.Namespace:
    release_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description='Standalone lexical grounding retrieval for Multilingual LLMs/2_Subword_Composition, restricted to raw embeddings + cosine similarity and using the 53-language LIFT catalog.')
    ap.add_argument('--languages_root', type=str, default=LANGUAGES_ROOT_DEFAULT)
    ap.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    ap.add_argument('--local_files_only', action='store_true')
    ap.add_argument('--max_batch_words', type=int, default=2048)
    ap.add_argument('--output_dir', type=Path, default=release_root / 'outputs' / 'subword_composition')
    ap.add_argument('--models', type=str, default='', help='Comma-separated subset of model repos or dir_names to run. Defaults to all MODEL_SPECS.')
    return ap.parse_args()

def select_model_specs(raw_selection: str) -> List[Dict[str, str]]:
    if not raw_selection.strip():
        return MODEL_SPECS
    wanted = {item.strip() for item in raw_selection.split(',') if item.strip()}
    selected = [spec for spec in MODEL_SPECS if spec['repo'] in wanted or spec['dir_name'] in wanted]
    missing = sorted(wanted - {spec['repo'] for spec in selected} - {spec['dir_name'] for spec in selected})
    if missing:
        raise ValueError(f'Unknown model selections: {missing}')
    return selected

def write_failures_csv(out_path: Path, rows: List[Dict[str, str]]) -> None:
    with out_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['repo', 'dir_name', 'error'])
        writer.writeheader()
        writer.writerows(rows)

def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == 'cuda':
        device = torch.device('cuda')
    elif args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    if device.type == 'cuda':
        try:
            print('CUDA device:', torch.cuda.get_device_name(0))
        except Exception:
            pass
    catalog_df = build_catalog_df(CATALOG_SUBSET)
    selected_specs = select_model_specs(args.models)
    failed_models: List[Dict[str, str]] = []
    for spec in selected_specs:
        try:
            run_for_model(repo=spec['repo'], dir_name=spec['dir_name'], languages_root=args.languages_root, catalog_df=catalog_df, device=device, local_files_only=bool(args.local_files_only), max_batch_words=int(args.max_batch_words), output_root=args.output_dir)
        except Exception as e:
            failed_models.append({'repo': str(spec['repo']), 'dir_name': str(spec['dir_name']), 'error': f'{type(e).__name__}: {e}'})
            print(f"\n[WARN] Model failed and was skipped: {spec['repo']} ({type(e).__name__}: {e})")
        finally:
            _cleanup_memory(device=device)
    if failed_models:
        failures_path = args.output_dir / 'retrieval_failures.csv'
        write_failures_csv(failures_path, failed_models)
        print(f'\nSome models failed. Details saved to: {failures_path.resolve()}')
    else:
        print('\nAll selected models completed without recorded failures.')
if __name__ == '__main__':
    main()
