#!/usr/bin/env python3
"""Evaluate base and LIFT tokenizers on FLORES+ and FineWeb2."""
from __future__ import annotations
import argparse
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import pandas as pd
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer
from transformers.utils.hub import cached_file
try:
    from transformers.tokenization_utils_base import VERY_LARGE_INTEGER
except Exception:
    VERY_LARGE_INTEGER = int(1e+30)
try:
    _LIBC = ctypes.CDLL('libc.so.6')
except Exception:
    _LIBC = None
ISO3_LANGS = {'arb', 'ben', 'ceb', 'dan', 'deu', 'ell', 'eus', 'fas', 'fil', 'fin', 'fra', 'gle', 'guj', 'hat', 'hau', 'hin', 'hun', 'ibo', 'ind', 'ita', 'jav', 'jpn', 'kan', 'kir', 'kor', 'lit', 'mal', 'mar', 'mya', 'nld', 'nya', 'pan', 'pol', 'por', 'rus', 'sin', 'sna', 'snd', 'som', 'spa', 'srp', 'sun', 'swe', 'tam', 'tel', 'tha', 'tur', 'ukr', 'urd', 'vie', 'xho', 'yor', 'zul'}
CATALOG_ALL: List[Dict[str, Any]] = [{'iso3': 'arb', 'name': 'Arabic', 'variety': 'Standard (MSA)', 'family_path': 'Afro-Asiatic > Semitic > Central Semitic', 'scripts': ['Arab'], 'resources': 'High'}, {'iso3': 'ben', 'name': 'Bengali', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Beng'], 'resources': 'Mid'}, {'iso3': 'guj', 'name': 'Gujarati', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Gujr'], 'resources': 'Low'}, {'iso3': 'hin', 'name': 'Hindi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Deva'], 'resources': 'High'}, {'iso3': 'mar', 'name': 'Marathi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Deva'], 'resources': 'Low'}, {'iso3': 'pan', 'name': 'Punjabi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Guru'], 'resources': 'Low'}, {'iso3': 'sin', 'name': 'Sinhala', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Sinh'], 'resources': 'Low'}, {'iso3': 'snd', 'name': 'Sindhi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Arab'], 'resources': 'Low'}, {'iso3': 'urd', 'name': 'Urdu', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Arab'], 'resources': 'Mid'}, {'iso3': 'fas', 'name': 'Persian', 'variety': 'Western Persian (Farsi)', 'family_path': 'Indo-European > Indo-Iranian > Iranian', 'scripts': ['Arab'], 'resources': 'High'}, {'iso3': 'pol', 'name': 'Polish', 'family_path': 'Indo-European > Balto-Slavic > Slavic > West Slavic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'rus', 'name': 'Russian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > East Slavic', 'scripts': ['Cyrl'], 'resources': 'High'}, {'iso3': 'srp', 'name': 'Serbian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > South Slavic', 'scripts': ['Cyrl'], 'resources': 'Mid'}, {'iso3': 'ukr', 'name': 'Ukrainian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > East Slavic', 'scripts': ['Cyrl'], 'resources': 'Mid'}, {'iso3': 'lit', 'name': 'Lithuanian', 'family_path': 'Indo-European > Balto-Slavic > Baltic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'dan', 'name': 'Danish', 'family_path': 'Indo-European > Germanic > North Germanic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'deu', 'name': 'German', 'family_path': 'Indo-European > Germanic > West Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'nld', 'name': 'Dutch', 'family_path': 'Indo-European > Germanic > West Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'swe', 'name': 'Swedish', 'family_path': 'Indo-European > Germanic > North Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'fra', 'name': 'French', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'ita', 'name': 'Italian', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'por', 'name': 'Portuguese', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'spa', 'name': 'Spanish', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'ell', 'name': 'Greek', 'family_path': 'Indo-European > Hellenic', 'scripts': ['Grek'], 'resources': 'Mid'}, {'iso3': 'fin', 'name': 'Finnish', 'family_path': 'Uralic > Finnic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'hun', 'name': 'Hungarian', 'family_path': 'Uralic > Ugric', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'jpn', 'name': 'Japanese', 'family_path': 'Japonic', 'scripts': ['Jpan'], 'resources': 'High'}, {'iso3': 'kor', 'name': 'Korean', 'family_path': 'Koreanic', 'scripts': ['Kore'], 'resources': 'Mid'}, {'iso3': 'kan', 'name': 'Kannada', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Knda'], 'resources': 'Low'}, {'iso3': 'mal', 'name': 'Malayalam', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Mlym'], 'resources': 'Low'}, {'iso3': 'tam', 'name': 'Tamil', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Taml'], 'resources': 'Mid'}, {'iso3': 'tel', 'name': 'Telugu', 'family_path': 'Dravidian > South Central Dravidian', 'scripts': ['Telu'], 'resources': 'Low'}, {'iso3': 'ceb', 'name': 'Cebuano', 'family_path': 'Austronesian > Malayo-Polynesian > Philippine', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'fil', 'name': 'Filipino', 'aliases': ['Tagalog'], 'family_path': 'Austronesian > Malayo-Polynesian > Philippine', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'ind', 'name': 'Indonesian', 'family_path': 'Austronesian > Malayo-Polynesian > Western Malayo-Polynesian', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'jav', 'name': 'Javanese', 'family_path': 'Austronesian > Malayo-Polynesian > Javanese', 'scripts': ['Java'], 'resources': 'Low'}, {'iso3': 'sun', 'name': 'Sundanese', 'family_path': 'Austronesian > Malayo-Polynesian > Sundanese', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'tha', 'name': 'Thai', 'family_path': 'Tai-Kadai > Kam-Tai > Tai', 'scripts': ['Thai'], 'resources': 'Mid'}, {'iso3': 'mya', 'name': 'Burmese', 'family_path': 'Sino-Tibetan > Lolo-Burmese > Burmese', 'scripts': ['Mymr'], 'resources': 'Low'}, {'iso3': 'kir', 'name': 'Kyrgyz', 'family_path': 'Turkic > Common Turkic > Kipchak', 'scripts': ['Cyrl'], 'resources': 'Low'}, {'iso3': 'tur', 'name': 'Turkish', 'family_path': 'Turkic > Oghuz', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'nya', 'name': 'Chichewa', 'aliases': ['Nyanja'], 'family_path': 'Niger-Congo > Atlantic-Congo > Benue-Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'sna', 'name': 'Shona', 'family_path': 'Niger-Congo > Atlantic-Congo > Benue-Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'xho', 'name': 'Xhosa', 'family_path': 'Niger-Congo > Atlantic-Congo > Benue-Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'zul', 'name': 'Zulu', 'family_path': 'Niger-Congo > Atlantic-Congo > Benue-Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'yor', 'name': 'Yoruba', 'family_path': 'Niger-Congo > Atlantic-Congo > Volta-Niger', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'ibo', 'name': 'Igbo', 'family_path': 'Niger-Congo > Atlantic-Congo > Volta-Niger', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'hau', 'name': 'Hausa', 'family_path': 'Afro-Asiatic > Chadic > West Chadic', 'scripts': ['Arab'], 'resources': 'Low'}, {'iso3': 'som', 'name': 'Somali', 'family_path': 'Afro-Asiatic > Cushitic > Lowland East Cushitic', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'gle', 'name': 'Irish', 'family_path': 'Indo-European > Celtic > Goidelic', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'vie', 'name': 'Vietnamese', 'family_path': 'Austroasiatic > Vietic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'eus', 'name': 'Basque', 'family_path': 'Isolate', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'hat', 'name': 'Haitian Creole', 'family_path': 'Creole > French-based', 'scripts': ['Latn'], 'resources': 'Low'}]
CATALOG_SUBSET = [row for row in CATALOG_ALL if row['iso3'] in ISO3_LANGS]
ENGLISH_BASELINE_ROW: Dict[str, Any] = {'iso3': 'eng', 'name': 'English', 'family_path': 'Indo-European > Germanic > West Germanic', 'scripts': ['Latn'], 'resources': 'High'}
FLORES_CATALOG_ROWS = CATALOG_SUBSET + [ENGLISH_BASELINE_ROW]
DEFAULT_HF_TOKENIZERS = ['google/gemma-3-1b-pt', 'CohereLabs/aya-expanse-8b', 'Qwen/Qwen3-4B', 'mistralai/Ministral-3-3B-Base-2512', 'meta-llama/Llama-3.1-8B', 'allenai/Olmo-3-1025-7B', 'openai/gpt-oss-20b']
FINEWEB_EXCLUDE_ISO3 = {'ceb', 'mal', 'tam', 'tel', 'hau'}

@dataclass
class FloresLanguageMetrics:
    language: str
    num_examples: int
    total_tokens: int
    total_bytes: int
    ctc: int
    tpb: float
    token_premium_vs_english: float
    ctc_token_premium_vs_english: float
    num_injected_vocab_types: int
    num_injected_token_instances: int
    num_injected_types_used: int
    injected_token_share: float
    injected_type_utilization: float

@dataclass
class FineWebLanguageMetrics:
    language: str
    num_documents: int
    total_tokens: int
    total_bytes: int
    tpb: float
    num_words: int
    total_word_token_count: int
    num_continued_words: int
    subword_fertility: float
    proportion_continued_words: float
    num_injected_vocab_types: int
    num_injected_token_instances: int
    num_injected_types_used: int
    injected_token_share: float
    injected_type_utilization: float

@dataclass
class TokenizerSpec:
    tokenizer_id: str
    tokenizer_label: str
    tokenizer_source: str
    base_model: str
    variant: str

def configure_runtime_environment(local_files_only: bool) -> None:
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if local_files_only:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'

def append_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode='a', header=write_header, index=False)

def trim_process_memory() -> None:
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass

def utf8_num_bytes(text: str) -> int:
    return len(text.encode('utf-8'))

def _encode_ids(tokenizer, text: str) -> List[int]:
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is not None:
        try:
            return list(backend.encode(text, add_special_tokens=False).ids)
        except TypeError:
            try:
                return list(backend.encode(text).ids)
            except Exception:
                pass
        except Exception:
            pass
    return list(tokenizer.encode(text, add_special_tokens=False))

def count_tokens(tokenizer, text: str) -> int:
    return len(_encode_ids(tokenizer, text))

def count_word_pieces(tokenizer, word: str) -> int:
    return len(_encode_ids(tokenizer, word))

def prepare_tokenizer_for_analysis(tokenizer):
    try:
        tokenizer.model_max_length = VERY_LARGE_INTEGER
    except Exception:
        pass
    try:
        if isinstance(getattr(tokenizer, 'init_kwargs', None), dict):
            tokenizer.init_kwargs['model_max_length'] = VERY_LARGE_INTEGER
    except Exception:
        pass
    return tokenizer

def normalize_rope_numeric_types(value: Any) -> Any:
    rope_float_keys = {'factor', 'attention_factor', 'beta_fast', 'beta_slow', 'low_freq_factor', 'high_freq_factor'}
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            v = normalize_rope_numeric_types(v)
            if k in rope_float_keys and isinstance(v, int) and (not isinstance(v, bool)):
                v = float(v)
            out[k] = v
        return out
    if isinstance(value, list):
        return [normalize_rope_numeric_types(v) for v in value]
    return value

def build_normalized_config_for_tokenizer(pretrained_model_name_or_path: str, hf_token: Optional[str], local_files_only: bool):
    try:
        config_path = cached_file(pretrained_model_name_or_path, 'config.json', token=hf_token, local_files_only=local_files_only)
    except Exception:
        return None
    try:
        raw_config = json.loads(Path(config_path).read_text(encoding='utf-8'))
        raw_config = normalize_rope_numeric_types(raw_config)
        model_type = raw_config.pop('model_type', None)
        if not isinstance(model_type, str) or not model_type:
            return None
        return AutoConfig.for_model(model_type, **raw_config)
    except Exception:
        return None

def load_tokenizer_for_analysis(tokenizer_id: str, use_fast: bool, trust_remote_code: bool, hf_token: Optional[str], local_files_only: bool):
    tokenizer_load_kwargs = {'use_fast': use_fast, 'trust_remote_code': trust_remote_code, 'token': hf_token, 'local_files_only': local_files_only}
    normalized_config = build_normalized_config_for_tokenizer(tokenizer_id, hf_token=hf_token, local_files_only=local_files_only)
    if normalized_config is not None:
        tokenizer_load_kwargs['config'] = normalized_config
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, **tokenizer_load_kwargs)
    return prepare_tokenizer_for_analysis(tokenizer)

def build_injected_token_id_set(spec: TokenizerSpec, tokenizer, base_vocab_cache: Dict[str, set[str]], use_fast: bool, trust_remote_code: bool, hf_token: Optional[str], local_files_only: bool) -> set[int]:
    if spec.tokenizer_source != 'custom' or spec.variant == 'base':
        return set()
    if spec.base_model not in base_vocab_cache:
        base_tokenizer = load_tokenizer_for_analysis(tokenizer_id=spec.base_model, use_fast=use_fast, trust_remote_code=trust_remote_code, hf_token=hf_token, local_files_only=local_files_only)
        base_vocab_cache[spec.base_model] = set(base_tokenizer.get_vocab().keys())
    base_vocab = base_vocab_cache[spec.base_model]
    custom_vocab = tokenizer.get_vocab()
    return {token_id for token, token_id in custom_vocab.items() if token not in base_vocab}

def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float('nan')
    return numerator / denominator

def gini_coefficient(values: List[float]) -> float:
    if not values:
        return float('nan')
    if any((v < 0 for v in values)):
        raise ValueError('Gini coefficient expects non-negative values.')
    mean_val = sum(values) / len(values)
    if mean_val == 0:
        return 0.0
    n = len(values)
    abs_diff_sum = 0.0
    for xi in values:
        for xj in values:
            abs_diff_sum += abs(xi - xj)
    return abs_diff_sum / (2.0 * n * n * mean_val)

def normalize_name(name: str) -> str:
    return re.sub('[^a-z0-9]+', '', name.lower())

def sanitize_name(name: str) -> str:
    cleaned = re.sub('[^A-Za-z0-9._-]+', '_', name)
    cleaned = re.sub('_+', '_', cleaned).strip('_')
    return cleaned or 'tokenizer'

def sort_ids(ids: Iterable[str]) -> List[str]:

    def key_fn(x: str) -> Tuple[int, Any]:
        try:
            return (0, int(x))
        except Exception:
            return (1, x)
    return sorted(ids, key=key_fn)

def _segment_japanese(text: str) -> List[str]:
    from fugashi import Tagger
    tagger = Tagger()
    return [w.surface for w in tagger(text) if w.surface.strip()]

def _segment_thai(text: str) -> List[str]:
    from pythainlp.tokenize import word_tokenize
    return [w for w in word_tokenize(text, engine='newmm') if w.strip()]

def _segment_burmese(text: str) -> List[str]:
    import pyidaungsu
    attempts = [lambda: pyidaungsu.tokenize(text), lambda: pyidaungsu.tokenize(text, form='word'), lambda: pyidaungsu.tokenize(text, 'word')]
    last_error = None
    for fn in attempts:
        try:
            result = fn()
            if isinstance(result, list):
                return [w for w in result if isinstance(w, str) and w.strip()]
            if isinstance(result, str):
                return [w for w in result.split() if w.strip()]
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f'Could not tokenize Burmese text with pyidaungsu. Last error: {last_error}')

def _segment_default(text: str) -> List[str]:
    return re.findall('\\S+', text, flags=re.UNICODE)

def segment_words(text: str, lang: str, segmentation_mode: str='auto') -> List[str]:
    if segmentation_mode == 'default':
        return _segment_default(text)
    lang_lower = lang.lower()
    try:
        if lang_lower in {'jpn', 'ja'}:
            return _segment_japanese(text)
        if lang_lower in {'tha', 'th'}:
            return _segment_thai(text)
        if lang_lower in {'mya', 'my', 'bur'}:
            return _segment_burmese(text)
    except Exception:
        pass
    return _segment_default(text)

def validate_parallel_corpora(corpora: Dict[str, List[str]]) -> None:
    lengths = {lang: len(texts) for lang, texts in corpora.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError('Parallel corpora are not aligned. Number of examples per language:\n' + '\n'.join((f'  {lang}: {n}' for lang, n in sorted(lengths.items()))))

def compute_flores_metrics(corpora: Dict[str, List[str]], tokenizer, english_lang: str='eng', show_progress: bool=True, injected_token_ids: Optional[set[int]]=None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    validate_parallel_corpora(corpora)
    injected_token_ids = injected_token_ids or set()
    num_injected_vocab_types = len(injected_token_ids)
    total_injected_token_instances = 0
    total_token_instances = 0
    injected_types_used_global: set[int] = set()
    rows: List[FloresLanguageMetrics] = []
    for lang, texts in sorted(corpora.items()):
        iterator = tqdm(texts, desc=f'FLORES data | {lang}', disable=not show_progress, leave=False)
        total_tokens = 0
        total_bytes = 0
        num_injected_token_instances = 0
        injected_types_used_lang: set[int] = set()
        for text in iterator:
            ids = _encode_ids(tokenizer, text)
            total_tokens += len(ids)
            total_bytes += utf8_num_bytes(text)
            if injected_token_ids:
                hits = [tok_id for tok_id in ids if tok_id in injected_token_ids]
                num_injected_token_instances += len(hits)
                injected_types_used_lang.update(hits)
        total_injected_token_instances += num_injected_token_instances
        total_token_instances += total_tokens
        injected_types_used_global.update(injected_types_used_lang)
        rows.append(FloresLanguageMetrics(language=lang, num_examples=len(texts), total_tokens=total_tokens, total_bytes=total_bytes, ctc=total_tokens, tpb=safe_div(total_tokens, total_bytes), token_premium_vs_english=float('nan'), ctc_token_premium_vs_english=float('nan'), num_injected_vocab_types=num_injected_vocab_types, num_injected_token_instances=num_injected_token_instances, num_injected_types_used=len(injected_types_used_lang), injected_token_share=safe_div(num_injected_token_instances, total_tokens), injected_type_utilization=safe_div(len(injected_types_used_lang), num_injected_vocab_types)))
    df = pd.DataFrame([r.__dict__ for r in rows]).sort_values('language').reset_index(drop=True)
    if english_lang not in set(df['language']):
        raise ValueError(f"English reference language '{english_lang}' is missing from the loaded FLORES+ corpora. token_premium_vs_english and max_token_premium are undefined without English.")
    eng_tpb = float(df.loc[df['language'] == english_lang, 'tpb'].iloc[0])
    eng_ctc = float(df.loc[df['language'] == english_lang, 'ctc'].iloc[0])
    df['token_premium_vs_english'] = df['tpb'].apply(lambda x: safe_div(x, eng_tpb) - 1.0)
    df['ctc_token_premium_vs_english'] = df['ctc'].apply(lambda x: safe_div(x, eng_ctc) - 1.0)
    non_english = df.loc[df['language'] != english_lang, 'token_premium_vs_english'].tolist()
    ctc_non_english = df.loc[df['language'] != english_lang, 'ctc_token_premium_vs_english'].tolist()
    max_premium = max(non_english) if non_english else float('nan')
    ctc_max_premium = max(ctc_non_english) if ctc_non_english else float('nan')
    summary = {'num_languages': float(len(df)), 'num_parallel_examples': float(df['num_examples'].iloc[0]) if not df.empty else 0.0, 'english_tpb': eng_tpb, 'english_ctc': eng_ctc, 'ctc_tokenizer_fairness_gini': gini_coefficient(df['ctc'].tolist()), 'ctc_max_token_premium': ctc_max_premium, 'tokenizer_fairness_gini': gini_coefficient(df['tpb'].tolist()), 'max_token_premium': max_premium, 'num_injected_vocab_types': float(num_injected_vocab_types), 'num_injected_token_instances_total': float(total_injected_token_instances), 'num_injected_types_used': float(len(injected_types_used_global)), 'injected_token_share': safe_div(total_injected_token_instances, total_token_instances), 'injected_type_utilization': safe_div(len(injected_types_used_global), num_injected_vocab_types)}
    return (df, summary)

def compute_fineweb_metrics(corpora: Dict[str, List[str]], tokenizer, segmentation_mode: str='auto', show_progress: bool=True, injected_token_ids: Optional[set[int]]=None) -> pd.DataFrame:
    injected_token_ids = injected_token_ids or set()
    num_injected_vocab_types = len(injected_token_ids)
    rows: List[FineWebLanguageMetrics] = []
    for lang, texts in sorted(corpora.items()):
        doc_iterator = tqdm(texts, desc=f'FineWeb data | {lang}', disable=not show_progress, leave=False)
        total_tokens = 0
        total_bytes = 0
        num_words = 0
        total_word_token_count = 0
        num_continued_words = 0
        num_injected_token_instances = 0
        injected_types_used_lang: set[int] = set()
        for text in doc_iterator:
            ids = _encode_ids(tokenizer, text)
            total_tokens += len(ids)
            total_bytes += utf8_num_bytes(text)
            if injected_token_ids:
                hits = [tok_id for tok_id in ids if tok_id in injected_token_ids]
                num_injected_token_instances += len(hits)
                injected_types_used_lang.update(hits)
            words = segment_words(text, lang=lang, segmentation_mode=segmentation_mode)
            for word in words:
                if not word.strip():
                    continue
                pieces = count_word_pieces(tokenizer, word)
                num_words += 1
                total_word_token_count += pieces
                if pieces > 1:
                    num_continued_words += 1
        rows.append(FineWebLanguageMetrics(language=lang, num_documents=len(texts), total_tokens=total_tokens, total_bytes=total_bytes, tpb=safe_div(total_tokens, total_bytes), num_words=num_words, total_word_token_count=total_word_token_count, num_continued_words=num_continued_words, subword_fertility=safe_div(total_word_token_count, num_words), proportion_continued_words=safe_div(num_continued_words, num_words), num_injected_vocab_types=num_injected_vocab_types, num_injected_token_instances=num_injected_token_instances, num_injected_types_used=len(injected_types_used_lang), injected_token_share=safe_div(num_injected_token_instances, total_tokens), injected_type_utilization=safe_div(len(injected_types_used_lang), num_injected_vocab_types)))
    return pd.DataFrame([r.__dict__ for r in rows]).sort_values('language').reset_index(drop=True)

def iter_jsonl_texts(data_file: Path, text_field: str='text', max_docs_per_language: Optional[int]=None) -> Iterable[str]:
    with data_file.open('r', encoding='utf-8') as f:
        num_yielded = 0
        for line in f:
            if max_docs_per_language is not None and num_yielded >= max_docs_per_language:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get(text_field)
            if isinstance(text, str) and text.strip():
                yield text
                num_yielded += 1

def compute_fineweb_summary(per_lang_df: pd.DataFrame) -> Dict[str, float]:
    summary = {'num_languages': float(len(per_lang_df))}
    if 'num_documents' in per_lang_df.columns:
        summary['num_documents_total'] = float(per_lang_df['num_documents'].sum())
    if 'tpb' in per_lang_df.columns:
        summary['fineweb_tpb_gini'] = gini_coefficient(per_lang_df['tpb'].dropna().tolist())
    if 'subword_fertility' in per_lang_df.columns:
        summary['fineweb_subword_fertility_gini'] = gini_coefficient(per_lang_df['subword_fertility'].dropna().tolist())
    if 'proportion_continued_words' in per_lang_df.columns:
        summary['fineweb_proportion_continued_words_gini'] = gini_coefficient(per_lang_df['proportion_continued_words'].dropna().tolist())
    return summary

def compute_fineweb_metrics_from_files(language_files: Dict[str, Path], tokenizer, segmentation_mode: str='auto', text_field: str='text', max_docs_per_language: Optional[int]=None, show_progress: bool=True, injected_token_ids: Optional[set[int]]=None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    injected_token_ids = injected_token_ids or set()
    num_injected_vocab_types = len(injected_token_ids)
    total_injected_token_instances = 0
    total_token_instances = 0
    injected_types_used_global: set[int] = set()
    rows: List[FineWebLanguageMetrics] = []
    for lang, data_file in sorted(language_files.items()):
        doc_iterator = tqdm(iter_jsonl_texts(data_file, text_field=text_field, max_docs_per_language=max_docs_per_language), desc=f'FineWeb data | {lang}', disable=not show_progress, leave=False)
        num_documents = 0
        total_tokens = 0
        total_bytes = 0
        num_words = 0
        total_word_token_count = 0
        num_continued_words = 0
        num_injected_token_instances = 0
        injected_types_used_lang: set[int] = set()
        for text in doc_iterator:
            num_documents += 1
            ids = _encode_ids(tokenizer, text)
            total_tokens += len(ids)
            total_bytes += utf8_num_bytes(text)
            if injected_token_ids:
                hits = [tok_id for tok_id in ids if tok_id in injected_token_ids]
                num_injected_token_instances += len(hits)
                injected_types_used_lang.update(hits)
            words = segment_words(text, lang=lang, segmentation_mode=segmentation_mode)
            for word in words:
                if not word.strip():
                    continue
                pieces = count_word_pieces(tokenizer, word)
                num_words += 1
                total_word_token_count += pieces
                if pieces > 1:
                    num_continued_words += 1
        if num_documents == 0:
            raise ValueError(f"FineWeb file for language '{lang}' produced zero valid texts: {data_file}")
        total_injected_token_instances += num_injected_token_instances
        total_token_instances += total_tokens
        injected_types_used_global.update(injected_types_used_lang)
        rows.append(FineWebLanguageMetrics(language=lang, num_documents=num_documents, total_tokens=total_tokens, total_bytes=total_bytes, tpb=safe_div(total_tokens, total_bytes), num_words=num_words, total_word_token_count=total_word_token_count, num_continued_words=num_continued_words, subword_fertility=safe_div(total_word_token_count, num_words), proportion_continued_words=safe_div(num_continued_words, num_words), num_injected_vocab_types=num_injected_vocab_types, num_injected_token_instances=num_injected_token_instances, num_injected_types_used=len(injected_types_used_lang), injected_token_share=safe_div(num_injected_token_instances, total_tokens), injected_type_utilization=safe_div(len(injected_types_used_lang), num_injected_vocab_types)))
    df = pd.DataFrame([r.__dict__ for r in rows]).sort_values('language').reset_index(drop=True)
    summary = {'num_injected_vocab_types': float(num_injected_vocab_types), 'num_injected_token_instances_total': float(total_injected_token_instances), 'num_injected_types_used': float(len(injected_types_used_global)), 'injected_token_share': safe_div(total_injected_token_instances, total_token_instances), 'injected_type_utilization': safe_div(len(injected_types_used_global), num_injected_vocab_types)}
    return (df, summary)

def build_language_metadata(catalog_rows: List[Dict[str, Any]]) -> pd.DataFrame:
    records = []
    for row in catalog_rows:
        family_path = str(row.get('family_path', '')).strip()
        family_root = family_path.split('>')[0].strip() if family_path else ''
        scripts = row.get('scripts', []) or []
        records.append({'iso3': row['iso3'], 'language_name': row.get('name', ''), 'resource_class': row.get('resources', ''), 'scripts': ';'.join(scripts), 'family': family_root, 'family_path': family_path})
    return pd.DataFrame(records)

def resolve_language_dir(root: Path, language_name: str, aliases: Optional[List[str]]=None) -> Optional[Path]:
    aliases = aliases or []
    if not root.exists():
        return None
    dir_map = {p.name: p for p in root.iterdir() if p.is_dir()}
    direct_candidates = [language_name, language_name.replace(' ', '_'), language_name.replace('_', ' ')]
    for alias in aliases:
        direct_candidates.extend([alias, alias.replace(' ', '_'), alias.replace('_', ' ')])
    for cand in direct_candidates:
        if cand in dir_map:
            return dir_map[cand]
    norm_map: Dict[str, List[Path]] = {}
    for name, path in dir_map.items():
        norm_map.setdefault(normalize_name(name), []).append(path)
    for cand in direct_candidates:
        hits = norm_map.get(normalize_name(cand), [])
        if len(hits) == 1:
            return hits[0]
    return None

def load_flores_plus_corpora(flores_root: Path, catalog_rows: List[Dict[str, Any]], text_field: str='text', id_field: str='id', show_progress: bool=True) -> Tuple[Dict[str, List[str]], pd.DataFrame, pd.DataFrame]:
    if not flores_root.exists():
        raise FileNotFoundError(f'FLORES+ directory not found: {flores_root}')
    loaded_maps: Dict[str, Dict[str, str]] = {}
    loaded_catalog_rows: List[Dict[str, Any]] = []
    load_report: List[Dict[str, Any]] = []
    lang_iter = tqdm(sorted(catalog_rows, key=lambda x: x['iso3']), desc='Load languages', disable=not show_progress)
    for row in lang_iter:
        iso3 = row['iso3']
        language_name = row.get('name', iso3)
        aliases = row.get('aliases', []) or []
        lang_dir = resolve_language_dir(flores_root, language_name, aliases=aliases)
        if lang_dir is None:
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'missing_dir', 'num_texts': 0, 'source_file': ''})
            continue
        json_files = sorted(lang_dir.glob('*.json'))
        if not json_files:
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'missing_json', 'num_texts': 0, 'source_file': str(lang_dir.relative_to(flores_root))})
            continue
        preferred = [p for p in json_files if p.name.endswith('_data.json')]
        source_file = preferred[0] if preferred else json_files[0]
        try:
            data = json.loads(source_file.read_text(encoding='utf-8'))
        except Exception as exc:
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': f'json_error:{type(exc).__name__}', 'num_texts': 0, 'source_file': str(source_file.relative_to(flores_root))})
            continue
        if not isinstance(data, list):
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'invalid_json_structure', 'num_texts': 0, 'source_file': str(source_file.relative_to(flores_root))})
            continue
        id_to_text: Dict[str, str] = {}
        for idx, sample in enumerate(data):
            if not isinstance(sample, dict):
                continue
            text = sample.get(text_field)
            if not isinstance(text, str) or not text.strip():
                continue
            sample_id = sample.get(id_field, idx)
            id_to_text[str(sample_id)] = text
        if not id_to_text:
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'no_text', 'num_texts': 0, 'source_file': str(source_file.relative_to(flores_root))})
            continue
        loaded_maps[iso3] = id_to_text
        loaded_catalog_rows.append(row)
        load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'loaded', 'num_texts': len(id_to_text), 'source_file': str(source_file.relative_to(flores_root))})
    if not loaded_maps:
        raise RuntimeError('No FLORES+ languages were loaded.')
    common_ids: Optional[set] = None
    for id_map in loaded_maps.values():
        ids = set(id_map.keys())
        common_ids = ids if common_ids is None else common_ids.intersection(ids)
    common_ids = common_ids or set()
    if not common_ids:
        raise RuntimeError('Loaded FLORES+ languages have no shared sample ids for alignment.')
    ordered_ids = sort_ids(common_ids)
    corpora = {iso3: [id_map[sample_id] for sample_id in ordered_ids] for iso3, id_map in sorted(loaded_maps.items())}
    metadata_df = build_language_metadata(loaded_catalog_rows)
    report_df = pd.DataFrame(load_report).sort_values(['status', 'iso3']).reset_index(drop=True)
    return (corpora, metadata_df, report_df)

def load_fineweb_corpora(fineweb_root: Path, catalog_rows: List[Dict[str, Any]], excluded_iso3: set, max_docs_per_language: Optional[int]=None, text_field: str='text', show_progress: bool=True) -> Tuple[Dict[str, Path], pd.DataFrame, pd.DataFrame]:
    if not fineweb_root.exists():
        raise FileNotFoundError(f'FineWeb directory not found: {fineweb_root}')
    language_files: Dict[str, Path] = {}
    loaded_catalog_rows: List[Dict[str, Any]] = []
    load_report: List[Dict[str, Any]] = []
    lang_iter = tqdm(sorted(catalog_rows, key=lambda x: x['iso3']), desc='Index FineWeb languages', disable=not show_progress)
    for row in lang_iter:
        iso3 = row['iso3']
        language_name = row.get('name', iso3)
        aliases = row.get('aliases', []) or []
        if iso3 in excluded_iso3:
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'excluded', 'num_texts': 0, 'source_file': ''})
            continue
        lang_dir = resolve_language_dir(fineweb_root, language_name, aliases=aliases)
        if lang_dir is None:
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'missing_dir', 'num_texts': 0, 'source_file': ''})
            continue
        data_file = lang_dir / 'train' / 'data.jsonl'
        if not data_file.exists():
            load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'missing_data_jsonl', 'num_texts': 0, 'source_file': str(data_file.relative_to(fineweb_root))})
            continue
        language_files[iso3] = data_file
        loaded_catalog_rows.append(row)
        load_report.append({'iso3': iso3, 'language_name': language_name, 'status': 'indexed', 'num_texts': max_docs_per_language if max_docs_per_language is not None else None, 'source_file': str(data_file.relative_to(fineweb_root))})
    if not language_files:
        raise RuntimeError('No FineWeb languages were indexed.')
    metadata_df = build_language_metadata(loaded_catalog_rows)
    report_df = pd.DataFrame(load_report).sort_values(['status', 'iso3']).reset_index(drop=True)
    return (language_files, metadata_df, report_df)

def discover_custom_tokenizers(models_dir: Path) -> List[TokenizerSpec]:
    if not models_dir.exists():
        return []
    specs: List[TokenizerSpec] = []
    for child in sorted((p for p in models_dir.iterdir() if p.is_dir())):
        has_tokenizer = any(((child / fname).exists() for fname in ['tokenizer.json', 'tokenizer.model', 'tokenizer_config.json']))
        if not has_tokenizer:
            continue
        label = child.name
        base_model = label
        variant = 'custom'
        if '__plus_' in label:
            left, right = label.split('__plus_', 1)
            base_model = left.replace('__', '/')
            variant = right
        specs.append(TokenizerSpec(tokenizer_id=str(child.resolve()), tokenizer_label=label, tokenizer_source='custom', base_model=base_model, variant=variant))
    return specs

def result_tokenizer_id(spec: TokenizerSpec) -> str:
    return spec.tokenizer_id if spec.tokenizer_source == 'hf' else spec.tokenizer_label

def dedupe_tokenizer_specs(specs: List[TokenizerSpec]) -> List[TokenizerSpec]:
    seen = set()
    out = []
    for spec in specs:
        key = spec.tokenizer_id
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out

def build_tokenizer_specs(args: argparse.Namespace) -> List[TokenizerSpec]:
    specs: List[TokenizerSpec] = []
    if args.include_hf_tokenizers:
        hf_list = [x.strip() for x in args.tokenizers.split(',') if x.strip()]
        for hf_id in hf_list:
            specs.append(TokenizerSpec(tokenizer_id=hf_id, tokenizer_label=hf_id, tokenizer_source='hf', base_model=hf_id, variant='base'))
    if args.include_custom_tokenizers:
        specs.extend(discover_custom_tokenizers(Path(args.models_dir)))
    specs = dedupe_tokenizer_specs(specs)
    if not specs:
        raise RuntimeError('No tokenizers to evaluate. Enable HF/custom tokenizers or provide valid paths.')
    return specs

def aggregate_group(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols)
    grouped = df.groupby(group_cols, dropna=False)
    out = grouped.size().reset_index(name='num_rows')
    if 'iso3' in df.columns:
        out['num_languages'] = grouped['iso3'].nunique().values
    sum_cols = ['total_tokens', 'total_bytes', 'num_examples', 'num_documents', 'num_words', 'total_word_token_count', 'num_continued_words', 'num_injected_token_instances']
    present_sum_cols = [c for c in sum_cols if c in df.columns]
    if present_sum_cols:
        sums = grouped[present_sum_cols].sum(min_count=1).reset_index()
        out = out.merge(sums, on=group_cols, how='left')
    mean_cols = ['ctc', 'tpb', 'token_premium_vs_english', 'ctc_token_premium_vs_english', 'subword_fertility', 'proportion_continued_words', 'injected_token_share', 'injected_type_utilization']
    for col in mean_cols:
        if col in df.columns:
            out[f'{col}_mean'] = grouped[col].mean().values
    if 'total_tokens' in out.columns and 'total_bytes' in out.columns:
        out['tpb_weighted'] = out['total_tokens'] / out['total_bytes']
    if 'total_word_token_count' in out.columns and 'num_words' in out.columns:
        out['subword_fertility_weighted'] = out['total_word_token_count'] / out['num_words']
    if 'num_continued_words' in out.columns and 'num_words' in out.columns:
        out['proportion_continued_words_weighted'] = out['num_continued_words'] / out['num_words']
    if 'num_injected_token_instances' in out.columns and 'total_tokens' in out.columns:
        out['injected_token_share_weighted'] = out['num_injected_token_instances'] / out['total_tokens']
    return out.sort_values(group_cols).reset_index(drop=True)

def merge_with_metadata(df: pd.DataFrame, metadata_df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.rename(columns={'language': 'iso3'}).copy()
    out = out.merge(metadata_df, on='iso3', how='left')
    return out

def attach_flores_group_premium_columns(grouped_df: pd.DataFrame, group_cols: List[str], per_lang_df: pd.DataFrame, tokenizer_summary_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if grouped_df.empty or tokenizer_summary_df is None or tokenizer_summary_df.empty or ('english_tpb' not in tokenizer_summary_df.columns):
        return grouped_df
    tokenizer_cols = ['tokenizer_label', 'tokenizer_source', 'base_model', 'variant']
    english_cols = tokenizer_cols + ['english_tpb']
    english_map = tokenizer_summary_df[english_cols].drop_duplicates()
    grouped_df = grouped_df.merge(english_map, on=tokenizer_cols, how='left')
    if 'tpb_weighted' in grouped_df.columns:
        grouped_df['token_premium_vs_english_weighted_including_english'] = grouped_df['tpb_weighted'] / grouped_df['english_tpb'] - 1.0
    if 'iso3' in per_lang_df.columns:
        non_english_df = per_lang_df[per_lang_df['iso3'] != 'eng'].copy()
        if not non_english_df.empty:
            non_eng_grouped = aggregate_group(non_english_df, group_cols)
            rename_map = {'num_languages': 'num_languages_non_english', 'ctc_mean': 'ctc_mean_non_english', 'tpb_mean': 'tpb_mean_non_english', 'token_premium_vs_english_mean': 'token_premium_vs_english_mean_non_english', 'ctc_token_premium_vs_english_mean': 'ctc_token_premium_vs_english_mean_non_english', 'tpb_weighted': 'tpb_weighted_non_english'}
            keep_cols = [c for c in list(rename_map.keys()) if c in non_eng_grouped.columns]
            non_eng_grouped = non_eng_grouped[group_cols + keep_cols].rename(columns=rename_map)
            grouped_df = grouped_df.merge(non_eng_grouped, on=group_cols, how='left')
            if 'tpb_weighted_non_english' in grouped_df.columns:
                grouped_df['token_premium_vs_english_weighted_non_english'] = grouped_df['tpb_weighted_non_english'] / grouped_df['english_tpb'] - 1.0
    return grouped_df

def write_dataset_outputs(dataset_name: str, dataset_dir: Path, per_lang_df: pd.DataFrame, tokenizer_summary_df: Optional[pd.DataFrame]=None) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    per_lang_path = dataset_dir / 'per_language_metrics.csv'
    per_lang_df.to_csv(per_lang_path, index=False)
    tokenizer_cols = ['tokenizer_label', 'tokenizer_source', 'base_model', 'variant']
    has_token_premium = 'token_premium_vs_english' in per_lang_df.columns
    language_group_cols = tokenizer_cols + ['iso3', 'language_name']
    resource_group_cols = tokenizer_cols + ['resource_class']
    script_group_cols = tokenizer_cols + ['script']
    family_group_cols = tokenizer_cols + ['family']
    grouped_language = aggregate_group(per_lang_df, language_group_cols)
    if has_token_premium:
        grouped_language = attach_flores_group_premium_columns(grouped_language, language_group_cols, per_lang_df, tokenizer_summary_df)
    if has_token_premium and tokenizer_summary_df is not None and (not grouped_language.empty):
        grouped_language = grouped_language.rename(columns={'token_premium_vs_english_mean': 'token_premium_vs_english_mean_including_english'})
    grouped_language.to_csv(dataset_dir / 'grouped_by_language.csv', index=False)
    grouped_resource = aggregate_group(per_lang_df, resource_group_cols)
    if has_token_premium:
        grouped_resource = attach_flores_group_premium_columns(grouped_resource, resource_group_cols, per_lang_df, tokenizer_summary_df)
    if has_token_premium and tokenizer_summary_df is not None and (not grouped_resource.empty):
        grouped_resource = grouped_resource.rename(columns={'token_premium_vs_english_mean': 'token_premium_vs_english_mean_including_english'})
    grouped_resource.to_csv(dataset_dir / 'grouped_by_resource_class.csv', index=False)
    script_df = per_lang_df.copy()
    script_df['script'] = script_df['scripts'].fillna('').astype(str).str.split(';')
    script_df = script_df.explode('script')
    script_df['script'] = script_df['script'].fillna('').astype(str).str.strip()
    script_df = script_df[script_df['script'] != '']
    grouped_script = aggregate_group(script_df, script_group_cols)
    if has_token_premium:
        grouped_script = attach_flores_group_premium_columns(grouped_script, script_group_cols, script_df, tokenizer_summary_df)
    if has_token_premium and tokenizer_summary_df is not None and (not grouped_script.empty):
        grouped_script = grouped_script.rename(columns={'token_premium_vs_english_mean': 'token_premium_vs_english_mean_including_english'})
    grouped_script.to_csv(dataset_dir / 'grouped_by_script.csv', index=False)
    grouped_family = aggregate_group(per_lang_df, family_group_cols)
    if has_token_premium:
        grouped_family = attach_flores_group_premium_columns(grouped_family, family_group_cols, per_lang_df, tokenizer_summary_df)
    if has_token_premium and tokenizer_summary_df is not None and (not grouped_family.empty):
        grouped_family = grouped_family.rename(columns={'token_premium_vs_english_mean': 'token_premium_vs_english_mean_including_english'})
    grouped_family.to_csv(dataset_dir / 'grouped_by_family.csv', index=False)
    summary_by_tokenizer = aggregate_group(per_lang_df, tokenizer_cols)
    if has_token_premium:
        summary_by_tokenizer = attach_flores_group_premium_columns(summary_by_tokenizer, tokenizer_cols, per_lang_df, tokenizer_summary_df)
    if has_token_premium and tokenizer_summary_df is not None and (not summary_by_tokenizer.empty):
        summary_by_tokenizer = summary_by_tokenizer.rename(columns={'token_premium_vs_english_mean': 'token_premium_vs_english_mean_including_english'})
    summary_metrics_path = dataset_dir / 'summary_metrics_by_tokenizer.csv'
    if tokenizer_summary_df is not None and (not tokenizer_summary_df.empty):
        tokenizer_summary_df = tokenizer_summary_df.copy()
        tokenizer_summary_df.to_csv(summary_metrics_path, index=False)
        summary_merge_df = tokenizer_summary_df.drop(columns=[c for c in ['dataset', 'tokenizer_id'] if c in tokenizer_summary_df.columns])
        overlapping_cols = [c for c in summary_merge_df.columns if c not in tokenizer_cols and c in summary_by_tokenizer.columns]
        if overlapping_cols:
            summary_merge_df = summary_merge_df.drop(columns=overlapping_cols)
        summary_by_tokenizer = summary_by_tokenizer.merge(summary_merge_df, on=tokenizer_cols, how='left')
        if has_token_premium and 'tpb_weighted' in summary_by_tokenizer.columns and ('english_tpb' in summary_by_tokenizer.columns) and ('token_premium_vs_english_weighted_including_english' not in summary_by_tokenizer.columns):
            summary_by_tokenizer['token_premium_vs_english_weighted_including_english'] = summary_by_tokenizer['tpb_weighted'] / summary_by_tokenizer['english_tpb'] - 1.0
    summary_by_tokenizer_path = dataset_dir / 'summary_by_tokenizer.csv'
    summary_by_tokenizer.to_csv(summary_by_tokenizer_path, index=False)
    print(f'[{dataset_name}] Saved:')
    print(f'  {per_lang_path}')
    print(f"  {dataset_dir / 'grouped_by_language.csv'}")
    print(f"  {dataset_dir / 'grouped_by_resource_class.csv'}")
    print(f"  {dataset_dir / 'grouped_by_script.csv'}")
    print(f"  {dataset_dir / 'grouped_by_family.csv'}")
    print(f'  {summary_by_tokenizer_path}')
    if tokenizer_summary_df is not None and (not tokenizer_summary_df.empty):
        print(f'  {summary_metrics_path}')

def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    release_root = script_dir.parent
    parser = argparse.ArgumentParser(description='Batch evaluate tokenizers on FLORES+ and FineWeb.')
    parser.add_argument('--datasets', type=str, default='flores,fineweb', help='Comma-separated datasets to run: flores,fineweb')
    parser.add_argument('--flores_dir', type=str, default=str(release_root / 'data' / 'flores_plus'), help='Path to FLORES+ merged folder containing language subfolders.')
    parser.add_argument('--fineweb_dir', type=str, default=str(release_root / 'data' / 'fineweb2'), help='Path to FineWeb root containing {Language}/train/data.jsonl.')
    parser.add_argument('--models_dir', type=str, default=str(release_root / 'outputs' / 'LIFT_injection'), help='Path to custom tokenizer/model directories.')
    parser.add_argument('--output_dir', type=str, default=str(release_root / 'outputs' / 'LIFT_tokenizer_evaluation'), help='Output root; subfolders FLORES+ and FineWeb will be created.')
    parser.add_argument('--tokenizers', type=str, default=','.join(DEFAULT_HF_TOKENIZERS), help='Comma-separated HF tokenizer ids to include.')
    parser.add_argument('--include_hf_tokenizers', action='store_true', default=True, help='Include HF tokenizers from --tokenizers.')
    parser.add_argument('--no_include_hf_tokenizers', action='store_false', dest='include_hf_tokenizers', help='Disable HF tokenizer evaluation.')
    parser.add_argument('--include_custom_tokenizers', action='store_true', default=True, help='Include custom tokenizers discovered under --models_dir.')
    parser.add_argument('--no_include_custom_tokenizers', action='store_false', dest='include_custom_tokenizers', help='Disable custom tokenizer evaluation.')
    parser.add_argument('--text_column', type=str, default='text', help='Text field for JSON/JSONL reading.')
    parser.add_argument('--max_docs_per_language', type=int, default=None, help='Optional cap per language for FineWeb docs (for faster experiments).')
    parser.add_argument('--english_lang', type=str, default='eng', help='Reference language for FLORES token premium. Must be present in FLORES+ data.')
    parser.add_argument('--segmentation_mode', type=str, default='auto', choices=['auto', 'default'], help='Word segmentation mode for FineWeb SF/PCW.')
    parser.add_argument('--use_fast', action='store_true', default=True, help='Use fast tokenizer if available.')
    parser.add_argument('--no_use_fast', action='store_false', dest='use_fast', help='Force slow tokenizer.')
    parser.add_argument('--trust_remote_code', action='store_true', help='Enable trust_remote_code when loading tokenizers.')
    parser.add_argument('--hf_token', type=str, default=None, help='Optional Hugging Face token.')
    parser.add_argument('--local_files_only', action='store_true', default=False, help='Load tokenizers only from local cache/files.')
    parser.add_argument('--no_local_files_only', action='store_false', dest='local_files_only', help='Allow Hugging Face remote resolution for uncached tokenizers.')
    parser.add_argument('--no_progress', action='store_true', help='Disable progress bars.')
    parser.add_argument('--subprocess_per_tokenizer', action='store_true', default=True, help='Run each tokenizer evaluation in a fresh subprocess (default: enabled).')
    parser.add_argument('--no_subprocess_per_tokenizer', action='store_false', dest='subprocess_per_tokenizer', help='Evaluate all tokenizers in one process.')
    parser.add_argument('--worker_spec_json', type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--worker_output_dir', type=str, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()

def parse_requested_datasets(datasets_arg: str) -> set[str]:
    requested_datasets = {x.strip().lower() for x in datasets_arg.split(',') if x.strip()}
    valid_datasets = {'flores', 'fineweb'}
    unknown = requested_datasets - valid_datasets
    if unknown:
        raise ValueError(f'Unknown datasets in --datasets: {sorted(unknown)}')
    return requested_datasets

def load_requested_dataset_payloads(args: argparse.Namespace, requested_datasets: set[str], show_progress: bool) -> Dict[str, Dict[str, Any]]:
    dataset_payloads: Dict[str, Dict[str, Any]] = {}
    if 'flores' in requested_datasets:
        flores_corpora, flores_metadata, flores_report = load_flores_plus_corpora(flores_root=Path(args.flores_dir), catalog_rows=FLORES_CATALOG_ROWS, text_field=args.text_column, id_field='id', show_progress=show_progress)
        dataset_payloads['flores'] = {'name': 'FLORES+', 'corpora': flores_corpora, 'metadata': flores_metadata, 'load_report': flores_report}
    if 'fineweb' in requested_datasets:
        fineweb_files, fineweb_metadata, fineweb_report = load_fineweb_corpora(fineweb_root=Path(args.fineweb_dir), catalog_rows=CATALOG_SUBSET, excluded_iso3=FINEWEB_EXCLUDE_ISO3, max_docs_per_language=args.max_docs_per_language, text_field=args.text_column, show_progress=show_progress)
        dataset_payloads['fineweb'] = {'name': 'FineWeb', 'language_files': fineweb_files, 'metadata': fineweb_metadata, 'load_report': fineweb_report}
    return dataset_payloads

def build_worker_command(args: argparse.Namespace, spec: TokenizerSpec, worker_output_dir: Path) -> List[str]:
    script_path = Path(__file__).resolve()
    cmd = [sys.executable, str(script_path), '--datasets', args.datasets, '--flores_dir', args.flores_dir, '--fineweb_dir', args.fineweb_dir, '--text_column', args.text_column, '--english_lang', args.english_lang, '--segmentation_mode', args.segmentation_mode, '--worker_spec_json', json.dumps(spec.__dict__), '--worker_output_dir', str(worker_output_dir), '--no_progress']
    if args.max_docs_per_language is not None:
        cmd.extend(['--max_docs_per_language', str(args.max_docs_per_language)])
    if args.use_fast:
        cmd.append('--use_fast')
    else:
        cmd.append('--no_use_fast')
    if args.trust_remote_code:
        cmd.append('--trust_remote_code')
    if args.hf_token is not None:
        cmd.extend(['--hf_token', args.hf_token])
    if args.local_files_only:
        cmd.append('--local_files_only')
    else:
        cmd.append('--no_local_files_only')
    return cmd

def run_worker_mode(args: argparse.Namespace) -> int:
    if not args.worker_spec_json or not args.worker_output_dir:
        raise ValueError('Worker mode requires --worker_spec_json and --worker_output_dir.')
    worker_output_dir = Path(args.worker_output_dir)
    worker_output_dir.mkdir(parents=True, exist_ok=True)
    spec = TokenizerSpec(**json.loads(args.worker_spec_json))
    requested_datasets = parse_requested_datasets(args.datasets)
    tokenizer = None
    injected_token_ids = None
    try:
        dataset_payloads = load_requested_dataset_payloads(args, requested_datasets, show_progress=False)
        tokenizer = load_tokenizer_for_analysis(tokenizer_id=spec.tokenizer_id, use_fast=args.use_fast, trust_remote_code=args.trust_remote_code, hf_token=args.hf_token, local_files_only=args.local_files_only)
        injected_token_ids = build_injected_token_id_set(spec=spec, tokenizer=tokenizer, base_vocab_cache={}, use_fast=args.use_fast, trust_remote_code=args.trust_remote_code, hf_token=args.hf_token, local_files_only=args.local_files_only)
        for dataset_key, payload in dataset_payloads.items():
            metadata_df = payload['metadata']
            if dataset_key == 'flores':
                per_lang_df, summary = compute_flores_metrics(corpora=payload['corpora'], tokenizer=tokenizer, english_lang=args.english_lang, show_progress=False, injected_token_ids=injected_token_ids)
            else:
                per_lang_df, utilization_summary = compute_fineweb_metrics_from_files(language_files=payload['language_files'], tokenizer=tokenizer, segmentation_mode=args.segmentation_mode, text_field=args.text_column, max_docs_per_language=args.max_docs_per_language, show_progress=False, injected_token_ids=injected_token_ids)
                summary = compute_fineweb_summary(per_lang_df)
                summary.update(utilization_summary)
            per_lang_df = merge_with_metadata(per_lang_df, metadata_df)
            public_id = result_tokenizer_id(spec)
            per_lang_df['tokenizer_id'] = public_id
            per_lang_df['tokenizer_label'] = spec.tokenizer_label
            per_lang_df['tokenizer_source'] = spec.tokenizer_source
            per_lang_df['base_model'] = spec.base_model
            per_lang_df['variant'] = spec.variant
            per_lang_df['dataset'] = payload['name']
            per_lang_df.to_csv(worker_output_dir / f'{dataset_key}_per_language_metrics.csv', index=False)
            tokenizer_summary_df = pd.DataFrame([{**summary, 'tokenizer_id': public_id, 'tokenizer_label': spec.tokenizer_label, 'tokenizer_source': spec.tokenizer_source, 'base_model': spec.base_model, 'variant': spec.variant, 'dataset': payload['name']}])
            tokenizer_summary_df.to_csv(worker_output_dir / f'{dataset_key}_summary_metrics_by_tokenizer.csv', index=False)
        return 0
    except Exception as exc:
        failure = {'tokenizer_id': result_tokenizer_id(spec), 'tokenizer_label': spec.tokenizer_label, 'dataset': 'all', 'error': f'worker_error: {type(exc).__name__}: {str(exc).replace(spec.tokenizer_id, result_tokenizer_id(spec))}'}
        (worker_output_dir / 'failure.json').write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding='utf-8')
        return 1
    finally:
        tokenizer = None
        injected_token_ids = None
        trim_process_memory()

def save_outputs_from_staging(output_root: Path, dataset_payloads: Dict[str, Dict[str, Any]], staging_files: Dict[str, Dict[str, Path]]) -> None:
    for dataset_key, payload in dataset_payloads.items():
        dataset_name = payload['name']
        dataset_dir = output_root / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        load_report_path = dataset_dir / 'language_loading_report.csv'
        payload['load_report'].to_csv(load_report_path, index=False)
        per_lang_stage = staging_files[dataset_key]['per_lang']
        summary_stage = staging_files[dataset_key]['summary']
        if per_lang_stage.exists() and per_lang_stage.stat().st_size > 0:
            combined_df = pd.read_csv(per_lang_stage)
            combined_summary_df = None
            if summary_stage.exists() and summary_stage.stat().st_size > 0:
                combined_summary_df = pd.read_csv(summary_stage)
            write_dataset_outputs(dataset_name, dataset_dir, combined_df, combined_summary_df)
        else:
            print(f'[{dataset_name}] No successful tokenizer evaluations; only loading report was saved.')
        print(f'[{dataset_name}] Saved loading report: {load_report_path}')
        trim_process_memory()

def run_subprocess_parent_mode(args: argparse.Namespace, requested_datasets: set[str]) -> int:
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    tokenizer_specs = build_tokenizer_specs(args)
    print(f'Tokenizers to evaluate: {len(tokenizer_specs)}')
    staging_dir = output_root / '_staging'
    workers_dir = staging_dir / 'workers'
    if workers_dir.exists():
        shutil.rmtree(workers_dir, ignore_errors=True)
    workers_dir.mkdir(parents=True, exist_ok=True)
    staging_files: Dict[str, Dict[str, Path]] = {}
    for dataset_key in requested_datasets:
        per_lang_stage = staging_dir / f'{dataset_key}_per_language_metrics.csv'
        summary_stage = staging_dir / f'{dataset_key}_summary_metrics_by_tokenizer.csv'
        if per_lang_stage.exists():
            per_lang_stage.unlink()
        if summary_stage.exists():
            summary_stage.unlink()
        staging_files[dataset_key] = {'per_lang': per_lang_stage, 'summary': summary_stage}
    failures: List[Dict[str, str]] = []
    token_iter = tqdm(tokenizer_specs, desc='Tokenizers', disable=args.no_progress)
    total_tokenizers = len(tokenizer_specs)
    for idx, spec in enumerate(token_iter, start=1):
        token_iter.set_postfix_str(spec.tokenizer_label)
        if not args.no_progress:
            print(f'[Tokenizer {idx}/{total_tokenizers}] Starting: {spec.tokenizer_label}', flush=True)
        worker_dir = workers_dir / sanitize_name(spec.tokenizer_label)
        if worker_dir.exists():
            shutil.rmtree(worker_dir, ignore_errors=True)
        worker_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_worker_command(args, spec, worker_dir)
        completed = subprocess.run(cmd, check=False)
        if completed.returncode != 0:
            failure_path = worker_dir / 'failure.json'
            if failure_path.exists():
                failures.append(json.loads(failure_path.read_text(encoding='utf-8')))
            else:
                failures.append({'tokenizer_id': result_tokenizer_id(spec), 'tokenizer_label': spec.tokenizer_label, 'dataset': 'all', 'error': f'worker_exit_code: {completed.returncode}'})
            if not args.no_progress:
                print(f'[Tokenizer {idx}/{total_tokenizers}] Failed: {spec.tokenizer_label}', flush=True)
            shutil.rmtree(worker_dir, ignore_errors=True)
            trim_process_memory()
            continue
        for dataset_key in requested_datasets:
            per_lang_path = worker_dir / f'{dataset_key}_per_language_metrics.csv'
            summary_path = worker_dir / f'{dataset_key}_summary_metrics_by_tokenizer.csv'
            if per_lang_path.exists():
                append_dataframe(pd.read_csv(per_lang_path), staging_files[dataset_key]['per_lang'])
            if summary_path.exists():
                append_dataframe(pd.read_csv(summary_path), staging_files[dataset_key]['summary'])
        if not args.no_progress:
            print(f'[Tokenizer {idx}/{total_tokenizers}] Finished: {spec.tokenizer_label}', flush=True)
        shutil.rmtree(worker_dir, ignore_errors=True)
        trim_process_memory()
    dataset_payloads = load_requested_dataset_payloads(args, requested_datasets, show_progress=False)
    if 'flores' in dataset_payloads:
        print(f"Loaded FLORES+ languages: {len(dataset_payloads['flores']['corpora'])} | aligned examples per language: {len(next(iter(dataset_payloads['flores']['corpora'].values())))}")
    if 'fineweb' in dataset_payloads:
        print(f"Indexed FineWeb languages: {len(dataset_payloads['fineweb']['language_files'])} | streaming from disk during evaluation")
    save_outputs_from_staging(output_root, dataset_payloads, staging_files)
    failures_df = pd.DataFrame(failures, columns=['tokenizer_id', 'tokenizer_label', 'dataset', 'error'])
    failures_path = output_root / 'tokenizer_evaluation_failures.csv'
    failures_df.to_csv(failures_path, index=False)
    print(f'Saved failures log: {failures_path}')
    print('Done.')
    return 0

def main() -> None:
    args = parse_args()
    if args.hf_token is None:
        args.hf_token = os.environ.get('HF_TOKEN')
    configure_runtime_environment(args.local_files_only)
    if args.worker_spec_json:
        raise SystemExit(run_worker_mode(args))
    requested_datasets = parse_requested_datasets(args.datasets)
    if args.subprocess_per_tokenizer:
        raise SystemExit(run_subprocess_parent_mode(args, requested_datasets))
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_payloads = load_requested_dataset_payloads(args, requested_datasets, show_progress=not args.no_progress)
    if 'flores' in dataset_payloads:
        flores_corpora = dataset_payloads['flores']['corpora']
        print(f'Loaded FLORES+ languages: {len(flores_corpora)} | aligned examples per language: {len(next(iter(flores_corpora.values())))}')
    if 'fineweb' in dataset_payloads:
        fineweb_files = dataset_payloads['fineweb']['language_files']
        print(f'Indexed FineWeb languages: {len(fineweb_files)} | streaming from disk during evaluation')
    tokenizer_specs = build_tokenizer_specs(args)
    print(f'Tokenizers to evaluate: {len(tokenizer_specs)}')
    staging_dir = output_root / '_staging'
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_files: Dict[str, Dict[str, Path]] = {}
    for dataset_key in dataset_payloads.keys():
        per_lang_stage = staging_dir / f'{dataset_key}_per_language_metrics.csv'
        summary_stage = staging_dir / f'{dataset_key}_summary_metrics_by_tokenizer.csv'
        if per_lang_stage.exists():
            per_lang_stage.unlink()
        if summary_stage.exists():
            summary_stage.unlink()
        staging_files[dataset_key] = {'per_lang': per_lang_stage, 'summary': summary_stage}
    base_vocab_cache: Dict[str, set[str]] = {}
    failures: List[Dict[str, str]] = []
    token_iter = tqdm(tokenizer_specs, desc='Tokenizers', disable=args.no_progress)
    for spec in token_iter:
        token_iter.set_postfix_str(spec.tokenizer_label)
        try:
            tokenizer = load_tokenizer_for_analysis(tokenizer_id=spec.tokenizer_id, use_fast=args.use_fast, trust_remote_code=args.trust_remote_code, hf_token=args.hf_token, local_files_only=args.local_files_only)
            injected_token_ids = build_injected_token_id_set(spec=spec, tokenizer=tokenizer, base_vocab_cache=base_vocab_cache, use_fast=args.use_fast, trust_remote_code=args.trust_remote_code, hf_token=args.hf_token, local_files_only=args.local_files_only)
        except Exception as exc:
            failures.append({'tokenizer_id': result_tokenizer_id(spec), 'tokenizer_label': spec.tokenizer_label, 'dataset': 'all', 'error': f'load_error: {str(exc).replace(spec.tokenizer_id, result_tokenizer_id(spec))}'})
            continue
        for dataset_key, payload in dataset_payloads.items():
            metadata_df = payload['metadata']
            per_lang_df: Optional[pd.DataFrame] = None
            tokenizer_summary_df: Optional[pd.DataFrame] = None
            try:
                if dataset_key == 'flores':
                    corpora = payload['corpora']
                    per_lang_df, summary = compute_flores_metrics(corpora=corpora, tokenizer=tokenizer, english_lang=args.english_lang, show_progress=not args.no_progress, injected_token_ids=injected_token_ids)
                    tokenizer_summary_df = pd.DataFrame([{**summary, 'tokenizer_id': result_tokenizer_id(spec), 'tokenizer_label': spec.tokenizer_label, 'tokenizer_source': spec.tokenizer_source, 'base_model': spec.base_model, 'variant': spec.variant, 'dataset': payload['name']}])
                else:
                    per_lang_df, utilization_summary = compute_fineweb_metrics_from_files(language_files=payload['language_files'], tokenizer=tokenizer, segmentation_mode=args.segmentation_mode, text_field=args.text_column, max_docs_per_language=args.max_docs_per_language, show_progress=not args.no_progress, injected_token_ids=injected_token_ids)
                    summary = compute_fineweb_summary(per_lang_df)
                    summary.update(utilization_summary)
                    tokenizer_summary_df = pd.DataFrame([{**summary, 'tokenizer_id': result_tokenizer_id(spec), 'tokenizer_label': spec.tokenizer_label, 'tokenizer_source': spec.tokenizer_source, 'base_model': spec.base_model, 'variant': spec.variant, 'dataset': payload['name']}])
                per_lang_df = merge_with_metadata(per_lang_df, metadata_df)
                per_lang_df['tokenizer_id'] = result_tokenizer_id(spec)
                per_lang_df['tokenizer_label'] = spec.tokenizer_label
                per_lang_df['tokenizer_source'] = spec.tokenizer_source
                per_lang_df['base_model'] = spec.base_model
                per_lang_df['variant'] = spec.variant
                per_lang_df['dataset'] = payload['name']
                append_dataframe(per_lang_df, staging_files[dataset_key]['per_lang'])
                if tokenizer_summary_df is not None:
                    append_dataframe(tokenizer_summary_df, staging_files[dataset_key]['summary'])
            except Exception as exc:
                failures.append({'tokenizer_id': result_tokenizer_id(spec), 'tokenizer_label': spec.tokenizer_label, 'dataset': payload['name'], 'error': f'evaluation_error: {str(exc).replace(spec.tokenizer_id, result_tokenizer_id(spec))}'})
            finally:
                per_lang_df = None
                tokenizer_summary_df = None
                trim_process_memory()
        tokenizer = None
        injected_token_ids = None
        trim_process_memory()
    save_outputs_from_staging(output_root, dataset_payloads, staging_files)
    failures_df = pd.DataFrame(failures, columns=['tokenizer_id', 'tokenizer_label', 'dataset', 'error'])
    failures_path = output_root / 'tokenizer_evaluation_failures.csv'
    failures_df.to_csv(failures_path, index=False)
    print(f'Saved failures log: {failures_path}')
    print('Done.')
if __name__ == '__main__':
    main()
