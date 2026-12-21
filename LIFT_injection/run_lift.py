#!/usr/bin/env python3
"""Select and inject learner-vocabulary tokens with LIFT."""
from __future__ import annotations
import argparse
import json
import os
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    import pulp
except ImportError as e:
    raise ImportError('This script requires PuLP for the exact maximin MILP solver.\nInstall it with: pip install pulp') from e
try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None

def progress(iterable, *, desc: str, total: Optional[int]=None, leave: bool=True):
    if _tqdm is None:
        return iterable
    return _tqdm(iterable, desc=desc, total=total, dynamic_ncols=True, leave=leave)
ISO3_LANGS = {'arb', 'ben', 'ceb', 'dan', 'deu', 'ell', 'eus', 'fas', 'fil', 'fin', 'fra', 'gle', 'guj', 'hat', 'hau', 'hin', 'hun', 'ibo', 'ind', 'ita', 'jav', 'jpn', 'kan', 'kir', 'kor', 'lit', 'mal', 'mar', 'mya', 'nld', 'nya', 'pan', 'pol', 'por', 'rus', 'sin', 'sna', 'snd', 'som', 'spa', 'srp', 'sun', 'swe', 'tam', 'tel', 'tha', 'tur', 'ukr', 'urd', 'vie', 'xho', 'yor', 'zul'}
CATALOG_ALL: List[Dict[str, Any]] = [{'iso3': 'arb', 'name': 'Arabic', 'variety': 'Standard (MSA)', 'family_path': 'Afro-Asiatic > Semitic > Central Semitic', 'scripts': ['Arab'], 'resources': 'High'}, {'iso3': 'ben', 'name': 'Bengali', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Beng'], 'resources': 'Mid'}, {'iso3': 'guj', 'name': 'Gujarati', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Gujr'], 'resources': 'Low'}, {'iso3': 'hin', 'name': 'Hindi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Deva'], 'resources': 'High'}, {'iso3': 'mar', 'name': 'Marathi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Deva'], 'resources': 'Low'}, {'iso3': 'pan', 'name': 'Punjabi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Guru'], 'resources': 'Low'}, {'iso3': 'sin', 'name': 'Sinhala', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Sinh'], 'resources': 'Low'}, {'iso3': 'snd', 'name': 'Sindhi', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Arab'], 'resources': 'Low'}, {'iso3': 'urd', 'name': 'Urdu', 'family_path': 'Indo-European > Indo-Iranian > Indo-Aryan', 'scripts': ['Arab'], 'resources': 'Mid'}, {'iso3': 'fas', 'name': 'Persian', 'variety': 'Western Persian (Farsi)', 'family_path': 'Indo-European > Indo-Iranian > Iranian', 'scripts': ['Arab'], 'resources': 'High'}, {'iso3': 'pol', 'name': 'Polish', 'family_path': 'Indo-European > Balto-Slavic > Slavic > West Slavic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'rus', 'name': 'Russian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > East Slavic', 'scripts': ['Cyrl'], 'resources': 'High'}, {'iso3': 'srp', 'name': 'Serbian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > South Slavic', 'scripts': ['Cyrl'], 'resources': 'Mid'}, {'iso3': 'ukr', 'name': 'Ukrainian', 'family_path': 'Indo-European > Balto-Slavic > Slavic > East Slavic', 'scripts': ['Cyrl'], 'resources': 'Mid'}, {'iso3': 'lit', 'name': 'Lithuanian', 'family_path': 'Indo-European > Balto-Slavic > Baltic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'dan', 'name': 'Danish', 'family_path': 'Indo-European > Germanic > North Germanic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'deu', 'name': 'German', 'family_path': 'Indo-European > Germanic > West Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'nld', 'name': 'Dutch', 'family_path': 'Indo-European > Germanic > West Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'swe', 'name': 'Swedish', 'family_path': 'Indo-European > Germanic > North Germanic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'fra', 'name': 'French', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'ita', 'name': 'Italian', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'por', 'name': 'Portuguese', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'spa', 'name': 'Spanish', 'family_path': 'Indo-European > Italic > Romance', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'ell', 'name': 'Greek', 'family_path': 'Indo-European > Hellenic', 'scripts': ['Grek'], 'resources': 'Mid'}, {'iso3': 'fin', 'name': 'Finnish', 'family_path': 'Uralic > Finnic', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'hun', 'name': 'Hungarian', 'family_path': 'Uralic > Ugric', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'jpn', 'name': 'Japanese', 'family_path': 'Japonic', 'scripts': ['Jpan'], 'resources': 'High'}, {'iso3': 'kor', 'name': 'Korean', 'family_path': 'Koreanic', 'scripts': ['Kore'], 'resources': 'Mid'}, {'iso3': 'kan', 'name': 'Kannada', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Knda'], 'resources': 'Low'}, {'iso3': 'mal', 'name': 'Malayalam', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Mlym'], 'resources': 'Low'}, {'iso3': 'tam', 'name': 'Tamil', 'family_path': 'Dravidian > South Dravidian', 'scripts': ['Taml'], 'resources': 'Mid'}, {'iso3': 'tel', 'name': 'Telugu', 'family_path': 'Dravidian > South Central Dravidian', 'scripts': ['Telu'], 'resources': 'Low'}, {'iso3': 'ceb', 'name': 'Cebuano', 'family_path': 'Austronesian > Malayo-Polynesian > Philippine', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'fil', 'name': 'Filipino', 'aliases': ['Tagalog'], 'family_path': 'Austronesian > Malayo-Polynesian > Philippine', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'ind', 'name': 'Indonesian', 'family_path': 'Austronesian > Malayo-Polynesian > Western Malayo-Polynesian', 'scripts': ['Latn'], 'resources': 'Mid'}, {'iso3': 'jav', 'name': 'Javanese', 'family_path': 'Austronesian > Malayo-Polynesian > Javanese', 'scripts': ['Java'], 'resources': 'Low'}, {'iso3': 'sun', 'name': 'Sundanese', 'family_path': 'Austronesian > Malayo-Polynesian > Sundanese', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'tha', 'name': 'Thai', 'family_path': 'Tai–Kadai > Kam–Tai > Tai', 'scripts': ['Thai'], 'resources': 'Mid'}, {'iso3': 'mya', 'name': 'Burmese', 'family_path': 'Sino-Tibetan > Lolo-Burmese > Burmese', 'scripts': ['Mymr'], 'resources': 'Low'}, {'iso3': 'kir', 'name': 'Kyrgyz', 'family_path': 'Turkic > Common Turkic > Kipchak', 'scripts': ['Cyrl'], 'resources': 'Low'}, {'iso3': 'tur', 'name': 'Turkish', 'family_path': 'Turkic > Oghuz', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'nya', 'name': 'Chichewa', 'aliases': ['Nyanja'], 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'sna', 'name': 'Shona', 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'xho', 'name': 'Xhosa', 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'zul', 'name': 'Zulu', 'family_path': 'Niger–Congo > Atlantic–Congo > Benue–Congo > Bantu', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'yor', 'name': 'Yoruba', 'family_path': 'Niger–Congo > Atlantic–Congo > Volta–Niger', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'ibo', 'name': 'Igbo', 'family_path': 'Niger–Congo > Atlantic–Congo > Volta–Niger', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'hau', 'name': 'Hausa', 'family_path': 'Afro-Asiatic > Chadic > West Chadic', 'scripts': ['Arab'], 'resources': 'Low'}, {'iso3': 'som', 'name': 'Somali', 'family_path': 'Afro-Asiatic > Cushitic > Lowland East Cushitic', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'gle', 'name': 'Irish', 'family_path': 'Indo-European > Celtic > Goidelic', 'scripts': ['Latn'], 'resources': 'Low'}, {'iso3': 'vie', 'name': 'Vietnamese', 'family_path': 'Austroasiatic > Vietic', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'eus', 'name': 'Basque', 'family_path': 'Isolate', 'scripts': ['Latn'], 'resources': 'High'}, {'iso3': 'hat', 'name': 'Haitian Creole', 'family_path': 'Creole > French-based', 'scripts': ['Latn'], 'resources': 'Low'}]
CATALOG_SUBSET = [row for row in CATALOG_ALL if row['iso3'] in ISO3_LANGS]
DEFAULT_MODEL_IDS = ['google/gemma-3-1b-pt', 'CohereLabs/aya-expanse-8b', 'Qwen/Qwen3-4B']
DEFAULT_BUDGETS = [5000, 10000, 20000, 30000]
DEFAULT_INIT_MODES = ['subword_mean']

@dataclass
class CoverageIssue:
    language_name: str
    issue: str
    path: str

@dataclass
class LanguageWordList:
    iso3: str
    name: str
    lang_key: str
    words: List[str]

@dataclass
class CandidateToken:
    token: str
    per_language_burden: Dict[str, int]
    total_burden: int
    num_languages_helped: int

@dataclass
class SelectionPlan:
    selection_id: str
    selection_mode: str
    budget_requested: int
    selected_tokens: List[CandidateToken]
    solver_status: str
    t_star: Optional[float]
    num_selected_by_solver: Optional[int]

def normalize_lang_key(language_name: str) -> str:
    s = unicodedata.normalize('NFKC', language_name.strip().lower())
    s = re.sub('[^a-z0-9]+', '_', s)
    s = re.sub('_+', '_', s).strip('_')
    return s

def model_slug(model_id: str) -> str:
    return model_id.replace('/', '__')

def load_wordlist_json(lang_dir: Path) -> List[dict]:
    json_files = sorted([p for p in lang_dir.iterdir() if p.is_file() and p.suffix.lower() == '.json'])
    if not json_files:
        raise FileNotFoundError(f'No JSON file found in: {lang_dir}')
    with json_files[0].open('r', encoding='utf-8') as f:
        return json.load(f)

def filter_single_word_entries(entries: List[dict], lang_key: str) -> List[dict]:
    out: List[dict] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        if lang_key not in e or 'english' not in e:
            continue
        if not isinstance(e[lang_key], str) or not isinstance(e['english'], str):
            continue
        if ' ' in e[lang_key].strip():
            continue
        out.append(e)
    return out

def load_filtered_language_wordlists(languages_root: Path, catalog: List[Dict[str, Any]]) -> Tuple[List[LanguageWordList], List[CoverageIssue]]:
    issues: List[CoverageIssue] = []
    language_wordlists: List[LanguageWordList] = []
    for row in catalog:
        lang_name = row['name']
        iso3 = row['iso3']
        lang_key = normalize_lang_key(lang_name)
        lang_dir = languages_root / lang_name
        if not lang_dir.exists() or not lang_dir.is_dir():
            issues.append(CoverageIssue(lang_name, 'missing_language_folder', str(lang_dir)))
            continue
        try:
            data = load_wordlist_json(lang_dir)
        except Exception as e:
            issues.append(CoverageIssue(lang_name, f'json_load_failed:{type(e).__name__}', str(lang_dir)))
            continue
        for x in data[:10]:
            if not isinstance(x, dict) or lang_key not in x or 'english' not in x:
                issues.append(CoverageIssue(lang_name, f"missing_expected_keys: expected '{lang_key}' and 'english'", str(lang_dir)))
                break
        filtered = filter_single_word_entries(data, lang_key)
        words = []
        seen = set()
        for e in filtered:
            w = e[lang_key].strip()
            if w and w not in seen:
                seen.add(w)
                words.append(w)
        language_wordlists.append(LanguageWordList(iso3=iso3, name=lang_name, lang_key=lang_key, words=words))
    language_wordlists = sorted(language_wordlists, key=lambda x: x.name.casefold())
    return (language_wordlists, issues)

def build_global_candidates_for_tokenizer(tokenizer, language_wordlists: List[LanguageWordList]) -> Tuple[List[CandidateToken], Dict[str, int], Dict[str, str]]:
    global_map: Dict[str, Dict[str, int]] = defaultdict(dict)
    language_unmet_burden: Dict[str, int] = defaultdict(int)
    iso3_to_name: Dict[str, str] = {}
    for lang in language_wordlists:
        iso3_to_name[lang.iso3] = lang.name
        for word in lang.words:
            num_pieces = len(tokenizer.tokenize(word))
            if num_pieces > 1:
                burden = num_pieces - 1
                language_unmet_burden[lang.iso3] += burden
                global_map[word][lang.iso3] = burden
    candidates: List[CandidateToken] = []
    for token in sorted(global_map.keys()):
        per_lang = global_map[token]
        candidates.append(CandidateToken(token=token, per_language_burden=per_lang, total_burden=sum(per_lang.values()), num_languages_helped=len(per_lang)))
    language_unmet_burden = {k: v for k, v in language_unmet_burden.items() if v > 0}
    return (candidates, language_unmet_burden, iso3_to_name)

def build_all_filtered_unique_words(language_wordlists: List[LanguageWordList]) -> List[str]:
    seen = set()
    out: List[str] = []
    for lang in language_wordlists:
        for w in lang.words:
            if w not in seen:
                seen.add(w)
                out.append(w)
    return out

def solve_lift_stage1_exact(candidates: List[CandidateToken], language_unmet_burden: Dict[str, int], budget: int, time_limit: int | None=None, threads: int | None=None, msg: bool=True, warm_start_selected_indices: Optional[List[int]]=None, warm_start_t: Optional[float]=None) -> Tuple[List[int], float, str]:
    if not language_unmet_burden:
        return ([], 1.0, 'NoUnmetBurden')
    if budget <= 0 or not candidates:
        return ([], 0.0, 'ZeroBudgetOrNoCandidates')
    budget = min(budget, len(candidates))
    per_lang_sparse: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for idx, cand in enumerate(candidates):
        for iso3, burden in cand.per_language_burden.items():
            if iso3 in language_unmet_burden:
                per_lang_sparse[iso3].append((idx, burden))
    prob = pulp.LpProblem('LIFT_Maximin_Stage1', pulp.LpMaximize)
    x_vars = [pulp.LpVariable(f'x_{i}', lowBound=0, upBound=1, cat='Binary') for i in range(len(candidates))]
    t_var = pulp.LpVariable('t', lowBound=0.0, upBound=1.0, cat='Continuous')
    prob += t_var
    for iso3, U_l in language_unmet_burden.items():
        prob += (pulp.lpSum((x_vars[idx] * burden for idx, burden in per_lang_sparse[iso3])) >= t_var * U_l, f'fairness_{iso3}')
    prob += (pulp.lpSum(x_vars) <= budget, 'budget')
    if warm_start_selected_indices:
        warm_idx = set(warm_start_selected_indices)
        for i, var in enumerate(x_vars):
            var.setInitialValue(1 if i in warm_idx else 0)
        if warm_start_t is not None:
            try:
                t_var.setInitialValue(float(warm_start_t))
            except Exception:
                pass
    try:
        solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, threads=threads, warmStart=bool(warm_start_selected_indices))
    except TypeError:
        solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, threads=threads)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]
    if status not in {'Optimal', 'Integer Feasible'}:
        raise RuntimeError(f'Solver did not return a usable solution. Status={status}')
    selected_indices = [i for i, x in enumerate(x_vars) if pulp.value(x) is not None and pulp.value(x) > 0.5]
    t_star = float(pulp.value(t_var)) if pulp.value(t_var) is not None else 0.0
    return (selected_indices, t_star, status)

def compute_language_results(selected_tokens: List[CandidateToken], language_unmet_burden: Dict[str, int], iso3_to_name: Dict[str, str]) -> pd.DataFrame:
    removed_by_lang = defaultdict(int)
    selected_count_by_lang = defaultdict(int)
    for cand in selected_tokens:
        for iso3, burden in cand.per_language_burden.items():
            if iso3 in language_unmet_burden:
                removed_by_lang[iso3] += burden
                selected_count_by_lang[iso3] += 1
    rows = []
    for iso3 in sorted(language_unmet_burden.keys()):
        U_l = language_unmet_burden[iso3]
        removed = removed_by_lang.get(iso3, 0)
        rel = removed / U_l if U_l > 0 else 1.0
        rows.append({'iso3': iso3, 'language': iso3_to_name.get(iso3, iso3), 'unmet_burden_U_l': U_l, 'removed_burden_I_l': removed, 'relative_burden_reduction_R_l': rel, 'selected_global_tokens_touching_language': selected_count_by_lang.get(iso3, 0)})
    return pd.DataFrame(rows).sort_values(['language', 'iso3']).reset_index(drop=True)

def sort_selected_tokens_for_saving(selected_tokens: List[CandidateToken]) -> List[CandidateToken]:
    return sorted(selected_tokens, key=lambda c: (-c.num_languages_helped, -c.total_burden, c.token))

def get_script_dir() -> Path:
    return Path(__file__).resolve().parent

def default_output_root(script_dir: Path) -> Path:
    return script_dir.parent / 'outputs' / 'LIFT_injection'

def snapshot_original_subword_ids(tokenizer, selected_token_strings: List[str]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for tok in selected_token_strings:
        ids = tokenizer.encode(tok, add_special_tokens=False)
        out[tok] = ids
    return out

def initialize_new_embeddings_from_subwords(model, tokenizer, selected_token_strings: List[str], original_subword_ids: Dict[str, List[int]], old_vocab_size: int, mode: str) -> None:
    assert mode in {'subword_mean', 'subword_sum'}
    input_emb = model.get_input_embeddings()
    input_weight = input_emb.weight.data
    output_emb = model.get_output_embeddings()
    output_weight = output_emb.weight.data if output_emb is not None else None
    for offset, tok in enumerate(selected_token_strings):
        new_id = old_vocab_size + offset
        old_ids = [i for i in original_subword_ids[tok] if i < old_vocab_size]
        if not old_ids:
            continue
        vecs = input_weight[old_ids]
        if mode == 'subword_mean':
            new_vec = vecs.mean(dim=0)
        else:
            new_vec = vecs.sum(dim=0)
        input_weight[new_id] = new_vec
        if output_weight is not None and output_weight.shape[0] == input_weight.shape[0]:
            output_weight[new_id] = new_vec.clone()

def save_artifacts(base_model_id: str, budget: int, init_mode: str, tokenizer, model, selected_tokens: List[CandidateToken], selection_mode: str, num_selected_requested: int, num_selected_by_solver: Optional[int], t_star: Optional[float], solver_status: str, language_results_df: pd.DataFrame, output_dir: Path, old_vocab_size: int, num_added: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    selected_rows = []
    for cand in selected_tokens:
        selected_rows.append({'token': cand.token, 'num_languages_helped': cand.num_languages_helped, 'total_burden': cand.total_burden, 'per_language_burden': cand.per_language_burden})
    with (output_dir / 'selected_tokens.json').open('w', encoding='utf-8') as f:
        json.dump(selected_rows, f, ensure_ascii=False, indent=2)
    with (output_dir / 'selected_tokens.txt').open('w', encoding='utf-8') as f:
        for cand in selected_tokens:
            f.write(cand.token + '\n')
    language_results_df.to_csv(output_dir / 'language_results.csv', index=False)
    metadata = {'method': 'LIFT_stage1_maximin_global_shared_vocab', 'base_model_id': base_model_id, 'selection_mode': selection_mode, 'budget_requested': budget, 'embedding_init_mode': init_mode, 'old_vocab_size': old_vocab_size, 'new_vocab_size': len(tokenizer), 'num_selected_unique_tokens': len(selected_tokens), 'num_selected_requested_before_tokenizer_api': num_selected_requested, 'num_selected_by_solver': num_selected_by_solver, 'num_added_by_tokenizer_api': num_added, 't_star': t_star, 'solver_status': solver_status}
    with (output_dir / 'run_metadata.json').open('w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

def expand_one_model(model_id: str, budgets: List[int], init_modes: List[str], language_wordlists: List[LanguageWordList], output_root: Path, hf_token: str | None, use_fast: bool, solver_time_limit: int | None, solver_threads: int | None, solver_msg: bool, torch_dtype: str, trust_remote_code: bool, selection_mode: str, milp_warm_start: bool) -> None:
    print('=' * 100)
    print(f'Processing model: {model_id}')
    base_tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=use_fast, token=hf_token, trust_remote_code=trust_remote_code)
    candidates, language_unmet_burden, iso3_to_name = build_global_candidates_for_tokenizer(tokenizer=base_tokenizer, language_wordlists=language_wordlists)
    print(f'  Unique global candidate tokens (|T(w)|>1): {len(candidates)}')
    print(f'  Languages with non-zero unmet burden: {len(language_unmet_burden)}')
    selection_plans: List[SelectionPlan] = []
    if selection_mode == 'milp':
        milp_candidates = candidates
        solve_budgets = sorted(set((int(b) for b in budgets)))
        if list(solve_budgets) != list(budgets):
            print(f'  MILP warm-start order uses ascending unique budgets: {solve_budgets}')
        prev_selected_indices: Optional[List[int]] = None
        prev_t_star: Optional[float] = None
        for budget in solve_budgets:
            print(f'  Solving budget B={budget} ...')
            selected_indices, t_star, status = solve_lift_stage1_exact(candidates=milp_candidates, language_unmet_burden=language_unmet_burden, budget=budget, time_limit=solver_time_limit, threads=solver_threads, msg=solver_msg, warm_start_selected_indices=prev_selected_indices if milp_warm_start else None, warm_start_t=prev_t_star if milp_warm_start else None)
            selected_tokens = sort_selected_tokens_for_saving([milp_candidates[i] for i in selected_indices])
            selection_plans.append(SelectionPlan(selection_id=str(budget), selection_mode='milp', budget_requested=budget, selected_tokens=selected_tokens, solver_status=status, t_star=t_star, num_selected_by_solver=len(selected_tokens)))
            if milp_warm_start:
                prev_selected_indices = selected_indices
                prev_t_star = t_star
    elif selection_mode == 'greedy':
        if budgets:
            print('  Note: --budgets is ignored in greedy mode.')
        all_filtered_words = build_all_filtered_unique_words(language_wordlists)
        vocab = base_tokenizer.get_vocab()
        vocab_tokens = set(vocab.keys())
        selected_token_strings = [w for w in all_filtered_words if w not in vocab_tokens]
        candidate_by_token = {c.token: c for c in candidates}
        selected_tokens_raw: List[CandidateToken] = []
        for tok in selected_token_strings:
            cand = candidate_by_token.get(tok)
            if cand is None:
                cand = CandidateToken(token=tok, per_language_burden={}, total_burden=0, num_languages_helped=0)
            selected_tokens_raw.append(cand)
        selected_tokens = sort_selected_tokens_for_saving(selected_tokens_raw)
        print(f'  Greedy mode: all filtered single-word types not in vocab: {len(selected_tokens)} / {len(all_filtered_words)}')
        selection_plans.append(SelectionPlan(selection_id='all', selection_mode='greedy', budget_requested=len(selected_tokens), selected_tokens=selected_tokens, solver_status='GreedyAllFilteredWords', t_star=None, num_selected_by_solver=None))
    else:
        raise ValueError(f'Unsupported selection_mode={selection_mode}')
    run_tasks: List[Tuple[SelectionPlan, str]] = [(plan, init_mode) for plan in selection_plans for init_mode in init_modes]
    for plan, init_mode in progress(run_tasks, desc=f'Runs [{model_slug(model_id)}]', total=len(run_tasks), leave=False):
        selected_token_strings = [c.token for c in plan.selected_tokens]
        original_subword_ids = snapshot_original_subword_ids(base_tokenizer, selected_token_strings)
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=use_fast, token=hf_token, trust_remote_code=trust_remote_code)
        dtype_arg = 'auto' if torch_dtype == 'auto' else getattr(torch, torch_dtype)
        model = AutoModelForCausalLM.from_pretrained(model_id, token=hf_token, torch_dtype=dtype_arg, low_cpu_mem_usage=True, trust_remote_code=trust_remote_code)
        old_vocab_size = len(tokenizer)
        num_added = tokenizer.add_tokens(selected_token_strings, special_tokens=False)
        actually_added_token_strings: List[str] = [tok for tok in selected_token_strings if tokenizer.convert_tokens_to_ids(tok) >= old_vocab_size]
        selected_by_token = {c.token: c for c in plan.selected_tokens}
        realized_selected_tokens = [selected_by_token[tok] for tok in actually_added_token_strings]
        realized_lang_df = compute_language_results(selected_tokens=realized_selected_tokens, language_unmet_burden=language_unmet_burden, iso3_to_name=iso3_to_name)
        if init_mode == 'hf_mean':
            model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
        else:
            model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        if init_mode in {'subword_mean', 'subword_sum'} and num_added > 0:
            initialize_new_embeddings_from_subwords(model=model, tokenizer=tokenizer, selected_token_strings=actually_added_token_strings, original_subword_ids=original_subword_ids, old_vocab_size=old_vocab_size, mode=init_mode)
        if plan.selection_mode == 'greedy':
            output_dir = output_root / f'{model_slug(model_id)}__plus_greedy_all__{init_mode}'
        else:
            output_dir = output_root / f'{model_slug(model_id)}__plus_{plan.selection_mode}_{plan.selection_id}__{init_mode}'
        save_artifacts(base_model_id=model_id, budget=plan.budget_requested, init_mode=init_mode, tokenizer=tokenizer, model=model, selected_tokens=realized_selected_tokens, selection_mode=plan.selection_mode, num_selected_requested=len(plan.selected_tokens), num_selected_by_solver=plan.num_selected_by_solver, t_star=plan.t_star, solver_status=plan.solver_status, language_results_df=realized_lang_df, output_dir=output_dir, old_vocab_size=old_vocab_size, num_added=num_added)
        t_star_text = 'N/A' if plan.t_star is None else f'{plan.t_star:.6f}'
        print(f'      Saved tokenizer+model to: {output_dir.resolve()} | selected={len(plan.selected_tokens)} | actually_added={num_added} | init_mode={init_mode} | selection={plan.selection_id} | t*={t_star_text}')
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='LIFT tokenizer/model expansion and saving.')
    parser.add_argument('--languages_root', type=str, default=str(Path(__file__).resolve().parents[1] / 'LexCore'), help='Root directory containing one folder per language.')
    parser.add_argument('--models', nargs='+', default=DEFAULT_MODEL_IDS, help='HF model ids to process.')
    parser.add_argument('--iso3_subset', nargs='+', default=None, help='Optional ISO3 subset used to filter the built-in language catalog. Example: --iso3_subset arb ben mya fra deu hin ind ita jpn kor por yor')
    parser.add_argument('--output_root', type=str, default=None, help='Optional directory where expanded checkpoints will be written. Defaults to outputs/LIFT_injection in the release directory.')
    parser.add_argument('--budgets', nargs='+', type=int, default=DEFAULT_BUDGETS, help='Vocabulary expansion budgets.')
    parser.add_argument('--init_modes', nargs='+', default=DEFAULT_INIT_MODES, choices=['hf_mean', 'random', 'subword_mean', 'subword_sum'], help='Embedding initialization modes for newly added tokens.')
    parser.add_argument('--hf_token', type=str, default=None, help='Optional Hugging Face token. HF_TOKEN is used when this is omitted.')
    parser.add_argument('--use_fast', action='store_true', default=True, help='Use fast tokenizers.')
    parser.add_argument('--no_use_fast', action='store_false', dest='use_fast', help='Disable fast tokenizers and use the slow tokenizer implementation.')
    parser.add_argument('--solver_time_limit', type=int, default=None, help='Optional CBC time limit in seconds.')
    parser.add_argument('--solver_threads', type=int, default=None, help='Optional number of CBC solver threads.')
    parser.add_argument('--solver_silent', action='store_true', help='Silence CBC solver logs.')
    parser.add_argument('--torch_dtype', type=str, default='auto', choices=['auto', 'float32', 'float16', 'bfloat16'], help='Torch dtype for model loading.')
    parser.add_argument('--trust_remote_code', action='store_true', help='Enable trust_remote_code for tokenizer/model loading if needed.')
    parser.add_argument('--selection_mode', type=str, default='milp', choices=['milp', 'greedy'], help="Token selection strategy. 'milp' uses Stage-1 maximin with --budgets. 'greedy' adds all filtered single-word types not already in vocab.")
    parser.add_argument('--no_milp_warm_start', action='store_true', help='Disable warm-start between ascending MILP budgets.')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    hf_token = args.hf_token or os.environ.get('HF_TOKEN')
    script_dir = get_script_dir()
    output_root = Path(args.output_root).expanduser().resolve() if args.output_root else default_output_root(script_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    raw_languages_root = Path(args.languages_root)
    if raw_languages_root.is_absolute():
        languages_root = raw_languages_root
    else:
        cwd_candidate = (Path.cwd() / raw_languages_root).resolve()
        script_candidate = (script_dir / raw_languages_root).resolve()
        languages_root = cwd_candidate if cwd_candidate.exists() else script_candidate
    catalog = CATALOG_SUBSET
    if args.iso3_subset:
        requested_iso3 = {code.strip().lower() for code in args.iso3_subset if code.strip()}
        unknown_iso3 = sorted(requested_iso3 - {row['iso3'] for row in CATALOG_ALL})
        if unknown_iso3:
            raise ValueError(f'Unknown ISO3 codes requested via --iso3_subset: {unknown_iso3}')
        catalog = [row for row in CATALOG_ALL if row['iso3'] in requested_iso3]
        if not catalog:
            raise RuntimeError('The requested --iso3_subset filtered the catalog down to zero languages.')
    print('Loading and filtering learner wordlists ...')
    language_wordlists, issues = load_filtered_language_wordlists(languages_root=languages_root, catalog=catalog)
    if issues:
        print('\nCoverage issues detected:')
        for it in issues:
            print(f'  - {it.language_name}: {it.issue} @ {it.path}')
        print('\nProceeding with the languages that loaded successfully.\n')
    else:
        print('No coverage issues detected.\n')
    if not language_wordlists:
        raise RuntimeError('No language wordlists were successfully loaded.')
    inventory_rows = [{'iso3': lang.iso3, 'language': lang.name, 'lang_key': lang.lang_key, 'num_filtered_single_word_types': len(lang.words)} for lang in language_wordlists]
    inventory_path = output_root / 'filtered_language_inventory.csv'
    pd.DataFrame(inventory_rows).to_csv(inventory_path, index=False)
    print(f'Saved filtered language inventory to: {inventory_path}')
    for model_id in progress(args.models, desc='Models', total=len(args.models), leave=True):
        expand_one_model(model_id=model_id, budgets=args.budgets, init_modes=args.init_modes, language_wordlists=language_wordlists, output_root=output_root, hf_token=hf_token, use_fast=args.use_fast, solver_time_limit=args.solver_time_limit, solver_threads=args.solver_threads, solver_msg=not args.solver_silent, torch_dtype=args.torch_dtype, trust_remote_code=args.trust_remote_code, selection_mode=args.selection_mode, milp_warm_start=not args.no_milp_warm_start)
    print(f'\nSaved requested tokenizer/model variants under {output_root}')
if __name__ == '__main__':
    main()
