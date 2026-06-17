#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core utilities for the PathRAG dynamic-evidence demo benchmark.

This file intentionally keeps only the reusable compressor, QA reader,
quality-judge prompt, token utilities and metric helpers extracted from the
original experimental script. Pairwise judging, plotting, paper-export logic,
profiling and old experiment modes are not included in the demo runner.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import statistics
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The repository is expected to be run with PYTHONPATH pointing to the official
# PathRAG repo, for example /home/ubuntu/llm/zh/PathRAG.
try:
    from PathRAG.utils import encode_string_by_tiktoken
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "Cannot import PathRAG.utils.encode_string_by_tiktoken. "
        "Please set PYTHONPATH to your official PathRAG repository."
    ) from e

def strip_think_blocks(text: str) -> str:
    """Remove Qwen3/Qwen3.5 thinking traces without deleting the real answer.

    Important: never use a greedy incomplete-block regex like
    ``<think>.*$`` here, because an unclosed thinking tag would erase the
    final answer. We remove complete think blocks and then strip leftover tags.
    """
    s = str(text or "")
    s = re.sub(r"(?is)<think\b[^>]*>.*?</think>\s*", "", s)
    s = re.sub(r"(?is)^\s*</think>\s*", "", s)
    s = re.sub(r"(?is)<think\b[^>]*>", "", s)
    s = re.sub(r"(?is)</think>", "", s)
    return s.strip()

def qwen_chat_extra_body(disable_thinking: bool = True) -> dict[str, Any] | None:
    """OpenAI-compatible extra_body for SGLang/vLLM Qwen3/Qwen3.5 thinking control."""
    if not disable_thinking:
        return None
    return {"chat_template_kwargs": {"enable_thinking": False}}

@dataclass
class QASample:
    """One QA example loaded from the benchmark question file."""

    qid: str
    question: str
    answers: list[str]
    context_id: str = ""
    title: str = ""

class TextUtil:
    @staticmethod
    def normalize_space(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip()

    @staticmethod
    def normalize_dash(text: str) -> str:
        return (
            str(text or "")
            .replace("‐", "-")
            .replace("‑", "-")
            .replace("‒", "-")
            .replace("–", "-")
            .replace("—", "-")
            .replace("−", "-")
        )

    @staticmethod
    def clean_csv_field(x: Any) -> str:
        s = str(x or "")
        s = s.replace("<SEP>", "; ")
        s = s.replace("\\n", " ")
        s = TextUtil.normalize_dash(s)
        s = TextUtil.normalize_space(s)
        for _ in range(4):
            s = s.strip().strip('"').strip("'").strip()
        s = s.replace('"""', '"').replace('""', '"')
        for _ in range(3):
            s = s.strip().strip('"').strip("'").strip()
        return TextUtil.normalize_space(s)

    @staticmethod
    def compact_text(text: str, max_len: int = 140) -> str:
        t = TextUtil.normalize_space(TextUtil.clean_csv_field(text))
        if len(t) <= max_len:
            return t
        return t[: max_len - 3].rstrip() + "..."

    @staticmethod
    def parse_float(x: Any, default: float = 0.0) -> float:
        try:
            return float(TextUtil.clean_csv_field(x))
        except Exception:
            return default

    @staticmethod
    def parse_rank(x: Any, default: float = 0.0) -> float:
        return TextUtil.parse_float(x, default)

    @staticmethod
    def split_semantic_units(text: str) -> list[str]:
        """Split noisy PathRAG descriptions into complete semantic units.

        We prefer existing <SEP> boundaries first, then sentence boundaries. This
        avoids cutting descriptions in the middle of a useful sentence.
        """
        raw = str(text or "")
        raw = raw.replace('\\n', ' ')
        parts: list[str] = []
        for block in re.split(r"<SEP>|\n+", raw):
            block = TextUtil.clean_csv_field(block)
            if not block:
                continue
            # Keep abbreviations reasonably intact; this does not need to be perfect.
            units = re.split(r"(?<=[。！？!?])\s+|(?<=[.;])\s+(?=[A-Z0-9_\"'])", block)
            for u in units:
                u = TextUtil.normalize_space(u)
                if u:
                    parts.append(u)
        return parts or ([TextUtil.clean_csv_field(raw)] if TextUtil.clean_csv_field(raw) else [])

    @staticmethod
    def sentence_aware_compact(text: str, max_len: int = 180, query_terms: set[str] | None = None, trigger_terms: set[str] | None = None) -> str:
        """Choose complete, useful sentences instead of hard-cutting chars."""
        units = TextUtil.split_semantic_units(text)
        if not units:
            return ""
        q = query_terms or set()
        trg = trigger_terms or set()

        def toks(s: str) -> set[str]:
            return set(re.findall(r"[A-Za-z0-9_\-]+", s.lower()))

        scored: list[tuple[float, int, str]] = []
        for i, u in enumerate(units):
            tu = toks(u)
            score = 0.0
            if q:
                score += 3.0 * len(q & tu)
            if trg:
                score += 1.0 * len(trg & tu)
            # Prefer informative sentence-like units, but avoid huge boilerplate.
            if len(u) >= 40:
                score += 0.5
            if len(u) > max_len * 2:
                score -= 0.5
            score += 1.0 / (1 + i)
            scored.append((score, i, u))
        scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)

        chosen: list[str] = []
        used = 0
        # Always try the best units first, then restore original order.
        for _score, i, u in scored:
            u = TextUtil.normalize_space(u)
            if not u:
                continue
            add_len = len(u) + (2 if chosen else 0)
            if chosen and used + add_len > max_len:
                continue
            if not chosen and len(u) > max_len:
                # Fall back to a word-boundary cut only when one sentence itself is too long.
                cut = u[: max_len - 3].rsplit(" ", 1)[0].rstrip()
                return (cut + "...") if cut else u[: max_len - 3].rstrip() + "..."
            chosen.append((i, u))
            used += add_len
            # Continue scanning for short high-value units until max_len is full.
        if not chosen:
            return TextUtil.compact_text(units[0], max_len)
        chosen.sort(key=lambda x: x[0])
        return TextUtil.normalize_space(" ".join(u for _, u in chosen))


    @staticmethod
    def parse_json_object(text: str) -> dict[str, Any]:
        s = strip_think_blocks(str(text or "")).strip()
        if not s:
            return {}
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"\s*```$", "", s).strip()
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            pass
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(s[start:end + 1])
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}

    @staticmethod
    def clamp(x: Any, lo: float = 0.0, hi: float = 10.0) -> float:
        try:
            v = float(x)
        except Exception:
            return lo
        return max(lo, min(hi, v))

class ContextProcessor:
    """Query-aware, evidence-first context compression for PathRAG.

    Dynamic evidence-preserving improvements:
      - conservative token normalization with short biomedical acronym protection;
      - exact entity/phrase/numeric fact rewards;
      - aspect-aware evidence coverage for comparison/list/multi-part questions;
      - MMR-style near-duplicate suppression;
      - normalized graph rank/weight features;
      - evidence-first dynamic budget redistribution;
      - real adaptive source/relation budget expansion;
      - no 75%/80% premature stop;
      - rows that do not fit are skipped instead of terminating selection;
      - short but information-dense facts are protected;
      - relation-neighbor caps are enforced;
      - fallback to raw context when no usable evidence can be identified.

    The implementation intentionally avoids an additional embedding-model call.
    It uses conservative lexical normalization, aspect coverage, source/relation
    row-level MMR, and simple entity/sentence selection to preserve quality while
    keeping compression overhead bounded and deterministic.
    """

    ENTITY_RE = re.compile(
        r"The entity\s+(.+?)\s+is a\s+(.+?)\s+with the description\((.*?)\)",
        flags=re.IGNORECASE,
    )
    EDGE_RE = re.compile(
        r"through edge\s*\((.*?)\)\s*to connect to\s+(.+?)\s+and\s+(.+?)\.",
        flags=re.IGNORECASE,
    )

    BIO_TRIGGER_WORDS = {
        "activate", "activation", "inhibit", "regulate", "bind", "encode",
        "expression", "mutation", "mutant", "pathway", "protein", "gene",
        "receptor", "phenotype", "cell", "disease", "domain", "complex",
        "interaction", "phosphorylation", "transcription", "translation",
        "metabolism", "enzyme", "signal", "signaling", "evolution",
        "adaptation", "infection", "immune", "genome", "genetic",
    }

    STOP_WORDS = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
        "by", "from", "is", "are", "was", "were", "be", "been", "being",
        "what", "which", "how", "why", "when", "where", "does", "do", "did",
        "can", "could", "would", "should", "this", "that", "these", "those",
        "as", "at", "it", "its", "into", "than", "then", "about", "between",
        "through", "during", "after", "before", "within", "without", "using",
        "used", "use", "role", "roles", "effect", "effects", "impact", "impacts",
        "describe", "explain", "discuss", "according", "based",
    }

    # Short terms that are semantically important in biology/technology.
    SHORT_TOKEN_WHITELIST = {
        "t", "b", "nk", "er", "ai", "iv", "ph", "3d",
        "dna", "rna", "mrna", "trna", "rrna", "hiv", "atp", "nad",
        "p53", "cd4", "cd8", "il6", "il-6", "mg", "kg",
    }

    # Conservative normalization. This is deliberately small to avoid
    # collapsing unrelated scientific terms.
    TOKEN_ALIASES = {
        "colours": "color", "colour": "color", "colors": "color",
        "fatal": "mortality", "fatality": "mortality", "deaths": "mortality",
        "domesticated": "domesticate", "domestication": "domesticate",
        "regulates": "regulate", "regulated": "regulate", "regulation": "regulate",
        "inhibits": "inhibit", "inhibited": "inhibit", "inhibition": "inhibit",
        "suppresses": "inhibit", "suppressed": "inhibit", "suppression": "inhibit",
        "binds": "bind", "binding": "bind", "bound": "bind",
        "expressed": "expression", "expresses": "expression",
        "genes": "gene", "proteins": "protein", "cells": "cell",
        "viruses": "virus", "viral": "virus",
        "bacteria": "bacterium", "bacterial": "bacterium",
        "fungi": "fungus", "fungal": "fungus",
        "mice": "mouse", "men": "man", "women": "woman",
        "differences": "difference", "different": "difference",
        "similarities": "similarity", "similar": "similarity",
        "benefits": "benefit", "challenges": "challenge",
        "measures": "measure", "factors": "factor",
        "technologies": "technology", "techniques": "technique",
    }

    QUESTION_CUES = {
        "compare", "comparison", "difference", "differ", "versus", "vs",
        "challenge", "benefit", "factor", "measure", "method", "technology",
        "role", "reason", "cause", "effect", "impact", "advantage", "disadvantage",
        "similarity", "relationship", "mechanism",
    }

    # Verbs/nouns that indicate a sentence contains an answer-bearing fact rather
    # than only mentioning an entity.  This is intentionally compact and generic;
    # it is used for evidence coverage and stricter relation matching.
    EVIDENCE_PREDICATE_WORDS = {
        "cause", "causes", "caused", "control", "controls", "controlled",
        "prevent", "prevents", "prevented", "reduce", "reduces", "reduced",
        "increase", "increases", "increased", "decrease", "decreases",
        "treat", "treats", "treated", "protect", "protects", "protected",
        "isolate", "isolates", "isolated", "trace", "traces", "tracing",
        "vaccinate", "vaccination", "quarantine", "burial", "screen", "screening",
        "bind", "binds", "binding", "encode", "encodes", "encoded",
        "regulate", "regulates", "regulated", "inhibit", "inhibits", "inhibited",
        "activate", "activates", "activated", "interact", "interacts", "interaction",
        "produce", "produces", "produced", "form", "forms", "formed",
        "discover", "discovers", "discovered", "establish", "established",
        "edit", "editor", "authored", "author", "published", "founded",
        "include", "includes", "included", "consist", "consists", "comprise",
        "lead", "leads", "led", "result", "results", "associated", "association",
        "difference", "similarity", "compare", "compared", "mechanism", "pathway",
        "method", "measure", "factor", "event", "challenge", "benefit", "role",
    }

    @staticmethod
    def split_section(text: str, start: str, end: str | None = None) -> str:
        s = text.find(start)
        if s < 0:
            return ""
        s += len(start)
        if end is None:
            return text[s:]
        e = text.find(end, s)
        return text[s:] if e < 0 else text[s:e]

    @staticmethod
    def parse_csv_block(block: str) -> tuple[list[str], list[list[str]]]:
        if not block.strip():
            return [], []
        try:
            rows = list(csv.reader(io.StringIO(block)))
        except Exception:
            return [], []
        if not rows:
            return [], []
        return rows[0], rows[1:]

    @staticmethod
    def csv_from_rows(header: list[str], rows: list[list[str]]) -> str:
        if not header:
            return ""
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)
        return out.getvalue().strip("\n")

    @staticmethod
    def index_map(header: list[str]) -> dict[str, int]:
        return {str(c).strip().lower(): i for i, c in enumerate(header)}

    @staticmethod
    def row_get(row: list[str], idx: dict[str, int], key: str, default: str = "") -> str:
        i = idx.get(key)
        if i is None or i >= len(row):
            return default
        return TextUtil.clean_csv_field(row[i])

    @staticmethod
    def parse_context_sections(context: str) -> dict[str, tuple[list[str], list[list[str]]]]:
        hl_ent = ContextProcessor.split_section(
            context,
            "-----high-level entity information-----\n```csv\n",
            "\n```\n-----high-level relationship information-----",
        )
        hl_rel = ContextProcessor.split_section(
            context,
            "-----high-level relationship information-----\n```csv\n",
            "\n```\n-----Sources-----",
        )
        src = ContextProcessor.split_section(
            context,
            "-----Sources-----\n```csv\n",
            "\n```\n-----local-information-----",
        )
        ll_ent = ContextProcessor.split_section(
            context,
            "-----low-level entity information-----\n```csv\n",
            "\n```\n-----low-level relationship information-----",
        )
        ll_rel = ContextProcessor.split_section(
            context,
            "-----low-level relationship information-----\n```csv\n",
            "\n```\n",
        )
        return {
            "hl_ent": ContextProcessor.parse_csv_block(hl_ent),
            "hl_rel": ContextProcessor.parse_csv_block(hl_rel),
            "src": ContextProcessor.parse_csv_block(src),
            "ll_ent": ContextProcessor.parse_csv_block(ll_ent),
            "ll_rel": ContextProcessor.parse_csv_block(ll_rel),
        }

    @staticmethod
    def parse_ll_context_row(text: str) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str, str]]]:
        entities: list[tuple[str, str, str]] = []
        edges: list[tuple[str, str, str, str]] = []
        for m in ContextProcessor.ENTITY_RE.finditer(str(text or "")):
            name, etype, desc = m.groups()
            entities.append((
                TextUtil.clean_csv_field(name),
                TextUtil.clean_csv_field(etype),
                TextUtil.clean_csv_field(desc),
            ))
        for m in ContextProcessor.EDGE_RE.finditer(str(text or "")):
            keyword, src, tgt = m.groups()
            edges.append((
                TextUtil.clean_csv_field(src),
                TextUtil.clean_csv_field(tgt),
                TextUtil.compact_text(TextUtil.clean_csv_field(keyword), 120),
                "",
            ))
        return entities, edges

    @staticmethod
    def _normalize_greek(text: str) -> str:
        table = str.maketrans({
            "α": " alpha ", "β": " beta ", "γ": " gamma ", "δ": " delta ",
            "κ": " kappa ", "λ": " lambda ", "μ": " micro ", "ω": " omega ",
            "Α": " alpha ", "Β": " beta ", "Γ": " gamma ", "Δ": " delta ",
        })
        return str(text or "").translate(table)

    @staticmethod
    def normalize_token(token: str) -> str:
        t = str(token or "").lower().strip("_-")
        if not t:
            return ""
        t = ContextProcessor.TOKEN_ALIASES.get(t, t)
        if t in ContextProcessor.TOKEN_ALIASES:
            t = ContextProcessor.TOKEN_ALIASES[t]

        # Conservative fallback lemmatization.
        if t not in ContextProcessor.SHORT_TOKEN_WHITELIST and t not in ContextProcessor.TOKEN_ALIASES.values():
            if len(t) > 6 and t.endswith("ies"):
                t = t[:-3] + "y"
            elif len(t) > 6 and t.endswith("ing"):
                base = t[:-3]
                if len(base) >= 3:
                    t = base
            elif len(t) > 5 and t.endswith("ed"):
                base = t[:-2]
                if len(base) >= 3:
                    t = base
            elif len(t) > 5 and t.endswith("es") and not t.endswith(("ses", "xes")):
                t = t[:-2]
            elif len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
                t = t[:-1]
        return ContextProcessor.TOKEN_ALIASES.get(t, t)

    @staticmethod
    def tokenize_for_score(text: str) -> set[str]:
        normalized = ContextProcessor._normalize_greek(text)
        raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", normalized)
        out: set[str] = set()
        for raw in raw_tokens:
            low = raw.lower()
            norm = ContextProcessor.normalize_token(low)
            if not norm or norm in ContextProcessor.STOP_WORDS:
                continue
            keep_short = (
                low in ContextProcessor.SHORT_TOKEN_WHITELIST
                or norm in ContextProcessor.SHORT_TOKEN_WHITELIST
                or any(ch.isdigit() for ch in low)
                or "-" in low
                or (raw.isupper() and len(raw) <= 5)
            )
            if len(norm) <= 2 and not keep_short:
                continue
            out.add(norm)
        return out

    @staticmethod
    def extract_question_entities(question: str) -> list[str]:
        q = str(question or "")
        entities: list[str] = []

        # Quoted phrases.
        for m in re.finditer(r'["“”\']([^"“”\']{2,80})["“”\']', q):
            entities.append(TextUtil.normalize_space(m.group(1)).lower())

        # Capitalized names/acronyms, including mixed alphanumeric scientific names.
        pattern = r"\b(?:[A-Z]{2,}[A-Za-z0-9-]*|[A-Z][a-z]+(?:[-'][A-Za-z]+)?)(?:\s+(?:[A-Z]{2,}[A-Za-z0-9-]*|[A-Z][a-z]+(?:[-'][A-Za-z]+)?)){0,4}\b"
        for m in re.finditer(pattern, q):
            phrase = TextUtil.normalize_space(m.group(0)).lower()
            if phrase and phrase not in {"what", "how", "why", "when", "where", "which"}:
                entities.append(phrase)

        # Explicit acronyms/technical tokens even if not captured above.
        for tok in re.findall(r"\b[A-Z0-9][A-Z0-9-]{1,7}\b", q):
            entities.append(tok.lower())

        seen: set[str] = set()
        out: list[str] = []
        for x in entities:
            x = TextUtil.normalize_space(x)
            if x and x not in seen:
                seen.add(x)
                out.append(x)
        return out[:12]

    @staticmethod
    def extract_question_phrases(question: str, q_terms: set[str]) -> list[str]:
        low = TextUtil.normalize_space(ContextProcessor._normalize_greek(question)).lower()
        phrases: list[str] = []

        # Preserve quoted phrases and capitalized entities first.
        phrases.extend(ContextProcessor.extract_question_entities(question))

        # Add informative contiguous 2-3 grams from the original question.
        raw = [
            ContextProcessor.normalize_token(x)
            for x in re.findall(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", low)
        ]
        raw = [x for x in raw if x and x not in ContextProcessor.STOP_WORDS and x in q_terms]
        for n in (3, 2):
            for i in range(0, max(0, len(raw) - n + 1)):
                gram = " ".join(raw[i:i+n])
                if any(t in ContextProcessor.QUESTION_CUES for t in raw[i:i+n]):
                    continue
                phrases.append(gram)

        seen: set[str] = set()
        out: list[str] = []
        for p in phrases:
            p = TextUtil.normalize_space(p.lower())
            if len(p) >= 3 and p not in seen:
                seen.add(p)
                out.append(p)
        return out[:16]

    @staticmethod
    def extract_aspects(question: str, max_aspects: int = 6) -> list[set[str]]:
        q = TextUtil.normalize_space(question)
        q_terms = ContextProcessor.tokenize_for_score(q)
        if not q_terms:
            return []

        # Split comparison/list/multi-clause questions into candidate facets.
        split_text = re.sub(
            r"(?i)\b(compared?\s+with|in\s+contrast\s+to|versus|vs\.?|differ(?:s|ed|ent)?\s+from|as\s+well\s+as)\b",
            " | ",
            q,
        )
        split_text = re.sub(r"(?i)\b(and|while|whereas|but|along\s+with)\b", " | ", split_text)
        parts = re.split(r"[|;,:?]+", split_text)

        aspects: list[set[str]] = []
        for part in parts:
            terms = ContextProcessor.tokenize_for_score(part)
            terms = {t for t in terms if t not in ContextProcessor.QUESTION_CUES}
            if 1 <= len(terms) <= 10:
                aspects.append(terms)

        # Named entities are particularly useful facets for compare questions.
        for ent in ContextProcessor.extract_question_entities(q):
            terms = ContextProcessor.tokenize_for_score(ent)
            if terms:
                aspects.append(terms)

        # Remove duplicates/subsets, but retain the full question as fallback.
        uniq: list[set[str]] = []
        for a in aspects:
            if not a:
                continue
            if any(a == b for b in uniq):
                continue
            uniq.append(a)
        if len(uniq) <= 1:
            return [q_terms]
        return uniq[:max_aspects]

    @staticmethod
    def build_question_profile(question: str, max_aspects: int = 6) -> dict[str, Any]:
        terms = ContextProcessor.tokenize_for_score(question)
        low = TextUtil.normalize_space(ContextProcessor._normalize_greek(question)).lower()
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", low))
        numeric_cue = bool(re.search(
            r"(?i)\b(when|year|date|rate|percent|percentage|how many|how much|mortality|fatality|number)\b",
            question,
        ))
        return {
            "question": question,
            "question_lower": low,
            "terms": terms,
            "entities": ContextProcessor.extract_question_entities(question),
            "phrases": ContextProcessor.extract_question_phrases(question, terms),
            "aspects": ContextProcessor.extract_aspects(question, max_aspects=max_aspects),
            "numbers": numbers,
            "numeric_cue": numeric_cue,
        }

    @staticmethod
    def classify_question(question: str) -> dict[str, Any]:
        """Classify question complexity with deterministic lexical rules.

        The classifier is deliberately lightweight: it does not call another LLM
        or embedding model, so it adds negligible overhead to the benchmark.
        """
        q = TextUtil.normalize_space(question).lower()
        list_cues = (
            "list", "who were", "who are", "which people", "what measures",
            "which measures", "what methods", "which methods", "what events",
            "which events", "which factors", "what factors", "name the",
            "challenges", "benefits", "advantages", "disadvantages",
        )
        comparison_cues = (
            "compare", "comparison", "difference", "differences", "differ",
            "similarity", "similarities", "versus", " vs ", "in contrast",
        )
        history_cues = (
            "history", "historical", "when was", "when did", "timeline",
            "event", "events", "founded", "established", "discovered",
        )
        measure_cues = (
            "measure", "measures", "control", "controlling", "prevent",
            "prevention", "strategy", "strategies", "intervention", "interventions",
        )
        mechanism_cues = (
            "mechanism", "how does", "how do", "why does", "why do",
            "role of", "cause", "causes", "effect", "effects", "pathway",
            "relationship", "interact", "regulate", "inhibit", "activate",
        )

        if any(cue in q for cue in list_cues):
            qtype, mult, high_risk = "list", 1.25, True
        elif any(cue in q for cue in measure_cues):
            qtype, mult, high_risk = "measures", 1.25, True
        elif any(cue in q for cue in comparison_cues):
            qtype, mult, high_risk = "comparison", 1.15, True
        elif any(cue in q for cue in history_cues):
            qtype, mult, high_risk = "history", 1.20, True
        elif any(cue in q for cue in mechanism_cues):
            qtype, mult, high_risk = "mechanism", 1.10, False
        else:
            qtype, mult, high_risk = "fact", 1.00, False

        return {
            "question_type": qtype,
            "complexity_multiplier": mult,
            "high_risk": high_risk,
        }

    @staticmethod
    def base_retain_ratio(
        raw_tokens: int,
        *,
        no_compress_threshold: int,
        ratio_6k_12k: float,
        ratio_12k_20k: float,
        ratio_20k_28k: float,
        ratio_over_28k: float,
    ) -> float:
        if raw_tokens <= no_compress_threshold:
            return 1.0
        if raw_tokens <= 12000:
            return ratio_6k_12k
        if raw_tokens <= 20000:
            return ratio_12k_20k
        if raw_tokens <= 28000:
            return ratio_20k_28k
        return ratio_over_28k

    @staticmethod
    def allocate_dynamic_budgets(target_tokens: int, question_type: str) -> dict[str, int]:
        """Allocate the dynamic budget while enforcing evidence-first shares."""
        if question_type in {"list", "comparison", "measures", "history"}:
            source_share, relation_share = 0.60, 0.28
        elif question_type == "mechanism":
            source_share, relation_share = 0.45, 0.40
        else:
            source_share, relation_share = 0.55, 0.30
        source = int(target_tokens * source_share)
        relation = int(target_tokens * relation_share)
        entity = max(0, target_tokens - source - relation)
        return {"source": source, "relation": relation, "entity": entity}

    @staticmethod
    def overlap_score(question_terms: set[str], text: str) -> float:
        if not question_terms:
            return 0.0
        terms = ContextProcessor.tokenize_for_score(text)
        if not terms:
            return 0.0
        return len(question_terms & terms) / max(1.0, len(question_terms) ** 0.5)

    @staticmethod
    def trigger_score(text: str) -> float:
        terms = ContextProcessor.tokenize_for_score(text)
        return min(2.0, 0.25 * len(terms & ContextProcessor.BIO_TRIGGER_WORDS))

    @staticmethod
    def _char_ngrams(text: str, n: int = 4) -> set[str]:
        s = re.sub(r"\s+", " ", ContextProcessor._normalize_greek(text).lower())
        s = re.sub(r"[^a-z0-9 ]+", "", s)
        if len(s) < n:
            return {s} if s else set()
        return {s[i:i+n] for i in range(len(s) - n + 1)}

    @staticmethod
    def semantic_proxy_similarity(a: str, b: str) -> float:
        """Low-cost semantic proxy based on normalized token overlap only.

        v13 used character 4-gram sets in every candidate comparison. That
        improved fuzzy matching slightly but made MMR noticeably more expensive.
        The lite version relies on the existing alias/lemmatization rules and a
        normalized token Jaccard score. It is deterministic and allocation-light.
        """
        ta = ContextProcessor.tokenize_for_score(a)
        tb = ContextProcessor.tokenize_for_score(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(1, len(ta | tb))

    @staticmethod
    def candidate_similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
        """Fast near-duplicate score for row-level source/relation MMR."""
        ta = a.get("terms") or ContextProcessor.tokenize_for_score(a.get("text", ""))
        tb = b.get("terms") or ContextProcessor.tokenize_for_score(b.get("text", ""))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(1, len(ta | tb))

    @staticmethod
    def text_features(profile: dict[str, Any], text: str) -> dict[str, Any]:
        clean = TextUtil.normalize_space(TextUtil.clean_csv_field(text))
        low = ContextProcessor._normalize_greek(clean).lower()
        terms = ContextProcessor.tokenize_for_score(clean)
        q_terms: set[str] = profile.get("terms", set())
        overlap_count = len(q_terms & terms)
        overlap = overlap_count / max(1.0, len(q_terms) ** 0.5)

        phrase_hits = sum(1 for p in profile.get("phrases", []) if p and p in low)
        entity_hits = sum(1 for e in profile.get("entities", []) if e and e in low)

        text_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", low))
        shared_numbers = len(text_numbers & set(profile.get("numbers", set())))
        numeric_fact = 1.0 if text_numbers and (profile.get("numeric_cue") or overlap_count > 0) else 0.0
        numeric_fact += 1.0 * shared_numbers

        predicate_hits = len(terms & ContextProcessor.EVIDENCE_PREDICATE_WORDS)
        complete_sentence = bool(len(clean) >= 45 and re.search(r"[.!?;:]", clean))

        # entity_aspect_hits describes lexical mention; evidence_aspect_hits is
        # stricter and requires an answer-bearing signal in the same text unit.
        entity_aspect_hits: set[int] = set()
        evidence_aspect_hits: set[int] = set()
        has_evidence_signal = bool(
            phrase_hits > 0
            or numeric_fact > 0
            or predicate_hits > 0
            or (complete_sentence and overlap_count >= 2)
        )
        for i, aspect in enumerate(profile.get("aspects", [])):
            if not aspect:
                continue
            required = 1 if len(aspect) <= 2 else max(1, int(math.ceil(len(aspect) * 0.34)))
            if len(aspect & terms) >= required:
                entity_aspect_hits.add(i)
                if has_evidence_signal:
                    evidence_aspect_hits.add(i)

        return {
            "text": clean,
            "terms": terms,
            "overlap": overlap,
            "overlap_count": overlap_count,
            "phrase_hits": min(3, phrase_hits),
            "entity_hits": min(3, entity_hits),
            "numeric_fact": min(3.0, numeric_fact),
            "predicate_hits": predicate_hits,
            "complete_sentence": complete_sentence,
            "trigger": ContextProcessor.trigger_score(clean),
            "semantic_proxy": ContextProcessor.semantic_proxy_similarity(profile.get("question", ""), clean),
            "aspect_hits": entity_aspect_hits,
            "entity_aspect_hits": entity_aspect_hits,
            "evidence_aspect_hits": evidence_aspect_hits,
        }

    @staticmethod
    def _protected_short_fact(text: str, profile: dict[str, Any]) -> bool:
        f = ContextProcessor.text_features(profile, text)
        has_number = bool(re.search(r"\b\d+(?:\.\d+)?%?\b", str(text or "")))
        has_acronym = bool(re.search(r"\b[A-Z]{2,}[A-Z0-9-]*\b", str(text or "")))
        return bool(
            has_number
            or has_acronym
            or f["entity_hits"] > 0
            or f["phrase_hits"] > 0
            or f["overlap_count"] >= 2
        )

    @staticmethod
    def is_low_quality_source(
        text: str,
        *,
        min_chars: int = 25,
        question_terms: set[str] | None = None,
        question_profile: dict[str, Any] | None = None,
    ) -> bool:
        s = TextUtil.clean_csv_field(text)
        if not s:
            return True
        s = re.sub(r"\[SOURCE_FILE\]\s+\S+", "", s).strip()
        profile = question_profile or {
            "question": "",
            "terms": question_terms or set(),
            "entities": [],
            "phrases": [],
            "aspects": [],
            "numbers": set(),
            "numeric_cue": False,
        }

        if len(s) < min_chars and not ContextProcessor._protected_short_fact(s, profile):
            return True
        if re.fullmatch(r"_?\d+([\-–]\d+)?_?(,\s*_?\d+([\-–]\d+)?_?)*", s):
            return True
        if re.fullmatch(r"(?:[A-Z]\.?\s*){1,4}", s):
            return True

        low = s.lower()
        if "[source_file]" in low or low.startswith("/home/"):
            return True
        if "_see_" in low or "see also" in low:
            return True

        features = ContextProcessor.text_features(profile, s)
        looks_like_bib = (
            bool(re.search(r"\(?(19|20)\d{2}\)?", s))
            and bool(re.search(r"\b(Nature|Science|J\.|Proc\.|Methods|Genet|Evol|Biol)\b", s))
        )
        if looks_like_bib and features["overlap_count"] == 0 and features["entity_hits"] == 0:
            return True

        letters = sum(ch.isalpha() for ch in s)
        alnum = sum(ch.isalnum() for ch in s)
        if alnum > 0 and letters / alnum < 0.40 and not ContextProcessor._protected_short_fact(s, profile):
            return True
        return False

    @staticmethod
    def compact_text_units(
        text: str,
        *,
        max_len: int,
        profile: dict[str, Any],
        query_weight: float,
        exact_entity_weight: float,
        exact_phrase_weight: float,
        number_weight: float,
        trigger_weight: float,
        semantic_proxy_weight: float,
        position_weight: float,
        mmr_lambda: float = 0.0,
    ) -> str:
        """Fast sentence-aware compaction without sentence-level MMR.

        MMR is useful for whole source/relation rows, where duplicate evidence can
        consume thousands of tokens. Inside one short description it adds little
        value and creates many small pairwise comparisons. Here we rank sentences
        once, greedily fill the character budget, and finally restore source order.
        """
        units = TextUtil.split_semantic_units(text)
        if not units:
            return ""

        candidates: list[dict[str, Any]] = []
        seen_exact: set[str] = set()
        for i, unit in enumerate(units):
            u = TextUtil.normalize_space(unit)
            norm = re.sub(r"\W+", " ", u.lower()).strip()
            if not u or not norm or norm in seen_exact:
                continue
            seen_exact.add(norm)
            f = ContextProcessor.text_features(profile, u)
            score = (
                query_weight * f["overlap"]
                + exact_entity_weight * f["entity_hits"]
                + exact_phrase_weight * f["phrase_hits"]
                + number_weight * f["numeric_fact"]
                + trigger_weight * f["trigger"]
                + semantic_proxy_weight * f["semantic_proxy"]
                + position_weight / (1 + i)
            )
            if len(u) > max_len * 2.5:
                score -= 0.5
            candidates.append({"text": u, "score": score, "orig_idx": i})

        if not candidates:
            return ""

        candidates.sort(key=lambda x: (x["score"], -x["orig_idx"]), reverse=True)
        selected: list[dict[str, Any]] = []
        used = 0
        for cand in candidates:
            u = cand["text"]
            if not selected and len(u) > max_len:
                cut = u[: max_len - 3].rsplit(" ", 1)[0].rstrip()
                return (cut + "...") if cut else u[: max_len - 3].rstrip() + "..."
            add = len(u) + (2 if selected else 0)
            if used + add > max_len:
                continue
            selected.append(cand)
            used += add

        if not selected:
            return TextUtil.compact_text(units[0], max_len)
        selected.sort(key=lambda x: x["orig_idx"])
        return TextUtil.normalize_space(" ".join(x["text"] for x in selected))

    @staticmethod
    def source_excerpt(
        text: str,
        *,
        max_len: int,
        question_terms: set[str] | None = None,
        question_profile: dict[str, Any] | None = None,
        min_chars: int,
        query_weight: float = 5.0,
        exact_entity_weight: float = 6.0,
        exact_phrase_weight: float = 3.0,
        number_weight: float = 1.5,
        trigger_weight: float = 0.20,
        semantic_proxy_weight: float = 0.30,
        position_weight: float = 0.10,
        mmr_lambda: float = 0.0,
    ) -> str:
        s = re.sub(r"\[SOURCE_FILE\]\s+\S+", "", str(text or "")).strip()
        profile = question_profile or {
            "question": "",
            "terms": question_terms or set(),
            "entities": [],
            "phrases": [],
            "aspects": [],
            "numbers": set(),
            "numeric_cue": False,
        }
        units = TextUtil.split_semantic_units(s)
        good_units = [
            u for u in units
            if not ContextProcessor.is_low_quality_source(
                u,
                min_chars=min_chars,
                question_profile=profile,
            )
        ]
        if not good_units:
            compact = ContextProcessor.compact_text_units(
                s,
                max_len=max_len,
                profile=profile,
                query_weight=query_weight,
                exact_entity_weight=exact_entity_weight,
                exact_phrase_weight=exact_phrase_weight,
                number_weight=number_weight,
                trigger_weight=trigger_weight,
                semantic_proxy_weight=semantic_proxy_weight,
                position_weight=position_weight,
                mmr_lambda=0.0,
            )
            return "" if ContextProcessor.is_low_quality_source(
                compact, min_chars=min_chars, question_profile=profile
            ) else compact

        return ContextProcessor.compact_text_units(
            " ".join(good_units),
            max_len=max_len,
            profile=profile,
            query_weight=query_weight,
            exact_entity_weight=exact_entity_weight,
            exact_phrase_weight=exact_phrase_weight,
            number_weight=number_weight,
            trigger_weight=trigger_weight,
            semantic_proxy_weight=semantic_proxy_weight,
            position_weight=position_weight,
            mmr_lambda=0.0,
        )

    @staticmethod
    def _row_tokens(header: list[str], row: list[str]) -> int:
        return len(encode_string_by_tiktoken(",".join(row)))

    @staticmethod
    def truncate_rows_by_budget(header: list[str], rows: list[list[str]], max_tokens: int) -> list[list[str]]:
        """Compatibility helper: skip oversized rows instead of terminating."""
        if not header or max_tokens <= 0:
            return []
        kept: list[list[str]] = []
        current = len(encode_string_by_tiktoken(",".join(header)))
        for row in rows:
            tokens = ContextProcessor._row_tokens(header, row)
            if current + tokens > max_tokens:
                continue
            kept.append(row)
            current += tokens
        return kept

    @staticmethod
    def _normalize_numeric(values: list[float]) -> list[float]:
        if not values:
            return []
        lo = min(values)
        hi = max(values)
        if hi - lo <= 1e-12:
            return [0.5 if hi > 0 else 0.0 for _ in values]
        return [(v - lo) / (hi - lo) for v in values]

    @staticmethod
    def _entity_match(profile: dict[str, Any], entity_name: str) -> float:
        name = TextUtil.clean_csv_field(entity_name)
        if not name:
            return 0.0
        low = name.lower()
        qlow = profile.get("question_lower", "")
        if re.search(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", qlow):
            return 1.0
        name_terms = ContextProcessor.tokenize_for_score(name)
        q_terms = profile.get("terms", set())
        if not name_terms:
            return 0.0
        return len(name_terms & q_terms) / len(name_terms)

    @staticmethod
    def _candidate_from_text(
        *,
        text: str,
        row: list[str],
        score: float,
        orig_idx: int,
        profile: dict[str, Any],
        matched: bool,
        kind: str,
        is_core: bool = False,
    ) -> dict[str, Any]:
        f = ContextProcessor.text_features(profile, text)
        clean_text = TextUtil.normalize_space(text)
        return {
            "text": clean_text,
            "row": row,
            "score": float(score),
            "orig_idx": int(orig_idx),
            "terms": f["terms"],
            "row_tokens": len(encode_string_by_tiktoken(",".join(row))),
            "aspect_hits": set(f["evidence_aspect_hits"]),
            "entity_aspect_hits": set(f["entity_aspect_hits"]),
            "evidence_aspect_hits": set(f["evidence_aspect_hits"]),
            "matched": bool(matched),
            "kind": kind,
            "is_core": bool(is_core),
        }

    @staticmethod
    def select_candidates_by_budget(
        *,
        header: list[str],
        candidates: list[dict[str, Any]],
        max_tokens: int,
        mmr_lambda: float,
        ensure_aspects: bool = True,
        required_aspects: set[int] | None = None,
        max_candidates: int = 100,
        similarity_cache: dict[tuple[int, int], float] | None = None,
        deadline: float | None = None,
        near_duplicate_threshold: float = 0.93,
        preselect_core: bool = False,
    ) -> tuple[list[list[str]], dict[str, Any]]:
        """Select rows under a token budget with core-source protection.

        Core sources are selected first and bypass MMR.  Non-core rows are
        exact/near deduplicated and then filled using low-strength row-level MMR.
        Evidence-aspect coverage, rather than entity mention alone, drives the
        coverage stage.
        """
        if max_tokens <= 0 or not candidates:
            return [], {
                "used_tokens": 0,
                "selected_count": 0,
                "matched_count": 0,
                "covered_aspects": [],
                "entity_covered_aspects": [],
                "evidence_covered_aspects": [],
                "core_selected_count": 0,
                "deadline_hit": False,
            }

        similarity_cache = similarity_cache if similarity_cache is not None else {}

        def cached_sim(x: dict[str, Any], y: dict[str, Any]) -> float:
            key = (min(id(x), id(y)), max(id(x), id(y)))
            if key not in similarity_cache:
                similarity_cache[key] = ContextProcessor.candidate_similarity(x, y)
            return similarity_cache[key]

        ordered = sorted(
            candidates,
            key=lambda x: (bool(x.get("is_core")), x["score"], -x["orig_idx"]),
            reverse=True,
        )[:max_candidates]

        unique: list[dict[str, Any]] = []
        seen_exact: set[str] = set()
        for cand in ordered:
            norm = re.sub(r"\W+", " ", cand["text"].lower()).strip()
            if not norm or norm in seen_exact:
                continue
            # Core evidence only receives exact dedup.  Near-duplicate pruning is
            # reserved for ordinary rows so complementary core passages survive.
            if not cand.get("is_core") and any(
                cached_sim(cand, prev) >= near_duplicate_threshold
                for prev in unique[-24:]
                if not prev.get("is_core")
            ):
                continue
            seen_exact.add(norm)
            unique.append(cand)
        candidates = unique

        selected: list[dict[str, Any]] = []
        selected_ids: set[int] = set()
        header_tokens = len(encode_string_by_tiktoken(",".join(header)))
        used = header_tokens
        deadline_hit = False

        def row_tokens(cand: dict[str, Any]) -> int:
            return int(cand.get("row_tokens") or ContextProcessor._row_tokens(header, cand["row"]))

        def fits(cand: dict[str, Any]) -> bool:
            return used + row_tokens(cand) <= max_tokens

        if preselect_core:
            for i, cand in enumerate(candidates):
                if not cand.get("is_core") or not fits(cand):
                    continue
                selected.append(cand)
                selected_ids.add(i)
                used += row_tokens(cand)

        if ensure_aspects:
            aspect_ids = sorted(required_aspects if required_aspects is not None else {
                a for cand in candidates for a in cand.get("evidence_aspect_hits", set())
            })
            for aspect_id in aspect_ids:
                if deadline is not None and time.perf_counter() >= deadline:
                    deadline_hit = True
                    break
                if any(aspect_id in c.get("evidence_aspect_hits", set()) for c in selected):
                    continue
                options = [
                    (i, cand) for i, cand in enumerate(candidates)
                    if i not in selected_ids
                    and aspect_id in cand.get("evidence_aspect_hits", set())
                    and fits(cand)
                ]
                if not options:
                    continue
                best_i, best = max(options, key=lambda x: (x[1]["score"], -x[1]["orig_idx"]))
                selected.append(best)
                selected_ids.add(best_i)
                used += row_tokens(best)

        while not deadline_hit:
            if deadline is not None and time.perf_counter() >= deadline:
                deadline_hit = True
                break
            best_i = -1
            best_utility = -1e18
            covered_aspects = {
                a for prev in selected for a in prev.get("evidence_aspect_hits", set())
            }
            for i, cand in enumerate(candidates):
                if i in selected_ids or not fits(cand):
                    continue
                redundancy = max((cached_sim(cand, prev) for prev in selected), default=0.0)
                new_aspects = cand.get("evidence_aspect_hits", set()) - covered_aspects
                diversity_bonus = 0.35 * len(new_aspects)
                utility = cand["score"] * (1.0 - mmr_lambda * redundancy) + diversity_bonus
                utility /= 1.0 + 0.04 * (row_tokens(cand) / 100.0)
                if utility > best_utility:
                    best_utility = utility
                    best_i = i
            if best_i < 0:
                break
            cand = candidates[best_i]
            selected.append(cand)
            selected_ids.add(best_i)
            used += row_tokens(cand)

        if deadline_hit:
            for i, cand in enumerate(candidates):
                if i in selected_ids or not fits(cand):
                    continue
                selected.append(cand)
                selected_ids.add(i)
                used += row_tokens(cand)

        rows: list[list[str]] = []
        for i, cand in enumerate(selected):
            row = list(cand["row"])
            if row:
                row[0] = str(i)
            rows.append(row)

        entity_covered = sorted({
            a for c in selected for a in c.get("entity_aspect_hits", set())
        })
        evidence_covered = sorted({
            a for c in selected for a in c.get("evidence_aspect_hits", set())
        })
        return rows, {
            "used_tokens": used,
            "selected_count": len(selected),
            "matched_count": sum(1 for c in selected if c.get("matched")),
            "covered_aspects": evidence_covered,
            "entity_covered_aspects": entity_covered,
            "evidence_covered_aspects": evidence_covered,
            "core_selected_count": sum(1 for c in selected if c.get("is_core")),
            "selected_candidate_indexes": [c["orig_idx"] for c in selected],
            "deadline_hit": deadline_hit,
        }

    @staticmethod
    def select_top_by_budget(
        *,
        header: list[str],
        candidates: list[dict[str, Any]],
        max_tokens: int,
        max_candidates: int = 60,
    ) -> tuple[list[list[str]], dict[str, Any]]:
        """Fast relevance-only selection for entity rows; no MMR."""
        ordered = sorted(
            candidates,
            key=lambda x: (x["score"], -x["orig_idx"]),
            reverse=True,
        )[:max_candidates]
        selected: list[dict[str, Any]] = []
        seen_exact: set[str] = set()
        used = len(encode_string_by_tiktoken(",".join(header)))
        for cand in ordered:
            norm = re.sub(r"\W+", " ", cand["text"].lower()).strip()
            if not norm or norm in seen_exact:
                continue
            tokens = int(cand.get("row_tokens") or ContextProcessor._row_tokens(header, cand["row"]))
            if used + tokens > max_tokens:
                continue
            seen_exact.add(norm)
            selected.append(cand)
            used += tokens

        rows: list[list[str]] = []
        for i, cand in enumerate(selected):
            row = list(cand["row"])
            if row:
                row[0] = str(i)
            rows.append(row)
        return rows, {
            "used_tokens": used,
            "selected_count": len(selected),
            "matched_count": sum(1 for c in selected if c.get("matched")),
            "covered_aspects": sorted({a for c in selected for a in c.get("aspect_hits", set())}),
            "selected_candidate_indexes": [c["orig_idx"] for c in selected],
            "deadline_hit": False,
        }

    @staticmethod
    def deep_compress_context(
        context: str,
        question: str = "",
        *,
        # Legacy fixed budgets are kept for compatibility when dynamic budgeting
        # is explicitly disabled.
        entity_budget_tokens: int = 1800,
        relation_budget_tokens: int = 2800,
        source_budget_tokens: int = 3600,
        dynamic_budget: bool = True,
        no_compress_threshold: int = 6000,
        min_target_context_tokens: int = 7000,
        max_target_context_tokens: int = 14000,
        retain_ratio_6k_12k: float = 0.70,
        retain_ratio_12k_20k: float = 0.55,
        retain_ratio_20k_28k: float = 0.45,
        retain_ratio_over_28k: float = 0.40,
        safe_retain_ratio: float = 0.60,
        evidence_coverage_threshold: float = 0.75,
        raw_fallback_evidence_threshold: float = 0.35,
        min_source_token_share: float = 0.45,
        core_source_count: int = 3,
        core_source_chars: int = 1400,
        normal_source_chars: int = 650,
        safe_core_source_chars: int = 1800,
        safe_normal_source_chars: int = 900,
        entity_desc_chars: int = 140,
        relation_label_chars: int = 100,
        relation_desc_chars: int = 420,
        source_chars: int = 650,
        max_neighbors_per_entity: int = 8,
        adaptive_compression: bool = True,
        adaptive_multiplier: float = 1.15,
        min_matched_sources: int = 2,
        min_matched_relations: int = 2,
        max_adaptive_rounds: int = 1,
        min_source_content_chars: int = 25,
        source_mmr_lambda: float = 0.10,
        relation_mmr_lambda: float = 0.05,
        near_duplicate_threshold: float = 0.93,
        max_question_aspects: int = 4,
        query_overlap_weight: float = 4.5,
        exact_entity_weight: float = 6.0,
        exact_phrase_weight: float = 3.0,
        number_fact_weight: float = 2.0,
        trigger_weight: float = 0.20,
        semantic_proxy_weight: float = 0.30,
        position_weight: float = 0.10,
        rank_weight: float = 1.00,
        relation_weight_weight: float = 0.80,
        max_source_candidates: int = 50,
        max_relation_candidates: int = 60,
        max_entity_candidates: int = 40,
        fallback_to_raw_on_no_evidence: bool = True,
        max_transform_seconds: float = 3.0,
        return_diagnostics: bool = False,
    ) -> str | tuple[str, dict[str, Any]]:
        """Compress PathRAG context with dynamic, evidence-first budgeting.

        The target context length is derived from the raw context length and a
        lightweight question-complexity multiplier.  Source evidence is selected
        before graph relations/entities, with long protection for a few core
        passages.  A safe mode increases retention when evidence coverage is weak.
        """
        raw_context = str(context or "")
        raw_tokens = len(encode_string_by_tiktoken(raw_context)) if raw_context else 0
        profile = ContextProcessor.build_question_profile(question, max_aspects=max_question_aspects)
        qclass = ContextProcessor.classify_question(question)
        profile.update(qclass)

        compression_start = time.perf_counter()
        deadline = compression_start + max_transform_seconds if max_transform_seconds > 0 else None

        base_ratio = ContextProcessor.base_retain_ratio(
            raw_tokens,
            no_compress_threshold=no_compress_threshold,
            ratio_6k_12k=retain_ratio_6k_12k,
            ratio_12k_20k=retain_ratio_12k_20k,
            ratio_20k_28k=retain_ratio_20k_28k,
            ratio_over_28k=retain_ratio_over_28k,
        )
        complexity_multiplier = float(qclass["complexity_multiplier"])
        if dynamic_budget:
            target_context_tokens = int(raw_tokens * base_ratio * complexity_multiplier)
            target_context_tokens = min(
                raw_tokens,
                max_target_context_tokens,
                max(min_target_context_tokens, target_context_tokens),
            )
            budgets = ContextProcessor.allocate_dynamic_budgets(
                target_context_tokens,
                str(qclass["question_type"]),
            )
        else:
            budgets = {
                "entity": int(entity_budget_tokens),
                "relation": int(relation_budget_tokens),
                "source": int(source_budget_tokens),
            }
            target_context_tokens = sum(budgets.values())

        diagnostics: dict[str, Any] = {
            "algorithm": "v14_dynamic_evidence",
            "raw_context_tokens": raw_tokens,
            "dynamic_budget_enabled": bool(dynamic_budget),
            "base_retain_ratio": base_ratio,
            "complexity_multiplier": complexity_multiplier,
            "question_type": qclass["question_type"],
            "question_high_risk": qclass["high_risk"],
            "target_context_tokens": target_context_tokens,
            "question_terms": sorted(profile["terms"]),
            "question_entities": profile["entities"],
            "question_phrases": profile["phrases"],
            "question_aspects": [sorted(x) for x in profile["aspects"]],
            "base_budgets": dict(budgets),
            "compression_mode": "normal",
            "safe_mode_triggered": False,
            "safe_mode_reasons": [],
            "adaptive_rounds": 0,
            "fallback_to_raw": False,
        }

        if raw_tokens <= 0:
            diagnostics["fallback_to_raw"] = True
            diagnostics["fallback_reason"] = "empty raw context"
            return (raw_context, diagnostics) if return_diagnostics else raw_context

        # Do not rewrite short or effectively uncompressed contexts.
        if raw_tokens <= no_compress_threshold or target_context_tokens >= int(raw_tokens * 0.98):
            diagnostics["fallback_to_raw"] = True
            diagnostics["fallback_reason"] = "raw context below dynamic no-compress threshold"
            diagnostics["compression_mode"] = "raw"
            return (raw_context, diagnostics) if return_diagnostics else raw_context

        sec = ContextProcessor.parse_context_sections(raw_context)
        hl_ent_h, hl_ent_rows = sec["hl_ent"]
        hl_rel_h, hl_rel_rows = sec["hl_rel"]
        src_h, src_rows = sec["src"]
        ll_ent_h, ll_ent_rows = sec["ll_ent"]
        ll_rel_h, ll_rel_rows = sec["ll_rel"]

        if not any((hl_ent_h, hl_rel_h, src_h, ll_ent_h, ll_rel_h)):
            diagnostics["fallback_to_raw"] = True
            diagnostics["fallback_reason"] = "PathRAG context sections could not be parsed"
            diagnostics["compression_mode"] = "raw"
            return (raw_context, diagnostics) if return_diagnostics else raw_context

        hl_ent_idx = ContextProcessor.index_map(hl_ent_h)
        ll_ent_idx = ContextProcessor.index_map(ll_ent_h)
        hl_rel_idx = ContextProcessor.index_map(hl_rel_h)
        ll_rel_idx = ContextProcessor.index_map(ll_rel_h)
        src_idx = ContextProcessor.index_map(src_h)

        def compact_desc(desc: str, max_len: int) -> str:
            return ContextProcessor.compact_text_units(
                desc,
                max_len=max_len,
                profile=profile,
                query_weight=query_overlap_weight,
                exact_entity_weight=exact_entity_weight,
                exact_phrase_weight=exact_phrase_weight,
                number_weight=number_fact_weight,
                trigger_weight=trigger_weight,
                semantic_proxy_weight=semantic_proxy_weight,
                position_weight=position_weight,
                mmr_lambda=0.0,
            )

        # ----------------------------- entities -----------------------------
        entity_map: dict[str, dict[str, Any]] = {}

        def upsert_entity(name: str, etype: str, desc: str, rank: Any = 0.0, prefer_desc: bool = False) -> None:
            name = TextUtil.clean_csv_field(name)
            if not name:
                return
            etype = TextUtil.clean_csv_field(etype) or "UNKNOWN"
            rank_v = TextUtil.parse_rank(rank, 0.0)
            compact = compact_desc(TextUtil.clean_csv_field(desc), entity_desc_chars)
            cur = entity_map.get(name)
            if cur is None:
                entity_map[name] = {
                    "type": etype,
                    "description": compact,
                    "rank": rank_v,
                    "order": len(entity_map),
                }
                return
            if etype and cur.get("type") == "UNKNOWN":
                cur["type"] = etype
            cur["rank"] = max(float(cur.get("rank", 0.0) or 0.0), rank_v)
            if prefer_desc and compact:
                cur["description"] = compact
            elif not cur.get("description") and compact:
                cur["description"] = compact

        for row in hl_ent_rows:
            upsert_entity(
                ContextProcessor.row_get(row, hl_ent_idx, "entity"),
                ContextProcessor.row_get(row, hl_ent_idx, "type", "UNKNOWN"),
                ContextProcessor.row_get(row, hl_ent_idx, "description"),
                ContextProcessor.row_get(row, hl_ent_idx, "rank", "0"),
                prefer_desc=True,
            )
        for row in ll_ent_rows:
            upsert_entity(
                ContextProcessor.row_get(row, ll_ent_idx, "entity"),
                ContextProcessor.row_get(row, ll_ent_idx, "type", "UNKNOWN"),
                ContextProcessor.row_get(row, ll_ent_idx, "description"),
                ContextProcessor.row_get(row, ll_ent_idx, "rank", "0"),
                prefer_desc=False,
            )

        # ---------------------------- relations -----------------------------
        relation_items: list[dict[str, Any]] = []
        for row in hl_rel_rows:
            src = ContextProcessor.row_get(row, hl_rel_idx, "source")
            tgt = ContextProcessor.row_get(row, hl_rel_idx, "target")
            if not src or not tgt:
                continue
            kw = ContextProcessor.row_get(row, hl_rel_idx, "keywords")
            desc = ContextProcessor.row_get(row, hl_rel_idx, "description")
            relation_items.append({
                "source": src,
                "target": tgt,
                "keywords": compact_desc(kw or desc or "related", relation_label_chars),
                "weight": TextUtil.parse_float(ContextProcessor.row_get(row, hl_rel_idx, "weight"), 0.0),
                "rank": TextUtil.parse_float(ContextProcessor.row_get(row, hl_rel_idx, "rank"), 0.0),
                "description": compact_desc(desc, relation_desc_chars),
                "order": len(relation_items),
            })

        ll_context_col = ll_rel_idx.get("context", 1 if len(ll_rel_h) > 1 else 0)
        for row in ll_rel_rows:
            if ll_context_col is None or ll_context_col >= len(row):
                continue
            row_entities, row_edges = ContextProcessor.parse_ll_context_row(row[ll_context_col])
            for name, etype, desc in row_entities:
                upsert_entity(name, etype, desc, rank=0.0, prefer_desc=False)
            for src, tgt, kw, desc in row_edges:
                if src and tgt:
                    relation_items.append({
                        "source": src,
                        "target": tgt,
                        "keywords": compact_desc(kw or "related", relation_label_chars),
                        "weight": 0.0,
                        "rank": 0.0,
                        "description": compact_desc(desc, relation_desc_chars),
                        "order": len(relation_items),
                    })

        # ------------------------- raw source ranking ------------------------
        raw_source_items: list[dict[str, Any]] = []
        src_content_col = src_idx.get("content", 1 if len(src_h) > 1 else 0)
        seen_full_sources: set[str] = set()
        if src_content_col is not None:
            for row_i, row in enumerate(src_rows):
                if src_content_col >= len(row):
                    continue
                full = re.sub(r"\[SOURCE_FILE\]\s+\S+", "", str(row[src_content_col] or "")).strip()
                full = TextUtil.clean_csv_field(full)
                norm = re.sub(r"\W+", " ", full.lower()).strip()
                if not full or not norm or norm in seen_full_sources:
                    continue
                if ContextProcessor.is_low_quality_source(
                    full,
                    min_chars=min_source_content_chars,
                    question_profile=profile,
                ):
                    continue
                seen_full_sources.add(norm)
                f = ContextProcessor.text_features(profile, full)
                score = (
                    max(5.0, query_overlap_weight) * f["overlap"]
                    + exact_entity_weight * f["entity_hits"]
                    + exact_phrase_weight * f["phrase_hits"]
                    + number_fact_weight * f["numeric_fact"]
                    + trigger_weight * f["trigger"]
                    + semantic_proxy_weight * f["semantic_proxy"]
                    + position_weight / (1 + row_i)
                    + 0.90 * len(f["evidence_aspect_hits"])
                )
                raw_source_items.append({
                    "full_text": full,
                    "score": score,
                    "orig_idx": row_i,
                    "full_features": f,
                })
        raw_source_items.sort(key=lambda x: (x["score"], -x["orig_idx"]), reverse=True)

        def build_source_candidates(core_chars: int, normal_chars: int) -> list[dict[str, Any]]:
            candidates: list[dict[str, Any]] = []
            seen_excerpt: set[str] = set()
            for rank_i, item in enumerate(raw_source_items[:max_source_candidates]):
                is_core = rank_i < max(0, core_source_count)
                excerpt = ContextProcessor.source_excerpt(
                    item["full_text"],
                    max_len=core_chars if is_core else normal_chars,
                    question_profile=profile,
                    min_chars=min_source_content_chars,
                    query_weight=max(5.0, query_overlap_weight),
                    exact_entity_weight=exact_entity_weight,
                    exact_phrase_weight=exact_phrase_weight,
                    number_weight=number_fact_weight,
                    trigger_weight=trigger_weight,
                    semantic_proxy_weight=semantic_proxy_weight,
                    position_weight=position_weight,
                    mmr_lambda=0.0,
                )
                norm = re.sub(r"\W+", " ", excerpt.lower()).strip()
                if not excerpt or not norm or norm in seen_excerpt:
                    continue
                seen_excerpt.add(norm)
                f = ContextProcessor.text_features(profile, excerpt)
                # Direct source evidence requires more than an isolated entity mention.
                evidence_signal = bool(
                    f["phrase_hits"] > 0
                    or f["numeric_fact"] > 0
                    or f["predicate_hits"] > 0
                    or f["complete_sentence"]
                )
                matched = bool(
                    f["phrase_hits"] > 0
                    or f["overlap_count"] >= 2
                    or (f["entity_hits"] > 0 and evidence_signal)
                    or bool(f["evidence_aspect_hits"])
                )
                score = float(item["score"]) + 0.75 * len(f["evidence_aspect_hits"])
                row_out = ["0", f"{score:.3f}", excerpt]
                candidates.append(ContextProcessor._candidate_from_text(
                    text=excerpt,
                    row=row_out,
                    score=score,
                    orig_idx=int(item["orig_idx"]),
                    profile=profile,
                    matched=matched,
                    kind="source",
                    is_core=is_core,
                ))
            return candidates

        source_candidates = build_source_candidates(core_source_chars, normal_source_chars or source_chars)

        # ----------------------- relation candidates ------------------------
        rel_unique: list[dict[str, Any]] = []
        rel_seen: set[tuple[str, str, str, str]] = set()
        for item in relation_items:
            src_name = TextUtil.clean_csv_field(item.get("source", ""))
            tgt_name = TextUtil.clean_csv_field(item.get("target", ""))
            kw = TextUtil.clean_csv_field(item.get("keywords", "")) or "related"
            desc = TextUtil.clean_csv_field(item.get("description", ""))
            key = (src_name.lower(), tgt_name.lower(), kw.lower(), desc.lower())
            if not src_name or not tgt_name or key in rel_seen:
                continue
            rel_seen.add(key)
            rel_unique.append({**item, "source": src_name, "target": tgt_name, "keywords": kw, "description": desc})

        rank_norms = ContextProcessor._normalize_numeric([
            float(x.get("rank", 0.0) or 0.0) for x in rel_unique
        ])
        weight_norms = ContextProcessor._normalize_numeric([
            float(x.get("weight", 0.0) or 0.0) for x in rel_unique
        ])

        relation_candidates: list[dict[str, Any]] = []
        neighbor_counts: dict[str, int] = {}
        prelim: list[tuple[float, int, dict[str, Any], dict[str, Any], float]] = []
        intent_terms = set(profile.get("terms", set())) & ContextProcessor.QUESTION_CUES
        for i, item in enumerate(rel_unique):
            text = " ".join([item["source"], item["target"], item["keywords"], item["description"]])
            f = ContextProcessor.text_features(profile, text)
            endpoint_match = (
                ContextProcessor._entity_match(profile, item["source"])
                + ContextProcessor._entity_match(profile, item["target"])
            )
            score = (
                query_overlap_weight * f["overlap"]
                + exact_entity_weight * max(f["entity_hits"], endpoint_match)
                + exact_phrase_weight * f["phrase_hits"]
                + number_fact_weight * f["numeric_fact"]
                + trigger_weight * f["trigger"]
                + semantic_proxy_weight * f["semantic_proxy"]
                + rank_weight * rank_norms[i]
                + relation_weight_weight * weight_norms[i]
                + position_weight / (1 + int(item.get("order", i)))
                + 0.90 * len(f["evidence_aspect_hits"])
            )
            prelim.append((score, i, item, f, endpoint_match))

        prelim.sort(key=lambda x: (x[0], -x[1]), reverse=True)
        for score, i, item, f, endpoint_match in prelim:
            src_key = item["source"].lower()
            tgt_key = item["target"].lower()
            if max_neighbors_per_entity > 0:
                src_cap = max_neighbors_per_entity * (2 if ContextProcessor._entity_match(profile, item["source"]) > 0 else 1)
                tgt_cap = max_neighbors_per_entity * (2 if ContextProcessor._entity_match(profile, item["target"]) > 0 else 1)
                if neighbor_counts.get(src_key, 0) >= src_cap or neighbor_counts.get(tgt_key, 0) >= tgt_cap:
                    continue
            relation_terms = f["terms"]
            intent_overlap = len(intent_terms & relation_terms)
            matched = bool(
                f["phrase_hits"] > 0
                or f["overlap_count"] >= 2
                or (
                    endpoint_match > 0
                    and (
                        intent_overlap > 0
                        or f["predicate_hits"] > 0
                        or f["numeric_fact"] > 0
                        or bool(f["evidence_aspect_hits"])
                    )
                )
            )
            neighbor_counts[src_key] = neighbor_counts.get(src_key, 0) + 1
            neighbor_counts[tgt_key] = neighbor_counts.get(tgt_key, 0) + 1
            row_out = [
                "0", f"{score:.3f}", item["source"], item["target"],
                item["keywords"], f"{float(item.get('weight', 0.0) or 0.0):.4g}",
                f"{float(item.get('rank', 0.0) or 0.0):.4g}", item["description"],
            ]
            relation_candidates.append(ContextProcessor._candidate_from_text(
                text=" ".join(row_out[2:]),
                row=row_out,
                score=score,
                orig_idx=int(item.get("order", i)),
                profile=profile,
                matched=matched,
                kind="relation",
            ))
            if len(relation_candidates) >= max_relation_candidates:
                break

        # ------------------------- entity candidates ------------------------
        entity_items = list(entity_map.items())
        entity_rank_norms = ContextProcessor._normalize_numeric([
            float(data.get("rank", 0.0) or 0.0) for _, data in entity_items
        ])
        entity_candidates: list[dict[str, Any]] = []
        for i, ((name, data), rank_norm) in enumerate(zip(entity_items, entity_rank_norms)):
            etype = TextUtil.clean_csv_field(data.get("type", "UNKNOWN")) or "UNKNOWN"
            desc = TextUtil.clean_csv_field(data.get("description", ""))
            text_value = " ".join([name, etype, desc])
            f = ContextProcessor.text_features(profile, text_value)
            entity_match = ContextProcessor._entity_match(profile, name)
            score = (
                query_overlap_weight * f["overlap"]
                + exact_entity_weight * max(f["entity_hits"], entity_match)
                + exact_phrase_weight * f["phrase_hits"]
                + number_fact_weight * f["numeric_fact"]
                + 0.5 * trigger_weight * f["trigger"]
                + semantic_proxy_weight * f["semantic_proxy"]
                + rank_weight * rank_norm
                + position_weight / (1 + int(data.get("order", i)))
                + 0.5 * len(f["evidence_aspect_hits"])
            )
            rank_v = float(data.get("rank", 0.0) or 0.0)
            row_out = [
                "0", f"{score:.3f}", name, etype,
                str(int(rank_v)) if rank_v.is_integer() else f"{rank_v:.2f}", desc,
            ]
            entity_candidates.append(ContextProcessor._candidate_from_text(
                text=text_value,
                row=row_out,
                score=score,
                orig_idx=int(data.get("order", i)),
                profile=profile,
                matched=(f["overlap_count"] > 0 or f["entity_hits"] > 0 or entity_match > 0),
                kind="entity",
            ))

        diagnostics["candidate_counts"] = {
            "source": len(source_candidates),
            "relation": len(relation_candidates),
            "entity": len(entity_candidates),
        }

        any_matched_source = any(c.get("matched") for c in source_candidates)
        any_matched_relation = any(c.get("matched") for c in relation_candidates)
        if fallback_to_raw_on_no_evidence and not any_matched_source and not any_matched_relation:
            diagnostics["fallback_to_raw"] = True
            diagnostics["fallback_reason"] = "no strictly query-matched source or relation evidence"
            diagnostics["compression_mode"] = "raw"
            return (raw_context, diagnostics) if return_diagnostics else raw_context
        if fallback_to_raw_on_no_evidence and not source_candidates:
            diagnostics["fallback_to_raw"] = True
            diagnostics["fallback_reason"] = "no usable source evidence after parsing and filtering"
            diagnostics["compression_mode"] = "raw"
            return (raw_context, diagnostics) if return_diagnostics else raw_context

        ent_header = ["id", "score", "entity", "type", "rank", "summary"]
        rel_header = ["id", "score", "source", "target", "relation", "weight", "rank", "evidence"]
        src_header = ["id", "score", "content"]
        all_aspects = set(range(len(profile["aspects"])))
        source_similarity_cache: dict[tuple[int, int], float] = {}
        relation_similarity_cache: dict[tuple[int, int], float] = {}

        def run_selection(
            cur_budgets: dict[str, int],
            cur_sources: list[dict[str, Any]],
            *,
            src_mmr: float,
            rel_mmr: float,
            duplicate_threshold: float,
        ):
            src_sel, src_diag = ContextProcessor.select_candidates_by_budget(
                header=src_header,
                candidates=cur_sources,
                max_tokens=cur_budgets["source"],
                mmr_lambda=src_mmr,
                ensure_aspects=True,
                required_aspects=all_aspects,
                max_candidates=max_source_candidates,
                similarity_cache=source_similarity_cache,
                deadline=deadline,
                near_duplicate_threshold=duplicate_threshold,
                preselect_core=True,
            )
            remaining_aspects = all_aspects - set(src_diag["evidence_covered_aspects"])
            rel_sel, rel_diag = ContextProcessor.select_candidates_by_budget(
                header=rel_header,
                candidates=relation_candidates,
                max_tokens=cur_budgets["relation"],
                mmr_lambda=rel_mmr,
                ensure_aspects=bool(remaining_aspects),
                required_aspects=remaining_aspects,
                max_candidates=max_relation_candidates,
                similarity_cache=relation_similarity_cache,
                deadline=deadline,
                near_duplicate_threshold=duplicate_threshold,
                preselect_core=False,
            )
            ent_sel, ent_diag = ContextProcessor.select_top_by_budget(
                header=ent_header,
                candidates=entity_candidates,
                max_tokens=cur_budgets["entity"],
                max_candidates=max_entity_candidates,
            )
            return src_sel, rel_sel, ent_sel, src_diag, rel_diag, ent_diag

        def selection_summary(src_diag: dict[str, Any], rel_diag: dict[str, Any], ent_diag: dict[str, Any]) -> dict[str, Any]:
            used_total = max(1, int(src_diag["used_tokens"] + rel_diag["used_tokens"] + ent_diag["used_tokens"]))
            entity_cov = set(src_diag.get("entity_covered_aspects", [])) | set(rel_diag.get("entity_covered_aspects", []))
            evidence_cov = set(src_diag.get("evidence_covered_aspects", [])) | set(rel_diag.get("evidence_covered_aspects", []))
            total_aspects = len(profile["aspects"])
            return {
                "used_total": used_total,
                "source_token_share": src_diag["used_tokens"] / used_total,
                "relation_token_share": rel_diag["used_tokens"] / used_total,
                "entity_token_share": ent_diag["used_tokens"] / used_total,
                "entity_coverage_rate": len(entity_cov) / total_aspects if total_aspects else 1.0,
                "evidence_coverage_rate": len(evidence_cov) / total_aspects if total_aspects else 1.0,
                "entity_covered_aspects": sorted(entity_cov),
                "evidence_covered_aspects": sorted(evidence_cov),
            }

        src_sel, rel_sel, ent_sel, src_diag, rel_diag, ent_diag = run_selection(
            budgets,
            source_candidates,
            src_mmr=source_mmr_lambda,
            rel_mmr=relation_mmr_lambda,
            duplicate_threshold=near_duplicate_threshold,
        )

        # Transfer all currently unused capacity to source evidence first.  The
        # relation/entity budgets are pinned to their actual use, preventing them
        # from expanding again and consuming the reclaimed capacity.
        used_total = src_diag["used_tokens"] + rel_diag["used_tokens"] + ent_diag["used_tokens"]
        unused = max(0, target_context_tokens - used_total)
        if unused > 64:
            budgets = {
                "source": int(src_diag["used_tokens"] + unused),
                "relation": int(rel_diag["used_tokens"]),
                "entity": int(ent_diag["used_tokens"]),
            }
            src_sel, rel_sel, ent_sel, src_diag, rel_diag, ent_diag = run_selection(
                budgets,
                source_candidates,
                src_mmr=source_mmr_lambda,
                rel_mmr=relation_mmr_lambda,
                duplicate_threshold=near_duplicate_threshold,
            )

        summary = selection_summary(src_diag, rel_diag, ent_diag)
        safe_reasons: list[str] = []
        if bool(qclass["high_risk"]):
            safe_reasons.append("high-risk list/comparison/measures/history question")
        if src_diag["matched_count"] < min_matched_sources:
            safe_reasons.append("too few directly matched source passages")
        if summary["evidence_coverage_rate"] < evidence_coverage_threshold:
            safe_reasons.append("evidence coverage below threshold")
        if summary["source_token_share"] < min_source_token_share:
            safe_reasons.append("actual source token share below threshold")
        if rel_diag["selected_count"] > max(10, 2 * max(1, src_diag["selected_count"])) and summary["source_token_share"] < 0.50:
            safe_reasons.append("relation-heavy selection with insufficient source evidence")

        if adaptive_compression and safe_reasons:
            diagnostics["safe_mode_triggered"] = True
            diagnostics["safe_mode_reasons"] = safe_reasons
            diagnostics["compression_mode"] = "safe"
            diagnostics["adaptive_rounds"] = 1
            safe_target = min(
                raw_tokens,
                max_target_context_tokens,
                max(target_context_tokens, int(raw_tokens * safe_retain_ratio)),
            )
            target_context_tokens = safe_target
            safe_budgets = {
                "source": int(safe_target * 0.60),
                "relation": int(safe_target * 0.28),
                "entity": safe_target - int(safe_target * 0.60) - int(safe_target * 0.28),
            }
            source_candidates = build_source_candidates(
                max(core_source_chars, safe_core_source_chars),
                max(normal_source_chars, safe_normal_source_chars),
            )
            budgets = safe_budgets
            src_sel, rel_sel, ent_sel, src_diag, rel_diag, ent_diag = run_selection(
                budgets,
                source_candidates,
                src_mmr=0.0,
                rel_mmr=0.0,
                duplicate_threshold=max(near_duplicate_threshold, 0.95),
            )
            used_total = src_diag["used_tokens"] + rel_diag["used_tokens"] + ent_diag["used_tokens"]
            unused = max(0, safe_target - used_total)
            if unused > 64:
                budgets = {
                    "source": int(src_diag["used_tokens"] + unused),
                    "relation": int(rel_diag["used_tokens"]),
                    "entity": int(ent_diag["used_tokens"]),
                }
                src_sel, rel_sel, ent_sel, src_diag, rel_diag, ent_diag = run_selection(
                    budgets,
                    source_candidates,
                    src_mmr=0.0,
                    rel_mmr=0.0,
                    duplicate_threshold=max(near_duplicate_threshold, 0.95),
                )
            summary = selection_summary(src_diag, rel_diag, ent_diag)

        diagnostics["target_context_tokens"] = target_context_tokens
        diagnostics["final_budgets"] = budgets
        diagnostics["selection"] = {"source": src_diag, "relation": rel_diag, "entity": ent_diag}
        diagnostics["entity_coverage_rate"] = summary["entity_coverage_rate"]
        diagnostics["evidence_coverage_rate"] = summary["evidence_coverage_rate"]
        diagnostics["aspect_coverage_rate"] = summary["evidence_coverage_rate"]
        diagnostics["entity_covered_aspects"] = summary["entity_covered_aspects"]
        diagnostics["evidence_covered_aspects"] = summary["evidence_covered_aspects"]
        diagnostics["matched_sources"] = src_diag["matched_count"]
        diagnostics["matched_relations"] = rel_diag["matched_count"]
        diagnostics["actual_source_tokens"] = src_diag["used_tokens"]
        diagnostics["actual_relation_tokens"] = rel_diag["used_tokens"]
        diagnostics["actual_entity_tokens"] = ent_diag["used_tokens"]
        diagnostics["source_token_share"] = summary["source_token_share"]
        diagnostics["relation_token_share"] = summary["relation_token_share"]
        diagnostics["entity_token_share"] = summary["entity_token_share"]
        diagnostics["core_source_count"] = core_source_count
        diagnostics["selected_core_sources"] = src_diag.get("core_selected_count", 0)
        diagnostics["deadline_hit"] = bool(src_diag.get("deadline_hit") or rel_diag.get("deadline_hit"))

        if fallback_to_raw_on_no_evidence and (
            not src_sel
            or (
                summary["evidence_coverage_rate"] < raw_fallback_evidence_threshold
                and src_diag["matched_count"] == 0
            )
        ):
            diagnostics["fallback_to_raw"] = True
            diagnostics["fallback_reason"] = "safe compression could not preserve minimum direct evidence"
            diagnostics["compression_mode"] = "raw"
            return (raw_context, diagnostics) if return_diagnostics else raw_context

        if not src_sel and not rel_sel and not ent_sel:
            diagnostics["fallback_to_raw"] = True
            diagnostics["fallback_reason"] = "selection produced no rows"
            diagnostics["compression_mode"] = "raw"
            return (raw_context, diagnostics) if return_diagnostics else raw_context

        compressed = f"""
-----retrieved-context-----
Use the following query-matched evidence, relations, and supporting entities.
Prioritize evidence snippets and relation evidence. Treat isolated entity names as supporting clues only.

-----supporting-evidence-----
```csv
{ContextProcessor.csv_from_rows(src_header, src_sel)}
```
-----relevant-relations-----
```csv
{ContextProcessor.csv_from_rows(rel_header, rel_sel)}
```
-----supporting-entities-----
```csv
{ContextProcessor.csv_from_rows(ent_header, ent_sel)}
```
""".strip() + "\n"

        diagnostics["transform_internal_seconds"] = time.perf_counter() - compression_start
        diagnostics["compressed_context_tokens"] = len(encode_string_by_tiktoken(compressed))
        diagnostics["compression_ratio"] = diagnostics["compressed_context_tokens"] / raw_tokens if raw_tokens > 0 else 0.0
        return (compressed, diagnostics) if return_diagnostics else compressed

class QAReader:
    @staticmethod
    def _as_answer_list(x: Any) -> list[str]:
        if x is None:
            return []
        if isinstance(x, list):
            return [str(v).strip() for v in x if str(v).strip()]
        if isinstance(x, str):
            return [x.strip()] if x.strip() else []
        return [str(x).strip()] if str(x).strip() else []

    @staticmethod
    def read(path: str) -> list[QASample]:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Question file not found: {p}")
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            return []

        samples: list[QASample] = []
        if text.startswith("["):
            arr = json.loads(text)
            for i, item in enumerate(arr):
                if isinstance(item, str):
                    q = item.strip()
                    if q:
                        samples.append(QASample(qid=f"q_{i}", question=q, answers=[]))
                elif isinstance(item, dict):
                    q = str(item.get("question") or item.get("input") or "").strip()
                    if q:
                        samples.append(
                            QASample(
                                qid=str(item.get("qid") or item.get("_id") or f"q_{i}"),
                                question=q,
                                answers=QAReader._as_answer_list(item.get("answers")),
                                context_id=str(item.get("context_id") or ""),
                                title=str(item.get("title") or ""),
                            )
                        )
            return samples

        for i, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                item = json.loads(line)
                q = str(item.get("question") or item.get("input") or "").strip()
                if q:
                    samples.append(
                        QASample(
                            qid=str(item.get("qid") or item.get("_id") or f"q_{i}"),
                            question=q,
                            answers=QAReader._as_answer_list(item.get("answers")),
                            context_id=str(item.get("context_id") or ""),
                            title=str(item.get("title") or ""),
                        )
                    )
            else:
                samples.append(QASample(qid=f"q_{i}", question=line, answers=[]))
        return samples

    @staticmethod
    def limit(samples: list[QASample], limit: int) -> list[QASample]:
        if limit is None or limit <= 0:
            return samples
        return samples[:limit]

    @staticmethod
    def repeat(samples: list[QASample], rounds: int) -> list[QASample]:
        out: list[QASample] = []
        for r in range(max(1, rounds)):
            for s in samples:
                out.append(
                    QASample(
                        qid=f"{s.qid}__round_{r}",
                        question=s.question,
                        answers=s.answers,
                        context_id=s.context_id,
                        title=s.title,
                    )
                )
        return out

CALIBRATED_JUDGE_TEMPLATE = """你是严格的 QA / RAG 质量评估器。请采用 reference-first 评分规则。

你会看到：
1. 用户问题
2. 数据集参考答案（主标准）
3. 统一参考上下文（辅助标准）
4. 待评估答案

评分优先级：
1. 数据集参考答案是主要 ground truth。首先判断待评估答案是否覆盖参考答案的关键语义。
2. 统一参考上下文只作为辅助：用于验证额外细节、判断语义等价、识别幻觉或矛盾。
3. 不要因为待评估答案没有覆盖“只出现在上下文、但参考答案没有要求”的额外细节而扣分。
4. 不要奖励冗长。简洁但完整覆盖参考答案的回答应给高分。
5. 只有当额外内容重要、误导、与参考答案/上下文矛盾或无依据时，才作为 unsupported / incorrect 扣分。

用户问题：
{question}

数据集参考答案：
{reference_answer}

统一参考上下文（辅助验证用，可能被截断）：
{context}

待评估答案：
{candidate_answer}

请先从数据集参考答案中抽取 2 到 6 个关键点，然后逐项判断待评估答案是否覆盖。

只输出 JSON，字段如下：
{{
  "reference_key_points": [
    {{"point": "参考答案关键点", "status": "covered|partial|missing"}}
  ],
  "label": "perfect|acceptable|missing|incorrect",
  "reference_correctness": 0.0,
  "reference_coverage": 0.0,
  "evidence_faithfulness": 0.0,
  "answer_relevance": 0.0,
  "incorrect_claims": ["与参考答案或上下文矛盾的重要错误"],
  "unsupported_extra_claims": ["参考答案未要求且上下文不支持的重要额外内容"],
  "missing_reference_points": ["遗漏的参考答案关键点"],
  "reason": "简短说明"
}}

打分要求：
- reference_correctness：0-10，核心答案语义正确性；如存在与参考答案矛盾的结论，应显著扣分。
- reference_coverage：0-10，参考答案关键点覆盖度；covered=完整覆盖，partial=部分覆盖，missing=遗漏。
- evidence_faithfulness：0-10，重要额外陈述是否能被参考答案或统一上下文支持。
- answer_relevance：0-10，是否直接回答问题、是否跑题。
- label：perfect=正确完整且无幻觉；acceptable=基本正确有轻微遗漏/无害额外信息；missing=没有回答核心问题但没有严重错误；incorrect=错误、矛盾或严重幻觉。
- 只输出 JSON，不要输出额外文本。
"""

class MetricsClient:
    # Candidate names cover recent vLLM releases plus legacy aliases. Histogram
    # averages are calculated from phase deltas of *_sum and *_count.
    CORE_CANDIDATES = {
        "ttft_sum": [
            "vllm:time_to_first_token_seconds_sum",
            "vllm:request_time_to_first_token_seconds_sum",
            "vllm:request_ttft_seconds_sum",
            "sglang:time_to_first_token_seconds_sum",
        ],
        "ttft_count": [
            "vllm:time_to_first_token_seconds_count",
            "vllm:request_time_to_first_token_seconds_count",
            "vllm:request_ttft_seconds_count",
            "sglang:time_to_first_token_seconds_count",
        ],
        "e2e_sum": [
            "vllm:e2e_request_latency_seconds_sum",
            "sglang:e2e_request_latency_seconds_sum",
        ],
        "e2e_count": [
            "vllm:e2e_request_latency_seconds_count",
            "sglang:e2e_request_latency_seconds_count",
        ],
        "queue_sum": [
            "vllm:request_queue_time_seconds_sum",
            "vllm:time_in_queue_requests_sum",
            "vllm:request_queue_seconds_sum",
            "sglang:queue_time_seconds_sum",
        ],
        "queue_count": [
            "vllm:request_queue_time_seconds_count",
            "vllm:time_in_queue_requests_count",
            "vllm:request_queue_seconds_count",
            "sglang:queue_time_seconds_count",
        ],
        "prefill_sum": [
            "vllm:request_prefill_time_seconds_sum",
        ],
        "prefill_count": [
            "vllm:request_prefill_time_seconds_count",
        ],
        "decode_sum": [
            "vllm:request_decode_time_seconds_sum",
        ],
        "decode_count": [
            "vllm:request_decode_time_seconds_count",
        ],
        "tpot_sum": [
            "vllm:inter_token_latency_seconds_sum",
            "vllm:request_time_per_output_token_seconds_sum",
            "vllm:time_per_output_token_seconds_sum",
        ],
        "tpot_count": [
            "vllm:inter_token_latency_seconds_count",
            "vllm:request_time_per_output_token_seconds_count",
            "vllm:time_per_output_token_seconds_count",
        ],
        "prompt_tokens_sum": [
            "vllm:request_prompt_tokens_sum",
            "vllm:prompt_tokens_sum",
            "vllm:prompt_tokens_total",
            "sglang:prompt_tokens_total",
            "sglang:prompt_tokens_histogram_sum",
        ],
        "generation_tokens_sum": [
            "vllm:request_generation_tokens_sum",
            "vllm:generation_tokens_sum",
            "vllm:generation_tokens_total",
            "sglang:generation_tokens_total",
            "sglang:generation_tokens_histogram_sum",
        ],
        "request_count": [
            "vllm:request_success_total",
            "vllm:request_success",
            "sglang:num_requests_total",
        ],
        "preemptions": [
            "vllm:num_preemptions_total",
            "vllm:num_preemptions",
        ],
        "running": [
            "vllm:num_requests_running",
            "sglang:num_running_reqs",
        ],
        "waiting": [
            "vllm:num_requests_waiting",
            "sglang:num_queue_reqs",
        ],
    }


    @staticmethod
    def read_raw_metrics_text(metrics_url: str) -> str:
        if not metrics_url:
            return ""
        try:
            with urllib.request.urlopen(metrics_url, timeout=10) as resp:
                return resp.read().decode("utf-8", "ignore")
        except Exception:
            return ""

    @staticmethod
    def _parse_prometheus_numeric_lines(text: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            name, value = parts
            try:
                out[name] = float(value)
            except Exception:
                continue
        return out

    @staticmethod
    def _base_metric_name(metric_line_name: str) -> str:
        return metric_line_name.split("{", 1)[0].strip()

    @staticmethod
    def _sum_metric_candidates(raw: dict[str, float], candidates: list[str]) -> float:
        candidates_set = set(candidates)
        return sum(float(v) for k, v in raw.items() if MetricsClient._base_metric_name(k) in candidates_set)

    @staticmethod
    def read(metrics_url: str) -> dict[str, float]:
        raw = MetricsClient._parse_prometheus_numeric_lines(MetricsClient.read_raw_metrics_text(metrics_url))
        return {name: MetricsClient._sum_metric_candidates(raw, cands) for name, cands in MetricsClient.CORE_CANDIDATES.items()}

    @staticmethod
    def read_prefix_cache_metrics(metrics_url: str) -> dict[str, float]:
        raw = MetricsClient._parse_prometheus_numeric_lines(MetricsClient.read_raw_metrics_text(metrics_url))
        return {k: float(v) for k, v in raw.items() if "prefix" in k.lower() or "cache" in k.lower()}

    @staticmethod
    def diff_metric_maps(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
        return {k: float(after.get(k, 0.0)) - float(before.get(k, 0.0)) for k in sorted(set(before) | set(after))}

    @staticmethod
    def summarize_prefix_cache_delta(delta: dict[str, float]) -> dict[str, float]:
        def sum_if(*needles: str, exclude: tuple[str, ...] = ()) -> float:
            total = 0.0
            for k, v in delta.items():
                low = k.lower()
                if all(n in low for n in needles) and not any(e in low for e in exclude):
                    total += float(v)
            return total
        prefix_queries = sum_if("prefix", "quer") + sum_if("prefix", "request")
        cache_queries = sum_if("cache", "quer")
        prefix_hits = sum_if("prefix", "hit", exclude=("token",))
        cache_hits = sum_if("cache", "hit", exclude=("token",))
        hit_tokens = sum_if("prefix", "hit", "token") + sum_if("cache", "hit", "token") + sum_if("prefill", "cache", "token")
        effective_queries = prefix_queries if prefix_queries > 0 else cache_queries
        effective_hits = prefix_hits if prefix_hits > 0 else cache_hits
        return {
            "prefix_cache_queries_delta": effective_queries,
            "prefix_cache_hits_delta": effective_hits,
            "prefix_cache_hit_rate": effective_hits / effective_queries if effective_queries > 0 else 0.0,
            "prefix_cache_hit_tokens_delta": hit_tokens,
        }

    @staticmethod
    async def wait_idle(*, metrics_url: str, timeout_seconds: float = 120.0, stable_checks: int = 3, poll_seconds: float = 0.5) -> None:
        deadline = time.time() + timeout_seconds
        stable = 0
        last = MetricsClient.read(metrics_url)
        while time.time() < deadline:
            await asyncio.sleep(poll_seconds)
            cur = MetricsClient.read(metrics_url)
            running = cur.get("running", 0.0)
            waiting = cur.get("waiting", 0.0)
            if running <= 0.0 and waiting <= 0.0:
                same = True
                for k in ("ttft_count", "prompt_tokens_sum", "generation_tokens_sum"):
                    if abs(cur.get(k, 0.0) - last.get(k, 0.0)) > 1e-9:
                        same = False
                        break
                stable = stable + 1 if same else 0
            else:
                stable = 0
            if stable >= stable_checks:
                return
            last = cur
        raise TimeoutError("vLLM engine did not become idle in time")

class BenchmarkAnalysis:
    @staticmethod
    def mean(xs: list[float]) -> float:
        return statistics.mean(xs) if xs else 0.0

    @staticmethod
    def percentile(xs: list[float], q: float) -> float:
        if not xs:
            return 0.0
        ys = sorted(xs)
        k = (len(ys) - 1) * q
        f = int(k)
        c = min(f + 1, len(ys) - 1)
        if f == c:
            return ys[f]
        return ys[f] + (ys[c] - ys[f]) * (k - f)

    @staticmethod
    def quality_mean(results: list[SampleResult]) -> dict[str, float]:
        qs = [r.quality for r in results if r.quality]
        if not qs:
            return {}
        def m(key: str) -> float:
            return BenchmarkAnalysis.mean([float(q.get(key, 0.0) or 0.0) for q in qs])
        return {
            "quality_final_mean": m("final_score"),
            "reference_correctness_mean": m("reference_correctness"),
            "reference_coverage_mean": m("reference_coverage"),
            "evidence_faithfulness_mean": m("evidence_faithfulness"),
            "relevance_mean": m("relevance"),
            "incorrect_count_mean": m("incorrect_count"),
            "unsupported_count_mean": m("unsupported_count"),
            "missing_count_mean": m("missing_count"),
        }

    @staticmethod
    def win_rate(baseline: list[SampleResult], compression: list[SampleResult], tie_threshold: float = 0.15) -> dict[str, Any]:
        """Score-based win rate with half-tie allocation.

        Only the absolute judge final_score is used. Ties within tie_threshold
        are split equally: each tie contributes 0.5 win to baseline and 0.5
        win to compression, so the two adjusted win rates sum to 100%.
        """
        b_by_idx = {r.sample_index: r for r in baseline}
        c_by_idx = {r.sample_index: r for r in compression}
        pairs: list[dict[str, Any]] = []
        strict = {"baseline": 0, "compression": 0, "tie": 0}
        adjusted_baseline = 0.0
        adjusted_compression = 0.0
        for idx in sorted(set(b_by_idx) & set(c_by_idx)):
            b = b_by_idx[idx]
            c = c_by_idx[idx]
            bq = float((b.quality or {}).get("final_score", 0.0) or 0.0)
            cq = float((c.quality or {}).get("final_score", 0.0) or 0.0)
            delta = cq - bq
            if abs(delta) <= tie_threshold:
                strict_winner = "tie"
                b_alloc, c_alloc = 0.5, 0.5
            elif delta > 0:
                strict_winner = "compression"
                b_alloc, c_alloc = 0.0, 1.0
            else:
                strict_winner = "baseline"
                b_alloc, c_alloc = 1.0, 0.0
            strict[strict_winner] += 1
            adjusted_baseline += b_alloc
            adjusted_compression += c_alloc
            pairs.append({
                "sample_index": idx,
                "qid": b.qid,
                "question": b.question,
                "baseline_score": bq,
                "compression_score": cq,
                "delta_compression_minus_baseline": delta,
                "strict_winner": strict_winner,
                "allocated_baseline_win": b_alloc,
                "allocated_compression_win": c_alloc,
                "tie_threshold": tie_threshold,
                "baseline_context_tokens": b.context_tokens,
                "compression_context_tokens": c.context_tokens,
                "baseline_final_prompt_tokens": b.final_prompt_tokens,
                "compression_final_prompt_tokens": c.final_prompt_tokens,
            })
        n = len(pairs)
        return {
            "protocol": "score_based_half_tie",
            "n_pairs": n,
            "strict_baseline_wins": strict["baseline"],
            "strict_compression_wins": strict["compression"],
            "strict_ties": strict["tie"],
            "strict_baseline_win_rate": strict["baseline"] / n if n else 0.0,
            "strict_compression_win_rate": strict["compression"] / n if n else 0.0,
            "strict_tie_rate": strict["tie"] / n if n else 0.0,
            "baseline_wins": adjusted_baseline,
            "compression_wins": adjusted_compression,
            "ties": strict["tie"],
            "baseline_win_rate": adjusted_baseline / n if n else 0.0,
            "compression_win_rate": adjusted_compression / n if n else 0.0,
            "win_rate_sum": (adjusted_baseline + adjusted_compression) / n if n else 0.0,
            "tie_allocation_policy": "each tie contributes 0.5 win to baseline and 0.5 win to compression",
            "tie_threshold": tie_threshold,
            "pairs": pairs,
        }
