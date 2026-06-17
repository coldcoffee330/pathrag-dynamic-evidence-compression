#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PathRAG dynamic evidence compression benchmark.

The benchmark compares two pipelines:

1. ``baseline``: PathRAG hybrid retrieval with the original context.
2. ``compression``: reuses the matching Baseline context and final-answer
   prompt, applies dynamic evidence-aware context reduction, and regenerates
   the answer.

The script reads the first ``test_limit`` records from ``question_file`` in
file order. A failure in one request, compression step, or judge call is
isolated to that sample so the remaining benchmark can continue.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from openai import AsyncOpenAI
except Exception as exc:  # pragma: no cover
    raise RuntimeError("The openai package is required for this benchmark.") from exc

# Official PathRAG imports. The run script adds the PathRAG root to PYTHONPATH.
from PathRAG import PathRAG, QueryParam  # type: ignore
from PathRAG.llm import jina_local_embedding, openai_embedding  # type: ignore
from PathRAG.utils import encode_string_by_tiktoken  # type: ignore
import PathRAG.operate as operate_module  # type: ignore

THIS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = THIS_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.evidence_compressor import (  # noqa: E402
    CALIBRATED_JUDGE_TEMPLATE,
    ContextProcessor,
    QAReader,
    QASample,
    TextUtil,
    qwen_chat_extra_body,
    strip_think_blocks,
)

sample_index_var: contextvars.ContextVar[int] = contextvars.ContextVar(
    "sample_index", default=-1
)
query_start_var: contextvars.ContextVar[float] = contextvars.ContextVar(
    "query_start", default=0.0
)


@dataclass
class GenerationOutput:
    text: str
    ttft_seconds: float
    e2e_seconds: float
    output_tokens: int
    effective_max_tokens: int
    overflow_retries: int
    request_retries: int


@dataclass
class LLMCall:
    call_index: int
    prompt: str
    system_prompt: str
    history_messages: Any
    rendered_prompt: str
    prompt_tokens: int
    output_text: str
    output_tokens: int
    model_ttft_seconds: float
    model_e2e_seconds: float
    pre_generation_seconds: float
    e2e_ttft_seconds: float


@dataclass
class PhaseResult:
    phase: str
    sample_index: int
    qid: str
    question: str
    reference_answers: list[str]
    raw_context: str
    context: str
    final_prompt: str
    answer: str
    raw_context_tokens: int
    context_tokens: int
    final_prompt_tokens: int
    answer_tokens: int
    transform_seconds: float
    query_analysis_seconds: float
    retrieval_context_seconds: float
    context_processing_seconds: float
    model_serving_ttft_seconds: float
    model_serving_e2e_seconds: float
    e2e_ttft_seconds: float
    e2e_latency_seconds: float
    status: str = "ok"
    error: str = ""
    prompt_context_replacements: int = 0
    quality: dict[str, Any] | None = None


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_name(text: str, max_len: int = 120) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))[:max_len].strip("_") or "sample"


def source_index_of(sample: QASample, fallback: int) -> int:
    """Return the file-order index attached during deterministic selection."""
    return int(getattr(sample, "source_index", fallback))


def select_samples(
    all_samples: list[QASample],
    test_limit: int,
) -> list[QASample]:
    """Select exactly the first ``test_limit`` records in file order.

    Dataset cleaning is performed by the user before running this benchmark.
    This function does not delete, exclude, replace, or reorder any record.
    """
    selected = QAReader.limit(all_samples, test_limit)
    if len(selected) < test_limit:
        raise RuntimeError(
            f"Expected at least {test_limit} samples, got {len(selected)}"
        )
    for source_index, sample in enumerate(selected):
        setattr(sample, "source_index", source_index)
    return selected

def build_messages(
    prompt: str,
    system_prompt: str = "",
    history_messages: Any = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": str(system_prompt)})
    if history_messages:
        if isinstance(history_messages, list):
            for message in history_messages:
                if isinstance(message, dict) and "role" in message and "content" in message:
                    messages.append(
                        {
                            "role": str(message.get("role") or "user"),
                            "content": str(message.get("content") or ""),
                        }
                    )
        else:
            messages.append({"role": "user", "content": str(history_messages)})
    messages.append({"role": "user", "content": str(prompt)})
    return messages


def render_prompt(
    prompt: str,
    system_prompt: str = "",
    history_messages: Any = None,
) -> str:
    lines: list[str] = []
    if system_prompt:
        lines.extend(["===== SYSTEM PROMPT =====", str(system_prompt), ""])
    if history_messages:
        lines.extend(
            [
                "===== HISTORY MESSAGES =====",
                json.dumps(history_messages, ensure_ascii=False, indent=2, default=str),
                "",
            ]
        )
    lines.extend(["===== USER PROMPT =====", str(prompt)])
    return "\n".join(lines).strip() + "\n"


def _context_variants(context: str) -> list[str]:
    candidates = [str(context or "")]
    stripped = str(context or "").strip()
    if stripped:
        candidates.extend([stripped, stripped + "\n"])
    # Preserve order while removing duplicates and empty strings.
    return list(dict.fromkeys(x for x in candidates if x))


def payload_contains_context(call: LLMCall, context: str) -> bool:
    if not context:
        return False
    rendered_history = json.dumps(call.history_messages, ensure_ascii=False, default=str)
    haystacks = [call.prompt, call.system_prompt, rendered_history, call.rendered_prompt]
    return any(variant in haystack for variant in _context_variants(context) for haystack in haystacks)


def _replace_text_exact(text: str, old_context: str, new_context: str) -> tuple[str, int]:
    value = str(text or "")
    for candidate in _context_variants(old_context):
        if candidate in value:
            return value.replace(candidate, new_context, 1), 1
    return value, 0


def _replace_history(value: Any, old_context: str, new_context: str) -> tuple[Any, int]:
    if isinstance(value, str):
        return _replace_text_exact(value, old_context, new_context)
    if isinstance(value, list):
        output: list[Any] = []
        total = 0
        for item in value:
            replaced, count = _replace_history(item, old_context, new_context)
            output.append(replaced)
            total += count
        return output, total
    if isinstance(value, dict):
        output_dict: dict[Any, Any] = {}
        total = 0
        for key, item in value.items():
            replaced, count = _replace_history(item, old_context, new_context)
            output_dict[key] = replaced
            total += count
        return output_dict, total
    return value, 0


def replace_context_in_payload(
    call: LLMCall,
    old_context: str,
    new_context: str,
) -> tuple[str, str, Any, int]:
    """Replace context only through exact payload matches.

    The old demo appended context when exact replacement failed, which could turn
    a keyword-analysis prompt into an answer-generation prompt. This version is
    intentionally conservative: a zero replacement count triggers a per-sample
    Baseline passthrough instead of constructing a malformed prompt.
    """
    prompt, count_prompt = _replace_text_exact(call.prompt, old_context, new_context)
    system_prompt, count_system = _replace_text_exact(
        call.system_prompt, old_context, new_context
    )
    history_messages, count_history = _replace_history(
        call.history_messages, old_context, new_context
    )
    return prompt, system_prompt, history_messages, count_prompt + count_system + count_history




class OpenAIStreamer:
    """OpenAI-compatible streaming client with retries and TTFT measurement."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        request_retries: int,
        overflow_retries: int,
        context_safety_tokens: int,
        min_output_tokens: int,
    ):
        self.model = model
        self.max_tokens = max(1, int(max_tokens))
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.request_retries = max(0, int(request_retries))
        self.overflow_retries = max(0, int(overflow_retries))
        self.context_safety_tokens = max(0, int(context_safety_tokens))
        self.min_output_tokens = max(1, int(min_output_tokens))
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    @staticmethod
    def _delta(chunk: Any) -> str:
        try:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                return ""
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                return ""
            content = getattr(delta, "content", None)
            if content is None and isinstance(delta, dict):
                content = delta.get("content")
            return str(content or "")
        except Exception:
            return ""

    @staticmethod
    def _parse_context_overflow(error_text: str) -> tuple[int, int] | None:
        text = str(error_text or "")
        context_match = re.search(
            r"maximum context length is\s+(\d+)\s+tokens", text, re.IGNORECASE
        )
        input_match = re.search(
            r"(?:prompt contains(?: at least)?|input(?: contains| has)?)\s+"
            r"(?:at least\s+)?(\d+)\s+input tokens",
            text,
            re.IGNORECASE,
        )
        if context_match and input_match:
            return int(context_match.group(1)), int(input_match.group(1))
        return None

    async def complete(
        self,
        *,
        prompt: str,
        system_prompt: str = "",
        history_messages: Any = None,
    ) -> GenerationOutput:
        messages = build_messages(prompt, system_prompt, history_messages)
        overall_start = time.perf_counter()
        effective_max_tokens = self.max_tokens
        overflow_count = 0
        request_retry_count = 0
        use_extra_body = True

        while True:
            parts: list[str] = []
            first_token_time: float | None = None
            try:
                request: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "max_tokens": effective_max_tokens,
                    "stream": True,
                }
                if use_extra_body:
                    request["extra_body"] = qwen_chat_extra_body(True)

                stream = await self.client.chat.completions.create(**request)
                async for chunk in stream:
                    delta = self._delta(chunk)
                    if delta and first_token_time is None:
                        first_token_time = time.perf_counter()
                    if delta:
                        parts.append(delta)

                end_time = time.perf_counter()
                answer = strip_think_blocks("".join(parts))
                return GenerationOutput(
                    text=answer,
                    ttft_seconds=(
                        first_token_time - overall_start
                        if first_token_time is not None
                        else 0.0
                    ),
                    e2e_seconds=end_time - overall_start,
                    output_tokens=(
                        len(encode_string_by_tiktoken(answer)) if answer else 0
                    ),
                    effective_max_tokens=effective_max_tokens,
                    overflow_retries=overflow_count,
                    request_retries=request_retry_count,
                )
            except TypeError as exc:
                if use_extra_body and "extra_body" in str(exc):
                    use_extra_body = False
                    continue
                raise
            except Exception as exc:
                overflow = self._parse_context_overflow(str(exc))
                if overflow is not None and overflow_count < self.overflow_retries:
                    context_window, input_tokens = overflow
                    available = context_window - input_tokens - self.context_safety_tokens
                    if available <= 0:
                        raise RuntimeError(
                            "Input prompt exceeds the model context window: "
                            f"input_tokens={input_tokens}, context_window={context_window}."
                        ) from exc
                    new_max_tokens = min(effective_max_tokens - 1, available)
                    if new_max_tokens < self.min_output_tokens:
                        new_max_tokens = max(1, available)
                    if new_max_tokens >= effective_max_tokens:
                        new_max_tokens = max(1, effective_max_tokens // 2)
                    overflow_count += 1
                    effective_max_tokens = int(new_max_tokens)
                    print(
                        "[WARN] Context overflow: "
                        f"max_tokens reduced to {effective_max_tokens}; retry={overflow_count}",
                        flush=True,
                    )
                    continue

                if request_retry_count < self.request_retries:
                    request_retry_count += 1
                    await asyncio.sleep(min(2.0, 0.5 * request_retry_count))
                    continue
                raise

    async def close(self) -> None:
        try:
            await self.client.close()
        except Exception:
            pass


class BenchmarkRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        if args.clean_output and args.resume_baseline:
            raise ValueError("--clean-output and --resume-baseline cannot be used together")
        if args.clean_output and self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.streamer = OpenAIStreamer(
            model=args.llm_model,
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            request_retries=args.request_retries,
            overflow_retries=args.context_overflow_retries,
            context_safety_tokens=args.context_safety_tokens,
            min_output_tokens=args.min_output_tokens,
        )
        self.judge_client = AsyncOpenAI(
            api_key=args.judge_api_key, base_url=args.judge_base_url
        )

        self.raw_contexts: dict[int, str] = {}
        self.baseline_calls: dict[int, list[LLMCall]] = {}
        self.baseline_results: list[PhaseResult] = []
        self.compression_results: list[PhaseResult] = []
        self.selected_source_indices: list[int] = []

    @staticmethod
    def disable_pathrag_cache() -> None:
        async def _disabled_handle_cache(*_args: Any, **_kwargs: Any):
            return None, None, None, None

        async def _disabled_save_cache(*_args: Any, **_kwargs: Any):
            return None

        operate_module.handle_cache = _disabled_handle_cache
        operate_module.save_to_cache = _disabled_save_cache

    def build_rag(self) -> PathRAG:
        """Create one PathRAG instance with a deepcopy-safe plain callback."""
        embedding_backend = os.getenv("EMBEDDING_BACKEND", "openai").strip().lower()
        embedding_func = (
            jina_local_embedding
            if embedding_backend in {"local_jina_v5", "jina_local", "local"}
            else openai_embedding
        )

        # PathRAG calls dataclasses.asdict(self) during initialization. A bound
        # method would make deepcopy traverse BenchmarkRunner and AsyncOpenAI's
        # unpicklable RLock. A local function object is deepcopy-safe.
        async def llm_callback(*args: Any, **kwargs: Any) -> str:
            return await self.pathrag_llm(*args, **kwargs)

        rag = PathRAG(
            working_dir=self.args.working_dir,
            llm_model_func=llm_callback,
            embedding_func=embedding_func,
            llm_model_name=self.args.llm_model,
        )
        if hasattr(rag, "cache_manager"):
            rag.cache_manager.enabled = False
            rag.cache_manager.node_cache.clear()
            rag.cache_manager.edge_cache.clear()
            rag.cache_manager.reset_stats()
        return rag

    async def pathrag_llm(self, *args: Any, **kwargs: Any) -> str:
        sample_index = sample_index_var.get()
        prompt = (
            str(args[0])
            if args
            else str(
                kwargs.get("prompt")
                or kwargs.get("query")
                or kwargs.get("user_prompt")
                or ""
            )
        )
        system_prompt = str(
            kwargs.get("system_prompt") or kwargs.get("system") or ""
        )
        history_messages = kwargs.get("history_messages") or kwargs.get("messages")
        rendered = render_prompt(prompt, system_prompt, history_messages)
        call_index = len(self.baseline_calls.get(sample_index, []))
        query_start = query_start_var.get()
        call_start = time.perf_counter()

        generated = await self.streamer.complete(
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
        )
        first_token_estimate = call_start + generated.ttft_seconds
        pre_generation = (
            max(0.0, call_start - query_start) if query_start > 0.0 else 0.0
        )
        e2e_ttft = (
            max(0.0, first_token_estimate - query_start)
            if query_start > 0.0
            else 0.0
        )
        call = LLMCall(
            call_index=call_index,
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            rendered_prompt=rendered,
            prompt_tokens=len(encode_string_by_tiktoken(rendered)),
            output_text=generated.text,
            output_tokens=generated.output_tokens,
            model_ttft_seconds=generated.ttft_seconds,
            model_e2e_seconds=generated.e2e_seconds,
            pre_generation_seconds=pre_generation,
            e2e_ttft_seconds=e2e_ttft,
        )
        self.baseline_calls.setdefault(sample_index, []).append(call)
        return generated.text

    @staticmethod
    def choose_final_call(
        calls: list[LLMCall], raw_context: str = ""
    ) -> LLMCall | None:
        if not calls:
            return None
        if raw_context:
            context_calls = [
                call for call in calls if payload_contains_context(call, raw_context)
            ]
            if context_calls:
                return max(context_calls, key=lambda call: call.prompt_tokens)
        return max(calls, key=lambda call: call.prompt_tokens)

    async def run_baseline(
        self, samples: list[QASample]
    ) -> tuple[list[PhaseResult], float]:
        original_build_context = operate_module._build_query_context

        async def capture_context(*args: Any, **kwargs: Any) -> str:
            sample_index = sample_index_var.get()
            raw = await original_build_context(*args, **kwargs)
            text = str(raw or "")
            if sample_index >= 0:
                current = self.raw_contexts.get(sample_index, "")
                # If a PathRAG version invokes the builder more than once, retain
                # the largest context, which is the final hybrid context in normal
                # operation.
                if len(encode_string_by_tiktoken(text)) >= len(
                    encode_string_by_tiktoken(current)
                ):
                    self.raw_contexts[sample_index] = text
            return text

        operate_module._build_query_context = capture_context
        semaphore = asyncio.Semaphore(self.args.concurrency)
        rag = self.build_rag()

        async def run_one(index: int, sample: QASample) -> PhaseResult:
            async with semaphore:
                index_token = sample_index_var.set(index)
                start_value = time.perf_counter()
                start_token = query_start_var.set(start_value)
                answer = ""
                error = ""
                status = "ok"
                total_seconds = 0.0
                try:
                    try:
                        answer = str(
                            await rag.aquery(
                                sample.question,
                                QueryParam(
                                    mode=self.args.mode,
                                    top_k=self.args.top_k,
                                    response_type=self.args.response_type,
                                ),
                            )
                            or ""
                        )
                    except Exception as exc:
                        error = f"PathRAG query failed: {type(exc).__name__}: {exc}"
                        status = "pathrag_error"
                        answer = ""
                    total_seconds = time.perf_counter() - start_value

                    calls = self.baseline_calls.get(index, [])
                    raw_context = self.raw_contexts.get(index, "")
                    final_call = self.choose_final_call(calls, raw_context)

                    if not raw_context.strip() and status == "ok":
                        status = "no_retrieved_context"
                        error = (
                            "PathRAG did not build a raw context; usually caused "
                            "by a keyword-analysis JSON failure or fail response."
                        )
                    if final_call is None and status == "ok":
                        status = "no_llm_call"
                        error = "No LLM call was captured for the sample."
                    elif (
                        final_call is not None
                        and raw_context.strip()
                        and not payload_contains_context(final_call, raw_context)
                        and status == "ok"
                    ):
                        status = "context_not_in_final_prompt"
                        error = (
                            "Captured raw context was not found in the selected "
                            "final-answer LLM payload."
                        )

                    if final_call is None:
                        final_prompt = ""
                        final_prompt_tokens = 0
                        model_ttft = 0.0
                        model_e2e = 0.0
                        e2e_ttft = 0.0
                        query_analysis = sum(call.model_e2e_seconds for call in calls)
                        retrieval_context = 0.0
                    else:
                        final_prompt = final_call.rendered_prompt
                        final_prompt_tokens = final_call.prompt_tokens
                        model_ttft = final_call.model_ttft_seconds
                        model_e2e = final_call.model_e2e_seconds
                        e2e_ttft = final_call.e2e_ttft_seconds
                        query_analysis = sum(
                            call.model_e2e_seconds
                            for call in calls
                            if call.call_index < final_call.call_index
                        )
                        retrieval_context = max(
                            0.0,
                            final_call.pre_generation_seconds - query_analysis,
                        )

                    clean_answer = strip_think_blocks(answer)
                    return PhaseResult(
                        phase="baseline",
                        sample_index=index,
                        qid=sample.qid,
                        question=sample.question,
                        reference_answers=sample.answers,
                        raw_context=raw_context,
                        context=raw_context,
                        final_prompt=final_prompt,
                        answer=clean_answer,
                        raw_context_tokens=(
                            len(encode_string_by_tiktoken(raw_context))
                            if raw_context
                            else 0
                        ),
                        context_tokens=(
                            len(encode_string_by_tiktoken(raw_context))
                            if raw_context
                            else 0
                        ),
                        final_prompt_tokens=final_prompt_tokens,
                        answer_tokens=(
                            len(encode_string_by_tiktoken(clean_answer))
                            if clean_answer
                            else 0
                        ),
                        transform_seconds=0.0,
                        query_analysis_seconds=query_analysis,
                        retrieval_context_seconds=retrieval_context,
                        context_processing_seconds=0.0,
                        model_serving_ttft_seconds=model_ttft,
                        model_serving_e2e_seconds=model_e2e,
                        e2e_ttft_seconds=e2e_ttft,
                        e2e_latency_seconds=total_seconds,
                        status=status,
                        error=error,
                        prompt_context_replacements=(
                            1
                            if final_call is not None
                            and payload_contains_context(final_call, raw_context)
                            else 0
                        ),
                    )
                finally:
                    query_start_var.reset(start_token)
                    sample_index_var.reset(index_token)

        try:
            print(
                f"[1/3] Running baseline: n={len(samples)}, "
                f"concurrency={self.args.concurrency}",
                flush=True,
            )
            phase_start = time.perf_counter()
            results = await asyncio.gather(
                *[run_one(source_index_of(sample, position), sample) for position, sample in enumerate(samples)]
            )
            wall_seconds = time.perf_counter() - phase_start
            self.baseline_results = list(results)
            return list(results), wall_seconds
        finally:
            operate_module._build_query_context = original_build_context

    @property
    def baseline_checkpoint_file(self) -> Path:
        return self.output_dir / "baseline_checkpoint.jsonl"

    def save_baseline_checkpoint(
        self, samples: list[QASample], wall_seconds: float
    ) -> None:
        selection_signature = {
            "test_limit": self.args.test_limit,
            "selected_source_indices": self.selected_source_indices,
            "selected_qids": [sample.qid for sample in samples],
        }
        with self.baseline_checkpoint_file.open("w", encoding="utf-8") as handle:
            for result in self.baseline_results:
                calls = self.baseline_calls.get(result.sample_index, [])
                record = {
                    "dataset_sha256": sha256_file(self.args.question_file),
                    "selection": selection_signature,
                    "mode": self.args.mode,
                    "top_k": self.args.top_k,
                    "wall_seconds": wall_seconds,
                    "result": asdict(result),
                    "calls": [asdict(call) for call in calls],
                }
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        print(f"[CHECKPOINT] Baseline saved to {self.baseline_checkpoint_file}", flush=True)

    def load_baseline_checkpoint(
        self, samples: list[QASample]
    ) -> tuple[list[PhaseResult], float] | None:
        path = self.baseline_checkpoint_file
        if not path.is_file():
            return None
        try:
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if len(records) != len(samples):
                raise ValueError(f"checkpoint samples={len(records)} expected={len(samples)}")
            expected_hash = sha256_file(self.args.question_file)
            expected_selection = {
                "test_limit": self.args.test_limit,
                "selected_source_indices": self.selected_source_indices,
                "selected_qids": [sample.qid for sample in samples],
            }
            result_fields = {field.name for field in fields(PhaseResult)}
            call_fields = {field.name for field in fields(LLMCall)}
            results: list[PhaseResult] = []
            wall_seconds = 0.0
            for position, (record, sample) in enumerate(zip(records, samples)):
                source_index = source_index_of(sample, position)
                if record.get("dataset_sha256") != expected_hash:
                    raise ValueError("dataset SHA256 does not match checkpoint")
                if record.get("selection") != expected_selection:
                    raise ValueError("sample selection does not match checkpoint")
                if record.get("mode") != self.args.mode or int(record.get("top_k", -1)) != self.args.top_k:
                    raise ValueError("PathRAG mode/top-k does not match checkpoint")
                result_data = {
                    key: value for key, value in record["result"].items() if key in result_fields
                }
                result = PhaseResult(**result_data)
                if result.sample_index != source_index or result.qid != sample.qid:
                    raise ValueError(f"sample mismatch at source_index={source_index}")
                calls = [
                    LLMCall(**{key: value for key, value in call_data.items() if key in call_fields})
                    for call_data in record.get("calls", [])
                ]
                self.baseline_calls[source_index] = calls
                self.raw_contexts[source_index] = result.raw_context
                results.append(result)
                wall_seconds = float(record.get("wall_seconds", wall_seconds))
            self.baseline_results = results
            print(f"[CHECKPOINT] Loaded baseline from {path}", flush=True)
            return results, wall_seconds
        except Exception as exc:
            print(f"[WARN] Cannot load baseline checkpoint: {exc}", flush=True)
            return None

    def make_compression_contexts(
        self, samples: list[QASample]
    ) -> dict[int, tuple[str, dict[str, Any], float]]:
        output: dict[int, tuple[str, dict[str, Any], float]] = {}
        baseline_by_index = {result.sample_index: result for result in self.baseline_results}
        print("[2/3] Building compression contexts from Baseline raw contexts", flush=True)
        for position, sample in enumerate(samples):
            source_index = source_index_of(sample, position)
            baseline = baseline_by_index[source_index]
            raw_context = baseline.raw_context
            if not raw_context.strip() or baseline.status != "ok":
                output[source_index] = (
                    raw_context,
                    {
                        "algorithm": "v14_dynamic_evidence",
                        "fallback_to_raw": True,
                        "fallback_reason": f"baseline sample is not compressible: {baseline.status}",
                    },
                    0.0,
                )
                continue

            start = time.perf_counter()
            try:
                compressed_result = ContextProcessor.deep_compress_context(
                    raw_context,
                    question=sample.question,
                    dynamic_budget=True,
                    no_compress_threshold=self.args.no_compress_threshold,
                    min_target_context_tokens=self.args.min_target_context_tokens,
                    max_target_context_tokens=self.args.max_target_context_tokens,
                    retain_ratio_6k_12k=self.args.retain_ratio_6k_12k,
                    retain_ratio_12k_20k=self.args.retain_ratio_12k_20k,
                    retain_ratio_20k_28k=self.args.retain_ratio_20k_28k,
                    retain_ratio_over_28k=self.args.retain_ratio_over_28k,
                    safe_retain_ratio=self.args.safe_retain_ratio,
                    evidence_coverage_threshold=self.args.evidence_coverage_threshold,
                    raw_fallback_evidence_threshold=self.args.raw_fallback_evidence_threshold,
                    min_source_token_share=self.args.min_source_token_share,
                    core_source_count=self.args.core_source_count,
                    core_source_chars=self.args.core_source_chars,
                    normal_source_chars=self.args.normal_source_chars,
                    safe_core_source_chars=self.args.safe_core_source_chars,
                    safe_normal_source_chars=self.args.safe_normal_source_chars,
                    entity_desc_chars=self.args.entity_desc_chars,
                    relation_label_chars=self.args.relation_label_chars,
                    relation_desc_chars=self.args.relation_desc_chars,
                    source_chars=self.args.source_chars,
                    min_source_content_chars=self.args.min_source_content_chars,
                    max_neighbors_per_entity=self.args.max_neighbors_per_entity,
                    adaptive_multiplier=self.args.adaptive_multiplier,
                    min_matched_sources=self.args.min_matched_sources,
                    min_matched_relations=self.args.min_matched_relations,
                    max_adaptive_rounds=self.args.max_adaptive_rounds,
                    source_mmr_lambda=self.args.source_mmr_lambda,
                    relation_mmr_lambda=self.args.relation_mmr_lambda,
                    near_duplicate_threshold=self.args.near_duplicate_threshold,
                    max_question_aspects=self.args.max_question_aspects,
                    max_source_candidates=self.args.max_source_candidates,
                    max_relation_candidates=self.args.max_relation_candidates,
                    max_entity_candidates=self.args.max_entity_candidates,
                    max_transform_seconds=self.args.max_transform_seconds,
                    query_overlap_weight=self.args.query_overlap_weight,
                    exact_entity_weight=self.args.exact_entity_weight,
                    exact_phrase_weight=self.args.exact_phrase_weight,
                    number_fact_weight=self.args.number_fact_weight,
                    trigger_weight=self.args.trigger_weight,
                    semantic_proxy_weight=self.args.semantic_proxy_weight,
                    position_weight=self.args.position_weight,
                    rank_weight=self.args.rank_weight,
                    relation_weight_weight=self.args.relation_weight_weight,
                    fallback_to_raw_on_no_evidence=True,
                    return_diagnostics=True,
                )
                if isinstance(compressed_result, tuple):
                    compressed, diagnostics = compressed_result
                else:
                    compressed, diagnostics = str(compressed_result), {}
                output[source_index] = (
                    str(compressed),
                    dict(diagnostics),
                    time.perf_counter() - start,
                )
            except Exception as exc:
                output[source_index] = (
                    raw_context,
                    {
                        "algorithm": "v14_dynamic_evidence",
                        "fallback_to_raw": True,
                        "fallback_reason": f"compression exception: {type(exc).__name__}: {exc}",
                    },
                    time.perf_counter() - start,
                )
                print(f"[WARN] Compression fallback source_index={source_index}: {exc}", flush=True)
        return output

    @staticmethod
    def clone_baseline_result(
        *,
        phase: str,
        baseline: PhaseResult,
        context: str,
        transform_seconds: float,
        reason: str,
    ) -> PhaseResult:
        """Use the Baseline answer/metrics when an offline variant is impossible."""
        return PhaseResult(
            phase=phase,
            sample_index=baseline.sample_index,
            qid=baseline.qid,
            question=baseline.question,
            reference_answers=baseline.reference_answers,
            raw_context=baseline.raw_context,
            context=context,
            final_prompt=baseline.final_prompt,
            answer=baseline.answer,
            raw_context_tokens=baseline.raw_context_tokens,
            context_tokens=(
                len(encode_string_by_tiktoken(context)) if context else 0
            ),
            final_prompt_tokens=baseline.final_prompt_tokens,
            answer_tokens=baseline.answer_tokens,
            transform_seconds=transform_seconds,
            query_analysis_seconds=baseline.query_analysis_seconds,
            retrieval_context_seconds=baseline.retrieval_context_seconds,
            context_processing_seconds=0.0,
            model_serving_ttft_seconds=baseline.model_serving_ttft_seconds,
            model_serving_e2e_seconds=baseline.model_serving_e2e_seconds,
            e2e_ttft_seconds=baseline.e2e_ttft_seconds,
            e2e_latency_seconds=baseline.e2e_latency_seconds,
            status=f"passthrough_{baseline.status}",
            error=reason,
            prompt_context_replacements=0,
        )

    async def generate_offline_phase(
        self,
        phase: str,
        samples: list[QASample],
        contexts: dict[int, str],
        transform_seconds: dict[int, float],
    ) -> tuple[list[PhaseResult], float]:
        semaphore = asyncio.Semaphore(self.args.concurrency)
        baseline_by_index = {
            result.sample_index: result for result in self.baseline_results
        }

        async def run_one(index: int, sample: QASample) -> PhaseResult:
            async with semaphore:
                baseline = baseline_by_index[index]
                new_context = contexts.get(index, baseline.raw_context)
                processing_seconds = float(transform_seconds.get(index, 0.0))

                if not baseline.raw_context.strip() or baseline.status != "ok":
                    return self.clone_baseline_result(
                        phase=phase,
                        baseline=baseline,
                        context=new_context,
                        transform_seconds=processing_seconds,
                        reason=(
                            "Offline generation skipped because Baseline has no "
                            f"valid retrievable context: {baseline.status}"
                        ),
                    )

                final_call = self.choose_final_call(
                    self.baseline_calls.get(index, []), baseline.raw_context
                )
                if final_call is None:
                    return self.clone_baseline_result(
                        phase=phase,
                        baseline=baseline,
                        context=new_context,
                        transform_seconds=processing_seconds,
                        reason="Offline generation skipped because final LLM call is missing.",
                    )

                prompt, system_prompt, history_messages, replacements = (
                    replace_context_in_payload(
                        final_call, baseline.raw_context, new_context
                    )
                )
                if replacements <= 0:
                    return self.clone_baseline_result(
                        phase=phase,
                        baseline=baseline,
                        context=new_context,
                        transform_seconds=processing_seconds,
                        reason=(
                            "Offline generation skipped because the Baseline raw "
                            "context could not be replaced exactly in the final prompt."
                        ),
                    )

                try:
                    generated = await self.streamer.complete(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        history_messages=history_messages,
                    )
                except Exception as exc:
                    return self.clone_baseline_result(
                        phase=phase,
                        baseline=baseline,
                        context=new_context,
                        transform_seconds=processing_seconds,
                        reason=(
                            f"Offline generation failed after retries: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    )

                rendered = render_prompt(prompt, system_prompt, history_messages)
                reused_pre_generation = (
                    baseline.query_analysis_seconds
                    + baseline.retrieval_context_seconds
                )
                return PhaseResult(
                    phase=phase,
                    sample_index=index,
                    qid=sample.qid,
                    question=sample.question,
                    reference_answers=sample.answers,
                    raw_context=baseline.raw_context,
                    context=new_context,
                    final_prompt=rendered,
                    answer=generated.text,
                    raw_context_tokens=baseline.raw_context_tokens,
                    context_tokens=(
                        len(encode_string_by_tiktoken(new_context))
                        if new_context
                        else 0
                    ),
                    final_prompt_tokens=len(encode_string_by_tiktoken(rendered)),
                    answer_tokens=generated.output_tokens,
                    transform_seconds=processing_seconds,
                    query_analysis_seconds=baseline.query_analysis_seconds,
                    retrieval_context_seconds=baseline.retrieval_context_seconds,
                    context_processing_seconds=processing_seconds,
                    model_serving_ttft_seconds=generated.ttft_seconds,
                    model_serving_e2e_seconds=generated.e2e_seconds,
                    e2e_ttft_seconds=(
                        reused_pre_generation
                        + processing_seconds
                        + generated.ttft_seconds
                    ),
                    e2e_latency_seconds=(
                        reused_pre_generation
                        + processing_seconds
                        + generated.e2e_seconds
                    ),
                    status="ok",
                    error="",
                    prompt_context_replacements=replacements,
                )

        print(
            f"[2/3] Generating {phase} answers offline: "
            f"n={len(samples)}, concurrency={self.args.concurrency}",
            flush=True,
        )
        phase_start = time.perf_counter()
        results = await asyncio.gather(
            *[run_one(source_index_of(sample, position), sample) for position, sample in enumerate(samples)]
        )
        wall_seconds = time.perf_counter() - phase_start
        if phase != "compression":
            raise ValueError(f"Unsupported offline phase: {phase}")
        self.compression_results = list(results)
        return list(results), wall_seconds

    async def _judge_request(self, prompt: str) -> dict[str, Any]:
        last_error = ""
        use_extra_body = True
        for attempt in range(1, self.args.judge_retries + 2):
            try:
                request: dict[str, Any] = {
                    "model": self.args.judge_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": self.args.judge_max_tokens,
                }
                if use_extra_body:
                    request["extra_body"] = qwen_chat_extra_body(True)
                response = await self.judge_client.chat.completions.create(**request)
                raw = response.choices[0].message.content or ""
                data = TextUtil.parse_json_object(strip_think_blocks(raw))
                has_score_content = bool(
                    data
                    and (
                        data.get("reference_key_points") is not None
                        or any(
                            key in data
                            for key in (
                                "reference_correctness",
                                "reference_coverage",
                                "evidence_faithfulness",
                                "answer_relevance",
                            )
                        )
                    )
                )
                if has_score_content:
                    data["raw_judge_output"] = raw
                    return data
                last_error = "judge returned invalid or non-JSON content"
            except TypeError as exc:
                if use_extra_body and "extra_body" in str(exc):
                    use_extra_body = False
                    continue
                last_error = f"{type(exc).__name__}: {exc}"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt <= self.args.judge_retries:
                await asyncio.sleep(min(2.0, 0.5 * attempt))
        return {"judge_error": last_error}

    async def judge_one(
        self, result: PhaseResult, judge_context: str
    ) -> dict[str, Any]:
        if not result.reference_answers:
            return {
                "judge_valid": False,
                "final_score": 0.0,
                "error": "missing_reference_answer",
            }
        if not result.answer.strip():
            return {
                "judge_valid": False,
                "reference_correctness": 0.0,
                "reference_coverage": 0.0,
                "evidence_faithfulness": 0.0,
                "answer_relevance": 0.0,
                "final_score": 0.0,
                "error": "empty_candidate_answer",
            }

        context = (
            judge_context
            if self.args.judge_context_max_chars <= 0
            else judge_context[: self.args.judge_context_max_chars]
        )
        prompt = CALIBRATED_JUDGE_TEMPLATE.format(
            question=result.question,
            reference_answer="\n".join(result.reference_answers),
            context=context,
            candidate_answer=result.answer,
        )
        data = await self._judge_request(prompt)
        if "judge_error" in data:
            return {
                "judge_valid": False,
                "reference_correctness": 0.0,
                "reference_coverage": 0.0,
                "evidence_faithfulness": 0.0,
                "answer_relevance": 0.0,
                "final_score": 0.0,
                "error": data["judge_error"],
                "raw": data,
            }

        key_points = data.get("reference_key_points") or []
        total_key_points = max(1, len(key_points))
        covered = 0.0
        partial_count = 0
        missing_count = 0
        for point in key_points:
            status = str(point.get("status", "")).strip().lower()
            if status == "covered":
                covered += 1.0
            elif status == "partial":
                covered += 0.5
                partial_count += 1
            else:
                missing_count += 1

        incorrect_claims = data.get("incorrect_claims", []) or []
        unsupported_claims = data.get("unsupported_extra_claims", []) or []
        missing_points = data.get("missing_reference_points", []) or []

        def clamp(value: Any) -> float:
            try:
                return max(0.0, min(10.0, float(value)))
            except Exception:
                return 0.0

        correctness = clamp(data.get("reference_correctness", 0.0))
        coverage = clamp(data.get("reference_coverage", 0.0))
        faithfulness = clamp(data.get("evidence_faithfulness", 0.0))
        relevance = clamp(data.get("answer_relevance", 0.0))

        # These fallbacks are only applied after a valid judge JSON response.
        if coverage <= 0.0 and key_points:
            coverage = 10.0 * covered / total_key_points
        if correctness <= 0.0:
            correctness = clamp(
                10.0
                - 2.0 * len(incorrect_claims)
                - 1.0 * len(missing_points)
                - 0.6 * missing_count
                - 0.3 * partial_count
            )
        if faithfulness <= 0.0:
            faithfulness = clamp(
                10.0
                - 1.2 * len(unsupported_claims)
                - 1.0 * len(incorrect_claims)
            )
        if relevance <= 0.0:
            relevance = clamp(max(coverage, 7.0))

        final_score = (
            0.45 * correctness
            + 0.30 * coverage
            + 0.15 * faithfulness
            + 0.10 * relevance
        )
        return {
            "judge_valid": True,
            "reference_correctness": correctness,
            "reference_coverage": coverage,
            "evidence_faithfulness": faithfulness,
            "answer_relevance": relevance,
            "final_score": final_score,
            "label": data.get("label", ""),
            "incorrect_count": len(incorrect_claims),
            "unsupported_count": len(unsupported_claims),
            "missing_count": len(missing_points) + missing_count,
            "raw": data,
        }

    async def judge_all(self, phases: list[list[PhaseResult]]) -> None:
        print(
            "[3/3] Running reference-first Quality judge; "
            "no pairwise judge is used",
            flush=True,
        )
        semaphore = asyncio.Semaphore(self.args.judge_concurrency)
        baseline_by_index = {
            result.sample_index: result for result in self.baseline_results
        }

        async def run_one(result: PhaseResult) -> None:
            async with semaphore:
                try:
                    judge_context = baseline_by_index[result.sample_index].raw_context
                    result.quality = await self.judge_one(result, judge_context)
                except Exception as exc:
                    result.quality = {
                        "judge_valid": False,
                        "final_score": 0.0,
                        "error": f"judge exception: {type(exc).__name__}: {exc}",
                    }

        await asyncio.gather(
            *[run_one(result) for phase_results in phases for result in phase_results]
        )

    @staticmethod
    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def summarize_phase(
        self,
        results: list[PhaseResult],
        wall_seconds: float,
        compression_diagnostics: dict[int, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        qualities = [result.quality or {} for result in results]
        quality_values = [
            float(quality.get("final_score", 0.0) or 0.0)
            for quality in qualities
        ]
        raw_mean = self.mean([float(result.raw_context_tokens) for result in results])
        context_mean = self.mean([float(result.context_tokens) for result in results])
        phase = results[0].phase if results else ""
        diagnostics = compression_diagnostics or {}
        fallback_count = (
            sum(
                bool(diagnostics.get(result.sample_index, {}).get("fallback_to_raw", False))
                for result in results
            )
            if phase == "compression"
            else 0
        )
        compressed_count = len(results) - fallback_count if phase == "compression" else 0
        return {
            "phase": phase,
            "sample_count": len(results),
            "ok_sample_count": sum(result.status == "ok" for result in results),
            "fallback_to_raw_count": fallback_count,
            "compressed_sample_count": compressed_count,
            "judge_valid_count": sum(
                bool(quality.get("judge_valid", False)) for quality in qualities
            ),
            "phase_wall_seconds": wall_seconds,
            "quality_mean": self.mean(quality_values),
            "quality_std": (
                statistics.stdev(quality_values)
                if len(quality_values) > 1
                else 0.0
            ),
            "reference_correctness_mean": self.mean(
                [
                    float(quality.get("reference_correctness", 0.0) or 0.0)
                    for quality in qualities
                ]
            ),
            "reference_coverage_mean": self.mean(
                [
                    float(quality.get("reference_coverage", 0.0) or 0.0)
                    for quality in qualities
                ]
            ),
            "evidence_faithfulness_mean": self.mean(
                [
                    float(quality.get("evidence_faithfulness", 0.0) or 0.0)
                    for quality in qualities
                ]
            ),
            "answer_relevance_mean": self.mean(
                [
                    float(quality.get("answer_relevance", 0.0) or 0.0)
                    for quality in qualities
                ]
            ),
            "raw_context_tokens_mean": raw_mean,
            "context_tokens_mean": context_mean,
            "context_reduction_rate_mean": (
                (raw_mean - context_mean) / raw_mean if raw_mean > 0 else 0.0
            ),
            "final_prompt_tokens_mean": self.mean(
                [float(result.final_prompt_tokens) for result in results]
            ),
            "final_prompt_tokens_median": (
                statistics.median([result.final_prompt_tokens for result in results])
                if results
                else 0.0
            ),
            "answer_tokens_mean": self.mean(
                [float(result.answer_tokens) for result in results]
            ),
            "transform_seconds_mean": self.mean(
                [result.transform_seconds for result in results]
            ),
            "query_analysis_seconds_mean": self.mean(
                [result.query_analysis_seconds for result in results]
            ),
            "retrieval_context_seconds_mean": self.mean(
                [result.retrieval_context_seconds for result in results]
            ),
            "context_processing_seconds_mean": self.mean(
                [result.context_processing_seconds for result in results]
            ),
            "model_serving_ttft_seconds_mean": self.mean(
                [result.model_serving_ttft_seconds for result in results]
            ),
            "model_serving_e2e_seconds_mean": self.mean(
                [result.model_serving_e2e_seconds for result in results]
            ),
            "e2e_ttft_seconds_mean": self.mean(
                [result.e2e_ttft_seconds for result in results]
            ),
            "e2e_ttft_seconds_median": (
                statistics.median([result.e2e_ttft_seconds for result in results])
                if results
                else 0.0
            ),
            "e2e_latency_seconds_mean": self.mean(
                [result.e2e_latency_seconds for result in results]
            ),
            "e2e_latency_seconds_median": (
                statistics.median([result.e2e_latency_seconds for result in results])
                if results
                else 0.0
            ),
        }

    def win_rate(
        self,
        left: list[PhaseResult],
        right: list[PhaseResult],
        left_name: str,
        right_name: str,
    ) -> dict[str, Any]:
        left_by_index = {result.sample_index: result for result in left}
        right_by_index = {result.sample_index: result for result in right}
        left_wins = right_wins = ties = 0
        left_allocated = right_allocated = 0.0
        pairs: list[dict[str, Any]] = []
        for index in sorted(set(left_by_index) & set(right_by_index)):
            left_quality = float(
                (left_by_index[index].quality or {}).get("final_score", 0.0)
                or 0.0
            )
            right_quality = float(
                (right_by_index[index].quality or {}).get("final_score", 0.0)
                or 0.0
            )
            delta = right_quality - left_quality
            if abs(delta) <= self.args.win_tie_threshold:
                winner = "tie"
                ties += 1
                left_allocated += 0.5
                right_allocated += 0.5
            elif delta > 0:
                winner = right_name
                right_wins += 1
                right_allocated += 1.0
            else:
                winner = left_name
                left_wins += 1
                left_allocated += 1.0
            pairs.append(
                {
                    "sample_index": index,
                    f"{left_name}_quality": left_quality,
                    f"{right_name}_quality": right_quality,
                    f"delta_{right_name}_minus_{left_name}": delta,
                    "winner": winner,
                }
            )
        pair_count = len(pairs)
        return {
            "protocol": "score_based_half_tie",
            "tie_threshold": self.args.win_tie_threshold,
            "left": left_name,
            "right": right_name,
            f"{left_name}_strict_wins": left_wins,
            f"{right_name}_strict_wins": right_wins,
            "ties": ties,
            f"{left_name}_allocated_wins": left_allocated,
            f"{right_name}_allocated_wins": right_allocated,
            f"{left_name}_win_rate": (
                left_allocated / pair_count if pair_count else 0.0
            ),
            f"{right_name}_win_rate": (
                right_allocated / pair_count if pair_count else 0.0
            ),
            "n_pairs": pair_count,
            "pairs": pairs,
        }

    def save_artifacts(
        self,
        walls: dict[str, float],
        compression_diagnostics: dict[int, dict[str, Any]],
    ) -> None:
        all_results = self.baseline_results + self.compression_results
        rows: list[dict[str, Any]] = []
        error_rows: list[dict[str, Any]] = []
        for result in all_results:
            quality = result.quality or {}
            diagnostics = (
                compression_diagnostics.get(result.sample_index, {})
                if result.phase == "compression"
                else {}
            )
            row = {
                "phase": result.phase,
                "sample_index": result.sample_index,
                "sample_number": result.sample_index + 1,
                "qid": result.qid,
                "question": result.question,
                "status": result.status,
                "error": result.error,
                "fallback_to_raw": bool(diagnostics.get("fallback_to_raw", False)),
                "fallback_reason": str(diagnostics.get("fallback_reason", "") or ""),
                "compression_mode": str(diagnostics.get("compression_mode", "") or ""),
                "prompt_context_replacements": result.prompt_context_replacements,
                "raw_context_tokens": result.raw_context_tokens,
                "context_tokens": result.context_tokens,
                "context_reduction_rate": (
                    (result.raw_context_tokens - result.context_tokens) / result.raw_context_tokens
                    if result.raw_context_tokens > 0 else 0.0
                ),
                "final_prompt_tokens": result.final_prompt_tokens,
                "answer_tokens": result.answer_tokens,
                "transform_seconds": result.transform_seconds,
                "query_analysis_seconds": result.query_analysis_seconds,
                "retrieval_context_seconds": result.retrieval_context_seconds,
                "context_processing_seconds": result.context_processing_seconds,
                "model_serving_ttft_seconds": result.model_serving_ttft_seconds,
                "model_serving_e2e_seconds": result.model_serving_e2e_seconds,
                "e2e_ttft_seconds": result.e2e_ttft_seconds,
                "ttft_decomposition_error_seconds": abs(
                    result.e2e_ttft_seconds
                    - result.query_analysis_seconds
                    - result.retrieval_context_seconds
                    - result.context_processing_seconds
                    - result.model_serving_ttft_seconds
                ),
                "e2e_latency_seconds": result.e2e_latency_seconds,
                "judge_valid": quality.get("judge_valid", False),
                "judge_error": quality.get("error", ""),
                "quality_final_score": quality.get("final_score", 0.0),
                "quality_reference_correctness": quality.get("reference_correctness", 0.0),
                "quality_reference_coverage": quality.get("reference_coverage", 0.0),
                "quality_evidence_faithfulness": quality.get("evidence_faithfulness", 0.0),
                "quality_answer_relevance": quality.get("answer_relevance", 0.0),
                "quality_label": quality.get("label", ""),
            }
            rows.append(row)
            if result.status != "ok" or not bool(quality.get("judge_valid", False)):
                error_rows.append(row)

        if not rows:
            raise RuntimeError("No result rows were produced")
        with (self.output_dir / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        summaries = [
            self.summarize_phase(self.baseline_results, walls["baseline"]),
            self.summarize_phase(
                self.compression_results,
                walls["compression"],
                compression_diagnostics,
            ),
        ]
        with (self.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)

        win = self.win_rate(
            self.baseline_results,
            self.compression_results,
            "baseline",
            "compression",
        )
        (self.output_dir / "win_rate.json").write_text(
            json.dumps(win, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (self.output_dir / "errors.jsonl").open("w", encoding="utf-8") as handle:
            for row in error_rows:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

        selected_lookup = {result.sample_index: result for result in self.baseline_results}
        with (self.output_dir / "selected_samples.jsonl").open("w", encoding="utf-8") as handle:
            for sample_index in self.selected_source_indices:
                result = selected_lookup[sample_index]
                handle.write(json.dumps({
                    "sample_index": sample_index,
                    "sample_number": sample_index + 1,
                    "qid": result.qid,
                    "question": result.question,
                }, ensure_ascii=False) + "\n")

        details_dir = self.output_dir / "details"
        details_dir.mkdir(exist_ok=True)
        for result in all_results:
            if result.sample_index < self.args.save_detail_count or result.status != "ok":
                stem = f"{result.sample_index:04d}_{result.phase}_{safe_name(result.qid)}"
                (details_dir / f"{stem}_context.txt").write_text(result.context, encoding="utf-8")
                (details_dir / f"{stem}_answer.txt").write_text(result.answer, encoding="utf-8")
                (details_dir / f"{stem}_final_prompt.txt").write_text(result.final_prompt, encoding="utf-8")
                (details_dir / f"{stem}_status.json").write_text(
                    json.dumps({"status": result.status, "error": result.error, "quality": result.quality}, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )

        diagnostics_dir = self.output_dir / "compression_diagnostics"
        diagnostics_dir.mkdir(exist_ok=True)
        for source_index, diagnostics in compression_diagnostics.items():
            if source_index < self.args.save_detail_count or diagnostics.get("fallback_to_raw"):
                (diagnostics_dir / f"{source_index:04d}_compression_diag.json").write_text(
                    json.dumps(diagnostics, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )

        manifest = {
            "created_at": datetime.now().isoformat(),
            "question_file": self.args.question_file,
            "question_file_sha256": sha256_file(self.args.question_file),
            "test_limit": self.args.test_limit,
            "sample_selection": "first_N_records_in_file_order",
            "selected_sample_indices": self.selected_source_indices,
            "selected_qids": [result.qid for result in self.baseline_results],
            "effective_sample_count": len(self.selected_source_indices),
            "working_dir": self.args.working_dir,
            "mode": self.args.mode,
            "top_k": self.args.top_k,
            "response_type": self.args.response_type,
            "concurrency": self.args.concurrency,
            "phases": ["baseline", "compression"],
            "llm_model": self.args.llm_model,
            "llm_base_url": self.args.llm_base_url,
            "judge_model": self.args.judge_model,
            "judge_protocol": "mean_quality_primary; score_based_half_tie_win_rate_auxiliary; no_pairwise",
            "win_tie_threshold": self.args.win_tie_threshold,
            "compression_fallback_to_raw_count": sum(
                bool(item.get("fallback_to_raw", False))
                for item in compression_diagnostics.values()
            ),
            "compression_applied_count": len(self.compression_results) - sum(
                bool(item.get("fallback_to_raw", False))
                for item in compression_diagnostics.values()
            ),
            "notes": [
                "the benchmark reads the first test_limit records from the user-maintained dataset without automatic exclusion",
                "compression reuses the matching baseline raw context and final-answer prompt payload",
                "compression reuses baseline query-analysis and retrieval/context time for closed E2E TTFT accounting",
                "only baseline and compression phases are used; no pairwise judge is used",
            ],
        }
        (self.output_dir / "experiment_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.write_readme_summary(summaries, win, len(error_rows))

    def write_readme_summary(
        self,
        summaries: list[dict[str, Any]],
        win: dict[str, Any],
        error_row_count: int,
    ) -> None:
        def fmt(value: Any, decimals: int = 4) -> str:
            try:
                return f"{float(value):.{decimals}f}"
            except Exception:
                return str(value)

        compact_win = {key: value for key, value in win.items() if key != "pairs"}
        compression_summary = next(
            (item for item in summaries if item.get("phase") == "compression"),
            {},
        )
        fallback_count = int(compression_summary.get("fallback_to_raw_count", 0) or 0)
        compressed_count = int(compression_summary.get("compressed_sample_count", 0) or 0)
        lines = [
            "# Benchmark Result Summary",
            "",
            f"The benchmark evaluates the first `{self.args.test_limit}` Biology QA records in the current question file, in file order. Effective sample count: `{len(self.selected_source_indices)}`.",
            "",
            "Primary metric: mean `Quality` from the reference-first LLM-as-Judge.",
            "",
            "| Phase | Prompt Tokens | E2E TTFT(s) | E2E Latency(s) | Quality | Coverage | Valid / Total |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for summary in summaries:
            lines.append(
                f"| {summary['phase']} | {fmt(summary['final_prompt_tokens_mean'], 1)} | "
                f"{fmt(summary['e2e_ttft_seconds_mean'], 3)} | {fmt(summary['e2e_latency_seconds_mean'], 3)} | "
                f"{fmt(summary['quality_mean'], 4)} | {fmt(summary['reference_coverage_mean'], 4)} | "
                f"{summary['judge_valid_count']} / {summary['sample_count']} |"
            )
        lines.extend([
            "",
            f"Compression was applied to `{compressed_count}` samples; `{fallback_count}` low-evidence samples safely reused the original context.",
            "",
            "Auxiliary Win Rate uses the Quality difference with tie threshold `0.15`; each tie contributes `0.5` win to both phases.",
            "",
            "```json",
            json.dumps(compact_win, ensure_ascii=False, indent=2),
            "```",
            "",
            f"Execution or judge errors: `{error_row_count}`. See `errors.jsonl`.",
            "",
            "## Figures",
            "",
            "![Quality boxplot](figures/boxplot_quality.png)",
            "",
            "![Prompt length boxplot](figures/boxplot_prompt_tokens.png)",
            "",
            "![End-to-end TTFT boxplot](figures/boxplot_e2e_ttft.png)",
            "",
            "![End-to-end TTFT breakdown](figures/e2e_ttft_breakdown_mean.png)",
            "",
        ])
        (self.output_dir / "README.md").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    async def run(self) -> None:
        try:
            self.disable_pathrag_cache()
            all_samples = QAReader.read(self.args.question_file)
            samples = select_samples(all_samples, self.args.test_limit)
            self.selected_source_indices = [
                source_index_of(sample, position)
                for position, sample in enumerate(samples)
            ]
            print(
                f"dataset_samples={len(all_samples)}, test_limit={self.args.test_limit}, "
                f"effective_samples={len(samples)}",
                flush=True,
            )

            baseline_checkpoint = self.load_baseline_checkpoint(samples) if self.args.resume_baseline else None
            if baseline_checkpoint is None:
                baseline, baseline_wall = await self.run_baseline(samples)
                self.save_baseline_checkpoint(samples, baseline_wall)
            else:
                baseline, baseline_wall = baseline_checkpoint

            compression_pack = self.make_compression_contexts(samples)
            compression_contexts = {index: value[0] for index, value in compression_pack.items()}
            compression_diagnostics = {index: value[1] for index, value in compression_pack.items()}
            compression_times = {index: value[2] for index, value in compression_pack.items()}

            compression, compression_wall = await self.generate_offline_phase(
                "compression", samples, compression_contexts, compression_times
            )
            await self.judge_all([baseline, compression])
            self.save_artifacts(
                {"baseline": baseline_wall, "compression": compression_wall},
                compression_diagnostics,
            )
            print(f"Done. output_dir={self.output_dir}", flush=True)
        finally:
            await self.streamer.close()
            try:
                await self.judge_client.close()
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PathRAG baseline/compression dynamic-evidence benchmark."
    )
    parser.add_argument("--working-dir", required=True)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--test-limit", type=int, default=60)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--top-k", type=int, default=60)
    parser.add_argument("--response-type", default="Multiple Paragraphs")
    parser.add_argument("--concurrency", type=int, default=4)

    parser.add_argument("--llm-model", default=os.getenv("LLM_MODEL", "qwen-local"))
    parser.add_argument(
        "--llm-base-url",
        default=(
            os.getenv("LLM_API_BASE")
            or os.getenv("OPENAI_API_BASE")
            or os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8003/v1")
        ),
    )
    parser.add_argument(
        "--llm-api-key",
        default=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "EMPTY"),
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--min-output-tokens", type=int, default=64)
    parser.add_argument("--context-safety-tokens", type=int, default=32)
    parser.add_argument("--context-overflow-retries", type=int, default=2)
    parser.add_argument("--request-retries", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)

    parser.add_argument(
        "--judge-model",
        default=os.getenv("JUDGE_MODEL", os.getenv("LLM_MODEL", "qwen-local")),
    )
    parser.add_argument(
        "--judge-base-url",
        default=os.getenv("JUDGE_BASE_URL", "http://127.0.0.1:8003/v1"),
    )
    parser.add_argument(
        "--judge-api-key", default=os.getenv("JUDGE_API_KEY", "EMPTY")
    )
    parser.add_argument("--judge-concurrency", type=int, default=1)
    parser.add_argument("--judge-max-tokens", type=int, default=1024)
    parser.add_argument("--judge-context-max-chars", type=int, default=20000)
    parser.add_argument("--judge-retries", type=int, default=2)
    parser.add_argument("--win-tie-threshold", type=float, default=0.15)

    # Core v14 dynamic-evidence parameters preserved from the original experiment.
    parser.add_argument("--no-compress-threshold", type=int, default=6000)
    parser.add_argument("--min-target-context-tokens", type=int, default=7000)
    parser.add_argument("--max-target-context-tokens", type=int, default=14000)
    parser.add_argument("--retain-ratio-6k-12k", type=float, default=0.70)
    parser.add_argument("--retain-ratio-12k-20k", type=float, default=0.55)
    parser.add_argument("--retain-ratio-20k-28k", type=float, default=0.45)
    parser.add_argument("--retain-ratio-over-28k", type=float, default=0.40)
    parser.add_argument("--safe-retain-ratio", type=float, default=0.60)
    parser.add_argument("--evidence-coverage-threshold", type=float, default=0.75)
    parser.add_argument("--raw-fallback-evidence-threshold", type=float, default=0.35)
    parser.add_argument("--min-source-token-share", type=float, default=0.45)
    parser.add_argument("--core-source-count", type=int, default=3)
    parser.add_argument("--core-source-chars", type=int, default=1400)
    parser.add_argument("--normal-source-chars", type=int, default=650)
    parser.add_argument("--safe-core-source-chars", type=int, default=1800)
    parser.add_argument("--safe-normal-source-chars", type=int, default=900)
    parser.add_argument("--entity-desc-chars", type=int, default=140)
    parser.add_argument("--relation-label-chars", type=int, default=100)
    parser.add_argument("--relation-desc-chars", type=int, default=420)
    parser.add_argument("--source-chars", type=int, default=650)
    parser.add_argument("--min-source-content-chars", type=int, default=25)
    parser.add_argument("--max-neighbors-per-entity", type=int, default=8)
    parser.add_argument("--adaptive-multiplier", type=float, default=1.15)
    parser.add_argument("--min-matched-sources", type=int, default=2)
    parser.add_argument("--min-matched-relations", type=int, default=2)
    parser.add_argument("--max-adaptive-rounds", type=int, default=1)
    parser.add_argument("--source-mmr-lambda", type=float, default=0.10)
    parser.add_argument("--relation-mmr-lambda", type=float, default=0.05)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.93)
    parser.add_argument("--max-question-aspects", type=int, default=4)
    parser.add_argument("--max-source-candidates", type=int, default=50)
    parser.add_argument("--max-relation-candidates", type=int, default=60)
    parser.add_argument("--max-entity-candidates", type=int, default=40)
    parser.add_argument("--max-transform-seconds", type=float, default=3.0)
    parser.add_argument("--query-overlap-weight", type=float, default=4.5)
    parser.add_argument("--exact-entity-weight", type=float, default=6.0)
    parser.add_argument("--exact-phrase-weight", type=float, default=3.0)
    parser.add_argument("--number-fact-weight", type=float, default=2.0)
    parser.add_argument("--trigger-weight", type=float, default=0.20)
    parser.add_argument("--semantic-proxy-weight", type=float, default=0.30)
    parser.add_argument("--position-weight", type=float, default=0.10)
    parser.add_argument("--rank-weight", type=float, default=1.0)
    parser.add_argument("--relation-weight-weight", type=float, default=0.8)

    parser.add_argument("--save-detail-count", type=int, default=3)
    parser.add_argument("--resume-baseline", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(BenchmarkRunner(parse_args()).run())
