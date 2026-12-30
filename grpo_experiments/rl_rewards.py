"""Binary rewards that reuse the repo's own evaluators (no re-implementation).

`eval_tooluse.py` / `eval_science.py` import vllm at module level. On machines without vllm (unit tests,
login nodes) a stub `vllm` module is registered first so the pure-python functions can still be imported.
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _import_repo_module(name: str):
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    try:
        return importlib.import_module(name)
    except ImportError as e:  # vllm missing
        if "vllm" not in str(e):
            raise
        stub = types.ModuleType("vllm")
        stub.LLM = object  # type: ignore[attr-defined]
        stub.SamplingParams = object  # type: ignore[attr-defined]
        sys.modules["vllm"] = stub
        sys.modules.pop(name, None)
        return importlib.import_module(name)


def tooluse_reward(completion: str, golden_answer: list[dict[str, str]]) -> float:
    """1.0 if the set of actions and the merged action-input dict both match the gold answer (repo evaluator)."""
    return float(_import_repo_module("eval_tooluse").evaluate_correctness([completion], [golden_answer])[0])


def science_reward(completion: str, answer: str) -> float:
    """1.0 if the extracted final choice equals the gold letter (repo evaluator)."""
    return float(_import_repo_module("eval_science").evaluate_correctness([completion], [answer])[0])


def science_gold_from_demo(output_text: str) -> str:
    """Science train rows have no `answer` field; derive it from the demonstration with the repo extractor."""
    return _import_repo_module("eval_science").extract_xml_answer(output_text)


def reward_for(task: str, completion: str, gold: Any) -> float:
    if task == "tool-use":
        return tooluse_reward(completion, gold)
    if task == "science":
        return science_reward(completion, gold)
    raise ValueError(task)
