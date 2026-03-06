import argparse
import json
import os
from typing import List, Tuple

from sources.cpp_index import CppFunctionIndex
from sources.judge import CallPathComplexityJudge
from sources.llm import HFLocalLLMJudge
from sources.utils import read_lines_strict, safe_mkdirs


def _parse_cpp_paths(arg: str) -> List[str]:
    parts = [p.strip() for p in arg.split(",") if p.strip()]
    out: List[str] = []
    for p in parts:
        if os.path.isdir(p):
            out.append(p)
        else:
            out.append(p)
    return out


def _load_callpaths_and_complexities(callpaths_txt: str, orig_complexities_txt: str) -> List[Tuple[int, str, str]]:
    call_lines = read_lines_strict(callpaths_txt, keep_empty=True)
    comp_lines = read_lines_strict(orig_complexities_txt, keep_empty=True)

    n = max(len(call_lines), len(comp_lines))
    results: List[Tuple[int, str, str]] = []
    for i in range(n):
        cp = call_lines[i] if i < len(call_lines) else ""
        oc = comp_lines[i] if i < len(comp_lines) else ""
        results.append((i, cp.strip(), oc.strip()))
    return results


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LLM-based time-complexity judge for call paths (C++ + tree-sitter).")
    p.add_argument("--cpp_paths", type=str, required=True,
                   help="Comma-separated list of C++ files and/or directories (recursively scanned).")
    p.add_argument("--callpaths_txt", type=str, required=True, help="Path to call paths .txt (one call path per line).")
    p.add_argument("--orig_complexities_txt", type=str, required=True,
                   help="Path to original complexities .txt (one per call path line).")
    p.add_argument("--input_var", type=str, default="n",
                   help="Input-size variable symbol to use in complexity expressions (e.g., n, N, m).")
    p.add_argument("--output_json", type=str, required=True, help="Output JSON path.")
    p.add_argument("--model_id", type=str, required=True, help="Hugging Face model id.")
    p.add_argument("--trust_remote_code", type=str, default="false", choices=["true", "false"])
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache_db", type=str, default=".llm_cache.sqlite3",
                   help="SQLite prompt/response cache (recommended).")
    p.add_argument("--max_code_chars", type=int, default=12000, help="Max chars of code to send to the LLM per prompt.")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    cpp_paths = _parse_cpp_paths(args.cpp_paths)
    
    trust_remote_code = (args.trust_remote_code.lower() == "true")

    safe_mkdirs(os.path.dirname(os.path.abspath(args.output_json)) or ".")

    call_specs = _load_callpaths_and_complexities(args.callpaths_txt, args.orig_complexities_txt)

    index = CppFunctionIndex.build_from_paths(cpp_paths)

    # print(index.functions)

    llm = HFLocalLLMJudge(
        model_id=args.model_id,
        trust_remote_code=trust_remote_code,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        cache_db_path=args.cache_db,
    )

    judge = CallPathComplexityJudge(
        cpp_index=index,
        llm=llm,
        input_var=args.input_var,
        max_code_chars=args.max_code_chars,
    )

    results = []
    for idx, callpath_raw, orig_complexity in call_specs:
        if not callpath_raw:
            results.append({
                "index": idx,
                "call_path": callpath_raw,
                "original_complexity": orig_complexity,
                "predicted_complexity": "const",
                "explanation": "Empty call path line; treated as const.",
                "per_step": [],
            })
            continue

        out = judge.judge_call_path(callpath_raw, orig_complexity, idx=idx)
        results.append(out)

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
