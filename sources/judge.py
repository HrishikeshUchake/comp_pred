import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sources.complexity_expr import ComplexityExpr
from sources.cpp_index import CppFunctionIndex, FunctionInfo
from sources.llm import HFLocalLLMJudge
from sources.prompts import PromptSpec, system_prompt, prompt_callsite_multiplier, prompt_full_function_complexity
from sources.utils import clamp_text

# ---------------------------------------------------------------------------
# Well-known MPI function complexities (binomial-tree / alpha-beta model).
# Values are valid DSL expressions (same language as the LLM is asked to produce).
# "constant" = O(1) per single call.
# ---------------------------------------------------------------------------
MPI_KNOWN_COMPLEXITY: Dict[str, str] = {
    # Initialisation / teardown
    "MPI_Init": "constant",
    "MPI_Init_thread": "constant",
    "MPI_Finalize": "constant",
    # Communicator queries
    "MPI_Comm_rank": "constant",
    "MPI_Comm_size": "constant",
    "MPI_Comm_dup": "constant",
    "MPI_Comm_split": "log2(p)^(1)",
    "MPI_Comm_create": "log2(p)^(1)",
    # Point-to-point (single message)
    "MPI_Send": "constant",
    "MPI_Recv": "constant",
    "MPI_Isend": "constant",
    "MPI_Irecv": "constant",
    "MPI_Ssend": "constant",
    "MPI_Rsend": "constant",
    "MPI_Bsend": "constant",
    "MPI_Sendrecv": "constant",
    "MPI_Sendrecv_replace": "constant",
    # Wait / test primitives
    "MPI_Wait": "constant",
    "MPI_Waitall": "constant",
    "MPI_Waitany": "constant",
    "MPI_Waitsome": "constant",
    "MPI_Test": "constant",
    "MPI_Testall": "constant",
    "MPI_Testany": "constant",
    # Collectives — O(log p) via binomial tree
    "MPI_Barrier": "log2(p)^(1)",
    "MPI_Bcast": "log2(p)^(1)",
    "MPI_Reduce": "log2(p)^(1)",
    "MPI_Allreduce": "log2(p)^(1)",
    "MPI_Scan": "log2(p)^(1)",
    "MPI_Exscan": "log2(p)^(1)",
    "MPI_Scatter": "log2(p)^(1)",
    "MPI_Scatterv": "log2(p)^(1)",
    "MPI_Gather": "log2(p)^(1)",
    "MPI_Gatherv": "log2(p)^(1)",
    "MPI_Allgather": "log2(p)^(1)",
    "MPI_Allgatherv": "log2(p)^(1)",
    "MPI_Reduce_scatter": "log2(p)^(1)",
    "MPI_Reduce_scatter_block": "log2(p)^(1)",
    # Collectives — O(p) all-to-all
    "MPI_Alltoall": "p^(1)",
    "MPI_Alltoallv": "p^(1)",
    "MPI_Alltoallw": "p^(1)",
    # Non-blocking collective stubs (per-call overhead)
    "MPI_Ibcast": "log2(p)^(1)",
    "MPI_Ireduce": "log2(p)^(1)",
    "MPI_Iallreduce": "log2(p)^(1)",
    "MPI_Igather": "log2(p)^(1)",
    "MPI_Iscatter": "log2(p)^(1)",
    "MPI_Iallgather": "log2(p)^(1)",
    # Miscellaneous
    "MPI_Probe": "constant",
    "MPI_Iprobe": "constant",
    "MPI_Get_count": "constant",
    "MPI_Wtime": "constant",
    "MPI_Wtick": "constant",
    "MPI_Abort": "constant",
    "MPI_Type_commit": "constant",
    "MPI_Type_free": "constant",
}

# ---------------------------------------------------------------------------
# Regex to rescue a DSL expression from a free-text explanation.
# Matches patterns like p^(1), n^(1), log2(p)^(1), p^(1) * log2(p)^(1), etc.
# ---------------------------------------------------------------------------
_DSL_PATTERN = re.compile(
    r"\b("
    r"(?:log2\([A-Za-z_]\w*\)\^\([0-9]+(?:/[0-9]+)?\)"
    r"|[A-Za-z_]\w*\^\([0-9]+(?:/[0-9]+)?\))"
    r"(?:\s*\*\s*"
    r"(?:log2\([A-Za-z_]\w*\)\^\([0-9]+(?:/[0-9]+)?\)"
    r"|[A-Za-z_]\w*\^\([0-9]+(?:/[0-9]+)?\)))*"
    r")",
    re.IGNORECASE,
)


@dataclass
class StepRecord:
    level: int
    function: str
    detail: str
    multiplier: str
    callee_complexity: str
    combined: str
    explanation: str


class CallPathComplexityJudge:
    def __init__(
        self,
        *,
        cpp_index: CppFunctionIndex,
        llm: HFLocalLLMJudge,
        input_var: str,
        max_code_chars: int,
    ) -> None:
        self.cpp_index = cpp_index
        self.llm = llm
        self.input_var = input_var
        self.max_code_chars = int(max_code_chars)

    def _split_call_path(self, callpath_raw: str) -> List[str]:
        parts = [p.strip() for p in callpath_raw.split("->") if p.strip()]
        if parts:
            parts[-1] = parts[-1].rstrip(".;,:")
        return parts

    def _get_function_code(self, fi: FunctionInfo) -> str:
        return clamp_text(fi.code, self.max_code_chars)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rescue_expr_from_explanation(explanation: str) -> Optional[str]:
        """
        When the LLM returns "constant" as prediction but its explanation
        mentions a concrete DSL expression (e.g. "p^(1)", "log2(p)^(1)"),
        extract and return the first such expression so it is not silently
        discarded.  Returns None if nothing useful is found.
        """
        m = _DSL_PATTERN.search(explanation)
        if m:
            candidate = m.group(1).strip()
            # Sanity: must reference p or the input variable (not just "constant")
            if re.search(r"\b(p|n|log2)\b", candidate, re.IGNORECASE):
                return candidate
        return None

    def _judge_full_function(self, fn_name: str, fi: Optional[FunctionInfo]) -> Dict[str, Any]:
        # Fast-path: well-known external function (e.g. MPI built-ins).
        if fi is None:
            known = MPI_KNOWN_COMPLEXITY.get(fn_name)
            if known is not None:
                return {
                    "prediction": known,
                    "explanation": (
                        f"Function `{fn_name}` is a well-known external routine; "
                        f"standard asymptotic complexity is {known}."
                    ),
                    "raw_text": "",
                }
            return {
                "prediction": "const",
                "explanation": f"Function `{fn_name}` not found in source; treated as constant.",
                "raw_text": "",
            }
        spec = PromptSpec(input_var=self.input_var)
        sys = system_prompt(spec)
        user = prompt_full_function_complexity(spec, fn_name, self._get_function_code(fi))
        res = self.llm.call_json(system=sys, user=user)
        print(res)
        return {"prediction": res.prediction, "explanation": res.explanation, "raw_text": res.raw_text}

    def _judge_multiplier(self, caller_name: str, callee_name: str, callsite_context: str) -> Dict[str, Any]:
        spec = PromptSpec(input_var=self.input_var, callee_name=callee_name)
        sys = system_prompt(spec)
        user = prompt_callsite_multiplier(spec, caller_name, callee_name, clamp_text(callsite_context, self.max_code_chars))
        res = self.llm.call_json(system=sys, user=user)
        prediction = res.prediction
        explanation = res.explanation

        # Post-process: if the LLM returned "constant" but its own explanation
        # mentions a concrete symbolic expression, prefer the expression extracted
        # from the explanation (the LLM correctly identified the bound but wrote
        # the wrong value in the prediction field).
        if prediction.lower().strip() in {"constant", "const", "o(1)", "1"}:
            rescued = self._rescue_expr_from_explanation(explanation)
            if rescued:
                explanation = (
                    f"[auto-corrected from 'constant'] {explanation}"
                )
                prediction = rescued

        return {"prediction": prediction, "explanation": explanation, "raw_text": res.raw_text}

    def judge_call_path(self, callpath_raw: str, orig_complexity: str, idx: int) -> Dict[str, Any]:
        funcs = self._split_call_path(callpath_raw)

        for i in enumerate(funcs):
            print(i)
            new_f = funcs[i[0]].split('(')[0].strip()
            funcs[i[0]] = new_f

        per_step: List[StepRecord] = []

        if not funcs:
            return {
                "index": idx,
                "call_path": callpath_raw,
                "original_complexity": orig_complexity,
                "predicted_complexity": "const",
                "explanation": "Empty call path after parsing; treated as const.",
                "per_step": [],
            }

        last = funcs[-1]
        last_fi = self.cpp_index.resolve_function(last)
        last_j = self._judge_full_function(last, last_fi)
        cur = ComplexityExpr.of(last_j["prediction"])
        expl_chain = [f"[{last}] {last_j['explanation']}"]

        per_step.append(
            StepRecord(
                level=len(funcs) - 1,
                function=last,
                detail="full_function",
                multiplier="const",
                callee_complexity="const",
                combined=str(cur),
                explanation=last_j["explanation"],
            )
        )

        for level in range(len(funcs) - 2, -1, -1):
            caller = funcs[level]
            callee = funcs[level + 1]

            caller_fi = self.cpp_index.resolve_function(caller, prefer_contains_call_to=callee)
            if caller_fi is None:
                expl_chain.append(f"[{caller}] Function not found; treated as const wrapper (no additional multiplier).")
                per_step.append(
                    StepRecord(
                        level=level,
                        function=caller,
                        detail=f"missing_function({caller})",
                        multiplier="const",
                        callee_complexity=str(cur),
                        combined=str(cur),
                        explanation="Caller function not found; cannot locate callsite; treated as const wrapper.",
                    )
                )
                continue

            callsite = self.cpp_index.find_best_callsite(caller_fi, callee)
            if callsite is None:
                expl_chain.append(
                    f"[{caller}] No callsite to `{callee}` found; leaving complexity unchanged."
                )
                per_step.append(
                    StepRecord(
                        level=level,
                        function=caller,
                        detail=f"no_callsite({caller}->{callee})",
                        multiplier="const",
                        callee_complexity=str(cur),
                        combined=str(cur),
                        explanation="No call_expression to callee found in chosen caller; leaving unchanged.",
                    )
                )
                continue

            if not callsite.loop_headers:
                expl_chain.append(
                    f"[{caller}] Call to `{callee}` not inside loops; complexity unchanged."
                )
                per_step.append(
                    StepRecord(
                        level=level,
                        function=caller,
                        detail=f"call_not_in_loop({caller}->{callee})",
                        multiplier="const",
                        callee_complexity=str(cur),
                        combined=str(cur),
                        explanation="Callsite not enclosed by loops; rule says do not multiply.",
                    )
                )
                continue

            context = []
            context.append(f"// Caller file: {caller_fi.file_path}:{caller_fi.start_line}-{caller_fi.end_line}")
            if caller_fi.signature:
                context.append(f"// Caller signature: {caller_fi.signature}")
            context.append("// Enclosing loops (outer -> inner):")
            for lh in callsite.loop_headers:
                context.append(f"//   {lh}")
            context.append("// Callsite context (nearby lines):")
            context.append(callsite.context)
            callsite_context = "\n".join(context)

            mult_j = self._judge_multiplier(caller, callee, callsite_context)
            mult = ComplexityExpr.of(mult_j["prediction"])

            combined = mult.multiply(cur)
            expl_chain.append(f"[{caller}] multiplier={mult} because {mult_j['explanation']}")
            cur = combined

            per_step.append(
                StepRecord(
                    level=level,
                    function=caller,
                    detail=f"loop_multiplier({caller}->{callee})",
                    multiplier=str(mult),
                    callee_complexity=str(cur),
                    combined=str(cur),
                    explanation=mult_j["explanation"],
                )
            )

        return {
            "index": idx,
            "call_path": callpath_raw,
            "original_complexity": orig_complexity,
            "predicted_complexity": str(cur),
            "explanation": " | ".join(expl_chain),
            "per_step": [sr.__dict__ for sr in per_step],
        }
