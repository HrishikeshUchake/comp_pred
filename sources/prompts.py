from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PromptSpec:
    input_var: str
    callee_name: Optional[str] = None


def system_prompt(spec: PromptSpec) -> str:
    return f"""You are a research-grade static complexity analyst.

You must output ONLY a valid JSON object, no markdown, no extra text.

We model time complexity in terms of:
- {spec.input_var}: input size (generic; only use if supported by the code / loop bounds)
- p: number of MPI processes (only use if supported by the code / MPI patterns)

Required output JSON schema:
{{
  "prediction": "<complexity expression>",
  "explanation": "<concise but rigorous justification>"
}}

Complexity expression DSL (STRICT):
- constant time: "constant"
- monomials: "{spec.input_var}^(a)", "p^(a)" where a is a rational like 1, 2, 2/3
- logarithms: "log2({spec.input_var})^(a)", "log2(p)^(a)"
- combine with " * " and " + "
- parentheses allowed for grouping, e.g. "(p^(1) + {spec.input_var}^(1)) * log2(p)^(1)"

Rules:
1) If {spec.input_var} is absent / irrelevant in a function, treat dependence on {spec.input_var} as constant.
2) If p is absent / irrelevant, treat dependence on p as constant.
3) If an external call is present (e.g., MPI collectives), you MAY model typical asymptotic dependence on p if the call semantics are clear.
4) Focus on the dominant term.
5) If complexity is dependent on both {spec.input_var} and p, include both in the expression. If only one is relevant, only include that one.

Do NOT invent variables beyond {spec.input_var} and p. Not matter what variable is in the code, output the timecopmplexity in terms of ONLY {spec.input_var} and p.

In result json's prediction field, output the prediction and in the explanation field give your chan of thought.
"""


def prompt_full_function_complexity(spec: PromptSpec, function_name: str, function_code: str) -> str:
    return f"""TASK: Estimate the asymptotic time complexity of this C++ function's execution.

Function name: {function_name}

C++ code:
{function_code}

Return JSON with:
- prediction: DSL complexity expression
- explanation: why (loops, recursion, MPI calls, dominant operations)

Remember: ONLY JSON.
"""


def prompt_callsite_multiplier(spec: PromptSpec, caller_name: str, callee_name: str, callsite_context: str) -> str:
    return f"""TASK: Estimate how many times the call to `{callee_name}` executes within `{caller_name}` at the specific callsite context.

You must output the MULTIPLIER complexity (call count) as a DSL expression.

Rules:
- If the call executes exactly once (no enclosing loop), multiplier is "constant".
- If the call is inside one or more loops, the multiplier is the PRODUCT of each loop's iteration count.
- Map loop-bound variables to the canonical symbols:
    * Variables representing the number of MPI processes (e.g. `size`, `np`, `nproc`, `num_procs`, `npes`, `P`, `comm_size`) → use `p^(1)`.
    * Variables representing input size (e.g. `n`, `N`, `m`, `M`, `len`, `total`, the specific variable `{spec.input_var}`) → use `{spec.input_var}^(1)`.
    * Constant bounds (literal integers, fixed parameters) → use "constant".
- CRITICAL: Your `prediction` field MUST be consistent with your `explanation`. If your explanation says the loop runs p times, your prediction MUST be `p^(1)`, not `constant`.

Caller: {caller_name}
Callee: {callee_name}

Callsite + enclosing loop context:
{callsite_context}

Return JSON with:
- prediction: MULTIPLIER expression (must match the reasoning in explanation)
- explanation: step-by-step loop reasoning, naming each loop bound and its mapping to p or {spec.input_var}

Remember: ONLY JSON.
"""
