import re
from dataclasses import dataclass
from typing import Optional


_ALLOWED_TOKEN_RE = re.compile(
    r"^(constant|[A-Za-z_]\w*\^\([0-9]+(?:/[0-9]+)?\)|log2\([A-Za-z_]\w*\)\^\([0-9]+(?:/[0-9]+)?\)"
    r"|[()+* ]|\+)+$"
)

_O_WRAPPER_RE = re.compile(r"^\s*O\((.*)\)\s*$", re.IGNORECASE)


def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def normalize_expr(expr: str) -> str:
    expr = _strip_code_fences(expr)
    expr = expr.strip()

    m = _O_WRAPPER_RE.match(expr)
    if m:
        expr = m.group(1).strip()

    if not expr:
        return "constant"

    low = expr.lower().strip()
    if low in {"1", "const", "constant", "o(1)", "theta(1)", "omega(1)"}:
        return "constant"
    # canonicalize spacing
    expr = re.sub(r"\s+", " ", expr)
    expr = expr.replace("×", "*").replace("·", "*")

    # allow minor variants
    expr = expr.replace("log2(p)", "log2(p)")
    expr = expr.replace("log2(n)", "log2(n)")

    if expr == "0":
        return "const"

    if not _ALLOWED_TOKEN_RE.match(expr):
        # last-resort: keep but mark as const-ish if totally invalid
        return "const"

    return expr


@dataclass(frozen=True)
class ComplexityExpr:
    raw: str

    @staticmethod
    def of(s: str) -> "ComplexityExpr":
        return ComplexityExpr(normalize_expr(s))

    def is_const(self) -> bool:
        return self.raw == "const"

    def multiply(self, other: "ComplexityExpr") -> "ComplexityExpr":
        if self.is_const():
            return other
        if other.is_const():
            return self
        a = self.raw
        b = other.raw
        if "+" in a:
            a = f"({a})"
        if "+" in b:
            b = f"({b})"
        return ComplexityExpr.of(f"{a} * {b}")

    def add(self, other: "ComplexityExpr") -> "ComplexityExpr":
        if self.is_const() and other.is_const():
            return ComplexityExpr.of("const")
        if self.is_const():
            return other
        if other.is_const():
            return self
        return ComplexityExpr.of(f"{self.raw} + {other.raw}")

    def __str__(self) -> str:
        return self.raw


def extract_json_object(text: str) -> Optional[str]:
    text = _strip_code_fences(text)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
