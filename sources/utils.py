import os
from typing import List


def safe_mkdirs(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def read_lines_strict(path: str, keep_empty: bool = False) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if keep_empty:
        return lines
    return [ln for ln in lines if ln.strip()]


def clamp_text(s: str, max_chars: int) -> str:
    if len(s) <= max_chars:
        return s
    head = s[: max_chars // 2]
    tail = s[-max_chars // 2 :]
    return head + "\n/* ... TRUNCATED ... */\n" + tail
