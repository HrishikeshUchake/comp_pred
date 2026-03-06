import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import tree_sitter_cpp  # type: ignore
from tree_sitter import Parser, Language

from sources.utils import clamp_text


def _iter_cpp_files(paths: Sequence[str]) -> List[str]:
    exts = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in files:
                    ext = os.path.splitext(fn)[1].lower()
                    if ext in exts:
                        out.append(os.path.join(root, fn))
        else:
            if os.path.splitext(p)[1].lower() in exts:
                out.append(p)
    # stable order
    out.sort()
    return out


def _get_cpp_language():
    try:
        return Language(tree_sitter_cpp.language())
    except Exception:
        try:
            from tree_sitter_languages import get_language  # type: ignore
            return get_language("cpp")
        except Exception as e:
            raise RuntimeError(
                "C++ tree-sitter language not found. Install one of:\n"
                "  pip install tree-sitter tree-sitter-cpp\n"
                "or\n"
                "  pip install tree-sitter-languages\n"
            ) from e


@dataclass
class CallSite:
    callee_base_name: str
    start_line: int
    end_line: int
    context: str
    loop_headers: List[str]


@dataclass
class FunctionInfo:
    base_name: str
    file_path: str
    start_line: int
    end_line: int
    signature: str
    code: str
    calls: List[CallSite]


class CppFunctionIndex:
    def __init__(self) -> None:
        self.functions: Dict[str, List[FunctionInfo]] = {}

    @staticmethod
    def build_from_paths(paths: Sequence[str]) -> "CppFunctionIndex":
        idx = CppFunctionIndex()
        files = _iter_cpp_files(paths)

        lang = _get_cpp_language()
        parser = Parser(lang)
        # parser.set_language(lang)

        for fp in files:
            try:
                with open(fp, "rb") as f:
                    src = f.read()
            except Exception:
                continue
            tree = parser.parse(src)
            idx._index_file(fp, src, tree.root_node)

        return idx

    def _index_file(self, file_path: str, src: bytes, root) -> None:
        def node_text(n) -> str:
            return src[n.start_byte:n.end_byte].decode("utf-8", errors="replace")

        def base_name_from_declarator(decl) -> Optional[str]:
            # Find the last identifier-like token inside declarator.

            if decl is None:
                return ""
            
            sig = node_text(decl).strip()
            name = sig.split('(')[0]
            return name
            # id_nodes = []
            # print("declarator type:", decl)
            # def walk(n):
            #     t = n.type
            #     if t in {"identifier", "field_identifier", "namespace_identifier", "type_identifier"}:
            #         id_nodes.append(n)
            #     for ch in n.children:
            #         walk(ch)

            # walk(decl)
            # if not id_nodes:
            #     return None
            # # Heuristic: choose last identifier token (often the function name without qualifiers).
            # return node_text(id_nodes[-1]).strip()

        def signature_from_function(fn_node) -> str:
            try:
                decl = fn_node.child_by_field_name("declarator")
                if decl is None:
                    return ""
                sig = node_text(decl).strip()
                sig = sig.replace("\n", " ")
                sig = " ".join(sig.split())
                return sig
            except Exception:
                return ""

        def is_loop_node(t: str) -> bool:
            return t in {"for_statement", "while_statement", "do_statement", "range_based_for_statement"}

        def loop_header(loop_node) -> str:
            text = node_text(loop_node).strip().replace("\n", " ")
            cut = len(text)
            for sep in ["{", ";"]:
                i = text.find(sep)
                if i != -1:
                    cut = min(cut, i + 1)
            text = text[:cut]
            text = " ".join(text.split())
            return clamp_text(text, 220)

        def callee_name_from_call(call_node) -> Optional[str]:
            fn = call_node.child_by_field_name("function")
            if fn is None:
                return None

            def last_ident(n) -> Optional[str]:
                if n.type in {"identifier", "field_identifier", "namespace_identifier", "type_identifier"}:
                    return node_text(n).strip()
                for ch in reversed(n.children):
                    got = last_ident(ch)
                    if got:
                        return got
                return None

            return last_ident(fn)

        def enclosing_loops(call_node) -> List[str]:
            loops = []
            cur = call_node.parent
            while cur is not None:
                if is_loop_node(cur.type):
                    loops.append(loop_header(cur))
                cur = cur.parent
            loops.reverse()
            return loops

        def context_snippet(call_node, lines_before: int = 10, lines_after: int = 10) -> str:
            try:
                all_lines = src.decode("utf-8", errors="replace").splitlines()
                sline = call_node.start_point[0]
                start = max(0, sline - lines_before)
                end = min(len(all_lines), sline + lines_after + 1)
                snippet = "\n".join(all_lines[start:end])
                return snippet
            except Exception:
                return clamp_text(node_text(call_node), 800)

        def collect_calls(body_node) -> List[CallSite]:
            out: List[CallSite] = []

            def walk(n):
                if n.type == "call_expression":
                    callee = callee_name_from_call(n)
                    if callee:
                        loops = enclosing_loops(n)
                        cs = CallSite(
                            callee_base_name=callee,
                            start_line=int(n.start_point[0]) + 1,
                            end_line=int(n.end_point[0]) + 1,
                            context=context_snippet(n),
                            loop_headers=loops,
                        )
                        out.append(cs)
                for ch in n.children:
                    walk(ch)

            walk(body_node)
            return out

        stack = [root]
        while stack:
            n = stack.pop()
            if n.type == "function_definition":
                # print("Function definition node:")
                # print(n)
                decl = n.child_by_field_name("declarator")
                body = n.child_by_field_name("body")
                if decl is None or body is None:
                    continue
                name = base_name_from_declarator(decl)
                print("found function:", name)
                if not name:
                    continue
                # signature=signature_from_function(n)
                # split_sig = signature.split("(")
                # name = split_sig[0].strip() if split_sig else "unknown_function"
                code = node_text(n)
                calls = collect_calls(body)
                fi = FunctionInfo(
                    base_name=name,
                    file_path=file_path,
                    start_line=int(n.start_point[0]) + 1,
                    end_line=int(n.end_point[0]) + 1,
                    signature=signature_from_function(n),
                    code=code,
                    calls=calls,
                )
                self.functions.setdefault(name, []).append(fi)

            for ch in n.children:
                stack.append(ch)

    def resolve_function(self, base_name: str, prefer_contains_call_to: Optional[str] = None) -> Optional[FunctionInfo]:
        print("looking for function:", base_name)
        cands = self.functions.get(base_name)
        # print("candidates:", cands)
        if not cands:
            return None
        if prefer_contains_call_to is not None:
            filtered = [f for f in cands if any(cs.callee_base_name == prefer_contains_call_to for cs in f.calls)]
            if filtered:
                cands = filtered
        def score(fi: FunctionInfo) -> Tuple[int, int]:
            ext = os.path.splitext(fi.file_path)[1].lower()
            is_cpp = 1 if ext in {".c", ".cc", ".cpp", ".cxx"} else 0
            return (is_cpp, len(fi.code))

        cands = sorted(cands, key=score, reverse=True)
        return cands[0]

    def find_best_callsite(self, caller: FunctionInfo, callee_base_name: str) -> Optional[CallSite]:
        matches = [cs for cs in caller.calls if cs.callee_base_name == callee_base_name]
        if not matches:
            return None
        matches.sort(key=lambda cs: (len(cs.loop_headers), -cs.start_line), reverse=True)
        return matches[0]
