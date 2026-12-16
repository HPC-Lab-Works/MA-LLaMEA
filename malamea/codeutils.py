"""Code extraction, static safety checks and structural distance."""
import ast
import difflib
import re

ALLOWED_IMPORTS = {
    "numpy", "scipy", "math", "random", "itertools", "functools",
    "collections", "heapq", "copy", "typing", "dataclasses", "statistics",
}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "input",
                   "globals", "locals", "vars", "breakpoint", "exit", "quit"}


class CodeError(Exception):
    pass


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        with_class = [b for b in blocks if "class " in b]
        return (with_class or blocks)[-1].strip()
    if "class " in text:
        return text[text.index("class "):].strip()
    raise CodeError("No code block found in the response.")


def extract_description(text: str) -> str:
    m = re.search(r"#\s*Description:\s*(.+)", text)
    return m.group(1).strip() if m else ""


def class_name(code: str) -> str:
    tree = ast.parse(code)
    names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)
             and any(isinstance(b, ast.FunctionDef) and b.name == "__call__" for b in n.body)]
    if not names:
        raise CodeError("No class with a __call__(self, func) method was found.")
    return names[-1]


def check_code(code: str) -> str:
    """Raise CodeError if the code is invalid or uses forbidden constructs. Returns class name."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise CodeError(f"SyntaxError: {e}") from e
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise CodeError(f"Import of '{a.name}' is not allowed. Allowed: {sorted(ALLOWED_IMPORTS)}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                raise CodeError(f"Import from '{node.module}' is not allowed. Allowed: {sorted(ALLOWED_IMPORTS)}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise CodeError(f"Call to '{node.func.id}' is not allowed.")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in (
                "__init__", "__call__", "__name__", "__class__"):
            raise CodeError(f"Access to dunder attribute '{node.attr}' is not allowed.")
    return class_name(code)


def _ast_tokens(code: str) -> list:
    try:
        return [type(n).__name__ for n in ast.walk(ast.parse(code))]
    except SyntaxError:
        return code.split()


def ast_profile(code: str, n: int = 3):
    """Multiset of n-grams of abstract-syntax-tree node types (breadth-first order)."""
    from collections import Counter
    t = _ast_tokens(code)
    return Counter(tuple(t[i:i + n]) for i in range(max(0, len(t) - n + 1)))


def profile_distance(pa, pb) -> float:
    """One minus the weighted Jaccard similarity of two n-gram multisets, in [0, 1]."""
    keys = pa.keys() | pb.keys()
    num = sum(min(pa[k], pb[k]) for k in keys)
    den = sum(max(pa[k], pb[k]) for k in keys)
    return 1.0 - num / den if den else 0.0


def code_distance(a: str, b: str) -> float:
    """Structural distance in [0, 1] between two programs."""
    return profile_distance(ast_profile(a), ast_profile(b))
