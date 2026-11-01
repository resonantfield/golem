"""golem-vllm patch 0001: pass quant_config and prefix to the Qwen3.5 embedding.

Problem (vLLM <= 0.32.0 at least): ``Qwen3_5Model.__init__`` in
``vllm/model_executor/models/qwen3_5.py`` builds

    self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)

with no ``quant_config`` and no ``prefix``. compressed-tensors' quantized embedding
(``CompressedTensorsEmbeddingWNA16Int``) is then never selected: the layer name is empty,
so a target like ``re:.*embed_tokens$`` cannot match, and the checkpoint's
``embed_tokens.weight_packed`` has nowhere to load. Upstream: vllm-project/vllm issue
#54304, PR #62636 (open as of 2026-11-01).

Fix: add ``quant_config=self.quant_config`` and
``prefix=maybe_prefix(prefix, "embed_tokens")`` to that call. Checkpoints with an
unquantized embedding are unaffected (no target matches, so it stays unquantized).

The edit is located with ``ast``, never by line number, and is verified after writing.

Exit status:
    0  applied now, or already applied by this patch
    3  not needed: upstream already passes quant_config (delete this patch)
    2  cannot apply: the code no longer has the expected shape (review by hand)

Usage: python -I 0001-qwen3_5-embed-quant-config.py --site-packages DIR [--apply]
Without --apply it only reports what it would do.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import py_compile
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PATCH_ID = "0001-qwen3_5-embed-quant-config"
MARKER = f"# golem-vllm patch {PATCH_ID}"
TARGET = Path("vllm/model_executor/models/qwen3_5.py")
CLASS_NAME = "Qwen3_5Model"

EXIT_OK = 0
EXIT_CANNOT_APPLY = 2
EXIT_UPSTREAM = 3


class PatchError(Exception):
    """The target code does not have the shape this patch expects."""


@dataclass(frozen=True)
class Site:
    """Location of the embed_tokens constructor call to patch."""

    last_arg_line: int  # 1-based line of the last positional argument
    close_line: int  # 1-based line of the closing parenthesis
    has_quant_config: bool


def find_site(source: str) -> Site:
    """Locate ``self.embed_tokens = VocabParallelEmbedding(...)`` in Qwen3_5Model.__init__.

    Raises:
        PatchError: if the class, method, call, or names the fix relies on are missing.
    """
    tree = ast.parse(source)
    imports_maybe_prefix = any(
        isinstance(node, ast.ImportFrom) and any(a.name == "maybe_prefix" for a in node.names)
        for node in ast.walk(tree)
    )
    if not imports_maybe_prefix:
        raise PatchError("maybe_prefix is not imported in qwen3_5.py")

    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == CLASS_NAME), None
    )
    if cls is None:
        raise PatchError(f"class {CLASS_NAME} not found")
    init = next(
        (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None
    )
    if init is None:
        raise PatchError(f"{CLASS_NAME}.__init__ not found")
    params = {a.arg for a in init.args.args + init.args.kwonlyargs}
    if not {"vllm_config", "prefix"} <= params:
        raise PatchError(f"{CLASS_NAME}.__init__ lacks vllm_config/prefix parameters")

    sets_quant_config = False
    for stmt in init.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Attribute)
            and isinstance(stmt.targets[0].value, ast.Name)
            and stmt.targets[0].value.id == "self"
        ):
            attr = stmt.targets[0].attr
            if attr == "quant_config":
                sets_quant_config = True
            if (
                attr == "embed_tokens"
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Name)
                and stmt.value.func.id == "VocabParallelEmbedding"
            ):
                call = stmt.value
                if not sets_quant_config:
                    raise PatchError("self.quant_config is not set before embed_tokens")
                if not call.args or call.end_lineno is None:
                    raise PatchError("unexpected VocabParallelEmbedding call shape")
                return Site(
                    last_arg_line=call.args[-1].end_lineno or call.args[-1].lineno,
                    close_line=call.end_lineno,
                    has_quant_config=any(k.arg == "quant_config" for k in call.keywords),
                )
    raise PatchError("self.embed_tokens = VocabParallelEmbedding(...) not found in __init__")


def patched_source(source: str, site: Site) -> str:
    """Return ``source`` with the two keyword arguments inserted before the ``)``."""
    lines = source.splitlines(keepends=True)
    last = lines[site.last_arg_line - 1]
    close = lines[site.close_line - 1]
    if close.strip() != ")":
        raise PatchError(f"closing parenthesis not on its own line: {close.strip()!r}")
    if not last.rstrip().endswith(","):
        lines[site.last_arg_line - 1] = last.rstrip("\n").rstrip() + ",\n"
    indent = last[: len(last) - len(last.lstrip())]
    insert = [
        f"{indent}quant_config=self.quant_config,  {MARKER}\n",
        f'{indent}prefix=maybe_prefix(prefix, "embed_tokens"),  {MARKER}\n',
    ]
    return "".join(lines[: site.close_line - 1] + insert + lines[site.close_line - 1 :])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(site_packages: Path, apply: bool) -> int:
    """Check or apply the patch; returns one of the EXIT_* codes."""
    path = site_packages / TARGET
    if not path.is_file():
        print(f"{PATCH_ID}: {path} not found", file=sys.stderr)
        return EXIT_CANNOT_APPLY
    source = path.read_text()
    try:
        site = find_site(source)
    except (PatchError, SyntaxError) as exc:
        print(f"{PATCH_ID}: cannot apply: {exc}", file=sys.stderr)
        return EXIT_CANNOT_APPLY

    if site.has_quant_config:
        if MARKER in source:
            print(f"{PATCH_ID}: already applied ({path})")
            return EXIT_OK
        print(f"{PATCH_ID}: upstream already passes quant_config; this patch is obsolete")
        return EXIT_UPSTREAM

    try:
        new_source = patched_source(source, site)
        check = find_site(new_source)
    except (PatchError, SyntaxError) as exc:
        print(f"{PATCH_ID}: cannot apply: {exc}", file=sys.stderr)
        return EXIT_CANNOT_APPLY
    if not check.has_quant_config:
        print(f"{PATCH_ID}: cannot apply: verification failed", file=sys.stderr)
        return EXIT_CANNOT_APPLY
    if not apply:
        print(f"{PATCH_ID}: would patch {path}")
        return EXIT_OK

    backup = path.with_name(path.name + ".golem-orig")
    if not backup.exists():
        shutil.copy2(path, backup)
    before = _sha256(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".golem-", suffix=".py")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(new_source)
        py_compile.compile(str(tmp), doraise=True)
        os.replace(tmp, path)
    except (OSError, py_compile.PyCompileError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"{PATCH_ID}: cannot apply: {exc}", file=sys.stderr)
        return EXIT_CANNOT_APPLY
    for pyc in (path.parent / "__pycache__").glob("qwen3_5.*.pyc"):
        pyc.unlink(missing_ok=True)
    print(f"{PATCH_ID}: applied to {path} (sha256 {before[:12]} -> {_sha256(path)[:12]})")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    return run(args.site_packages, args.apply)


if __name__ == "__main__":
    sys.exit(main())
