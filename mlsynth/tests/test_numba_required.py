"""numba is a core dependency, and no module runs without it.

The compiled kernels are the library's solvers: the cover simplex, the branch and bound, the volume tree, the scoring
passes. Run as plain Python they are tens to hundreds of times slower, so an install without numba used to take other
code (``scipy``'s LP, numpy passes, a skipped search) and return other diagnostics. Three things hold now, each read
off the repository and not off this machine's site-packages:

- ``pyproject.toml`` and ``requirements.txt`` list numba among the core dependencies (CI installs from the second);
- no module imports numba or llvmlite inside a ``try`` that catches the import's failure, and none defines its own
  ``njit``: a guard is what made the second code path;
- no module keeps a flag for whether numba is installed.

The sweep's instrument, :func:`guarded_imports`, is itself held by a property over generated sources.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "mlsynth"
COMPILED = ("numba", "llvmlite")
#: Exceptions whose handler catches a failed import.
CATCHES_IMPORT = ("ImportError", "ModuleNotFoundError", "Exception", "BaseException")
#: Names that recorded whether numba was installed.
RETIRED = ("_NUMBA", "HAVE_NUMBA", "_COMPILED")


def _is_compiled_import(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] in COMPILED for a in node.names)
    return isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] in COMPILED


def _catches_import(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    kinds = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(k, ast.Name) and k.id in CATCHES_IMPORT for k in kinds)


def guarded_imports(source: str) -> list:
    """The lines of ``source`` that import numba or llvmlite in the body of a ``try`` one of whose handlers catches a
    failed import (``ImportError``, ``ModuleNotFoundError``, ``Exception``, ``BaseException``, or a bare
    ``except``), at any depth. A ``try`` with only a ``finally``, or with handlers for other exceptions, lets the
    failure through and is not a guard."""
    lines = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Try) and any(_catches_import(h) for h in node.handlers):
            for stmt in node.body:
                lines.update(sub.lineno for sub in ast.walk(stmt) if _is_compiled_import(sub))
    return sorted(lines)


def _sources():
    return sorted(p for p in PACKAGE.rglob("*.py") if "tests" not in p.relative_to(PACKAGE).parts)


def _imports_compiled(tree: ast.AST) -> bool:
    return any(_is_compiled_import(node) for node in ast.walk(tree))


# --- the dependency -----------------------------------------------------------------------------------------------

def _core_dependencies() -> list:
    text = (ROOT / "pyproject.toml").read_text()
    block = re.search(r"^dependencies = \[\n(.*?)^\]", text, re.S | re.M).group(1)
    return re.findall(r'"([^"]+)"', block)


def test_numba_is_a_core_dependency_of_the_package():
    """Smoke: ``pip install mlsynth`` installs numba; it is not an extra."""
    assert any(re.match(r"numba\b", d) for d in _core_dependencies())


def test_no_extra_offers_numba_as_an_option():
    """Unit: an extra that lists numba says the library runs without it."""
    text = (ROOT / "pyproject.toml").read_text()
    extras = text.split("[project.optional-dependencies]")[1].split("\n[")[0]
    listed = [line for line in extras.splitlines() if not line.lstrip().startswith("#")]
    assert not any("numba" in line for line in listed)


def test_the_requirements_file_ci_installs_from_lists_numba():
    """Unit: the workflows install ``requirements.txt``, so the suite's interpreter has numba from that file and not
    from a step of its own."""
    lines = [line.split("#")[0].strip() for line in (ROOT / "requirements.txt").read_text().splitlines()]
    assert any(re.match(r"numba\b", line) for line in lines)
    for workflow in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        assert not re.search(r"pip install [\"']?numba", workflow.read_text()), workflow.name


# --- no second code path ------------------------------------------------------------------------------------------

def test_some_modules_import_numba():
    """The sweep below reads the package it means to read."""
    assert sum(_imports_compiled(ast.parse(p.read_text())) for p in _sources()) >= 20


def test_no_module_guards_its_numba_import():
    found = {str(p.relative_to(ROOT)): guarded_imports(p.read_text()) for p in _sources()}
    assert {name: lines for name, lines in found.items() if lines} == {}


def test_no_module_defines_its_own_njit():
    """Unit: the stand-in decorator that returned the function unchanged, under which every kernel ran as Python."""
    found = [str(p.relative_to(ROOT)) for p in _sources()
             if any(isinstance(node, ast.FunctionDef) and node.name == "njit" for node in ast.walk(ast.parse(p.read_text())))]
    assert found == []


def test_no_flag_records_whether_numba_is_installed():
    """Unit: the retired names are bound nowhere in the package, its tests or the benchmarks, and a module that
    imports numba binds no ``AVAILABLE``."""
    me = Path(__file__).resolve()
    word = re.compile(r"\b(" + "|".join(RETIRED) + r")\b")
    found = [str(p.relative_to(ROOT)) for top in (PACKAGE, ROOT / "benchmarks")
             for p in sorted(top.rglob("*.py")) if p.resolve() != me and word.search(p.read_text())]
    assert found == []
    available = []
    for p in _sources():
        tree = ast.parse(p.read_text())
        if _imports_compiled(tree) and any(
                isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "AVAILABLE" for t in node.targets)
                for node in ast.walk(tree)):
            available.append(str(p.relative_to(ROOT)))
    assert available == []


def test_no_test_is_skipped_for_want_of_numba():
    """Unit: a test that skips without numba passes vacuously on the install the library no longer supports."""
    me = Path(__file__).resolve()
    skip = re.compile(r"importorskip\(\s*[\"'](numba|llvmlite)|numba is not installed|numba not installed")
    found = [str(p.relative_to(ROOT)) for top in (PACKAGE, ROOT / "benchmarks")
             for p in sorted(top.rglob("*.py")) if p.resolve() != me and skip.search(p.read_text())]
    assert found == []


def test_without_numba_the_package_does_not_import():
    """Failure: an interpreter without numba gets an ``ImportError`` naming it at ``import mlsynth``, not a slower
    library."""
    code = "import sys\nsys.modules['numba'] = None\nimport mlsynth\n"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert run.returncode != 0
    assert "numba" in run.stderr and ("ImportError" in run.stderr or "ModuleNotFoundError" in run.stderr)


# --- the instrument -----------------------------------------------------------------------------------------------

def test_the_sweep_sees_a_guard_and_passes_a_plain_import():
    """Smoke: the two forms the change is about."""
    guard = "try:\n    from numba import njit\nexcept ImportError:\n    def njit(f):\n        return f\n"
    assert guarded_imports(guard) == [2]
    assert guarded_imports("from numba import njit\n") == []


def test_the_sweep_on_degenerate_sources():
    """Edge: no source, no import, a ``try`` with only a ``finally``, a relative import of a module named numba, and
    an import in the handler or the ``else`` (outside the guarded body)."""
    assert guarded_imports("") == []
    assert guarded_imports("try:\n    x = 1\nexcept ImportError:\n    x = 2\n") == []
    assert guarded_imports("try:\n    import numba\nfinally:\n    pass\n") == []
    assert guarded_imports("try:\n    from .numba import njit\nexcept ImportError:\n    pass\n") == []
    assert guarded_imports("try:\n    x = 1\nexcept ImportError:\n    import numba\nelse:\n    import llvmlite\n") == []


def test_the_sweep_refuses_a_source_that_does_not_parse():
    """Failure: a file the sweep cannot read is an error, not a module without guards."""
    with pytest.raises(SyntaxError):
        guarded_imports("try:\n  import numba\nexcept")


_IMPORTS = ("import numba", "import numba as nb", "from numba import njit", "from numba.extending import intrinsic",
            "import llvmlite.binding as ll", "from llvmlite import ir", "import os, numba")
_OTHERS = ("import numpy", "from scipy import sparse", "from .numba import njit", "import numbalike", "x = 1")
_HANDLERS = (("except ImportError:", True), ("except ModuleNotFoundError:", True), ("except Exception:", True),
             ("except BaseException as e:", True), ("except:", True), ("except (ValueError, ImportError):", True),
             ("except ValueError:", False), ("except (KeyError, OSError):", False), ("finally:", False))


@settings(max_examples=300, deadline=None)
@given(blocks=st.lists(st.tuples(st.sampled_from(_IMPORTS + _OTHERS), st.sampled_from(_HANDLERS + (None,)),
                                 st.booleans(), st.integers(0, 2)), min_size=0, max_size=6))
def test_property_the_sweep_names_exactly_the_guarded_imports(blocks):
    """For any sequence of statements, each bare or in a ``try`` under one of the handlers, at module level or in a
    function, with or without a nested ``if``, the sweep returns the lines of the numba and llvmlite imports under
    a handler that catches a failed import, and no other line."""
    lines, want = [], []
    for stmt, handler, in_function, pad in blocks:
        lines += [""] * pad
        indent = ""
        if in_function:
            lines.append("def f():")
            indent = "    "
        compiled = stmt in _IMPORTS
        if handler is None:
            lines.append(indent + stmt)
            continue
        text, catches = handler
        lines.append(indent + "try:")
        lines.append(indent + "    if True:")
        lines.append(indent + "        " + stmt)
        if compiled and catches:
            want.append(len(lines))
        lines.append(indent + text)
        lines.append(indent + "    pass")
    assert guarded_imports("\n".join(lines) + "\n") == want
