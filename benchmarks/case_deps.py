"""Which benchmark cases a change can actually reach.

``pr-suite`` runs the whole registry on every pull request, and the wall clock is
set by a handful of Monte Carlo and MIP cases that most changes cannot touch.
This module holds the map from a case to the files its ``run()`` executes, and
the rule for selecting cases from a diff.

Why the map is measured, not written
-----------------------------------
Two cheaper approaches fail on this repository. Cases import inside their
functions, so a static scan of imports sees entry points and never reach --
``from mlsynth import PPSCM`` says nothing about PPSCM using
``conformal/resample.py``. And tracing imports at runtime is worse than useless:
``mlsynth/__init__.py`` imports every estimator, so a case that executes one file
has an import closure of 834.

So the manifest records what a case's ``run()`` *executes*, measured with
coverage while the package is already imported, which separates running a module
from loading it. Measured that way ``conformal_window_count`` executes exactly
``mlsynth/utils/conformal/resample.py``.

Regenerate with ``python tools/benchmark_deps.py --all``. The daily workflow does
it and commits the result, so the map is at most a day behind the code.

Why the selection rule is lopsided
----------------------------------
A case with no entry runs whenever the diff holds a file a case can read, and a
changed file that no entry mentions selects every case unless one of the rules
below settles it. Both directions spend time; neither can silence a case. That
asymmetry is the point: a skipped check reports success, and a skipped success is
indistinguishable from a real one, so the map is allowed to cost time and is not
allowed to hide anything.

A case with no entry and a diff no case can read
------------------------------------------------
A case has no entry when the nightly measurement could not run it to the end:
its reference toolchain (R, Octave, a reference package) is absent on that
runner, or it raised. Its reach is unknown, and until 2026-12 it ran on every
diff. Its reach is still bounded by what any case can read: a file under
:data:`REACHABLE` that is neither a test module nor prose
(:func:`reaches_a_case`). #1409 changed one study test module,
``benchmarks/studies/tbr_bnb/test_fastqp.py``, and its suite selected 31 of 250
cases, the 31 without an entry; 30 of them skipped on the runner, which has no
reference toolchain either. A diff that holds no file a case can read selects no
case, with or without an entry.

Three paths the map can never claim
-----------------------------------
Widening on an unclaimed file is right when the map might have claimed it and
did not. Three kinds of path cannot be claimed however often the map is
refreshed, so treating them as holes widened every selection to the whole
registry and the rule never narrowed anything.

The registry loads only ``benchmarks.cases``, so no case's ``run()`` executes a
test module -- :data:`NEVER_REACHABLE`, and a study's test modules beside its
code (:func:`never_reachable`). A file the diff creates did not exist
when any pre-existing case ran -- the ``added`` argument. ``__init__.py``
executes at import, before measurement starts, which is the separation that
stops a case from measuring all 834 library files -- :data:`RE_EXPORT_ONLY`,
whose one member is checked against the file itself in the tests, since the
claim holds only while that file is imports and an ``__all__``. And a README is
prose, which the rule already answers for by directory: ``docs/ppscm.rst`` is
outside :data:`REACHABLE` and so reaches nothing. :data:`PROSE_SUFFIXES` says
the same thing by kind, for the prose that sits under a reachable prefix.

An estimator pull request trips all three at once: new helper modules, new test
modules, and one export line.

Files read before any case runs
-------------------------------
The map records what a case's ``run()`` executes and reads. The suite's install
reads ``pyproject.toml`` and ``benchmarks/constraints.txt`` before any case runs,
and what it installs is what every case runs on, so a change to either reaches
every case and no measurement can show it: a sweep records the constraints as
read by nothing, and ``pyproject.toml`` is outside :data:`REACHABLE`. Read
through the map, a change to the pins ran the 26 unmapped cases of 243 once the
first inventory reached ``main``. :data:`ENVIRONMENT` lists them, and a change to
one selects every case before the map is consulted.

That holds for a change to what the install is asked for, and a change to one of
these files need not be one. #1408 moved ``numba>=0.60`` from the ``all`` extra
to the project's dependencies. The suite installs ``.[all]``, so pip was asked
for the same requirements before and after, and the suite ran 250 of 250 cases
on each of two pushes, its slowest shard for 63 minutes; read without
``pyproject.toml`` the same diff selects 100. :func:`installs_the_same` compares
the two versions of a file by what pip is asked for, :func:`settled_environment`
applies it to the diff's base revision, and a file settled that way does not
select every case (``settled`` in :func:`select`). A file that cannot be read,
a base revision git cannot give and any other difference in the file all leave
it unsettled, and it selects every case as before.

Modules that run only at import
-------------------------------
Measuring after import has a blind side. A module whose code runs only at import
-- class definitions, a table of constants, ``structures.py`` in every
estimator's helpers -- executes nothing during any ``run()``, so no case claims
it however many cases build its classes. Read as a hole it ran the whole
registry: #855 changed ``marex_helpers/structures.py`` and its suite ran 243 of
243 cases. Read through the sweep inventory it would run none of the cases that
use it, which is the same defect pointed the dangerous way.

A change to a module's import-time code reaches only the modules that import
it, so for a module no entry claims, :func:`select` runs the cases that claim
any of its importers (:func:`importers_of`, over :func:`import_graph`). The
graph is read from the source at the diff's head, so it is never older than the
change, and it settles the question before the inventory is consulted. It is
not used for claimed modules: the cases that run a module are the ones it
reaches at run time, and adding importers there would add 124 cases to a change
to ``accelerate.py``.

A table of relocated names
--------------------------
``config_models`` keeps the shared bases and re-exports the per-estimator
configs that moved next to their helpers. It does so lazily: a table maps each
class name to the module defining it, and a module-level ``__getattr__`` imports
that module when an importer asks for the name. Read as imports, the table's 80
module paths made the hub an importer of every config, and since every estimator
imports its config from the hub, every estimator reached every config. PR 1338
changed ``pangeo_helpers/structures.py``, which PANGEO's config reads through
``border.py``, and its suite selected 222 of 249 cases.

:func:`_lazy_exports` reads such a table as the hub's exports. A name an
importer reads from the hub is resolved to the module defining it, as the names
``mlsynth/__init__.py`` re-exports are, and the table is not an import of the
hub. PEP 562 is what makes the second half true: the hub's own lookups of a
global bypass its ``__getattr__``. The two routes the PEP names for a module's
code to reach its own ``__getattr__`` are checked for, and a hub that takes
either, or reads its table outside ``__getattr__``, keeps the table as imports.
A module holding the hub as a module object can read any name, so it reaches
every module the table names. With the table read this way PR 1338's diff
selects 45 cases, and ``structures.py`` alone the two PANGEO cases besides the
30 that have no entry.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import warnings
from functools import lru_cache
from pathlib import Path
from typing import AbstractSet, Dict, FrozenSet, Iterable, List, Mapping, Sequence, Tuple

try:
    import tomllib as _toml
except ImportError:  # pragma: no cover - Python 3.10, where tomli is the reader
    try:
        import tomli as _toml
    except ImportError:
        _toml = None

#: Prefixes a case can execute. A change outside all of them reaches no case, so
#: it is neither a selection nor a hole in the map -- docs and prose land here.
REACHABLE = ("mlsynth/", "basedata/", "benchmarks/")

#: Prefixes under :data:`REACHABLE` that no measurement can ever claim. The
#: registry loads only ``benchmarks.cases``, so no case's ``run()`` executes a
#: test module; the references to test files in case docstrings are prose.
NEVER_REACHABLE = ("mlsynth/tests/", "benchmarks/tests/")

#: Where a study keeps its tests beside its code. A study is a package under
#: ``benchmarks/studies/`` whose modules a case may import, so the prefix stays
#: reachable; its test modules are pytest's (``test_*.py`` and ``conftest.py``),
#: and no case imports one. Without this, a study test module added after the
#: last sweep was a hole, and a pull request touching it ran the whole registry:
#: #1091 changed ``tbr_bnb/test_relative.py``, added to main after the nightly
#: sweep, and ran all 244 cases for a diff no case could reach.
STUDIES = "benchmarks/studies/"


def never_reachable(path: str) -> bool:
    """Whether no case can execute ``path``: a module under a test tree
    (:data:`NEVER_REACHABLE`), or a study's test module (:data:`STUDIES`)."""
    if path.startswith(NEVER_REACHABLE):
        return True
    if not path.startswith(STUDIES):
        return False
    name = path.rsplit("/", 1)[-1]
    return name == "conftest.py" or (name.startswith("test_") and name.endswith(".py"))

#: Prefixes under :data:`REACHABLE` that git does not track. The reference
#: cache holds what the references download: a case reads it and the
#: measurement sees the reads, but no diff can name it, and it exists only
#: where the references were fetched.
UNTRACKED = ("benchmarks/reference/.cache/",)

#: Suffixes that are prose. A change outside :data:`REACHABLE` already reaches no
#: case -- that is how ``docs/ppscm.rst`` is neither a selection nor a hole. A
#: README one directory over is the same prose, so it gets the same answer.
PROSE_SUFFIXES = (".md", ".rst")

#: Files the pull-request suite's install reads, ``pip install -e '.[all]' -c
#: benchmarks/constraints.txt``: the project's dependencies and the versions they
#: are pinned to. They decide what every case runs on and are read before any
#: case runs, so no measurement of ``run()`` claims them, and a complete sweep
#: records them as read by nothing. A change to one selects every case.
#: ``benchmarks/tests/test_workflow_sharding.py`` holds the list to the install
#: step.
ENVIRONMENT = ("benchmarks/constraints.txt", "pyproject.toml")

#: The extras that install names, the ``all`` of ``.[all]``.
#: ``benchmarks/tests/test_workflow_sharding.py`` holds the tuple to the install
#: step, as it does :data:`ENVIRONMENT`.
INSTALLED_EXTRAS = ("all",)

#: Modules that re-export and do nothing else. These execute at import, before
#: measurement starts, so coverage never attributes them to a case -- and a file
#: of imports and an ``__all__`` can add or remove a name but cannot change what
#: any estimator computes. The claim is checked against the file itself in
#: ``benchmarks/tests/test_case_deps.py``; break it and the entry comes out.
RE_EXPORT_ONLY = ("mlsynth/__init__.py",)

#: Modules :func:`importers_of` does not walk through. Each reaches every case
#: and each use of it touches one: the package root imports every estimator
#: and nearly every case imports a name from it, and the registry names every
#: case module and every case is loaded through it. Following either makes a
#: module one case uses an importer of all of them. A test checks the shipped
#: tree for any other module that loads more than one case.
NOT_FOLLOWED = RE_EXPORT_ONLY + ("benchmarks/registry.py",)

#: The trees whose Python modules :func:`import_graph` reads. Test modules are
#: left out by :data:`NEVER_REACHABLE`, as everywhere else.
IMPORT_ROOTS = ("mlsynth/", "benchmarks/")

PATH = Path(__file__).resolve().parent / "case_deps.json"

#: Where a complete sweep records the reachable files that existed when it ran.
#: The manifest holds positive claims only, so an unclaimed file under
#: :data:`REACHABLE` is ambiguous: either nothing measured it, or everything did
#: and no case executes it. The first is doubt and widens the selection; the
#: second is an answer. This file is what separates them, and it is written only
#: by a sweep that produced an entry for every registered case -- a case that
#: raised contributes no entry, and its files would otherwise read as uncovered
#: when they were merely unmeasured.
SWEPT_PATH = Path(__file__).resolve().parent / "case_deps_swept.json"


def reaches_a_case(path: str) -> bool:
    """Whether a case could execute or read ``path`` at all.

    True for a path under :data:`REACHABLE` that is neither a test module
    (:func:`never_reachable`) nor prose (:data:`PROSE_SUFFIXES`). These are the
    structural tests :func:`_is_hole` applies before it consults the map, so
    they bound every case's reach, a case with no entry included. A file the
    diff creates and a re-exporting ``__init__.py`` count: the first may be a
    new case's own module, and the second can take a name away from a case
    whose imports nobody measured.
    """
    return (path.startswith(REACHABLE) and not never_reachable(path)
            and not path.endswith(PROSE_SUFFIXES))


class _Unreadable(Exception):
    """A ``pyproject.toml`` whose requirements this module cannot list."""


def _canonical(name: str) -> str:
    """A project or extra name as pip compares it: lower case, with each run of
    ``-``, ``_`` and ``.`` read as one ``-`` (PEP 503 for projects, PEP 685 for
    extras)."""
    return re.sub(r"[-_.]+", "-", name).lower()


#: A requirement that is nothing but a project name and extras, ``mlsynth[a,b]``.
_NAMED_EXTRAS = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*\[([^\]]*)\]\s*")


def _asked_of_pip(text: str) -> tuple:
    """What ``pip install '.[all]'`` is asked for by a ``pyproject.toml``.

    Two parts. The first is the set of requirement strings pip receives: the
    project's ``dependencies`` and those of each extra in
    :data:`INSTALLED_EXTRAS`, following a requirement that names the project
    itself with extras (``mlsynth[design]``) into those extras. The second is
    the rest of the document, with the two requirement tables taken out: the
    build backend, the project's other metadata and every tool's table.
    """
    try:
        doc = _toml.loads(text)
        project = doc["project"]
        dynamic = project.get("dynamic", ())
        if "dependencies" in dynamic or "optional-dependencies" in dynamic:
            raise _Unreadable("the build backend supplies the requirements")
        me = _canonical(project["name"])
        core = project.get("dependencies", [])
        extras = {_canonical(k): v
                  for k, v in project.get("optional-dependencies", {}).items()}
        tables = [core, *extras.values()]
        if not all(isinstance(t, list) and all(isinstance(r, str) for r in t)
                   for t in tables):
            raise _Unreadable("a requirement table is not a list of strings")
    except (_toml.TOMLDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise _Unreadable(str(exc)) from exc
    asked = {r.strip() for r in core}
    todo, read = [_canonical(e) for e in INSTALLED_EXTRAS], set()
    while todo:
        extra = todo.pop()
        if extra in read:
            continue
        read.add(extra)
        if extra not in extras:
            raise _Unreadable(f"no extra named {extra!r}")
        for req in extras[extra]:
            named = _NAMED_EXTRAS.fullmatch(req)
            if named and _canonical(named.group(1)) == me:
                todo.extend(_canonical(e.strip()) for e in named.group(2).split(","))
            else:
                asked.add(req.strip())
    rest = {k: v for k, v in doc.items() if k != "project"}
    rest["project"] = {k: v for k, v in project.items()
                       if k not in ("dependencies", "optional-dependencies")}
    return frozenset(asked), rest


def _pins(text: str) -> frozenset:
    """The lines of a constraints file that say something to pip: each line
    without its comment, blank lines dropped. pip starts a comment at a ``#``
    that opens the line or follows whitespace (pip's requirements file format),
    so a ``#`` inside a URL stays."""
    lines = (re.sub(r"(^|\s)#.*$", "", line).strip() for line in text.splitlines())
    return frozenset(line for line in lines if line)


def installs_the_same(path: str, before: str, after: str) -> bool:
    """Whether two versions of a file the install reads ask pip for the same thing.

    For ``pyproject.toml``: the set of requirement strings ``pip install
    '.[all]'`` receives is equal, and so is everything else in the file. The
    file is otherwise free to divide that set between ``dependencies`` and the
    extras, to change an extra the install does not reach, and to change its
    comments and layout. For ``benchmarks/constraints.txt``: the set of lines,
    comments and blank lines aside, is equal.

    Conditions. pip takes the requirements from the built metadata, which
    setuptools writes from these tables, and resolves the set as a whole, so
    the claim is that an equal set under equal pins resolves to equal versions.
    That holds where the set has a solution pip reaches without backtracking,
    since each distribution then takes the newest version every requirement
    and pin admits; under a conflict the order of the requirements can decide
    which candidate pip tries first. Requirement strings are compared as
    written, so two spellings of one requirement count as different and the
    answer is ``False``. A file that does not parse, that lacks an extra the
    install names, or whose requirements come from the build backend
    (``dynamic``) answers ``False`` against everything, itself included.

    Raises
    ------
    ValueError
        ``path`` is not in :data:`ENVIRONMENT`.
    """
    if path not in ENVIRONMENT:
        raise ValueError(
            f"{path!r} is not a file the install reads; those are "
            f"{', '.join(ENVIRONMENT)}. Only a change to one of them is settled "
            f"by comparing what pip is asked for."
        )
    if path != "pyproject.toml":
        return _pins(before) == _pins(after)
    if _toml is None:  # pragma: no cover - Python 3.10 without tomli: no reader
        return False
    try:
        return _asked_of_pip(before) == _asked_of_pip(after)
    except _Unreadable:
        return False


def _at_revision(path: str, rev: str, root: Path) -> str | None:
    """``path`` as ``rev`` holds it, or ``None`` when git cannot give it: no
    repository, no such revision in this checkout's history, or no such file
    there."""
    try:
        shown = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=root,
                               capture_output=True, text=True, check=False)
    except OSError:  # pragma: no cover - git is not installed
        return None
    return shown.stdout if shown.returncode == 0 else None


def settled_environment(changed: Sequence[str], rev: str,
                        root: Path | None = None) -> frozenset:
    """The changed files of :data:`ENVIRONMENT` that install what ``rev`` did.

    Each such file in ``changed`` is read at ``rev``, the revision the diff is
    measured from, and in the checked-out tree, and kept when
    :func:`installs_the_same` holds for the pair. A file either side lacks is
    not kept, so a shallow checkout that cannot show ``rev`` settles nothing.

    Raises
    ------
    ValueError
        ``rev`` is empty, starts with a dash, or holds a colon or whitespace.
        It is passed to ``git show`` as ``REV:path``.
    """
    if not rev or rev.startswith("-") or re.search(r"[:\s]", rev):
        raise ValueError(
            f"{rev!r} is not a revision this can read a file at. Give a commit, "
            f"a branch or an expression such as HEAD^1, with no leading dash, "
            f"colon or space: it is passed to git as REV:path."
        )
    base = Path(root) if root is not None else PATH.parent.parent
    kept = set()
    for path in set(changed).intersection(ENVIRONMENT):
        before, here = _at_revision(path, rev, base), base / path
        if before is not None and here.is_file() \
                and installs_the_same(path, before, here.read_text()):
            kept.add(path)
    return frozenset(kept)


def load(path: Path | None = None) -> Dict[str, List[str]]:
    """The manifest as shipped, or an empty map when it has not been built."""
    p = PATH if path is None else Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def save(manifest: Mapping[str, Iterable[str]], path: Path | None = None) -> None:
    """Write the manifest sorted and deduplicated, so it diffs as content."""
    p = PATH if path is None else Path(path)
    tidy = {k: sorted(set(v)) for k, v in sorted(manifest.items())}
    p.write_text(json.dumps(tidy, indent=1) + "\n")


def load_swept(path: Path | None = None) -> frozenset:
    """The files a complete sweep measured, or an empty set when none has run.

    An empty set is the conservative answer and reproduces the behaviour from
    before the inventory existed: every unclaimed reachable file is a hole.
    """
    p = SWEPT_PATH if path is None else Path(path)
    if not p.exists():
        return frozenset()
    body = json.loads(p.read_text())
    files = body.get("files") if isinstance(body, dict) else body
    if not isinstance(files, list) or any(not isinstance(f, str) for f in files):
        raise ValueError(
            f"{p} must hold a list of repository-relative paths under "
            f'"files"; got {type(files).__name__}. Regenerate it with '
            f"`python tools/benchmark_deps.py --combine <slices>` over a sweep "
            f"that covered every registered case."
        )
    return frozenset(files)


def save_swept(files: Iterable[str], *, cases: int,
               path: Path | None = None) -> None:
    """Record the sweep's inventory, sorted and deduplicated.

    ``cases`` is how many cases the sweep produced an entry for, kept so a
    reader can tell the inventory came from a complete run.
    """
    import datetime as _dt

    p = SWEPT_PATH if path is None else Path(path)
    body = {
        "generated": _dt.datetime.now(_dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "cases": int(cases),
        "files": sorted(set(files)),
    }
    p.write_text(json.dumps(body, indent=1) + "\n")


def reachable_inventory(root: Path | None = None) -> List[str]:
    """Every file a case could have claimed, as a sweep would see the tree.

    The filters mirror :func:`_is_hole`'s structural ones, so the inventory
    holds exactly the paths whose unclaimed status is otherwise ambiguous.
    Anything this leaves out is not a hole for a reason of its own and needs no
    record.
    """
    base = Path(root) if root is not None else PATH.parent.parent
    out = []
    for prefix in REACHABLE:
        for f in sorted((base / prefix).rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(base).as_posix()
            if "__pycache__" in rel:
                continue
            if never_reachable(rel) or rel.startswith(UNTRACKED) or rel in RE_EXPORT_ONLY:
                continue
            if rel.endswith(PROSE_SUFFIXES):
                continue
            out.append(rel)
    return out


def _case_source(name: str) -> str:
    """The case's own module, which always selects it."""
    return f"benchmarks/cases/{name}.py"


def _module_name(rel: str) -> str:
    """``mlsynth/pkg/m.py`` -> ``mlsynth.pkg.m``; a package's ``__init__`` is
    the package."""
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _package_of(rel: str) -> str:
    """The package a module's relative imports start from."""
    name = _module_name(rel)
    return name if rel.endswith("/__init__.py") else name.rpartition(".")[0]


def _from_base(rel: str, node: ast.ImportFrom) -> str:
    """The module an ``ImportFrom`` names, with its dots resolved."""
    if not node.level:
        return node.module or ""
    parts = _package_of(rel).split(".")
    parts = parts[: len(parts) - (node.level - 1)]
    return ".".join(parts + ([node.module] if node.module else []))


def _resolve(rel: str, dotted: str, by_name: Mapping[str, str]) -> str | None:
    """``dotted`` as an absolute name, or failing that as a script's sibling.

    A study script puts its own directory on ``sys.path`` and imports its
    neighbours by bare name; reading such a name as a sibling can only add
    edges, which can only add cases.
    """
    if dotted in by_name:
        return dotted
    here = rel.rpartition("/")[0].replace("/", ".")
    sibling = f"{here}.{dotted}"
    return sibling if dotted and sibling in by_name else None


def _exports(rel: str, tree: ast.Module, by_name: Mapping[str, str]) -> Dict[str, set]:
    """Each name a re-export module binds, mapped to the file defining it."""
    out: Dict[str, set] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        base = _from_base(rel, node)
        for alias in node.names:
            sub = f"{base}.{alias.name}"
            name = sub if sub in by_name else base
            if name in by_name and by_name[name] not in RE_EXPORT_ONLY:
                out.setdefault(alias.asname or alias.name, set()).add(by_name[name])
    return out


def _reaches_own_getattr(rel: str, tree: ast.Module) -> bool:
    """Whether the module's own code can reach its module-level ``__getattr__``.

    PEP 562 ("Specification"): "Looking up a name as a module global will
    bypass module ``__getattr__``." The PEP then names the routes by which a
    module's code still reaches it: ``sys.modules[__name__].some_global`` and
    ``from . import some_global``. Each is checked here in the spellings it
    takes -- ``sys.modules`` under any alias of ``sys`` or imported by name, a
    from-import whose module is this one (absolute, or relative as the PEP
    writes it), and ``import_module(__name__)`` or ``__import__(__name__)``, which
    return the module object.

    A module importing itself whole (``import mlsynth.config_models as me``) is
    not checked here. That import holds the module object, and :func:`_edges`
    gives a module object of a lazy module every module its table names, the
    same edges the table's paths would give. A check here would change no edge:
    its mutant survived the whole suite, and the graph of the shipped tree is
    the same with it and without it.
    """
    own = _module_name(rel)
    sys_names = {"sys"} | {a.asname for n in ast.walk(tree) if isinstance(n, ast.Import)
                           for a in n.names if a.name == "sys" and a.asname}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "modules" \
                and isinstance(node.value, ast.Name) and node.value.id in sys_names:
            return True
        if isinstance(node, ast.ImportFrom):
            if node.module == "sys" and not node.level \
                    and any(a.name in ("modules", "*") for a in node.names):
                return True
            if _from_base(rel, node) == own:
                return True
        if isinstance(node, ast.Call) and node.args \
                and isinstance(node.args[0], ast.Name) and node.args[0].id == "__name__":
            f = node.func
            if (isinstance(f, ast.Name) and f.id in ("__import__", "import_module")) \
                    or (isinstance(f, ast.Attribute) and f.attr == "import_module"):
                return True
    return False


def _lazy_exports(rel: str, tree: ast.Module, by_name: Mapping[str, str]
                  ) -> Tuple[Dict[str, set], FrozenSet[int]]:
    """The names a module re-exports through a table its ``__getattr__`` reads.

    ``config_models`` keeps the shared bases and re-exports the relocated
    per-estimator configs lazily: ``_RELOCATED_CONFIGS`` maps each class name to
    the module defining it, and a module-level ``__getattr__`` (PEP 562) imports
    that module when an importer asks for the name. Two documents settle what
    such a table is.

    * The Python Language Reference (3.13), section 7.11, the ``from`` form of
      ``import``: it checks "if the imported module has an attribute by that
      name". PEP 562 ("Specification"): when that lookup fails, ``__getattr__``
      is called with the name. So ``from config_models import VanillaSCConfig``
      reads the module the table names for ``VanillaSCConfig``, and an importer
      of the name is an importer of that module.
    * PEP 562 ("Specification"): the module's own lookups of a global bypass
      its ``__getattr__``. So no code in the hub reads the table's modules,
      unless the hub reaches its own ``__getattr__`` by a route the PEP names
      (:func:`_reaches_own_getattr`) or reads the table somewhere else.

    A table here is a dict literal of string names to module paths in this
    tree, bound at module level to a name that ``__getattr__`` reads. An entry
    whose key is not a string or whose path is not a module of the tree
    exports nothing.

    Returns
    -------
    dict
        Each re-exported name mapped to the set holding its defining file.
    frozenset of int
        The ``id`` of each path string in the table that is not an import of
        the hub: all of them while the second point holds, none otherwise.
    """
    hook = next((n for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name == "__getattr__"), None)
    if hook is None:
        return {}, frozenset()
    in_hook = {id(n) for n in ast.walk(hook)}
    loads = [n for n in ast.walk(tree)
             if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)]
    read_in_hook = {n.id for n in loads if id(n) in in_hook}
    read_elsewhere = {n.id for n in loads if id(n) not in in_hook}
    alone = not _reaches_own_getattr(rel, tree)
    names: Dict[str, set] = {}
    exempt: set = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if not (isinstance(target, ast.Name) and isinstance(value, ast.Dict)
                and target.id in read_in_hook):
            continue
        hub_reads_none = alone and target.id not in read_elsewhere
        for key, path in zip(value.keys, value.values):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)
                    and isinstance(path, ast.Constant)
                    and isinstance(path.value, str) and path.value in by_name):
                continue
            names.setdefault(key.value, set()).add(by_name[path.value])
            if hub_reads_none:
                exempt.add(id(path))
    return names, frozenset(exempt)


def _edges(rel: str, tree: ast.Module, by_name: Mapping[str, str],
           exports: Mapping[str, Mapping[str, set]],
           lazy: AbstractSet[str] = frozenset(),
           exempt: AbstractSet[int] = frozenset()) -> set:
    """The files whose names module ``rel`` reads, however it spells the import.

    ``lazy`` holds the modules that re-export through a table their
    ``__getattr__`` reads (:func:`_lazy_exports`), whose names are in
    ``exports``. A module holding one of them as a module object -- imported
    whole, as a submodule, or named in a string -- can read any name the table
    maps, so it reads every module the table names. ``exempt`` holds the
    ``id`` of each string in ``rel``'s own table that is not one of its imports.

    An edge is a module whose definitions ``rel`` can see, not every module
    importing it executes. ``import a.b.c`` also runs ``a/__init__.py`` and
    ``a/b/__init__.py``, but ``rel`` reads ``c``'s names, and a package's
    ``__init__`` reaches it only through a name bound there -- ``from a.b import
    X`` -- which is an edge of its own. Counting execution instead made a module
    that imports one config an importer of every structure its package
    re-exports; on the shipped tree a change to ``marex_helpers/structures.py``
    then selected 230 of 243 cases. Execution matters only through import-time
    side effects, and ``test_case_deps_imports`` pins that library modules have
    none.
    """
    out: set = set()
    bound: Dict[str, str] = {}       # a local name -> the re-export module it is

    def held(path: str) -> None:     # a module object in hand reads any name
        out.add(path)
        if path in lazy:
            out.update(*exports[path].values())

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found = _resolve(rel, alias.name, by_name)
                if found:
                    held(by_name[found])
                top = alias.name if alias.asname else alias.name.split(".")[0]
                if by_name.get(top) in exports:
                    bound[alias.asname or top] = by_name[top]
        elif isinstance(node, ast.ImportFrom):
            base = _from_base(rel, node)
            if not node.level:
                base = _resolve(rel, base, by_name) or base
            names = exports.get(by_name.get(base, ""), {})
            for alias in node.names:
                sub = f"{base}.{alias.name}"
                if sub in by_name:                  # a submodule
                    held(by_name[sub])
                elif base in by_name:               # a name bound in ``base``
                    out.add(by_name[base])
                if alias.name == "*":
                    out.update(*names.values())
                out |= names.get(alias.name, set())
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and node.value in by_name and id(node) not in exempt:
            held(by_name[node.value])
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id in bound:
            out |= exports[bound[node.value.id]].get(node.attr, set())
    out.discard(rel)
    return out


def import_graph(root: Path | None = None) -> Dict[str, FrozenSet[str]] | None:
    """Which reachable modules each module imports, read from the source.

    Keys are every Python file under :data:`IMPORT_ROOTS` outside
    :data:`NEVER_REACHABLE`; each value is the set of those files whose names
    the module imports, at any depth of its body. Absolute, relative and
    in-function imports count, so do a string literal that names a module
    (``__import__`` on a literal) and a script's bare-name sibling. A name
    imported from a :data:`RE_EXPORT_ONLY` module is resolved to the module
    that defines it, since that module is never followed. So is a name a module
    re-exports through a table its ``__getattr__`` reads, and that table is the
    module's exports, not its imports (:func:`_lazy_exports`).

    Returns ``None`` when any file fails to parse: a graph with a module
    missing would read that module's imports as none.
    """
    if root is None:
        return _shipped_graph(PATH.parent.parent)
    base = Path(root)
    files = sorted(
        f.relative_to(base).as_posix()
        for prefix in IMPORT_ROOTS
        for f in (base / prefix).rglob("*.py")
        if f.is_file() and "__pycache__" not in f.parts
        and not never_reachable(f.relative_to(base).as_posix()))
    by_name = {_module_name(f): f for f in files}
    trees = {}
    for rel in files:
        try:
            with warnings.catch_warnings():    # a docstring's "\m" is not ours
                warnings.simplefilter("ignore", SyntaxWarning)
                trees[rel] = ast.parse((base / rel).read_text(encoding="utf-8"),
                                       filename=rel)
        except (SyntaxError, UnicodeDecodeError, ValueError):
            return None
    exports = {rel: _exports(rel, trees[rel], by_name)
               for rel in RE_EXPORT_ONLY if rel in trees}
    lazy: set = set()
    exempt: Dict[str, FrozenSet[int]] = {}
    for rel, tree in trees.items():
        names, exempt[rel] = _lazy_exports(rel, tree, by_name)
        if names:
            lazy.add(rel)
            table = exports.setdefault(rel, {})
            for name, files in names.items():
                table.setdefault(name, set()).update(files)
    return {rel: frozenset(_edges(rel, tree, by_name, exports, lazy, exempt[rel]))
            for rel, tree in trees.items()}


@lru_cache(maxsize=4)
def _shipped_graph(root: Path) -> Dict[str, FrozenSet[str]] | None:
    """The graph of the tree at ``root``, read once per process and kept by root:
    a test that points ``PATH`` at a temporary tree gets that tree's graph, and
    the checked-out tree's graph is not replaced by it."""
    return import_graph(root)


def importers_of(path: str,
                 graph: Mapping[str, AbstractSet[str]]) -> FrozenSet[str]:
    """Every module that imports ``path``, directly or through others.

    The walk does not pass through a :data:`NOT_FOLLOWED` module.
    ``mlsynth/__init__.py`` imports every estimator and nearly every case
    imports a name from it, so following it would make every case an importer
    of every module; :func:`import_graph` resolves the names it re-exports
    instead. The registry is the same shape from the other side: it names every
    case module, and every case runs through it.
    """
    reverse: Dict[str, set] = {}
    for src, deps in graph.items():
        for dep in deps:
            reverse.setdefault(dep, set()).add(src)
    seen: set = set()
    todo = [path]
    while todo:
        for src in reverse.get(todo.pop(), ()):
            if src in seen or src in NOT_FOLLOWED:
                continue
            seen.add(src)
            todo.append(src)
    seen.discard(path)
    return frozenset(seen)


def _is_hole(path: str, known: set, created: set,
             swept: frozenset = frozenset()) -> bool:
    """Whether ``path`` is a dependency the map failed to record.

    A hole widens the selection to the whole registry, so the question is not
    "did the map claim this?" but "could it have?". Four kinds of path answer no
    by construction and are not holes; everything else under :data:`REACHABLE`
    that no entry names is.

    The fourth is ``swept``: a file a complete sweep measured and no case
    executed is covered by nothing, which is an answer and not a gap. Without
    it, library code no benchmark reaches widened every selection that touched
    it -- the common case, since the manifest claims 673 files and the reachable
    tree holds far more.
    """
    if not reaches_a_case(path) or path in RE_EXPORT_ONLY:
        return False
    if path in created:
        return False
    if path in swept:
        return False
    return path not in known


def select(
    changed: Sequence[str],
    cases: Sequence[str],
    manifest: Mapping[str, Sequence[str]] | None = None,
    *,
    added: Sequence[str] = (),
    swept: frozenset | None = None,
    imports: Mapping[str, AbstractSet[str]] | None = None,
    settled: AbstractSet[str] = frozenset(),
) -> List[str]:
    """The cases a diff can reach, in the order ``cases`` gives them.

    Parameters
    ----------
    changed : sequence of str
        Repository-relative paths the diff touches.
    cases : sequence of str
        Candidate case names, already filtered for references and sharding.
    manifest : mapping, optional
        Case to executed files. Defaults to the shipped manifest.
    added : sequence of str, optional
        The subset of ``changed`` the diff creates. A file that did not exist
        cannot have been executed by a pre-existing case, so its absence from
        the map is not a hole. It still selects on a positive match, which is
        what runs a newly added case.
    swept : frozenset of str, optional
        The files a complete sweep measured, from :func:`load_swept`. One of
        these that no entry claims is covered by nothing, so it is not a hole.
        Pass ``frozenset()`` to treat every unclaimed file as doubt.
    imports : mapping, optional
        Module to the modules it imports, from :func:`import_graph`. Defaults to
        the graph of the checked-out tree. A changed module no entry claims
        selects the cases that claim any of its importers, before the inventory
        is consulted. When the tree does not parse the graph is unknown, and such
        a module widens the selection.
    settled : set of str, optional
        The files of :data:`ENVIRONMENT` whose change asks pip for what the
        base revision asked, from :func:`settled_environment`. One of these
        does not select every case, is not a hole in the map and is not a file
        a case can read; a case whose entry names it is still selected.

    Returns
    -------
    list of str
        Every case when a changed file is one the install reads
        (:data:`ENVIRONMENT`) and is not in ``settled``. Otherwise a case is
        selected when it has no manifest entry and some changed file is one a
        case can read (:func:`reaches_a_case`), when its entry names a changed
        file, when its own
        module changed, when its entry or its module imports a changed module
        no entry claims, or when some changed file under :data:`REACHABLE` is
        unclaimed with nothing to settle it -- that last being a hole in the
        map, which widens the selection instead of narrowing it.
    """
    if isinstance(changed, (str, bytes)) or not isinstance(changed, Sequence):
        raise TypeError(
            f"changed must be a sequence of repository-relative paths, not "
            f"{type(changed).__name__}. A single path must be wrapped in a list, "
            f"since a bare string would iterate character by character."
        )
    if isinstance(added, (str, bytes)) or not isinstance(added, Sequence):
        raise TypeError(
            f"added must be a sequence of repository-relative paths, not "
            f"{type(added).__name__}. It names the subset of `changed` the diff "
            f"creates; pass () when the diff adds nothing."
        )
    if imports is not None and not isinstance(imports, Mapping):
        raise TypeError(
            f"imports must map each module to the modules it imports, as "
            f"import_graph() returns, not {type(imports).__name__}. Omit it to "
            f"read the checked-out tree."
        )
    if isinstance(settled, (str, bytes)) or not isinstance(settled, (AbstractSet, Sequence)):
        raise TypeError(
            f"settled must be a collection of repository-relative paths, as "
            f"settled_environment() returns, not {type(settled).__name__}. A "
            f"bare string would be read character by character."
        )
    same = frozenset(str(s) for s in settled)
    if not same <= set(ENVIRONMENT):
        raise ValueError(
            f"settled names {sorted(same - set(ENVIRONMENT))}, and only a file "
            f"the install reads ({', '.join(ENVIRONMENT)}) can be settled as "
            f"asking pip for the same thing."
        )
    m = load() if manifest is None else manifest
    seen = load_swept() if swept is None else frozenset(swept)
    changed = [str(c) for c in changed]
    created = {str(a) for a in added}
    if not (set(ENVIRONMENT) - same).isdisjoint(changed):  # what every case runs on
        return list(cases)
    live = any(reaches_a_case(c) for c in changed if c not in same)

    known = {p for deps in m.values() for p in deps}
    known.update(_case_source(name) for name in m)
    graph = import_graph() if imports is None else imports
    via: set = set()
    for c in changed:
        if c in same or not _is_hole(c, known, created):  # settled, claimed, created
            continue                                      # or structural
        if c.endswith(".py"):
            if graph is None:                  # nothing can vouch for its reach
                return list(cases)
            claimed = importers_of(c, graph) & known
            if claimed:
                via |= claimed
                continue
        if _is_hole(c, known, created, seen):
            return list(cases)

    touched = set(changed) | via
    out = []
    for name in cases:
        deps = m.get(name)
        if deps is None:                       # never measured: any file a case
            if live:                           # can read may reach it
                out.append(name)
        elif _case_source(name) in touched or touched.intersection(deps):
            out.append(name)
    return out
