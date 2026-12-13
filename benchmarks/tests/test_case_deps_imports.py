"""A module no case executes still reaches the cases that import it.

The map records what each case's ``run()`` executes, measured with the package
already imported. That separation is what keeps a case from claiming the whole
library, and it has a blind side: code that runs only at import is never
attributed to anyone. A module of class definitions -- ``structures.py`` in
every estimator's helpers -- runs nothing after import, so no case claims it,
however many cases build its classes.

Before this rule such a module was either a hole, which runs the whole registry,
or, once a sweep inventory exists, a file "covered by nothing", which runs none
of the cases that use it. The first is the incident: #855 changed
``mlsynth/utils/marex_helpers/structures.py`` and its PR suite ran 243 of 243
cases. The second is the same defect pointed the dangerous way.

The import graph answers the question the map cannot. A change to a module's
import-time code reaches only modules that import it, so the cases claiming any
of its importers are the ones to run. The graph is read from the source at the
diff's head, so it is never older than the change.

Levels: smoke, unit, edge, failure, and properties over generated graphs.
"""
from __future__ import annotations

import ast
import warnings
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks import case_deps, registry


def _tree(root: Path, files: dict) -> dict | None:
    for rel, text in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return case_deps.import_graph(root)


# --------------------------------------------------------------------------- smoke
@pytest.fixture(scope="module")
def graph():
    return case_deps.import_graph()


class TestTheShippedTree:

    def test_it_parses(self, graph):
        assert graph is not None
        assert "mlsynth/utils/marex_helpers/structures.py" in graph

    def test_it_holds_no_test_module(self, graph):
        assert not [f for f in graph if case_deps.never_reachable(f)]
        assert "benchmarks/studies/tbr_bnb/beds.py" in graph
        assert "mlsynth/utils/tbr_helpers/design/exact/treatment.py" in graph
        assert "benchmarks/studies/tbr_bnb/test_treatment.py" not in graph

    def test_every_module_that_loads_cases_in_bulk_is_not_followed(self, graph):
        """A module with edges into more than one case module dispatches to
        them; the walk must stop there, as it does at the package root. Two
        modules reach one case each -- a case reusing another's helpers, a
        study reusing a case's panel -- and those are followed."""
        bulk = {src for src, deps in graph.items()
                if sum(d.startswith("benchmarks/cases/")
                       and not d.endswith("__init__.py") for d in deps) > 1}
        assert bulk <= set(case_deps.NOT_FOLLOWED), bulk - set(case_deps.NOT_FOLLOWED)

    def test_every_edge_lands_on_a_node(self, graph):
        stray = {d for deps in graph.values() for d in deps} - set(graph)
        assert not stray, sorted(stray)[:5]

    def test_the_incident_selects_the_marex_cases_and_not_the_registry(self):
        """#855's structures.py change, against the shipped map, with an
        inventory that records the file as covered by nothing.

        Every case that runs the MAREX estimator builds ``MAREXResults``, so
        each must be selected; the inventory must not silence them, and the
        registry must not run whole.
        """
        path = "mlsynth/utils/marex_helpers/structures.py"
        manifest = case_deps.load()
        cases = list(registry.CASES)
        picked = case_deps.select([path], cases, manifest,
                                  swept=frozenset({path}))
        # orchestration.py builds MAREXResults; every case that runs it is owed.
        marex = {c for c, deps in manifest.items()
                 if "mlsynth/utils/marex_helpers/orchestration.py" in deps}
        assert marex, "no mapped case builds MAREXResults; the check has no power"
        assert marex <= set(picked)
        assert len(picked) <= len(cases) // 4, len(picked)

    def test_pr_1338_selects_the_pangeo_cases_and_no_other_estimators(self):
        """PR 1338 changed ``pangeo_helpers/structures.py``, which no case
        executes after import, and its suite selected 222 of 249 cases. The walk
        went from it through ``border.py`` and PANGEO's config into
        ``config_models``, whose table of relocated configs read as imports, and
        from there out to every estimator that imports its config from the hub.

        Every case that runs PANGEO's pipeline builds its results, so each must
        be selected; a mapped case that runs no PANGEO module must not be.
        """
        path = "mlsynth/utils/pangeo_helpers/structures.py"
        manifest = case_deps.load()
        cases = list(registry.CASES)
        picked = set(case_deps.select([path], cases, manifest,
                                      swept=frozenset({path})))
        owed = {c for c, deps in manifest.items()
                if "mlsynth/utils/pangeo_helpers/pipeline.py" in deps}
        assert owed, "no mapped case runs PANGEO's pipeline; the check has no power"
        assert owed <= picked
        pangeo = {c for c, deps in manifest.items()
                  if any(d.startswith("mlsynth/utils/pangeo_helpers/") for d in deps)}
        unmapped = {c for c in cases if c not in manifest}
        assert picked - unmapped <= pangeo, sorted(picked - unmapped - pangeo)

    def test_the_config_hub_imports_none_of_the_configs_it_re_exports(self, graph):
        """``config_models`` names 80 relocated configs in a table its
        ``__getattr__`` reads; an estimator reaches its own config by name."""
        configs = {f for f in graph
                   if f.startswith("mlsynth/utils/") and f.endswith("_helpers/config.py")}
        assert len(configs) > 50, len(configs)
        assert not graph["mlsynth/config_models.py"] & configs
        assert "mlsynth/utils/vanillasc_helpers/config.py" in \
            graph["mlsynth/estimators/vanillasc.py"]


# --------------------------------------------------------------- unit: the graph
class TestTheShippedGraphIsKeyedByItsTree:
    """The shipped graph is read once per process and kept. A test that points
    ``PATH`` at a temporary tree and reaches :func:`import_graph` (the nightly
    ``--combine`` tests do) must not leave that tree's graph behind for the
    shipped one: on #983 it did, and in the worker that ran them next the shipped
    graph read as ``{}``."""

    def test_a_graph_read_under_another_path_is_not_kept_for_the_shipped_tree(
            self, tmp_path, monkeypatch):
        case_deps._shipped_graph.cache_clear()
        with monkeypatch.context() as m:
            m.setattr(case_deps, "PATH", tmp_path / "benchmarks" / "case_deps.json")
            assert case_deps.import_graph() == {}          # the temporary tree has no module
        assert "mlsynth/utils/marex_helpers/structures.py" in case_deps.import_graph()

    def test_the_shipped_graph_is_read_once(self, monkeypatch):
        case_deps._shipped_graph.cache_clear()
        first = case_deps.import_graph()
        assert case_deps.import_graph() is first


class TestTheGraphReadsEverySpelling:
    """Each way of naming a module produces the same edge."""

    def test_an_absolute_import_names_its_module_and_not_its_parents(self, tmp_path):
        """Importing ``mlsynth.pkg.b`` runs the two ``__init__`` files above it,
        but the importer reads ``b``'s names. Counting what runs made one
        config import an importer of every structure its package re-exports."""
        g = _tree(tmp_path, {
            "mlsynth/__init__.py": "",
            "mlsynth/pkg/__init__.py": "",
            "mlsynth/pkg/b.py": "",
            "mlsynth/a.py": "import mlsynth.pkg.b\n",
        })
        assert g["mlsynth/a.py"] == {"mlsynth/pkg/b.py"}

    def test_a_name_from_a_module(self, tmp_path):
        g = _tree(tmp_path, {
            "mlsynth/pkg/m.py": "X = 1\n",
            "mlsynth/c.py": "from mlsynth.pkg.m import X\n",
        })
        assert "mlsynth/pkg/m.py" in g["mlsynth/c.py"]

    def test_a_submodule_from_its_package(self, tmp_path):
        g = _tree(tmp_path, {
            "mlsynth/pkg/__init__.py": "",
            "mlsynth/pkg/m.py": "",
            "mlsynth/c.py": "from mlsynth.pkg import m\n",
        })
        assert g["mlsynth/c.py"] == {"mlsynth/pkg/m.py"}

    def test_a_name_bound_in_a_package_init(self, tmp_path):
        """``from pkg import X`` reads ``pkg/__init__.py``, which is how a
        re-exported structure reaches the modules using it."""
        g = _tree(tmp_path, {
            "mlsynth/pkg/__init__.py": "from .s import X\n",
            "mlsynth/pkg/s.py": "X = 1\n",
            "mlsynth/c.py": "from mlsynth.pkg import X\n",
        })
        assert g["mlsynth/c.py"] == {"mlsynth/pkg/__init__.py"}
        assert case_deps.importers_of("mlsynth/pkg/s.py", g) == {
            "mlsynth/pkg/__init__.py", "mlsynth/c.py"}

    def test_relative_imports_at_every_level(self, tmp_path):
        g = _tree(tmp_path, {
            "mlsynth/top.py": "Y = 1\n",
            "mlsynth/pkg/__init__.py": "from .m import X\n",
            "mlsynth/pkg/m.py": "X = 1\n",
            "mlsynth/pkg/n.py": "",
            "mlsynth/pkg/r.py": ("from .m import X\n"
                                 "from . import n\n"
                                 "from ..top import Y\n"),
        })
        assert {"mlsynth/pkg/m.py", "mlsynth/pkg/n.py",
                "mlsynth/top.py"} <= g["mlsynth/pkg/r.py"]
        assert "mlsynth/pkg/m.py" in g["mlsynth/pkg/__init__.py"]

    def test_an_import_inside_a_function(self, tmp_path):
        """Cases import inside ``run()``; so do lazy helpers."""
        g = _tree(tmp_path, {
            "mlsynth/pkg/m.py": "",
            "benchmarks/cases/c.py": ("def run():\n"
                                      "    from mlsynth.pkg.m import X\n"),
        })
        assert "mlsynth/pkg/m.py" in g["benchmarks/cases/c.py"]

    def test_a_string_that_names_a_module(self, tmp_path):
        """One helper calls ``__import__`` on a literal, and a table of module
        paths that no ``__getattr__`` re-exports through is read the same way."""
        g = _tree(tmp_path, {
            "mlsynth/pkg/m.py": "",
            "mlsynth/table.py": '_TABLE = {"X": "mlsynth.pkg.m"}\n',
        })
        assert "mlsynth/pkg/m.py" in g["mlsynth/table.py"]

    def test_a_name_the_package_re_exports(self, tmp_path):
        """201 case imports are ``from mlsynth import X``. The package itself is
        not followed, so the name is resolved to the module that defines it."""
        g = _tree(tmp_path, {
            "mlsynth/__init__.py": ("from .estimators.est import EST\n"
                                    "__all__ = ['EST']\n"),
            "mlsynth/estimators/est.py": "class EST: ...\n",
            "benchmarks/cases/c.py": ("def run():\n"
                                      "    from mlsynth import EST\n"),
        })
        assert "mlsynth/estimators/est.py" in g["benchmarks/cases/c.py"]

    @pytest.mark.parametrize("src", [
        "import mlsynth\ndef run():\n    mlsynth.EST()\n",
        "import mlsynth as ms\ndef run():\n    ms.EST()\n",
    ])
    def test_a_re_exported_name_read_as_an_attribute(self, tmp_path, src):
        g = _tree(tmp_path, {
            "mlsynth/__init__.py": "from .estimators.est import EST\n",
            "mlsynth/estimators/est.py": "class EST: ...\n",
            "benchmarks/cases/c.py": src,
        })
        assert "mlsynth/estimators/est.py" in g["benchmarks/cases/c.py"]

    def test_a_sibling_imported_by_a_script(self, tmp_path):
        """A study script puts its own directory on ``sys.path`` and imports
        its neighbours by bare name."""
        g = _tree(tmp_path, {
            "benchmarks/studies/s/search.py": "",
            "benchmarks/studies/s/run.py": "import search\n",
        })
        assert "benchmarks/studies/s/search.py" in g["benchmarks/studies/s/run.py"]

    def test_a_third_party_import_is_not_an_edge(self, tmp_path):
        g = _tree(tmp_path, {"mlsynth/a.py": "import numpy\nfrom scipy import linalg\n"})
        assert g["mlsynth/a.py"] == frozenset()


# ------------------------------------------------------ unit: a lazy re-export
#: A hub shaped like ``config_models``: shared definitions, and relocated
#: classes re-exported through a table its module-level ``__getattr__`` reads.
_HUB = (
    "class Base: ...\n"
    "_RELOCATED = {\n"
    "    'XConfig': 'mlsynth.utils.x_helpers.config',\n"
    "    'YConfig': 'mlsynth.utils.y_helpers.config',\n"
    "}\n"
    "def __getattr__(name):\n"
    "    path = _RELOCATED.get(name)\n"
    "    if path is not None:\n"
    "        import importlib\n"
    "        return getattr(importlib.import_module(path), name)\n"
    "    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n"
)
HUB = "mlsynth/config_models.py"
XCFG = "mlsynth/utils/x_helpers/config.py"
YCFG = "mlsynth/utils/y_helpers/config.py"
YSTRUCT = "mlsynth/utils/y_helpers/structures.py"
XEST = "mlsynth/estimators/x.py"
YEST = "mlsynth/estimators/y.py"


def _hub_tree(root: Path, extra: dict | None = None) -> dict | None:
    """Two estimators whose configs the hub re-exports; ``y``'s config reads a
    structures module, as PANGEO's reads ``border.py`` and through it
    ``structures.py``."""
    files = {
        "mlsynth/__init__.py": "",
        HUB: _HUB,
        "mlsynth/utils/__init__.py": "",
        "mlsynth/utils/x_helpers/__init__.py": "",
        XCFG: "from mlsynth.config_models import Base\nclass XConfig(Base): ...\n",
        "mlsynth/utils/y_helpers/__init__.py": "",
        YSTRUCT: "class YResults: ...\n",
        YCFG: ("from ...config_models import Base\n"
               "from .structures import YResults\n"
               "class YConfig(Base): ...\n"),
        "mlsynth/estimators/__init__.py": "",
        XEST: "from mlsynth.config_models import XConfig\n",
        YEST: "from ..config_models import YConfig\n",
    }
    files.update(extra or {})
    return _tree(root, files)


class TestALazyReExport:
    """``config_models`` keeps the shared bases and re-exports 80 relocated
    configs through a table that a module-level ``__getattr__`` reads (PEP 562).
    Read as imports, the table made the hub an importer of every config and
    every estimator an importer of the hub, so a module that one estimator's
    config reads reached the whole registry: PR 1338's change to
    ``pangeo_helpers/structures.py`` selected 222 of 249 cases."""

    def test_a_relocated_name_reaches_the_module_that_defines_it(self, tmp_path):
        g = _hub_tree(tmp_path)
        assert XCFG in g[XEST]
        assert YCFG in g[YEST]                                  # spelled relatively

    def test_an_importer_reaches_only_the_relocated_names_it_reads(self, tmp_path):
        g = _hub_tree(tmp_path)
        assert YCFG not in g[XEST]
        assert XCFG not in g[YEST]

    def test_the_table_is_not_an_import_of_the_hub(self, tmp_path):
        """PEP 562: the hub's own lookups of a global bypass its ``__getattr__``,
        so no code in the hub reads what the table maps."""
        g = _hub_tree(tmp_path)
        assert not g[HUB] & {XCFG, YCFG}

    def test_a_change_behind_one_config_reaches_its_estimator_and_no_other(self, tmp_path):
        reach = case_deps.importers_of(YSTRUCT, _hub_tree(tmp_path))
        assert {YCFG, YEST} <= reach
        assert not reach & {HUB, XCFG, XEST}, sorted(reach)

    def test_a_change_to_the_hub_still_reaches_everything_that_reads_it(self, tmp_path):
        reach = case_deps.importers_of(HUB, _hub_tree(tmp_path))
        assert {XCFG, YCFG, XEST, YEST} <= reach

    @pytest.mark.parametrize("src", [
        "import mlsynth.config_models as cm\ndef f():\n    return cm.XConfig\n",
        "import mlsynth.config_models\n",
        "from mlsynth import config_models\n",
        "from .. import config_models\n",
        ("import importlib\n"
         "def f(name):\n"
         "    return getattr(importlib.import_module('mlsynth.config_models'), name)\n"),
        "from mlsynth.config_models import *\n",
    ])
    def test_the_hub_held_as_a_module_reaches_every_relocated_name(self, tmp_path, src):
        """With the module object in hand any name can be read, as an attribute
        or through ``getattr`` on a string, so every relocated module is an edge."""
        g = _hub_tree(tmp_path, {"mlsynth/estimators/z.py": src})
        assert {XCFG, YCFG} <= g["mlsynth/estimators/z.py"]

    @pytest.mark.parametrize("use", [
        "import sys\ndef f():\n    return sys.modules[__name__].XConfig\n",
        "import sys as _s\ndef f():\n    return _s.modules[__name__].XConfig\n",
        "from sys import modules\ndef f():\n    return modules[__name__].XConfig\n",
        "def f():\n    from mlsynth.config_models import XConfig\n    return XConfig\n",
        "def f():\n    from .config_models import XConfig\n    return XConfig\n",
        "def f():\n    import mlsynth.config_models as me\n    return me.XConfig\n",
        "import importlib\ndef f():\n    return importlib.import_module(__name__).XConfig\n",
        "def f():\n    return __import__(__name__)\n",
    ])
    def test_a_hub_whose_code_reaches_its_own_getattr_imports_its_table(self, tmp_path, use):
        """PEP 562 names the ways a module's own code reaches its ``__getattr__``:
        through ``sys.modules[__name__]``, or by importing from itself. A hub
        that does either reads its table, so the table's paths are imports."""
        g = _hub_tree(tmp_path, {HUB: _HUB + use})
        assert {XCFG, YCFG} <= g[HUB]

    def test_an_annotated_table(self, tmp_path):
        hub = _HUB.replace("_RELOCATED = {", "_RELOCATED: dict = {")
        g = _hub_tree(tmp_path, {HUB: hub})
        assert XCFG in g[XEST] and not g[HUB] & {XCFG, YCFG}

    def test_a_table_the_hub_reads_outside_its_getattr_is_an_import(self, tmp_path):
        """Only ``__getattr__`` is bypassed for the hub's own code; a loop over
        the table elsewhere in the hub imports every module it names."""
        loop = "def configs():\n    return [__import__(p) for p in _RELOCATED.values()]\n"
        g = _hub_tree(tmp_path, {HUB: _HUB + loop})
        assert {XCFG, YCFG} <= g[HUB]
        assert YCFG not in g[XEST]                 # the names still resolve one by one

    def test_a_path_the_hub_names_outside_its_table_is_still_an_import(self, tmp_path):
        load = "def load():\n    return __import__('mlsynth.utils.x_helpers.config')\n"
        g = _hub_tree(tmp_path, {HUB: _HUB + load})
        assert XCFG in g[HUB]
        assert YCFG not in g[HUB]


class TestWhatIsNotALazyReExport:

    def test_a_table_the_getattr_does_not_read(self, tmp_path):
        hub = ("_PATHS = {'XConfig': 'mlsynth.utils.x_helpers.config'}\n"
               "def __getattr__(name):\n"
               "    raise AttributeError(name)\n")
        g = _hub_tree(tmp_path, {HUB: hub})
        assert XCFG in g[HUB]
        assert XCFG not in g[XEST]                 # nothing re-exports the name

    def test_a_getattr_that_is_a_method(self, tmp_path):
        hub = ("_RELOCATED = {'XConfig': 'mlsynth.utils.x_helpers.config'}\n"
               "class Lazy:\n"
               "    def __getattr__(self, name):\n"
               "        return _RELOCATED[name]\n")
        g = _hub_tree(tmp_path, {HUB: hub})
        assert XCFG in g[HUB]
        assert XCFG not in g[XEST]

    def test_an_entry_that_is_not_a_name_and_a_module_path(self, tmp_path):
        """A key that is not a string exports nothing and its path stays an
        import of the hub, so the estimator still reaches it through the hub; a
        path outside the tree is no edge; a spread entry is skipped."""
        hub = _HUB.replace(
            "    'YConfig': 'mlsynth.utils.y_helpers.config',\n",
            "    1: 'mlsynth.utils.y_helpers.config', 'Z': 'numpy.linalg', **{},\n")
        g = _hub_tree(tmp_path, {HUB: hub})
        assert YCFG in g[HUB] and XCFG not in g[HUB]
        assert XCFG in g[XEST]
        assert YEST in case_deps.importers_of(YSTRUCT, g)


# ------------------------------------------------------------------- edge cases
class TestWhatTheGraphHolds:

    def test_test_modules_are_not_nodes(self, tmp_path):
        g = _tree(tmp_path, {
            "mlsynth/a.py": "",
            "mlsynth/tests/test_a.py": "import mlsynth.a\n",
            "benchmarks/tests/test_b.py": "import mlsynth.a\n",
        })
        assert set(g) == {"mlsynth/a.py"}

    def test_a_module_does_not_import_itself(self, tmp_path):
        g = _tree(tmp_path, {"mlsynth/a.py": "import mlsynth.a\n"})
        assert g["mlsynth/a.py"] == frozenset()


class TestImportersOf:
    """The reverse closure, which is what a change to a module can reach."""

    def test_it_is_transitive(self):
        g = {"a": {"b"}, "b": {"c"}, "c": set()}
        assert case_deps.importers_of("c", g) == {"a", "b"}

    def test_it_does_not_pass_through_the_package_root(self):
        """``mlsynth/__init__.py`` imports every estimator and every module
        imports it as a parent package; following it would make every module an
        importer of every other."""
        g = {"mlsynth/__init__.py": {"mlsynth/c.py"},
             "mlsynth/x.py": {"mlsynth/__init__.py"},
             "mlsynth/c.py": set()}
        assert case_deps.importers_of("mlsynth/c.py", g) == frozenset()

    def test_it_passes_through_a_subpackage_init(self):
        """Importing ``pkg.d`` executes ``pkg/__init__.py``, which binds ``c``'s
        names, so ``y`` sees them."""
        g = {"mlsynth/pkg/__init__.py": {"mlsynth/pkg/c.py"},
             "mlsynth/y.py": {"mlsynth/pkg/__init__.py", "mlsynth/pkg/d.py"},
             "mlsynth/pkg/c.py": set(), "mlsynth/pkg/d.py": set()}
        assert case_deps.importers_of("mlsynth/pkg/c.py", g) == {
            "mlsynth/pkg/__init__.py", "mlsynth/y.py"}

    def test_it_does_not_pass_through_the_case_loader(self):
        """The registry names every case module, and every case runs through
        it, so it is claimed by every case. Following it made any module one
        case imports select the whole registry; each load touches one case."""
        g = {"benchmarks/registry.py": {"benchmarks/cases/a.py",
                                        "benchmarks/cases/b.py"},
             "benchmarks/run_benchmarks.py": {"benchmarks/registry.py"},
             "benchmarks/cases/a.py": {"mlsynth/m.py"},
             "benchmarks/cases/b.py": set(), "mlsynth/m.py": set()}
        assert case_deps.importers_of("mlsynth/m.py", g) == {"benchmarks/cases/a.py"}

    def test_a_cycle_terminates(self):
        g = {"a": {"b"}, "b": {"a"}}
        assert case_deps.importers_of("a", g) == {"b"}

    def test_a_module_nothing_imports(self):
        assert case_deps.importers_of("z", {"a": set()}) == frozenset()


# ------------------------------------------------- unit: the selection it drives
STRUCT = "mlsynth/h/structures.py"
EST = "mlsynth/est/marex.py"
MAP = {"marex": [EST], "other": ["mlsynth/y.py"]}
GRAPH = {EST: {STRUCT}, STRUCT: set(), "mlsynth/y.py": set(),
         "mlsynth/h/lonely.py": set()}
CASES = ["marex", "other"]


class TestImportClaims:

    def test_an_unclaimed_module_selects_the_cases_claiming_its_importers(self):
        assert case_deps.select([STRUCT], CASES, MAP, swept=frozenset(),
                                imports=GRAPH) == ["marex"]

    def test_the_inventory_cannot_silence_a_module_its_importers_use(self):
        """Rung 4 of the ladder. Swept and unclaimed is true of
        ``structures.py`` and says nothing about the classes it defines."""
        assert case_deps.select([STRUCT], CASES, MAP, swept=frozenset({STRUCT}),
                                imports=GRAPH) == ["marex"]

    def test_through_an_unclaimed_importer(self):
        g = {EST: {"mlsynth/h/mid.py"}, "mlsynth/h/mid.py": {STRUCT},
             STRUCT: set(), "mlsynth/y.py": set()}
        assert case_deps.select([STRUCT], CASES, MAP, swept=frozenset({STRUCT}),
                                imports=g) == ["marex"]

    def test_a_case_whose_own_module_imports_it(self):
        g = dict(GRAPH, **{"benchmarks/cases/other.py": {STRUCT}})
        assert case_deps.select([STRUCT], CASES, MAP, swept=frozenset(),
                                imports=g) == ["marex", "other"]

    def test_with_no_claimed_importer_the_inventory_decides(self):
        lonely = "mlsynth/h/lonely.py"
        assert case_deps.select([lonely], CASES, MAP, swept=frozenset({lonely}),
                                imports=GRAPH) == []
        assert case_deps.select([lonely], CASES, MAP, swept=frozenset(),
                                imports=GRAPH) == CASES

    def test_a_data_file_is_left_to_the_map_and_the_inventory(self):
        panel = "basedata/unread.csv"
        assert case_deps.select([panel], CASES, MAP, swept=frozenset({panel}),
                                imports=GRAPH) == []
        assert case_deps.select([panel], CASES, MAP, swept=frozenset(),
                                imports=GRAPH) == CASES

    def test_the_runner_claimed_by_every_case_does_not_widen(self):
        """Once the map measures the runner's own call, the registry and the
        runner are claimed by every case. A module one case imports must
        still select that case alone."""
        harness = ["benchmarks/registry.py", "benchmarks/run_benchmarks.py"]
        m = {"a": harness, "b": harness}
        g = {"benchmarks/registry.py": {"benchmarks/cases/a.py",
                                        "benchmarks/cases/b.py"},
             "benchmarks/run_benchmarks.py": {"benchmarks/registry.py"},
             "benchmarks/cases/a.py": {"mlsynth/m.py"},
             "benchmarks/cases/b.py": set(), "mlsynth/m.py": set()}
        assert case_deps.select(["mlsynth/m.py"], ["a", "b"], m,
                                swept=frozenset({"mlsynth/m.py"}),
                                imports=g) == ["a"]

    def test_a_claimed_module_selects_its_claimers_only(self):
        """The rule is for modules the map cannot claim. A claimed module's
        importers are not added: on the shipped tree that would add 124 cases
        to a change to ``accelerate.py``, and the cases that run a module are
        the ones it reaches at run time."""
        g = dict(GRAPH, **{"mlsynth/y.py": {EST}})
        assert case_deps.select([EST], CASES, MAP, swept=frozenset(),
                                imports=g) == ["marex"]


class TestThePremise:
    """The importer rule follows names, not execution. That is sound only while
    a library module's import-time code changes nothing outside the names it
    defines, so check the modules."""

    ALLOWED = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
               ast.ClassDef, ast.Assign, ast.AnnAssign)

    def _flags(self, rel, tree):
        out = []
        defined = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
        for node in tree.body:
            if isinstance(node, self.ALLOWED):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue                                    # a docstring
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                    and isinstance(node.value.func, ast.Attribute) \
                    and node.value.func.attr == "model_rebuild" \
                    and isinstance(node.value.func.value, ast.Name) \
                    and node.value.func.value.id in defined:
                continue                     # pydantic finishing its own class
            if isinstance(node, ast.If) and ast.unparse(node.test) in (
                    "TYPE_CHECKING", "__name__ == '__main__'"):
                continue
            if isinstance(node, ast.Try) and all(
                    isinstance(n, (*self.ALLOWED, ast.Pass))
                    for part in (node.body, node.orelse, node.finalbody,
                                 *[h.body for h in node.handlers])
                    for n in part):
                continue                                 # an optional import
            out.append(f"{rel}:{node.lineno} {ast.unparse(node).splitlines()[0]}")
        return out

    def test_library_modules_have_no_import_time_side_effects(self):
        root = Path(case_deps.__file__).resolve().parents[1]
        flags = []
        for f in sorted((root / "mlsynth").rglob("*.py")):
            rel = f.relative_to(root).as_posix()
            if rel.startswith(case_deps.NEVER_REACHABLE):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                flags += self._flags(rel, ast.parse(f.read_text()))
        assert not flags, flags

    def test_the_check_sees_a_side_effect(self):
        tree = ast.parse("import warnings\nwarnings.filterwarnings('ignore')\n")
        assert self._flags("mlsynth/x.py", tree)


# --------------------------------------------------------------------- failure
class TestAnUnreadableTree:

    def test_a_file_that_does_not_parse_leaves_the_graph_unknown(self, tmp_path):
        assert _tree(tmp_path, {"mlsynth/a.py": "",
                                "mlsynth/bad.py": "def (:\n"}) is None

    def test_an_unknown_graph_widens_on_an_unclaimed_module(self, monkeypatch):
        """Without the graph nothing can vouch for what the module's
        definitions reach, so the inventory does not get the last word."""
        monkeypatch.setattr(case_deps, "import_graph", lambda root=None: None)
        assert case_deps.select([STRUCT], CASES, MAP,
                                swept=frozenset({STRUCT})) == CASES

    def test_an_unknown_graph_still_lets_a_data_file_narrow(self, monkeypatch):
        monkeypatch.setattr(case_deps, "import_graph", lambda root=None: None)
        panel = "basedata/unread.csv"
        assert case_deps.select([panel], CASES, MAP,
                                swept=frozenset({panel})) == []

    @pytest.mark.parametrize("bad", ["mlsynth/a.py", 3])
    def test_imports_must_be_a_mapping(self, bad):
        with pytest.raises(TypeError, match="imports"):
            case_deps.select([STRUCT], CASES, MAP, imports=bad)


# ------------------------------------------------------------------ properties
_NODES = ["mlsynth/a.py", "mlsynth/b.py", "mlsynth/c.py", "mlsynth/d.py",
          "mlsynth/e.py", "benchmarks/cases/k.py", "basedata/p.csv"]
_PY = [n for n in _NODES if n.endswith(".py")]


@st.composite
def _worlds(draw):
    graph = {n: frozenset(draw(st.sets(st.sampled_from(_PY), max_size=3)))
             - {n} for n in _PY}
    manifest = {name: draw(st.lists(st.sampled_from(_NODES), max_size=3,
                                    unique=True))
                for name in ("j", "k", "l")}
    changed = draw(st.lists(st.sampled_from(_NODES), max_size=4, unique=True))
    added = draw(st.lists(st.sampled_from(changed), unique=True)) if changed else []
    swept = frozenset(draw(st.sets(st.sampled_from(_NODES))))
    return graph, manifest, changed, added, swept


@given(_worlds())
@settings(max_examples=300, deadline=None)
def test_no_case_that_claims_an_importer_is_silenced(world):
    """For every changed module the map cannot claim, every case claiming one
    of its importers runs, whatever the inventory says."""
    graph, manifest, changed, added, swept = world
    cases = ["j", "k", "l"]
    picked = set(case_deps.select(changed, cases, manifest, added=added,
                                  swept=swept, imports=graph))
    known = {p for deps in manifest.values() for p in deps}
    known |= {f"benchmarks/cases/{c}.py" for c in manifest}
    for c in changed:
        if c in known or c in added or not c.endswith(".py"):
            continue
        via = case_deps.importers_of(c, graph) & known
        owed = {n for n in cases
                if via & (set(manifest[n]) | {f"benchmarks/cases/{n}.py"})}
        assert owed <= picked, (c, via, owed, picked)


@given(_worlds())
@settings(max_examples=300, deadline=None)
def test_the_inventory_still_only_narrows(world):
    graph, manifest, changed, added, swept = world
    cases = ["j", "k", "l", "m"]
    wide = case_deps.select(changed, cases, manifest, added=added,
                            swept=frozenset(), imports=graph)
    narrow = case_deps.select(changed, cases, manifest, added=added,
                              swept=swept, imports=graph)
    assert set(narrow) <= set(wide)


@given(_worlds())
@settings(max_examples=300, deadline=None)
def test_import_claims_never_select_past_the_hole_rule(world):
    """What the graph adds is bounded by what treating every unclaimed file as
    a hole selected, so the rule cannot cost more time than it replaced."""
    graph, manifest, changed, added, swept = world
    cases = ["j", "k", "l", "m"]
    before = case_deps.select(changed, cases, manifest, added=added,
                              swept=frozenset(), imports={})
    after = case_deps.select(changed, cases, manifest, added=added,
                             swept=swept, imports=graph)
    assert set(after) <= set(before)


_DEFINERS = [f"mlsynth/d{i}.py" for i in range(4)]
_LAZY = [f"C{i}" for i in range(6)]
_READERS = [f"mlsynth/r{i}.py" for i in range(3)]


@st.composite
def _lazy_hubs(draw):
    """A hub table over some of the names (several may share a module), the
    names each reader imports, whether it spells the import relatively, and
    whether the hub's own code reaches its ``__getattr__``."""
    table = {n: draw(st.sampled_from(_DEFINERS))
             for n in draw(st.lists(st.sampled_from(_LAZY), unique=True))}
    reads = {r: draw(st.lists(st.sampled_from(_LAZY), unique=True, max_size=3))
             for r in _READERS}
    relative = {r: draw(st.booleans()) for r in _READERS}
    return table, reads, relative, draw(st.booleans())


@given(_lazy_hubs())
@settings(max_examples=200, deadline=None)
def test_a_reader_reaches_exactly_the_modules_that_define_the_names_it_reads(
        tmp_path_factory, world):
    """Sound and narrow at once: every module behind a name a reader imports is
    among the reader's importees, no other relocated module is, and the walk
    back from each defining module finds exactly the readers of its names. A
    hub whose code reaches its own ``__getattr__`` imports its whole table."""
    table, reads, relative, self_reads = world
    hub = ("_T = {" + ", ".join(f"{n!r}: {m[:-3].replace('/', '.')!r}"
                                for n, m in table.items()) + "}\n"
           "def __getattr__(name):\n"
           "    return _T[name]\n")
    if self_reads:
        hub += "import sys\ndef own(name):\n    return getattr(sys.modules[__name__], name)\n"
    files = {"mlsynth/__init__.py": "", "mlsynth/hub.py": hub,
             **{d: "" for d in _DEFINERS}}
    for r, names in reads.items():
        spell = "from .hub import " if relative[r] else "from mlsynth.hub import "
        files[r] = spell + ", ".join(names) + "\n" if names else ""
    g = _tree(tmp_path_factory.mktemp("hub"), files)
    for r, names in reads.items():
        assert g[r] & set(_DEFINERS) == {table[n] for n in names if n in table}, r
    assert g["mlsynth/hub.py"] & set(_DEFINERS) == (set(table.values()) if self_reads
                                                     else set())
    for d in _DEFINERS:
        readers = {r for r, names in reads.items() if any(table.get(n) == d for n in names)}
        if self_reads and d in table.values():
            readers |= {r for r, names in reads.items() if names}   # through the hub
        assert case_deps.importers_of(d, g) & set(_READERS) == readers, d


_LAYOUT = ["mlsynth/p/__init__.py", "mlsynth/p/q/__init__.py",
           "mlsynth/p/q/r/__init__.py"]
_HOMES = ["mlsynth/p/i.py", "mlsynth/p/q/i.py", "mlsynth/p/q/r/i.py",
          "mlsynth/p/q/__init__.py"]
_TARGETS = ["mlsynth/p/t.py", "mlsynth/p/q/t.py", "mlsynth/p/q/r/t.py"]


def _relative(home: str, target: str) -> str:
    here = home.split("/")[:-1]
    there = target[:-3].split("/")
    common = 0
    while common < min(len(here), len(there) - 1) and here[common] == there[common]:
        common += 1
    level = len(here) - common + 1
    rest = ".".join(there[common:-1])
    return f"from {'.' * level}{rest} import {there[-1]}\n"


@given(home=st.sampled_from(_HOMES), target=st.sampled_from(_TARGETS))
@settings(max_examples=60, deadline=None)
def test_a_relative_spelling_reaches_what_the_absolute_one_does(tmp_path_factory,
                                                                 home, target):
    absolute = f"from {target[:-3].rsplit('/', 1)[0].replace('/', '.')} " \
               f"import {target[:-3].rsplit('/', 1)[1]}\n"
    edges = []
    for src in (absolute, _relative(home, target)):
        root = tmp_path_factory.mktemp("tree")
        files = {p: "" for p in _LAYOUT + _TARGETS}
        files[home] = src
        edges.append(_tree(root, files)[home])
    assert edges[0] == edges[1]
    assert target in edges[0]
