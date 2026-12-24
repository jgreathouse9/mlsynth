"""Two rules that ran benchmark cases no change could reach.

A change to ``pyproject.toml`` selected every case, on the ground that the
install reads it and every case runs on the install. Pull request 1408 moved
``numba>=0.60`` from the ``all`` extra to the project's dependencies. The suite
installs ``.[all]``, so pip was asked for the same requirements before and
after, and the suite ran 250 of 250 cases, its slowest shard for 63 minutes.
:func:`case_deps.installs_the_same` compares what pip is asked for, and a file
that asks for the same thing does not select every case.

A case with no entry in the map ran on every diff, a diff of prose and test
modules included. Pull request 1409 changed one study test module and the suite
selected the 31 cases that had no entry. No case can read such a file, a case
without an entry included, so a diff that holds nothing a case can read selects
no case.

Levels: smoke, unit invariants, edge, failure, properties.
"""
import json
import subprocess

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks import case_deps, run_benchmarks

PYPROJECT = "pyproject.toml"
PINS = "benchmarks/constraints.txt"


@pytest.fixture(autouse=True, scope="module")
def _no_shipped_inventory(tmp_path_factory):
    """Select against no inventory unless a test passes one, as
    ``test_case_deps.py`` does: the nightly job rewrites the shipped one."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(case_deps, "SWEPT_PATH",
                   tmp_path_factory.mktemp("inventory") / "none.json")
        yield


def _toml(dependencies=(), extras=None, *, name="mlsynth", version="2.0.0",
          build=("setuptools>=77.0.0",), dynamic=None, tool=None):
    """A ``pyproject.toml`` holding the tables the install reads."""
    quoted = lambda items: "[" + ", ".join(json.dumps(i) for i in items) + "]"
    lines = ["[build-system]", f"requires = {quoted(build)}", "",
             "[project]", f"name = {json.dumps(name)}",
             f"version = {json.dumps(version)}"]
    if dynamic is not None:
        lines.append(f"dynamic = {quoted(dynamic)}")
    lines.append(f"dependencies = {quoted(dependencies)}")
    lines += ["", "[project.optional-dependencies]"]
    for extra, items in (extras or {}).items():
        lines.append(f"{json.dumps(extra)} = {quoted(items)}")
    for table, pairs in (tool or {}).items():
        lines += ["", f"[tool.{table}]"]
        lines += [f"{key} = {json.dumps(value)}" for key, value in pairs.items()]
    return "\n".join(lines) + "\n"


#: Pull request 1408's change, reduced to the tables it touched.
BEFORE_1408 = _toml(["numpy", "scipy"],
                    {"design": ["pyscipopt>=4.4.0", "highspy>=1.7.0"],
                     "bayes": ["numpyro"], "fast": ["numba>=0.60"],
                     "all": ["pyscipopt>=4.4.0", "highspy>=1.7.0", "numpyro",
                             "numba>=0.60"]})
AFTER_1408 = _toml(["numpy", "scipy", "numba>=0.60"],
                   {"design": ["pyscipopt>=4.4.0", "highspy>=1.7.0"],
                    "bayes": ["numpyro"],
                    "all": ["pyscipopt>=4.4.0", "highspy>=1.7.0", "numpyro"]})


# ------------------------------------------------------------------------ smoke
def test_moving_a_requirement_from_the_installed_extra_to_the_core_installs_the_same():
    """Pull request 1408: pip is asked for the same requirements either way."""
    assert case_deps.installs_the_same(PYPROJECT, BEFORE_1408, AFTER_1408) is True


def test_a_settled_install_file_no_longer_selects_every_case():
    m = {"a": ["mlsynth/x.py"], "b": ["mlsynth/y.py"]}
    diff = [PYPROJECT, "mlsynth/x.py"]
    assert case_deps.select(diff, ["a", "b"], m) == ["a", "b"]
    assert case_deps.select(diff, ["a", "b"], m, settled={PYPROJECT}) == ["a"]


def test_a_diff_no_case_can_read_selects_no_case_mapped_or_not():
    """Pull request 1409: one study test module, and 31 cases with no entry."""
    m = {"a": ["mlsynth/x.py"]}
    diff = ["benchmarks/studies/tbr_bnb/test_fastqp.py"]
    assert case_deps.select(diff, ["a", "unmapped"], m) == []


# ------------------------------------------------------- unit: what pip is asked
def test_a_new_requirement_does_not_install_the_same():
    after = AFTER_1408.replace('"numpy", ', '"numpy", "toolz", ')
    assert case_deps.installs_the_same(PYPROJECT, AFTER_1408, after) is False


def test_a_changed_bound_does_not_install_the_same():
    after = AFTER_1408.replace("numba>=0.60", "numba>=0.61")
    assert case_deps.installs_the_same(PYPROJECT, AFTER_1408, after) is False


def test_a_requirement_dropped_from_the_installed_extra_does_not_install_the_same():
    """Before the move numba came from ``all`` alone, so taking it out of
    ``all`` without adding it to the core stops installing it."""
    after = BEFORE_1408.replace('"numpyro", "numba>=0.60"]', '"numpyro"]')
    assert case_deps.installs_the_same(PYPROJECT, BEFORE_1408, after) is False


def test_an_extra_the_install_does_not_ask_for_is_not_compared():
    """``docs`` is not reachable from ``all``, so pip never reads it."""
    before = _toml(["numpy"], {"all": ["numpyro"], "docs": ["sphinx"]})
    after = _toml(["numpy"], {"all": ["numpyro"], "docs": ["sphinx", "furo"]})
    assert case_deps.installs_the_same(PYPROJECT, before, after) is True


def test_an_extra_named_by_the_installed_one_is_followed():
    """``all = ["mlsynth[design]"]`` installs whatever ``design`` lists."""
    before = _toml(["numpy"], {"all": ["mlsynth[design]"], "design": ["highspy"]})
    same = _toml(["numpy"], {"all": ["highspy"], "design": ["highspy"]})
    more = _toml(["numpy"], {"all": ["mlsynth[design]"],
                             "design": ["highspy", "pyscipopt"]})
    assert case_deps.installs_the_same(PYPROJECT, before, same) is True
    assert case_deps.installs_the_same(PYPROJECT, before, more) is False


def test_extras_that_name_each_other_end():
    """A cycle of self-references is two extras read once each."""
    looped = _toml(["numpy"], {"all": ["mlsynth[a]"], "a": ["mlsynth[all]", "x"]})
    flat = _toml(["numpy"], {"all": ["x"], "a": []})
    assert case_deps.installs_the_same(PYPROJECT, looped, flat) is True


def test_an_extra_name_is_read_as_pip_normalises_it():
    """PEP 685: ``Fast_Path`` and ``fast-path`` are one extra."""
    before = _toml(["numpy"], {"all": ["MLSynth[Fast_Path]"], "fast-path": ["numba"]})
    after = _toml(["numpy", "numba"], {"all": [], "fast-path": []})
    assert case_deps.installs_the_same(PYPROJECT, before, after) is True


def test_another_projects_extra_is_a_requirement_not_a_reference():
    before = _toml(["numpy"], {"all": ["jax[cpu]"], "cpu": ["x"]})
    after = _toml(["numpy"], {"all": ["jax[cpu]"], "cpu": ["x", "y"]})
    other = _toml(["numpy"], {"all": ["jax[cuda]"], "cpu": ["x"]})
    assert case_deps.installs_the_same(PYPROJECT, before, after) is True
    assert case_deps.installs_the_same(PYPROJECT, before, other) is False


@pytest.mark.parametrize("change", [
    dict(version="2.0.1"),
    dict(build=("setuptools>=78.0.0",)),
    dict(name="mlsynth2"),
    dict(tool={"setuptools": {"include-package-data": True}}),
], ids=["version", "build-system", "name", "tool table"])
def test_any_other_change_to_the_file_does_not_install_the_same(change):
    """Only the split of the requirements between tables is argued away. The
    build backend, the project's own metadata and a tool's table are compared
    whole."""
    base = dict(dependencies=["numpy"], extras={"all": ["numpyro"]})
    assert case_deps.installs_the_same(
        PYPROJECT, _toml(**base), _toml(**base, **change)) is False


def test_comments_and_layout_install_the_same():
    after = "# a note\n" + AFTER_1408.replace('["numpy", "scipy", "numba>=0.60"]',
                                              '[\n  "numpy",\n  "scipy",  # arrays\n  "numba>=0.60",\n]')
    assert case_deps.installs_the_same(PYPROJECT, AFTER_1408, after) is True


def test_the_pins_are_compared_as_a_set_of_lines():
    before = "numpy==2.1.0\nscipy==1.14.0\n"
    assert case_deps.installs_the_same(
        PINS, before, "# pinned\nscipy==1.14.0   # solver\n\nnumpy==2.1.0\n") is True
    assert case_deps.installs_the_same(
        PINS, before, "numpy==2.1.1\nscipy==1.14.0\n") is False
    assert case_deps.installs_the_same(PINS, before, "numpy==2.1.0\n") is False


def test_a_hash_inside_a_pin_is_not_a_comment():
    """pip starts a comment at ``#`` only at a line's start or after a space,
    so a URL fragment stays part of the requirement."""
    before = "pkg @ https://example.org/pkg.whl#sha256=aa\n"
    after = "pkg @ https://example.org/pkg.whl#sha256=bb\n"
    assert case_deps.installs_the_same(PINS, before, after) is False


# ------------------------------------------------------------------------- edge
@pytest.mark.parametrize("dynamic", [["dependencies"], ["optional-dependencies"]])
def test_requirements_read_from_elsewhere_are_never_the_same(dynamic):
    """With ``dynamic`` the build backend takes the list from another file,
    which this comparison does not read."""
    doc = _toml(["numpy"], {"all": []}, dynamic=dynamic)
    assert case_deps.installs_the_same(PYPROJECT, doc, doc) is False


def test_a_file_without_the_installed_extra_is_never_the_same():
    doc = _toml(["numpy"], {"design": ["highspy"]})
    assert case_deps.installs_the_same(PYPROJECT, doc, doc) is False


def test_a_reference_to_an_extra_that_is_not_there_is_never_the_same():
    doc = _toml(["numpy"], {"all": ["mlsynth[gone]"]})
    assert case_deps.installs_the_same(PYPROJECT, doc, doc) is False


@pytest.mark.parametrize("bad", ["[project", "", "project = 3\n",
                                 '[project]\nname = "mlsynth"\ndependencies = "numpy"\n'])
def test_a_file_that_does_not_read_as_a_project_is_never_the_same(bad):
    assert case_deps.installs_the_same(PYPROJECT, bad, bad) is False
    assert case_deps.installs_the_same(PYPROJECT, AFTER_1408, bad) is False


def test_an_empty_diff_selects_no_case():
    assert case_deps.select([], ["a", "unmapped"], {"a": ["mlsynth/x.py"]}) == []


@pytest.mark.parametrize("path", ["mlsynth/x.py", "mlsynth/__init__.py",
                                  "basedata/p.csv", "benchmarks/cases/new.py",
                                  "benchmarks/studies/s/run.py"])
def test_a_case_with_no_entry_runs_when_the_diff_holds_a_file_a_case_can_read(path):
    """Its reach is unknown, so any file a case could execute or read selects
    it. The map decides for the cases it has an entry for."""
    m = {"a": ["mlsynth/x.py"], "b": [path]}
    picked = case_deps.select([path], ["a", "b", "unmapped"], m, added=[path])
    assert "unmapped" in picked


@pytest.mark.parametrize("path", ["docs/pangeo.rst", "README.md", "CLAUDE.md",
                                  "tools/mutation/targets.toml",
                                  ".github/workflows/build.yml",
                                  "mlsynth/tests/test_pangeo.py",
                                  "benchmarks/tests/test_case_deps.py",
                                  "benchmarks/studies/tbr_bnb/test_fastqp.py",
                                  "benchmarks/studies/tbr_bnb/conftest.py",
                                  "benchmarks/studies/supergeo/PANGEO_ROADMAP.md",
                                  "benchmarks/README.rst", "requirements.txt"])
def test_a_file_no_case_can_read_does_not_select_a_case_with_no_entry(path):
    assert case_deps.reaches_a_case(path) is False
    assert case_deps.select([path], ["unmapped"], {}) == []


def test_a_settled_file_still_selects_a_case_whose_entry_names_it():
    """A case measured to read the file runs when it changes, whatever pip is
    asked for."""
    m = {"reads_it": [PYPROJECT], "b": ["mlsynth/y.py"]}
    assert case_deps.select([PYPROJECT], ["reads_it", "b", "unmapped"], m,
                            settled={PYPROJECT}) == ["reads_it"]


def test_a_settled_pins_file_is_not_a_hole_and_reaches_no_unmapped_case():
    """The pins sit under ``benchmarks/``, where an unclaimed file is a hole
    in the map. Settled, the file's one reader asked for the same thing."""
    m = {"a": ["mlsynth/x.py"]}
    assert case_deps.select([PINS], ["a", "unmapped"], m,
                            swept=frozenset()) == ["a", "unmapped"]
    assert case_deps.select([PINS], ["a", "unmapped"], m, swept=frozenset(),
                            settled={PINS}) == []


def test_one_settled_file_does_not_settle_the_other():
    m = {"a": ["mlsynth/x.py"], "b": ["mlsynth/y.py"]}
    assert case_deps.select([PYPROJECT, PINS], ["a", "b"], m,
                            settled={PYPROJECT}) == ["a", "b"]


# ---------------------------------------------------------------------- failure
def test_only_a_file_the_install_reads_can_be_compared():
    with pytest.raises(ValueError, match="install"):
        case_deps.installs_the_same("requirements.txt", "numpy\n", "numpy\n")


def test_only_a_file_the_install_reads_can_be_settled():
    with pytest.raises(ValueError, match="mlsynth/x.py"):
        case_deps.select(["mlsynth/x.py"], ["a"], {}, settled={"mlsynth/x.py"})


@pytest.mark.parametrize("bad", ["pyproject.toml", b"pyproject.toml", 3])
def test_settled_must_be_a_collection_of_paths(bad):
    """A bare string would be read character by character."""
    with pytest.raises(TypeError, match="settled"):
        case_deps.select([PYPROJECT], ["a"], {}, settled=bad)


# ------------------------------------------------- the base revision, from git
def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org",
         "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
        cwd=repo, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    """Two commits: the base, and a head that regroups the requirements and
    moves one pin."""
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / PYPROJECT).write_text(BEFORE_1408)
    (tmp_path / PINS).write_text("numpy==2.1.0\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base")
    (tmp_path / PYPROJECT).write_text(AFTER_1408)
    (tmp_path / PINS).write_text("numpy==2.2.0\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "head")
    return tmp_path


def test_the_files_whose_base_copy_installs_the_same_are_settled(repo):
    settled = case_deps.settled_environment([PYPROJECT, PINS, "mlsynth/x.py"],
                                            "HEAD^1", root=repo)
    assert settled == frozenset({PYPROJECT})


def test_only_files_in_the_diff_are_looked_at(repo):
    assert case_deps.settled_environment(["mlsynth/x.py"], "HEAD^1",
                                         root=repo) == frozenset()


def test_a_revision_git_cannot_give_settles_nothing(repo):
    """A shallow checkout has no parent to show. Nothing is settled, and the
    change selects every case as before."""
    assert case_deps.settled_environment([PYPROJECT], "HEAD~7",
                                         root=repo) == frozenset()


def test_a_file_the_base_did_not_hold_is_not_settled(repo):
    _git(repo, "rm", "-q", "--cached", PYPROJECT)
    _git(repo, "commit", "-q", "-m", "untracked at the new base")
    (repo / PYPROJECT).write_text(AFTER_1408)
    assert case_deps.settled_environment([PYPROJECT], "HEAD",
                                         root=repo) == frozenset()


@pytest.mark.parametrize("rev", ["HEAD~7", "HEAD"])
def test_a_pins_file_with_no_pin_is_not_settled_against_a_base_git_cannot_show(repo, rev):
    """A constraints file that holds no pin, only a comment, installs what an
    empty file installs. A base git cannot show is not an empty file: at a
    revision the checkout does not hold, and at one that did not hold the file,
    the base was never read, so nothing says the two install the same."""
    _git(repo, "rm", "-q", "--cached", PINS)
    _git(repo, "commit", "-q", "-m", "the pins are untracked at the new base")
    (repo / PINS).write_text("# no pin yet\n")
    assert case_deps.installs_the_same(PINS, "", "# no pin yet\n")
    assert case_deps.settled_environment([PINS], rev, root=repo) == frozenset()


def test_a_file_the_head_deleted_is_not_settled(repo):
    (repo / PYPROJECT).unlink()
    assert case_deps.settled_environment([PYPROJECT], "HEAD",
                                         root=repo) == frozenset()


def test_outside_a_repository_nothing_is_settled(tmp_path):
    (tmp_path / PYPROJECT).write_text(AFTER_1408)
    assert case_deps.settled_environment([PYPROJECT], "HEAD",
                                         root=tmp_path) == frozenset()


@pytest.mark.parametrize("rev", ["-p", "--output=/tmp/x", "", "HEAD:x", "a b"])
def test_a_revision_that_is_not_a_revision_is_refused(repo, rev):
    """The revision goes to ``git show`` as ``REV:path``. A leading dash would
    be read as an option, and a colon or a space would name another object."""
    with pytest.raises(ValueError, match="revision"):
        case_deps.settled_environment([PYPROJECT], rev, root=repo)


# ---------------------------------------------------------- the runner's option
def test_the_runner_takes_the_base_revision():
    args = run_benchmarks.build_parser().parse_args(
        ["--all", "--changed-from", "c.txt", "--base-rev", "HEAD^1"])
    assert args.base_rev == "HEAD^1"
    assert run_benchmarks.build_parser().parse_args(["--all"]).base_rev is None


def test_a_base_revision_without_a_diff_is_refused(capsys):
    ap = run_benchmarks.build_parser()
    with pytest.raises(SystemExit):
        run_benchmarks._check_args(ap, ap.parse_args(["--all", "--base-rev", "HEAD^1"]))
    assert "--base-rev" in capsys.readouterr().err


def test_the_runner_settles_the_install_files_before_selecting(repo, monkeypatch, capsys):
    """End to end on a diff that regroups the requirements and changes one
    library file: the mapped case that file reaches is selected and no other."""
    (repo / "changed.txt").write_text(f"{PYPROJECT}\nmlsynth/x.py\n")
    seen = {}

    def fake_select(changed, cases, manifest=None, **kw):
        seen.update(kw, changed=list(changed))
        return ["a"]

    monkeypatch.setattr(case_deps, "select", fake_select)
    monkeypatch.setattr(case_deps, "PATH", repo / "benchmarks" / "case_deps.json")
    monkeypatch.setattr(run_benchmarks, "run_one",
                        lambda name: {"name": name, "status": "pass"})
    monkeypatch.setattr("sys.argv", ["run_benchmarks.py", "--all", "--changed-from",
                                     str(repo / "changed.txt"), "--base-rev", "HEAD^1"])
    assert run_benchmarks.main() == 0
    assert seen["settled"] == frozenset({PYPROJECT})
    out = capsys.readouterr().out
    assert "install unchanged by: pyproject.toml" in out


def test_the_runner_refuses_a_revision_that_is_not_one(tmp_path, monkeypatch, capsys):
    (tmp_path / "changed.txt").write_text(f"{PYPROJECT}\n")
    monkeypatch.setattr("sys.argv", ["run_benchmarks.py", "--all", "--changed-from",
                                     str(tmp_path / "changed.txt"), "--base-rev=-p"])
    with pytest.raises(SystemExit):
        run_benchmarks.main()
    assert "revision" in capsys.readouterr().err


def test_without_a_base_revision_the_runner_settles_nothing(tmp_path, monkeypatch, capsys):
    (tmp_path / "changed.txt").write_text(f"{PYPROJECT}\n")
    seen = {}
    monkeypatch.setattr(case_deps, "select",
                        lambda changed, cases, manifest=None, **kw: seen.update(kw) or [])
    monkeypatch.setattr("sys.argv", ["run_benchmarks.py", "--all", "--changed-from",
                                     str(tmp_path / "changed.txt")])
    assert run_benchmarks.main() == 0
    assert seen["settled"] == frozenset()
    assert "install unchanged" not in capsys.readouterr().out


# ------------------------------------------------------------------- properties
_REQS = st.sampled_from(["numpy", "scipy>=1.14", "numba>=0.60", "highspy>=1.7.0",
                         "numpyro", "pyscipopt>=4.4.0", "toolz", "jax[cpu]"])
_HOMES = st.sampled_from(["core", "all", "design", "bayes"])


def _split(homes):
    """A project whose ``all`` names ``design`` and ``bayes``, holding each
    requirement in the table ``homes`` gives it."""
    put = lambda table: sorted(r for r, home in homes.items() if home == table)
    return _toml(put("core"), {"all": put("all") + ["mlsynth[design,bayes]"],
                               "design": put("design"), "bayes": put("bayes"),
                               "docs": ["sphinx"]})


@given(first=st.dictionaries(_REQS, _HOMES, max_size=8), data=st.data())
@settings(max_examples=200, deadline=None)
def test_any_split_of_one_requirement_set_installs_the_same(first, data):
    """However the requirements are divided between the dependencies and the
    extras the install reaches, pip is asked for the same set. One requirement
    more or less, anywhere in that reach, is a different install."""
    second = {r: data.draw(_HOMES) for r in first}
    assert case_deps.installs_the_same(PYPROJECT, _split(first), _split(second)) is True
    assert case_deps.installs_the_same(PYPROJECT, _split(second), _split(first)) is True
    extra = data.draw(_REQS)
    grown = dict(second, **{extra: data.draw(_HOMES)})
    assert case_deps.installs_the_same(
        PYPROJECT, _split(first), _split(grown)) is (extra in first)


_PIN_LINES = st.sampled_from(["numpy==2.1.0", "scipy==1.14.0", "clarabel==0.9.0",
                              "numba==0.60.0", "pandas==2.2.3"])
_NOISE = st.sampled_from(["", "# a comment", "   ", "#"])


@given(pins=st.lists(_PIN_LINES, unique=True, max_size=5), data=st.data())
@settings(max_examples=200, deadline=None)
def test_the_pins_install_the_same_in_any_order_with_any_comments(pins, data):
    shuffled = data.draw(st.permutations(pins))
    noise = data.draw(st.lists(_NOISE, max_size=4))
    tails = data.draw(st.lists(st.sampled_from(["", "  # why"]), min_size=len(pins),
                               max_size=len(pins)))
    body = [p + t for p, t in zip(shuffled, tails)] + noise
    after = "\n".join(data.draw(st.permutations(body))) + "\n"
    before = "\n".join(pins) + "\n"
    assert case_deps.installs_the_same(PINS, before, after) is True
    other = data.draw(_PIN_LINES)
    assert case_deps.installs_the_same(
        PINS, before, after + other.replace("==", "==9.") + "\n") is False


_ANY = st.sampled_from([
    "mlsynth/x.py", "mlsynth/y.py", "mlsynth/utils/unclaimed.py", "basedata/p.csv",
    "benchmarks/cases/a.py", "mlsynth/tests/test_a.py", "docs/a.rst",
    "benchmarks/studies/s/test_s.py", "benchmarks/studies/s/NOTES.md",
    "tools/mutation/targets.toml", "requirements.txt", "README.md"])
_ENV = st.sampled_from(list(case_deps.ENVIRONMENT))
_ENTRIES = st.dictionaries(st.sampled_from("abcd"),
                           st.lists(st.one_of(_ANY, _ENV), max_size=3), max_size=4)


@given(changed=st.lists(_ANY, max_size=6), env=st.sets(_ENV), settled=st.sets(_ENV),
       added=st.lists(_ANY, max_size=3), swept=st.lists(_ANY, max_size=6),
       entries=_ENTRIES, cases=st.permutations(list("abcde")))
@settings(max_examples=300, deadline=None)
def test_a_settled_file_selects_what_the_diff_selects_without_it(
        changed, env, settled, added, swept, entries, cases):
    """Over any diff, map and inventory: an install file left unsettled runs
    every case, and with each one settled the selection is the diff's own
    without those files, plus the cases whose entries name one of them."""
    kw = dict(added=added, swept=frozenset(swept), imports={})
    picked = case_deps.select(changed + sorted(env), cases, entries,
                              settled=settled, **kw)
    if env - settled:
        assert picked == list(cases)
        return
    plain = set(case_deps.select(changed, cases, entries, **kw))
    named = {c for c in cases if env & set(entries.get(c, ()))}
    assert picked == [c for c in cases if c in plain | named]


@given(changed=st.lists(_ANY, max_size=6), added=st.lists(_ANY, max_size=3),
       swept=st.lists(_ANY, max_size=6), entries=_ENTRIES,
       cases=st.permutations(list("abcde")))
@settings(max_examples=300, deadline=None)
def test_cases_with_no_entry_run_exactly_when_a_case_could_read_the_diff(
        changed, added, swept, entries, cases):
    """Over any diff, map and inventory, the cases with no entry are selected
    together, and exactly when some changed file is one a case can read."""
    picked = case_deps.select(changed, cases, entries, added=added,
                              swept=frozenset(swept), imports={})
    live = any(case_deps.reaches_a_case(c) for c in changed)
    unmapped = [c for c in cases if c not in entries]
    assert [c for c in picked if c not in entries] == (unmapped if live else [])
