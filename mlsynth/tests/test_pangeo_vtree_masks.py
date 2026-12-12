"""The groups' bit masks (:func:`vtree._group_masks`): a compiled loop, and numpy's ``bitwise_or.at`` without numba.

Every :func:`vtree.search` builds the masks of the groups it is handed, so POPMUSIC builds them once per subproblem.
With numba the build is one compiled pass over the members (:func:`vtree._group_masks_kernel`); without it, the
compiled loop would run as Python, so the numpy form (:func:`vtree._group_masks_numpy`) is kept for that case. The
two are held to each other and to masks built with Python integers.
"""
from __future__ import annotations

import time

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlsynth.exceptions import MlsynthDataError
from mlsynth.utils.pangeo_helpers import vtree

_BUILDERS = (vtree._group_masks, vtree._group_masks_numpy)


def _reference(members, words):
    """The masks from Python integers: bit u of a row's integer is set for each unit u >= 0 of the row."""
    out = np.zeros((len(members), words), dtype=np.uint64)
    for i, row in enumerate(members):
        whole = 0
        for u in row:
            if u >= 0:
                whole |= 1 << int(u)
        for w in range(words):
            out[i, w] = (whole >> (64 * w)) & (2 ** 64 - 1)
    return out


def _same(a, b):
    return a.dtype == b.dtype == np.uint64 and a.shape == b.shape and np.array_equal(a, b)


def _table(rows, width=None):
    width = max((len(r) for r in rows), default=0) if width is None else width
    out = np.full((len(rows), width), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


# --- smoke --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("build", _BUILDERS)
def test_smoke_a_groups_mask_has_its_units_bits(build):
    out = build(_table([[0, 1], [2, 5, 7], [3]]), 1)
    assert _same(out, np.array([[0b11], [0b10100100], [0b1000]], dtype=np.uint64))


# --- unit ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("build", _BUILDERS)
def test_units_across_a_word_boundary(build):
    """Units 63, 64 and 127: the last bit of the first word, the first of the second and its last."""
    mem = _table([[63], [64], [127], [63, 64], [0, 127], [62, 63, 64, 65]])
    out = build(mem, 2)
    top = np.uint64(1) << np.uint64(63)
    assert _same(out, _reference(mem, 2))
    assert out[0, 0] == top and out[0, 1] == 0
    assert out[1, 0] == 0 and out[1, 1] == 1
    assert out[2, 0] == 0 and out[2, 1] == top
    assert out[3, 0] == top and out[3, 1] == 1


@pytest.mark.parametrize("build", _BUILDERS)
def test_padding_sets_no_bit_wherever_it_sits(build):
    """-1 pads a row; unit 0 is a unit. Padding before, between and after the units changes nothing."""
    a = build(np.array([[0, 4, -1, -1]], dtype=np.int64), 1)
    b = build(np.array([[-1, 0, -1, 4]], dtype=np.int64), 1)
    assert _same(a, b) and a[0, 0] == 0b10001


@pytest.mark.parametrize("build", _BUILDERS)
def test_spare_words_stay_zero(build):
    out = build(_table([[1, 2]]), 3)
    assert out.shape == (1, 3) and out[0, 0] == 0b110 and not out[0, 1:].any()


def test_with_numba_the_compiled_loop_builds_the_masks(monkeypatch):
    calls = []
    real = vtree._group_masks_kernel
    monkeypatch.setattr(vtree, "_group_masks_kernel", lambda m, w: calls.append(m.shape) or real(m, w))
    monkeypatch.setattr(vtree, "_group_masks_numpy", lambda m, w: pytest.fail("the numpy builder ran"))
    assert vtree._NUMBA
    vtree._group_masks(_table([[0, 1]]), 1)
    assert calls == [(1, 2)]


def test_without_numba_the_numpy_form_builds_the_masks(monkeypatch):
    monkeypatch.setattr(vtree, "_NUMBA", False)
    monkeypatch.setattr(vtree, "_group_masks_kernel", lambda m, w: pytest.fail("the loop ran as Python"))
    mem = _table([[0, 63], [64, 100]])
    assert _same(vtree._group_masks(mem, 2), _reference(mem, 2))


def test_the_compiled_loop_is_not_slower_than_the_numpy_form():
    """CLAUDE.md invariant 11, on a call the size POPMUSIC makes: 17 to 22 times faster measured; held to 2."""
    rng = np.random.default_rng(0)
    mem = np.sort(rng.integers(0, 75, size=(50_000, 4)), axis=1).astype(np.int64)
    mem[::3, 3] = -1
    vtree._group_masks(mem[:2], 2)

    def best(build):
        times = []
        for _ in range(5):
            t = time.perf_counter()
            build(mem, 2)
            times.append(time.perf_counter() - t)
        return min(times)
    assert 2.0 * best(vtree._group_masks) <= best(vtree._group_masks_numpy)


# --- edge ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("build", _BUILDERS)
@pytest.mark.parametrize("shape", [(0, 4), (0, 0), (3, 0)])
def test_an_empty_table(build, shape):
    out = build(np.zeros(shape, dtype=np.int64), 2)
    assert out.dtype == np.uint64 and out.shape == (shape[0], 2) and not out.any()


@pytest.mark.parametrize("build", _BUILDERS)
def test_a_row_of_padding_alone(build):
    assert not build(np.full((2, 3), -1, dtype=np.int64), 1).any()


@pytest.mark.parametrize("build", _BUILDERS)
def test_other_integer_types_and_layouts(build):
    """A narrower dtype and a non-contiguous view give the masks of the same values."""
    mem = _table([[0, 5, 70], [64, 3, -1], [9, -1, -1], [1, 2, 3]])
    want = _reference(mem, 2)
    assert _same(build(mem.astype(np.int32), 2), want)
    assert _same(build(np.asfortranarray(mem), 2), want)
    assert _same(build(mem[::2], 2), want[::2])


# --- failure ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("build", _BUILDERS)
@pytest.mark.parametrize("unit, words", [(64, 1), (128, 2), (1000, 1)])
def test_a_unit_past_the_words_is_refused(build, unit, words):
    """The compiled loop does not check its indices; a unit with no bit to set is reported, not written."""
    with pytest.raises(MlsynthDataError, match=rf"unit {unit}.*{64 * words}"):
        build(_table([[0, 1], [2, unit]]), words)


@pytest.mark.parametrize("build", _BUILDERS)
@pytest.mark.parametrize("words", [0, -1])
def test_no_words_is_refused(build, words):
    """Refused for what it is, whatever the table holds: a table of padding alone has no unit to object to."""
    for mem in (_table([[0, 1]]), np.full((2, 2), -1, dtype=np.int64), np.zeros((0, 2), dtype=np.int64)):
        with pytest.raises(MlsynthDataError, match="words must be a positive integer"):
            build(mem, words)


# --- properties ---------------------------------------------------------------------------------------------------

_tables = st.integers(1, 3).flatmap(lambda words: st.tuples(
    st.just(words),
    st.lists(st.lists(st.one_of(st.just(-1), st.integers(0, 64 * words - 1),
                                st.sampled_from([0, 63, 64 * words - 1, min(64, 64 * words - 1)])),
                      min_size=0, max_size=5), min_size=0, max_size=12),
    st.integers(0, 2)))


@settings(max_examples=300, deadline=None)
@given(case=_tables)
def test_property_both_builders_are_the_python_integer_masks(case):
    """Any members, any padding (anywhere in a row, whole rows, extra columns), 1 to 3 words: the compiled loop and
    the numpy form give the masks Python integers give, word for word."""
    words, rows, extra = case
    mem = _table(rows, max((len(r) for r in rows), default=0) + extra)
    want = _reference(mem, words)
    assert _same(vtree._group_masks(mem, words), want)
    assert _same(vtree._group_masks_numpy(mem, words), want)


@settings(max_examples=100, deadline=None)
@given(words=st.integers(-2, 3), unit=st.integers(-3, 400))
def test_property_a_mask_or_a_refusal_for_every_unit_and_word_count(words, unit):
    """Over the whole domain of one unit and a word count, invalid ones included: the builders agree on whether to
    refuse, and a mask that is returned has that unit's bit and no other."""
    mem = _table([[unit]])
    ok = words >= 1 and unit < 64 * words
    for build in _BUILDERS:
        if not ok:
            with pytest.raises(MlsynthDataError):
                build(mem, words)
            continue
        out = build(mem, words)
        assert sum(int(x).bit_count() for x in out[0]) == (1 if unit >= 0 else 0)
        assert unit < 0 or (int(out[0, unit >> 6]) >> (unit & 63)) & 1
