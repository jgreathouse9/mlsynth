"""PANGEOConfig refuses a key it does not define.

An option the config does not know was accepted and ignored, so a misspelt option (``stratum`` for ``strata``,
``min_pair`` for ``min_pairs``) returned a design computed without it and with no sign that it had been dropped.
The config now forbids unknown keys, as architecture invariant 1 requires of every estimator's config.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from mlsynth import PANGEO
from mlsynth.exceptions import MlsynthConfigError
from mlsynth.utils.pangeo_helpers.config import PANGEOConfig
from mlsynth.utils.pangeo_helpers.simulation import make_seasonal_sales_panel
from mlsynth.utils.pangeo_helpers.structures import PangeoResults

KNOWN = set(PANGEOConfig.model_fields)


def _config(**extra):
    df = make_seasonal_sales_panel(units_per_arm=6, arms=("A",), T=20, seed=0)
    return {"df": df, "outcome": "sales", "arm": "arm", "unitid": "unit", "time": "time", "max_supergeo_size": 1,
            "compute_power": False, "display_graphs": False, **extra}


def test_the_documented_keys_still_fit():
    assert isinstance(PANGEO(_config()).fit(), PangeoResults)


@pytest.mark.parametrize("typo", ["stratum", "min_pair", "max_supergeo_sizes", "seed", "Strata"])
def test_a_misspelt_option_is_refused_and_named(typo):
    assert typo not in KNOWN
    with pytest.raises(MlsynthConfigError, match=typo):
        PANGEO(_config(**{typo: 1}))


def test_the_model_itself_refuses_an_unknown_key():
    with pytest.raises(ValidationError, match="bogus"):
        PANGEOConfig(**_config(bogus=1))


@settings(max_examples=40, deadline=None)
@given(st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,20}", fullmatch=True).filter(lambda k: k not in KNOWN))
def test_property_no_key_outside_the_fields_is_accepted(key):
    with pytest.raises(MlsynthConfigError):
        PANGEO(_config(**{key: None}))
