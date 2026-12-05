"""Plumbing for kits A and B, built on open-source tools only.

Everything statistical in this module comes from third-party, open-source
software or data:

* **PyMC-Marketing** (PyMC Labs, Apache 2.0): the MMM itself
  (`pymc_marketing.mmm.multidimensional.MMM`, geometric adstock, logistic
  saturation) and the data-generating recipe of its documentation notebook
  "MMM data generator" (`docs/source/notebooks/mmm/mmm_data_generator.ipynb`):
  build the MMM, fix the parameters with `pymc.do`, draw the target from the
  prior predictive. `simulate_mmm` below follows that recipe.
* **Meridian** (Google, Apache 2.0): the second MMM engine, and its sample data
  sets in `../open_data/` (see `../open_data/README.md` for sources and
  licences).

The code here only wires these pieces together: it contains no model or data
of its own.

    from open_mmm import simulate_mmm, fit_mmm, steady_state_response, ...
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .data import (  # noqa: E402
    MERIDIAN_CHANNELS,
    OPEN_DATA,
    load_meridian_geo,
    load_meridian_national,
)
from .decision import optimize_allocation, steady_state_response  # noqa: E402
from .diagnostics import convergence_report  # noqa: E402
from .meridian import (  # noqa: E402
    MERIDIAN_MEDIA_PARAMETERS,
    fit_meridian,
    lognormal_roi_prior,
    meridian_input_data,
    meridian_roi_by_geo,
)
from .pymc_mmm import (  # noqa: E402
    channel_scale,
    draws,
    fit_mmm,
    make_mmm,
    target_scale,
)
from .simulation import generator_priors, simulate_mmm  # noqa: E402
from .transforms import (  # noqa: E402
    channel_contributions,
    geometric_adstock,
    logistic,
)

__all__ = [
    "OPEN_DATA",
    "generator_priors",
    "simulate_mmm",
    "make_mmm",
    "fit_mmm",
    "target_scale",
    "channel_scale",
    "draws",
    "logistic",
    "geometric_adstock",
    "channel_contributions",
    "steady_state_response",
    "optimize_allocation",
    "convergence_report",
    "load_meridian_national",
    "load_meridian_geo",
    "meridian_input_data",
    "lognormal_roi_prior",
    "fit_meridian",
    "meridian_roi_by_geo",
]
