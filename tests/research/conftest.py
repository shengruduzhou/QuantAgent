"""The made-up models of the evening's tests have formulas of their own; of them nobody has to say that rounding decides none (``hybrid_evening_formulas.ON_THE_EDGE``)."""
from __future__ import annotations

import pytest


class _NoneOfThem(dict):
    def get(self, key, default=None):
        return super().get(key, ())


@pytest.fixture(autouse=True, scope="module")
def _formulas_of_made_up_models(request):
    """For the whole module, before the days that it makes once for all its tests."""
    with pytest.MonkeyPatch.context() as patch:
        if "hybrid_evening" in request.module.__name__ and not request.module.__name__.endswith("hybrid_evening_formulas"):
            from quantagent.research import hybrid_evening_formulas as formulas

            patch.setattr(formulas, "ON_THE_EDGE", _NoneOfThem(formulas.ON_THE_EDGE))
        yield
