"""Named Multipole settings shared by LongBench/pred_longbench.py and benchmark/benchmark_e2e.py.

    full                     dense attention (use_centroids=False)
    mpattn@<budget>          Multipole Attention: centroid lookup + centroid replacement (use_replacement=True)
    sqattn@<budget>          the lookup only, no replacement (Squeezed Attention's selection)
    mpattn+var@<budget>      mpattn with the variance term in the lookup ranking (centroid_variance='lookup')
    sqattn+var@<budget>      sqattn with the variance term in the lookup ranking
    mpattn+varmass@<budget>  mpattn with the variance term in the ranking and the replacement weight
                             (centroid_variance='lookup+replacement')

``<budget>`` is LongBench/pred.py's ``--percentiles_lst`` (keys read from the clustered part of the prompt).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

KINDS = {  # kind -> (use_replacement, centroid_variance)
    'mpattn': (True, 'none'),
    'sqattn': (False, 'none'),
    'mpattn+var': (True, 'lookup'),
    'sqattn+var': (False, 'lookup'),
    'mpattn+varmass': (True, 'lookup+replacement'),
}


@dataclass(frozen=True)
class Setting:
    name: str
    use_centroids: bool
    use_replacement: bool = False
    centroid_variance: str = 'none'
    budget: float = 0.0

    @classmethod
    def parse(cls, name: str) -> Setting:
        if name == 'full':
            return cls(name, False)
        kind, _, budget = name.partition('@')
        if kind not in KINDS or not budget:
            raise ValueError(f'unknown setting {name!r}')
        replacement, variance = KINDS[kind]
        return cls(name, True, replacement, variance, float(budget))

    def options(self) -> dict[str, Any]:
        """The config options of this setting (multipoleattention.models.load_model)."""
        return {'use_centroids': self.use_centroids, 'use_replacement': self.use_replacement,
                'centroid_variance': self.centroid_variance,
                'percentiles_lst': [self.budget] if self.use_centroids else []}  # fmt: skip
