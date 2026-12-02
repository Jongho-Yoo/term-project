"""Weighted ensemble of already-fitted models (two models = the classic CF + content hybrid).

- predict: weighted average of the models' predicted ratings
- recommend: each model ranks its top `pool` books, and a book gets Σ weight / rank over the models
  (weighted reciprocal-rank fusion). Ranks are used instead of raw scores because every model's
  scores live on a different scale (similarity sums vs. counts vs. cosines).

The ensemble never refits its members: they are passed in already tuned and fitted, so trying
different weights is cheap and cannot change the members' settings.
"""
from collections import defaultdict

import numpy as np

from .base import Recommender


def fuse_rankings(rankings, weights, k: int) -> list[int]:
    """Weighted reciprocal-rank fusion of several ranked lists of book_ids."""
    score = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        if w == 0:
            continue
        for rank, book in enumerate(ranking, start=1):
            score[book] += w / rank
    # sorted is stable, so equal scores keep the order in which books were first seen
    return [b for b, _ in sorted(score.items(), key=lambda x: -x[1])][:k]


class Ensemble(Recommender):
    def __init__(self, models, weights, pool: int = 200):
        """
        models: list of fitted Recommenders (e.g. [ItemKNN, MF, ContentBased])
        weights: one weight per model; normalized to sum to 1
        pool: how many top books each model contributes to the fusion
        """
        w = np.asarray(weights, dtype=float)
        self.models, self.weights, self.pool = list(models), w / w.sum(), pool

    def fit(self, train=None) -> "Ensemble":
        return self                     # members are already fitted (see module docstring)

    def predict(self, user_id: int, book_id: int) -> float:
        return float(sum(w * m.predict(user_id, book_id) for m, w in zip(self.models, self.weights)))

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        lists = [m.recommend(user_id, self.pool) if w > 0 else [] for m, w in zip(self.models, self.weights)]
        return fuse_rankings(lists, self.weights, k)

    def recommend_from_books(self, liked_book_ids, k: int = 10) -> list[int]:
        lists = [m.recommend_from_books(liked_book_ids, self.pool) if w > 0 else []
                 for m, w in zip(self.models, self.weights)]
        return fuse_rankings(lists, self.weights, k)


def Hybrid(cf_model, content_model, alpha: float = 0.9, pool: int = 200) -> Ensemble:
    """The two-model hybrid: alpha × collaborative filtering + (1 − alpha) × content."""
    return Ensemble([cf_model, content_model], [alpha, 1 - alpha], pool)
