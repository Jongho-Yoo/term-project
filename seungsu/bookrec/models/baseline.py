"""Baselines: the simplest rules a real model has to beat."""
import numpy as np
import pandas as pd

from .base import Recommender


class Popularity(Recommender):
    """Predicts each book's average rating and recommends the most-rated books.

    69% of ratings are 4 or 5 stars, so "the book's average" is already a decent rating guess,
    and "what everybody reads" is a decent list. Real models are compared against these two.
    """

    def fit(self, train: pd.DataFrame) -> "Popularity":
        self.global_mean_ = float(train["rating"].mean())
        self.book_mean_ = train.groupby("book_id")["rating"].mean().to_dict()
        counts = train["book_id"].value_counts()
        self.item_ids_ = counts.index.to_numpy()                    # most rated first
        self.item_pos_ = {b: i for i, b in enumerate(self.item_ids_)}
        self.counts_ = counts.to_numpy(dtype=np.float64)
        self._remember_history(train)
        return self

    def predict(self, user_id: int, book_id: int) -> float:
        return float(self.book_mean_.get(book_id, self.global_mean_))

    def book_scores(self, liked_book_ids) -> np.ndarray:
        return self.counts_          # same score for every reader: the number of ratings
