"""Common interface for every recommender in this package."""
import numpy as np
import pandas as pd


class Recommender:
    """Every model implements fit / predict / book_scores; recommend and the rest are shared.

    - fit(train): learn from a ratings DataFrame (user_id, book_id, rating)
    - predict(user_id, book_id): predicted rating (1~5); never raises for unseen users/books
    - book_scores(liked_book_ids): one ranking score per book in self.item_ids_,
      computed from a list of books the reader liked (sum of similarities to those books)

    Because the score only needs a list of liked books, the same model can recommend for
    a user in the training data (recommend) and for a brand-new reader (recommend_from_books),
    which is what the demo app uses.
    """
    like_threshold = 4.0

    def fit(self, train: pd.DataFrame) -> "Recommender":
        raise NotImplementedError

    def predict(self, user_id: int, book_id: int) -> float:
        raise NotImplementedError

    def book_scores(self, liked_book_ids) -> np.ndarray:
        raise NotImplementedError

    # ── shared helpers ────────────────────────────────────────────
    def _remember_history(self, train: pd.DataFrame):
        """Store each user's rated books and liked books (rating >= like_threshold) for recommend()."""
        self.history_ = train.groupby("user_id")["book_id"].apply(np.array).to_dict()
        liked = train[train["rating"] >= self.like_threshold]
        self.liked_books_ = liked.groupby("user_id")["book_id"].apply(np.array).to_dict()
        self.popularity_ = train["book_id"].value_counts()      # books sorted by number of ratings

    def _top_k(self, scores: np.ndarray, exclude, k: int) -> list[int]:
        """book_ids of the k highest scores, skipping the book_ids in exclude."""
        scores = scores.astype(np.float64).copy()
        pos = self.item_pos_
        idx = [pos[b] for b in exclude if b in pos]
        scores[idx] = -np.inf
        k = min(k, int(np.isfinite(scores).sum()))
        if k <= 0:
            return []
        # np.argpartition: moves the k largest values to the front without sorting everything
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return self.item_ids_[top].tolist()

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        """Top-k unread books for a user in the training data (popular books for unknown users)."""
        seen = self.history_.get(user_id)
        if seen is None:
            return self.popularity_.index[:k].tolist()
        liked = self.liked_books_.get(user_id, seen)   # no liked book → use every rated book
        return self._top_k(self.book_scores(liked), seen, k)

    def recommend_from_books(self, liked_book_ids, k: int = 10) -> list[int]:
        """Top-k books for a new reader who only tells us which books they liked."""
        liked = [b for b in liked_book_ids if b in self.item_pos_]
        if not liked:
            return [b for b in self.popularity_.index if b not in set(liked_book_ids)][:k]
        return self._top_k(self.book_scores(liked), liked_book_ids, k)

    def rank_scores(self, user_id: int, book_ids) -> np.ndarray:
        """Ranking score of the given books for a training user (used by the read-only evaluation)."""
        liked = self.liked_books_.get(user_id, self.history_.get(user_id, []))
        scores = self.book_scores(liked)
        return np.array([scores[self.item_pos_[b]] if b in self.item_pos_ else -np.inf
                         for b in book_ids])
