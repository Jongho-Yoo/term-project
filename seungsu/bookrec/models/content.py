"""Content-based filtering: books are similar when their tags, authors and titles are similar.

It never looks at other readers' ratings to compare books, so it can also handle new books
that have almost no ratings yet (cold start), where ItemKNN and MF fail.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .base import Recommender


class ContentBased(Recommender):
    def __init__(self, books: pd.DataFrame, w_tags: float = 1.0, w_authors: float = 1.0,
                 w_title: float = 0.8, min_df: int = 2, max_df: float = 0.8,
                 like_threshold: float = 4.0):
        """
        books: output of data.load_books() (book_id, title, authors, tags)
        w_tags, w_authors, w_title: how much each field counts in the similarity
            (tuned in the ML term project: giving authors and titles more weight helped most)
        min_df, max_df: drop words that appear in fewer than min_df books or in more than max_df of all books
        """
        self.books = books.reset_index(drop=True)
        self.weights = {"tags": w_tags, "authors": w_authors, "title": w_title}
        self.min_df, self.max_df = min_df, max_df
        self.like_threshold = like_threshold

    def _field_text(self, field: str) -> pd.Series:
        """One text per book for each field. Multi-word tags and names are kept as one token."""
        if field == "tags":
            return self.books["tags"].apply(lambda ts: " ".join(t.replace("-", "_") for t in ts))
        if field == "authors":
            # "J.K. Rowling, Mary GrandPré" → "jk_rowling mary_grandpré": an author is one token,
            # so two books share an author token only when they share the author
            return self.books["authors"].fillna("").apply(
                lambda a: " ".join(n.strip().lower().replace(".", "").replace(" ", "_")
                                   for n in a.split(",")))
        return self.books["title"].fillna("")

    def fit(self, train: pd.DataFrame) -> "ContentBased":
        # ── 1. one TF-IDF matrix per field ───────────────────────────
        # TfidfVectorizer turns texts into vectors where a word weighs more when it is frequent in this
        # book but rare across books. Each row is scaled to length 1, so a dot product = cosine similarity.
        # token_pattern \S+ keeps tokens such as "science_fiction" or "jk_rowling" whole.
        blocks = []
        for field, w in self.weights.items():
            vec = TfidfVectorizer(token_pattern=r"\S+", min_df=self.min_df, max_df=self.max_df,
                                  stop_words="english" if field == "title" else None)
            X = vec.fit_transform(self._field_text(field))
            # Multiplying a block by √w makes its share of the dot product w × (cosine of that field)
            blocks.append(np.sqrt(w) * X)
        # scipy.sparse.hstack: put the blocks side by side → one sparse vector per book
        self.X_ = sp.hstack(blocks, format="csr")
        # Divide by the total weight so that a book compared with itself scores 1
        self.X_ = self.X_ / np.sqrt(sum(self.weights.values()))

        self.item_ids_ = self.books["book_id"].to_numpy()
        self.item_pos_ = {b: i for i, b in enumerate(self.item_ids_)}

        # ── 2. reader histories for predict / recommend ───────────────
        self.global_mean_ = float(train["rating"].mean())
        self.user_ratings_ = {u: (g["book_id"].to_numpy(), g["rating"].to_numpy(dtype=float))
                              for u, g in train.groupby("user_id")}
        self._remember_history(train)
        return self

    def _sims(self, book_ids) -> np.ndarray:
        """Similarity of the given books (rows) to every book (columns)."""
        idx = [self.item_pos_[b] for b in book_ids if b in self.item_pos_]
        # linear_kernel(A, B) = A · Bᵀ: all dot products at once; equal to cosine similarity here
        return linear_kernel(self.X_[idx], self.X_)

    def predict(self, user_id: int, book_id: int) -> float:
        """Similarity-weighted average of the reader's own ratings."""
        if user_id not in self.user_ratings_ or book_id not in self.item_pos_:
            return self.global_mean_
        books, ratings = self.user_ratings_[user_id]
        known = np.array([b in self.item_pos_ for b in books])
        books, ratings = books[known], ratings[known]
        sims = linear_kernel(self.X_[self.item_pos_[book_id]],
                             self.X_[[self.item_pos_[b] for b in books]])[0]
        mask = sims > 0
        if not mask.any():
            return self.global_mean_
        return float(np.clip(np.dot(sims[mask], ratings[mask]) / sims[mask].sum(), 1.0, 5.0))

    def book_scores(self, liked_book_ids) -> np.ndarray:
        """score(i) = Σ cos(i, j) over the liked books j (same ranking rule as ItemKNN and MF)."""
        liked = [b for b in liked_book_ids if b in self.item_pos_]
        if not liked:
            return np.zeros(len(self.item_ids_))
        return self._sims(liked).sum(axis=0)
