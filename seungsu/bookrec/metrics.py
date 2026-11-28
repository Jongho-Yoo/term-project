"""Evaluation metrics.

Main evaluation (whole catalog)
- RMSE / MAE: predicted vs. real stars on hidden ratings
- Precision@K / Recall@K: recommend K unread books; a hidden book rated >= 4 counts as a hit

Extra evaluation (added after the ML term project presentation, Appendix B of the report)
- read_only_precision: rank only the books the reader actually read (hidden ones) and check the top K.
  Unlike the main evaluation, a good book the reader never read cannot count as a miss.
- user_normalized_ndcg: same candidates, but each rating is compared with the reader's own
  average (z-score from train), so a 5 from a harsh rater counts more than a 5 from a generous one.
"""
import numpy as np
import pandas as pd

SEED = 42


def rmse(y_true, y_pred) -> float:
    d = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.sqrt(np.mean(d ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def sample_ratings(test: pd.DataFrame, n: int = 50_000, seed: int = SEED) -> pd.DataFrame:
    """Fixed random sample of hidden ratings, so every model is scored on the same rows."""
    return test.sample(n, random_state=seed) if len(test) > n else test


def relevant_books(test: pd.DataFrame, threshold: float = 4.0) -> dict:
    """{user_id: set of hidden books rated >= threshold}. Users without one are left out."""
    rel = test[test["rating"] >= threshold]
    return rel.groupby("user_id")["book_id"].apply(set).to_dict()


def sample_users(relevant: dict, n: int = 2_000, seed: int = SEED) -> np.ndarray:
    """Fixed random sample of users, so every model is scored on the same people."""
    users = np.array(sorted(relevant))
    if len(users) > n:
        users = np.random.default_rng(seed).choice(users, n, replace=False)
    return users


def topk_metrics(rec_lists: dict, relevant: dict, ks=(5, 10)) -> dict:
    """Precision@K and Recall@K averaged over users. rec_lists: {user_id: ranked list of book_ids}."""
    out = {}
    for k in ks:
        p, r = [], []
        for u, recs in rec_lists.items():
            hits = len(set(recs[:k]) & relevant[u])
            p.append(hits / k)
            r.append(hits / len(relevant[u]))
        out[f"P@{k}"], out[f"R@{k}"] = float(np.mean(p)), float(np.mean(r))
    return out


# ── Extra evaluation: ranking only the books the reader actually read ────────
def read_only_candidates(train: pd.DataFrame, test: pd.DataFrame, users, min_books: int = 10):
    """For each user: their hidden books, the raw ratings and z-scored ratings (train mean/std).

    Users with fewer than min_books hidden books, or whose train ratings are all equal (std 0), are skipped.
    """
    stats = train.groupby("user_id")["rating"].agg(["mean", "std"])
    out = {}
    for u, g in test[test["user_id"].isin(users)].groupby("user_id"):
        if len(g) < min_books or not stats.loc[u, "std"] > 0:
            continue
        r = g["rating"].to_numpy(float)
        z = (r - stats.loc[u, "mean"]) / stats.loc[u, "std"]
        out[u] = (g["book_id"].to_numpy(), r, z)
    return out


def read_only_metrics(candidates: dict, score_fn, k: int = 5) -> dict:
    """P@k (relevant = rating >= 4) and nDCG@k (gain = max(z, 0)) when each user's candidates
    are ordered by score_fn(user_id, book_ids) (higher first)."""
    disc = 1 / np.log2(np.arange(2, k + 2))          # DCG discount for ranks 1..k
    prec, ndcg = [], []
    for u, (books, ratings, z) in candidates.items():
        order = np.argsort(-np.asarray(score_fn(u, books), float), kind="stable")[:k]
        prec.append(np.mean(ratings[order] >= 4))
        gain = np.maximum(z, 0)
        ideal = np.sort(gain)[::-1][:k]
        if ideal.sum() > 0:
            ndcg.append((gain[order] * disc[:len(order)]).sum() / (ideal * disc[:len(ideal)]).sum())
    return {f"P@{k} (read books)": float(np.mean(prec)),
            f"nDCG@{k} (user-normalized)": float(np.mean(ndcg))}
