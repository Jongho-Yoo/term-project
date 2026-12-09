"""Evaluate every model and ensemble on Goodbooks-10k and save the tables to results/.

Usage
    python evaluate.py                 # validation set: single models, hybrids, 3-model ensembles
    python evaluate.py --split test    # test set (use once, after choosing settings on validation)
    python evaluate.py --extra         # + read-only evaluation (Appendix B.2 / B.3 of the report)
    python evaluate.py --cold          # cold-start scenario (new books with only 5 ratings)

Speed-up: each base model's predictions and top-200 lists are computed once and cached;
every ensemble is then built from those caches with the same fusion rule as models.Ensemble,
so trying 66 weight combinations takes seconds instead of hours.
"""
import argparse
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from bookrec.data import download, load_ratings, load_books, split_by_user, cold_start_split
from bookrec.metrics import (rmse, mae, sample_ratings, relevant_books, sample_users, topk_metrics,
                             read_only_candidates, read_only_metrics)
from bookrec.models import Popularity, ItemKNN, MatrixFactorization, ContentBased, fuse_rankings

OUT = Path(__file__).resolve().parent / "results"
POOL = 200


def fit_models(train, books):
    models = {"Popularity": Popularity(), "ItemKNN": ItemKNN(), "MF": MatrixFactorization(),
              "Content": ContentBased(books)}
    for name, m in models.items():
        t = time.time()
        m.fit(train)
        print(f"  fit {name:10s} {time.time() - t:5.0f}s", flush=True)
    return models


def cache_outputs(models, rating_rows, users):
    """Predictions on the rating sample and top-POOL lists for the sampled users, per model."""
    preds, lists = {}, {}
    for name, m in models.items():
        t = time.time()
        preds[name] = np.array([m.predict(u, b) for u, b in zip(rating_rows["user_id"], rating_rows["book_id"])])
        lists[name] = {u: m.recommend(int(u), POOL) for u in users}
        print(f"  cache {name:10s} {time.time() - t:5.0f}s", flush=True)
    return preds, lists


def score_combo(weights, preds, lists, y, relevant, users):
    """RMSE/MAE/P@K/R@K of a weighted ensemble {model name: weight}, computed from the caches."""
    names = [n for n, w in weights.items() if w > 0]
    total = sum(weights[n] for n in names)
    p = sum(weights[n] / total * preds[n] for n in names)
    recs = {u: fuse_rankings([lists[n][u] for n in names], [weights[n] for n in names], 10) for u in users}
    return {"RMSE": rmse(y, p), "MAE": mae(y, p), **topk_metrics(recs, relevant)}


def evaluate_split(train, test, books, tag, extra=False):
    rows = sample_ratings(test)
    relevant = relevant_books(test)
    users = sample_users(relevant)
    print(f"[{tag}] {len(rows)} ratings, {len(users)} users", flush=True)
    models = fit_models(train, books)
    preds, lists = cache_outputs(models, rows, users)
    y = rows["rating"].to_numpy()
    rel = {u: relevant[u] for u in users}

    configs = {
        "Popularity (baseline)": {"Popularity": 1},
        "ItemKNN": {"ItemKNN": 1},
        "Matrix Factorization": {"MF": 1},
        "Content-based": {"Content": 1},
        "Hybrid (KNN + Content, a=0.9)": {"ItemKNN": 0.9, "Content": 0.1},
        "Hybrid (MF + Content, a=0.9)": {"MF": 0.9, "Content": 0.1},
        "Ensemble (KNN + MF + Content, 1/3 each)": {"ItemKNN": 1, "MF": 1, "Content": 1},
    }
    table = pd.DataFrame({name: score_combo(w, preds, lists, y, rel, users) for name, w in configs.items()}).T

    # 3-model ensemble: every weight combination in steps of 0.1 (weights sum to 1)
    grid = []
    for a, b in product(np.round(np.arange(0, 1.01, 0.1), 1), repeat=2):
        c = round(1 - a - b, 1)
        if c < 0:
            continue
        w = {"ItemKNN": a, "MF": b, "Content": c}
        grid.append({"w_knn": a, "w_mf": b, "w_content": c, **score_combo(w, preds, lists, y, rel, users)})
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / f"ensemble_grid_{tag}.csv", index=False)
    # Weights are chosen on validation. On test (or cold start) we reuse the validation choice,
    # because picking the best weights on the test set itself would make the test score look better than it is.
    chooser = grid
    val_grid = OUT / "ensemble_grid_val.csv"
    if tag != "val" and val_grid.exists():
        chooser = pd.read_csv(val_grid)
    keys = ["w_knn", "w_mf", "w_content"]
    for label, idx in [("best RMSE", chooser["RMSE"].idxmin()), ("best P@10", chooser["P@10"].idxmax())]:
        w = chooser.loc[idx, keys]
        best = grid[(grid[keys] - w.to_numpy()).abs().sum(axis=1) < 1e-9].iloc[0]
        name = f"Ensemble {label} on val ({w.w_knn:.1f}/{w.w_mf:.1f}/{w.w_content:.1f})"
        table.loc[name] = best[["RMSE", "MAE", "P@5", "R@5", "P@10", "R@10"]]
    table = table.astype(float).round(4)
    table.to_csv(OUT / f"results_{tag}.csv")
    print(table.to_string(), flush=True)

    if extra:
        cands = read_only_candidates(train, test, users)
        out = {}
        for name in ["Popularity", "ItemKNN", "MF", "Content"]:
            m = models[name]
            out[(name, "predicted stars")] = read_only_metrics(
                cands, lambda u, b, m=m: [m.predict(u, x) for x in b])
            if name != "Popularity":
                out[(name, "similarity to liked books")] = read_only_metrics(cands, m.rank_scores)
        rng = np.random.default_rng(0)
        out[("Random", "-")] = read_only_metrics(cands, lambda u, b: rng.random(len(b)))
        extra_table = pd.DataFrame(out).T.round(4)
        extra_table.index.names = ["model", "ranking rule"]
        extra_table.to_csv(OUT / f"read_only_{tag}.csv")
        print(f"\nread-only evaluation ({len(cands)} users)\n{extra_table.to_string()}", flush=True)
    return table


def plot(table, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = table.loc[[i for i in table.index if "best P@10" not in i and "1/3 each" not in i]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    names = [n.split(" (")[0] if "Hybrid" not in n else n.replace(", a=0.9", "") for n in t.index]
    for axis, col, better in [(ax[0], "RMSE", "lower is better"), (ax[1], "P@10", "higher is better")]:
        colors = ["#9aa5b1"] * len(t)
        best = t[col].idxmin() if col == "RMSE" else t[col].idxmax()
        colors[list(t.index).index(best)] = "#2f6fdb"
        axis.barh(names, t[col], color=colors)
        axis.invert_yaxis()
        axis.set_title(f"{col} ({better})")
        for i, v in enumerate(t[col]):
            axis.text(v, i, f" {v:.3f}", va="center", fontsize=9)
        if col == "RMSE":
            axis.set_xlim(0.7, max(t[col]) * 1.06)
        else:
            axis.set_xlim(0, max(t[col]) * 1.2)
    ax[1].set_yticklabels([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--extra", action="store_true", help="also run the read-only evaluation")
    ap.add_argument("--cold", action="store_true", help="run the cold-start scenario instead")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    download()
    ratings, books = load_ratings(), load_books()
    if args.cold:
        train, test = cold_start_split(ratings)
        table = evaluate_split(train, test, books, "cold_start")
        plot(table, OUT / "results_cold_start.png", "Cold start: 500 books with only 5 ratings in train")
        return
    train, val, test = split_by_user(ratings)
    data = val if args.split == "val" else test
    table = evaluate_split(train, data, books, args.split, extra=args.extra)
    plot(table, OUT / f"results_{args.split}.png", f"{args.split} set")


if __name__ == "__main__":
    main()
