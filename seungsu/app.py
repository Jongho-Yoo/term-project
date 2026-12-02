"""Web demo: pick books you liked and get recommendations.

Usage
    python app.py            # ItemKNN, Content-based and their Hybrid (starts in about 30 seconds)
    python app.py --mf       # also Matrix Factorization and the 3-model ensemble (about 2 more minutes)

Models are trained once on all ratings and saved to cache/, so the next start is fast.
"""
import argparse
import pickle
from pathlib import Path

import gradio as gr
import pandas as pd

from bookrec.data import download, load_ratings, load_books
from bookrec.models import ItemKNN, MatrixFactorization, ContentBased, Ensemble, Hybrid

CACHE = Path(__file__).resolve().parent / "cache"


def build_models(use_mf: bool):
    """Train (or load from cache) the models on every rating."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / ("models_mf.pkl" if use_mf else "models.pkl")
    if path.exists():
        # the cached models are about 300 MB, so loading takes a while; say so instead of looking frozen
        print(f"loading trained models from {path.name} (about 300 MB, may take up to a minute) ...", flush=True)
        with open(path, "rb") as f:
            return pickle.load(f)
    download()
    ratings, books = load_ratings(), load_books()
    print("training ItemKNN and Content-based ...")
    knn, content = ItemKNN().fit(ratings), ContentBased(books).fit(ratings)
    models = {"Hybrid (ItemKNN + Content)": Hybrid(knn, content, alpha=0.9),
              "ItemKNN": knn, "Content-based": content}
    if use_mf:
        print("training Matrix Factorization ...")
        mf = MatrixFactorization().fit(ratings)
        models["Matrix Factorization"] = mf
        models["Ensemble (KNN + MF + Content)"] = Ensemble([knn, mf, content], [0.8, 0.1, 0.1])
    with open(path, "wb") as f:
        pickle.dump((models, books), f)
    return models, books


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mf", action="store_true", help="also load Matrix Factorization")
    # default None: Gradio tries 7860 and moves on to the next free port if it is busy
    ap.add_argument("--port", type=int, default=None, help="port for the web demo (default: first free port from 7860)")
    args = ap.parse_args()

    print("starting the demo ...", flush=True)
    models, books = build_models(args.mf)
    label = {r.book_id: f"{r.title} - {r.authors}" for r in books.itertuples()}
    book_of = {v: k for k, v in label.items()}
    info = books.set_index("book_id")

    def recommend(chosen, model_name, k):
        if not chosen:
            return pd.DataFrame(columns=["#", "Title", "Authors"]), []
        liked = [book_of[c] for c in chosen]
        recs = models[model_name].recommend_from_books(liked, int(k))
        table = pd.DataFrame({"#": range(1, len(recs) + 1),
                              "Title": [info.loc[b, "title"] for b in recs],
                              "Authors": [info.loc[b, "authors"] for b in recs]})
        covers = [(info.loc[b, "image_url"], info.loc[b, "title"]) for b in recs]
        return table, covers

    with gr.Blocks(title="Book Recommender") as demo:
        gr.Markdown("## Book Recommender (Goodbooks-10k)\n"
                    "Pick a few books you liked, choose a model, and get books to read next.")
        with gr.Row():
            with gr.Column(scale=2):
                chosen = gr.Dropdown(choices=sorted(label.values()), multiselect=True,
                                     label="Books you liked (type to search)")
                model_name = gr.Radio(list(models), value=list(models)[0], label="Model")
                k = gr.Slider(5, 20, value=10, step=1, label="Number of recommendations")
                button = gr.Button("Recommend", variant="primary")
            with gr.Column(scale=3):
                table = gr.Dataframe(label="Recommendations", wrap=True)
        covers = gr.Gallery(label="Covers", columns=10, height=260)
        button.click(recommend, [chosen, model_name, k], [table, covers])
    demo.launch(server_port=args.port)


if __name__ == "__main__":
    main()
