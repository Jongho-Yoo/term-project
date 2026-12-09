"""Loading, cleaning and splitting the Goodbooks-10k data.

Functions
- download(data_dir): downloads the four CSV files from the Goodbooks-10k GitHub repo if they are missing
- load_ratings(data_dir): user_id, book_id, rating (duplicates removed)
- load_books(data_dir): book_id, title, authors, image_url, tags (cleaned tag list)
- split_by_user(ratings): per-user 80/10/10 train/val/test split
- cold_start_split(ratings): new-book scenario (chosen books keep only a few ratings in train)
"""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
FILES = ["ratings.csv", "books.csv", "book_tags.csv", "tags.csv"]
SEED = 42


def download(data_dir=DATA_DIR):
    """Download the CSV files into data_dir (skips files that already exist)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = data_dir / name
        if not path.exists():
            print(f"downloading {name} ...")
            # urllib.request.urlretrieve(url, filename): saves the file at url to filename
            urlretrieve(BASE_URL + name, path)


def load_ratings(data_dir=DATA_DIR) -> pd.DataFrame:
    """Ratings as (user_id, book_id, rating). A user can rate the same book twice in the raw file; keep one."""
    df = pd.read_csv(Path(data_dir) / "ratings.csv", usecols=["user_id", "book_id", "rating"])
    return df.drop_duplicates(["user_id", "book_id"]).reset_index(drop=True)


# ── Tag cleaning ───────────────────────────────────────────────────
# Goodreads tags are "shelves" that readers make for themselves. Many of them say something
# about the reader ("to-read", "owned", "2016-reads") rather than about the book.
# Such tags would make every book look similar, so they are removed before TF-IDF.
SHELF_WORDS = ("to-read", "currently-reading", "favorite", "favourite", "owned", "own",
               "kindle", "ebook", "e-book", "audio", "library", "wish", "tbr", "default",
               "re-read", "reread", "dnf", "did-not-finish", "unfinished", "abandoned",
               "borrowed", "book-club", "my-books", "books-i-have", "to-buy", "audible",
               "shelf", "bookshelf", "physical", "i-own", "have-read", "read-again",
               "maybe", "bookclub", "didn-t-finish", "paperback", "hardcover")
# Regular expression for numeric tags: years ("2015", "2016-reads", "read-in-2014") and stars ("5-stars")
NUMERIC_TAG = r"(read-in-)?\d+(-?(reads?|books?|stars?))?|reads?-\d+"


def _is_shelf_tag(tag: str) -> bool:
    return any(w in tag for w in SHELF_WORDS) or tag in {"read", "reading", "books", "book",
                                                           "novels", "novel", "have", "faves", "fave"}


def load_books(data_dir=DATA_DIR, max_tags: int = 30) -> pd.DataFrame:
    """Book metadata with a cleaned tag list (most used first, at most max_tags per book)."""
    data_dir = Path(data_dir)
    books = pd.read_csv(data_dir / "books.csv",
                        usecols=["book_id", "goodreads_book_id", "title", "authors", "image_url"])
    tags = pd.read_csv(data_dir / "tags.csv")
    book_tags = pd.read_csv(data_dir / "book_tags.csv")

    # book_tags.csv identifies books by goodreads_book_id, so join through books.csv to get book_id
    bt = (book_tags.merge(tags, on="tag_id")
                   .merge(books[["book_id", "goodreads_book_id"]], on="goodreads_book_id"))
    bt = bt[bt["count"] > 0]
    keep = ~bt["tag_name"].map(_is_shelf_tag)
    # str.fullmatch(pattern): True only when the whole tag matches the pattern
    keep &= ~bt["tag_name"].str.fullmatch(NUMERIC_TAG)
    bt = bt[keep].sort_values(["book_id", "count"], ascending=[True, False])
    # groupby(...).head(n): first n rows of each group = the n most used tags of each book
    bt = bt.groupby("book_id").head(max_tags)

    tag_lists = bt.groupby("book_id")["tag_name"].apply(list)
    books["tags"] = books["book_id"].map(tag_lists).apply(lambda x: x if isinstance(x, list) else [])
    return books.drop(columns="goodreads_book_id").reset_index(drop=True)


# ── Splits ─────────────────────────────────────────────────────────
def split_by_user(ratings: pd.DataFrame, val_ratio=0.1, test_ratio=0.1, seed: int = SEED):
    """Per-user split: each user's ratings are shuffled, then 10% go to val and 10% to test.

    Splitting per user (not over all rows at random) guarantees that every user keeps most of
    their history in train, so collaborative models always have something to learn from.
    Users with fewer than 5 ratings stay entirely in train.
    """
    rng = np.random.default_rng(seed)
    # random order of all rows, then a stable sort by user keeps that random order inside each user
    order = rng.permutation(len(ratings))
    df = ratings.iloc[order]
    df = df.iloc[np.argsort(df["user_id"].to_numpy(), kind="stable")].reset_index(drop=True)

    g = df.groupby("user_id")["book_id"]
    pos = g.cumcount().to_numpy()            # 0, 1, 2, ... inside each user
    n = g.transform("size").to_numpy()       # number of ratings of that row's user
    n_test = np.maximum(1, np.round(n * test_ratio))
    n_val = np.maximum(1, np.round(n * val_ratio))
    big_enough = n >= 5

    is_test = big_enough & (pos < n_test)
    is_val = big_enough & (pos >= n_test) & (pos < n_test + n_val)
    is_train = ~(is_test | is_val)
    return (df[is_train].reset_index(drop=True), df[is_val].reset_index(drop=True),
            df[is_test].reset_index(drop=True))


def cold_start_split(ratings: pd.DataFrame, n_books: int = 500, keep: int = 5,
                     min_ratings: int = 100, seed: int = SEED):
    """New-book scenario: n_books popular books keep only `keep` ratings in train, the rest go to test.

    Books with at least min_ratings ratings are used so that enough hidden ratings remain to evaluate.
    """
    rng = np.random.default_rng(seed)
    counts = ratings["book_id"].value_counts()
    candidates = np.sort(counts[counts >= min_ratings].index.to_numpy())
    cold = rng.choice(candidates, size=min(n_books, len(candidates)), replace=False)

    is_cold = ratings["book_id"].isin(cold).to_numpy()
    cold_rows = ratings[is_cold].sample(frac=1.0, random_state=seed)
    kept = cold_rows.groupby("book_id").head(keep).index          # `keep` random ratings per cold book
    test = cold_rows.drop(index=kept)
    train = ratings.drop(index=test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)
