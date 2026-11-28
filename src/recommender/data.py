"""Data validation and cleaning pipeline for the movies dataset. The goal is to ensure that the data is in a consistent and usable format for downstream tasks, such as machine learning or analysis.
- Right input format
- Non Empty input
- Remove duplicates
- Right data types
- Reset index
"""

import ast

import pandas as pd

from recommender.config import load_settings

COLUMNS = [
    "id",
    "title",
    "overview",
    "genres",
    "keywords",
    "director",
    "cast",
    "release_date",
    "vote_average",
    "vote_count",
]


def _parse_list(text: str) -> list[dict]:
    """Turn a JSON-like string into a list of dicts. Anything invalid -> []."""
    if not isinstance(text, str) or not text.strip():
        return []

    try:
        items = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []

    if isinstance(items, list):
        return [item for item in items if isinstance(item, dict)]
    return []


def validate_and_dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce strict rules: drop rows missing critical IDs/titles and remove duplicates."""
    return (
        df.dropna(subset=["id", "title"])
        .assign(title=lambda d: d["title"].str.strip())
        .query("title != ''")
        .drop_duplicates(subset=["id"], keep="first")
        .drop_duplicates(subset=["title"], keep="first")
    )


def _extract_names(text: str, limit: int | None = None) -> list[str]:
    """Safely parses JSON-like strings into a list of names.
    '[{"id": 28, "name": "Action"}]' -> ["Action"]"""

    names = [item["name"] for item in _parse_list(text) if "name" in item]
    return names[:limit] if limit else names


def _extract_director(text: str) -> str:
    """Safely parses JSON-like strings into a list of director names."""
    for item in _parse_list(text):
        if item.get("job", "").strip() == "Director":
            return item.get("name", "")
    return ""


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Safely impute missing values and parse nested columns."""
    return df.assign(
        overview=lambda d: d["overview"].fillna("").str.strip(),
        genres=lambda d: d["genres"].apply(_extract_names),
        keywords=lambda d: d["keywords"].apply(_extract_names),
        cast=lambda d: d["cast"].apply(lambda t: _extract_names(t, limit=3)),
        director=lambda d: d["crew"].apply(_extract_director),
        release_date=lambda d: pd.to_datetime(d["release_date"], errors="coerce"),
        vote_average=lambda d: pd.to_numeric(d["vote_average"], errors="coerce").fillna(
            0.0
        ),
        vote_count=lambda d: (
            pd.to_numeric(d["vote_count"], errors="coerce").fillna(0).astype(int)
        ),
    )


def load_movies() -> pd.DataFrame:
    """Load and clean the movies dataset, returning a DataFrame with only the relevant columns."""
    settings = load_settings()
    movies = settings.data_dir / settings.movies_file
    credits = settings.data_dir / settings.credits_file

    movies_df = pd.read_csv(movies, encoding="utf-8")
    credits_df = pd.read_csv(credits, encoding="utf-8")
    credits_df = credits_df.drop(columns=["title"])

    merged_df = pd.merge(
        movies_df, credits_df, left_on="id", right_on="movie_id", how="inner"
    )
    merged_df.info()

    # clear data for ML
    before = len(merged_df)
    cleaned_df = (
        merged_df.pipe(validate_and_dedupe)
        .pipe(clean_columns)
        .reset_index(
            drop=True
        )  # Crucial: keeps row index aligned with scikit-learn matrices!
    )
    print(f"dropped {before - len(cleaned_df)} rows")  # temporary check
    return cleaned_df[COLUMNS]
