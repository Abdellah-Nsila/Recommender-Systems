import pandas as pd
import ast
from recommender.config import load_settings

def _names(text: str, limit: int | None = None) -> list[str]:
    """'[{"id": 28, "name": "Action"}]' -> ["Action"]"""
    items = ast.literal_eval(text)
    names = [item["name"] for item in items]
    return names[:limit] if limit else names

def load_movies() -> pd.DataFrame:
    settings = load_settings()
    movies = settings.data_dir / settings.movies_file
    credits = settings.data_dir / settings.credits_file
    
    movies_df = pd.read_csv(movies, encoding="utf-8")
    credits_df = pd.read_csv(credits, encoding="utf-8")
    
    merged_df = pd.merge(movies_df, credits_df, left_on='id', right_on='movie_id', how='inner')
    
    # clear data for ML
    merged_df["overview"] = merged_df["overview"].fillna("")
    merged_df["genres"] = merged_df["genres"].apply(_names)
    merged_df["keywords"] = merged_df["keywords"].apply(_names)
    merged_df["crew"] = merged_df["crew"].apply(_names)
    merged_df["cast"] = merged_df["cast"].apply(lambda t: _names(t, limit=3))


    return merged_df[["id", "title", "overview", "genres", "keywords", "cast", "director",
        "vote_average", "vote_count"]]

