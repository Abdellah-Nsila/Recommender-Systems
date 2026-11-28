import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _build_soup(row: pd.Series) -> str:

    weighted_parts = (
        row["genres"] * 2 + row["keywords"] + row["cast"] + [row["director"]] * 3
    )
    tokens = [part.replace(" ", "") for part in weighted_parts]
    return " ".join(tokens) + " " + row["overview"]


class ContentBasedModel:
    def __init__(self):
        self.similarity = None
        self.titles: pd.Series | None = None

    def fit(self, movies: pd.DataFrame) -> "ContentBasedModel":
        """Fit the model to the provided movies DataFrame."""
        # Build the soup for each movie
        soup = movies.apply(_build_soup, axis=1)
        # Create a CountVectorizer to convert the soup into a matrix of token counts
        vectorizer = TfidfVectorizer(stop_words="english")
        # Fit the vectorizer to the soup and transform it into a matrix
        matrix = vectorizer.fit_transform(soup)  # shape: (4803, n_words)
        # Compute the cosine similarity between all pairs of movies
        self.similarity = cosine_similarity(matrix)  # shape: (4803, 4803)
        # Store the titles for later use in recommendations
        self.titles = movies["title"].reset_index(drop=True)
        return self
    
    def recommend(self, title: str, n_recommendations: int = 5) -> pd.DataFrame:
        matches = self.titles[self.titles.str.lower() == title.lower()]
        if matches.empty:
            raise KeyError(f"Movie not found: {title}")
        idx = matches.index[0]
        scores = list(enumerate(self.similarity[idx]))
        scores.sort(key=lambda pair: pair[1], reverse=True)
        top = [i for i, _ in scores[1 : n_recommendations + 1]]  # skip [0]: the movie itself
        return self.titles.iloc[top].tolist()
         
