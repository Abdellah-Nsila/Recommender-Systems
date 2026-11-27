import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

class Settings :
    data_dir : Path = Path(os.getenv("DATA_DIR", ROOT / "data" / "raw"))
    movies_file: str = "tmdb_5000_movies.csv"
    credits_file: str = "tmdb_5000_credits.csv"
    port: int = int(os.getenv("PORT", "8080"))
    default_n: int = 5
    
def load_settings() -> Settings:
    return Settings()