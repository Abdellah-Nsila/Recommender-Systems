import os
from pathlib import Path

class Settings :
    data_dir : Path = Path(os.getenv("DATA_DIR", "data"))
    port: int = int(os.getenv("PORT", "8080"))
    
def load_settings() -> Settings:
    return Settings()