from pathlib import Path
import numpy as np
import pandas as pd


def table() -> None:
    table = pd.DataFrame({'Yes': [50, 21], 'No': [131, 2]})
    print(table)

