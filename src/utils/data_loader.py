import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=None,
        engine="python"
    )

    return df