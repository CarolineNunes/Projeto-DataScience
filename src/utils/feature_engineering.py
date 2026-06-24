def prepare_features(df):
    df = df.copy()

    df.columns = df.columns.str.strip()

    print("Nulos por coluna:")
    print(df.isnull().sum())

    df = df.dropna(subset=[
        "Price",
        "Size",
        "Latitude",
        "Longitude"
    ])

    df = df[df["Size"] > 0]

    df["m2"] = df["Price"] / df["Size"]

    features = [
        "Latitude",
        "Longitude",
        "Size",
        "Rooms",
        "Toilets",
        "Suites",
        "Parking"
    ]

    df = df.dropna(subset=features)

    X = df[features]
    y = df["m2"]

    return X, y