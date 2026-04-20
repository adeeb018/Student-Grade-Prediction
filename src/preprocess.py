import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess(df, target='G3'):
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop(target, axis=1)
    y = df[target]

    return X, y