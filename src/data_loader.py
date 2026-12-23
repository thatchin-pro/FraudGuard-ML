import pandas as pd


def load_data():
    # load dataset
    df = pd.read_csv("data/payment_fraud.csv")

    print(df.head())
    # print(df.describe())

    # seperate X and y
    X = df.drop("label",axis=1)
    y = df["label"]

    return X,y,df