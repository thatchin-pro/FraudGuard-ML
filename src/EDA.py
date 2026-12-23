import matplotlib.pyplot as plt
import pandas as pd

# EDA
def visualization(df):
    df["label"].hist()
    plt.xlabel("Label_target")

    # plt.scatter(df["paymentMethodAgeDays"],df["label"])
    # plt.xlabel("paymentMethodAgeDays")
    # plt.ylabel("label")
    # plt.title("scatter plot")
    plt.show()