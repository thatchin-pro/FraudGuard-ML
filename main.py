import pandas as pd
import matplotlib.pyplot as plt

from src.data_loader import load_data
from src.EDA import visualization
from src.preprocessing import preprocessor
from src.model_Training import Allmodel
from src.evaluation import modelEvaluation

from sklearn.model_selection import train_test_split

X,y,df = load_data()

visualization(df)


preprocessing = preprocessor()

# split train and test
X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = Allmodel(X_train,y_train)

results = modelEvaluation(X_test,y_test,models)

results_df = pd.DataFrame(results)

print(results_df)