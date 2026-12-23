from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


# numeric and categorical variable
NumericColumns = ["accountAgeDays","numItems","localTime","paymentMethodAgeDays","isWeekend",]
CategoricalColumns = ["paymentMethod","Category"]


def preprocessor():
    # Numeric Preprocessing
    NumericPreprocessing = Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical Preprocessing
    CategoricalPreprocessing= Pipeline(steps=[
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("encoder",OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # combining both
    preprocessing = ColumnTransformer(transformers=[
        ("num",NumericPreprocessing,NumericColumns),
        ("cat",CategoricalPreprocessing,CategoricalColumns)
    ])

    return preprocessing