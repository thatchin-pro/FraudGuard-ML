import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score,classification_report


# 1.load dataset
df = pd.read_csv("payment_fraud.csv")

print(df.head())
# print(df.describe())

# 2. seperate X and y
X = df.drop("label",axis=1)
y = df["label"]

# 3.numeric and categorical variable
NumericColumns = ["accountAgeDays","numItems","localTime","paymentMethodAgeDays","isWeekend",]
CategoricalColumns = ["paymentMethod","Category"]

# 4.Numeric Preprocessing
NumericPreprocessing = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 5.Categorical Preprocessing
CategoricalPreprocessing= Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

# 6.combining both
preprocessing = ColumnTransformer(transformers=[
    ("num",NumericPreprocessing,NumericColumns),
    ("cat",CategoricalPreprocessing,CategoricalColumns)
])

# 7.split train and test
X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 8.Elbow method
error = []
for k in range(1,21):

    model = Pipeline(steps=[
        ("preprocessor",preprocessing),
        ("knn",KNeighborsClassifier(n_neighbors=k))
    ])

    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)

    error.append(1-accuracy_score(y_test,y_pred))

# 9. Plot graph
plt.figure(figsize=(8, 5))

plt.plot(range(1, 21), error, marker='o')

plt.xlabel("K Values")
plt.ylabel("Error Rate")
plt.title("KNN Elbow Method - insurance")

plt.xticks(range(1, 31))
plt.grid(True)
plt.show()
