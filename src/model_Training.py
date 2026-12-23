from src.preprocessing import preprocessor

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB




def Allmodel(X_train,y_train):
    # model traning

    # logistic regression
    LogisticModel = Pipeline(steps=[
        ("preprocessor", preprocessor()),
        ("logistic",LogisticRegression(max_iter=1000))
    ])
    LogisticModel.fit(X_train,y_train)

    # Support Vector Machine
    svmModel = Pipeline(steps=[
        ("preprocessor", preprocessor()),
        ("SVM",SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ))
    ])
    svmModel.fit(X_train,y_train)

    # Decision Tree
    DecisionTreeModel = Pipeline(steps=[
        ("preprocessor",preprocessor()),
        ("DecesionTree",DecisionTreeClassifier(
            criterion="gini",
            max_depth=4,
            random_state=42
        ))
    ])
    DecisionTreeModel.fit(X_train,y_train)

    # Random Forest
    rfModel = Pipeline(steps=[
        ("preprocessor", preprocessor()),
        ("randomforest", RandomForestClassifier(
            n_estimators=100,
            criterion="gini",
            max_depth=5,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=42
        ))
    ])
    rfModel.fit(X_train,y_train)


    #adaBoosting
    adaModel = Pipeline(steps=[
        ("preprocessor", preprocessor()),
        ("adaboost", AdaBoostClassifier(
            n_estimators=100,
            learning_rate=0.5,
            random_state=42
        ))
    ])
    adaModel.fit(X_train,y_train)

    # XGboost
    XGmodel = Pipeline(steps=[
        ("preprocessor", preprocessor()),
        ("xgboost", XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
        ))
    ])
    XGmodel.fit(X_train,y_train)


    # KNN

    best_k = 3

    KnnModel = Pipeline(steps=[
            ("preprocessor",preprocessor()),
            ("knn",KNeighborsClassifier(
                n_neighbors=best_k,
                weights="distance",
                metric="euclidean"
            ))
        ])
    KnnModel.fit(X_train,y_train)

    # NaiveBayes
    NBmodel = Pipeline(steps=[
        ("preprocessor",preprocessor()),
        ("gaussian",GaussianNB(var_smoothing=1e-9))
    ])
    NBmodel.fit(X_train,y_train)

    # with GridSearchcv - DecisionTree

    grid_param = {
        "criterion": ["gini","entropy"],
        "max_depth": [4,7,10],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "random_state": [42]
    }

    dt = DecisionTreeClassifier()

    GridSearchCV_DecisionTree = Pipeline(steps=[
        ("preprocessor",preprocessor()),
        ("gridSearch",GridSearchCV(
            estimator=dt,
            param_grid=grid_param,
            cv=5,
            scoring="accuracy",
            n_jobs=-1,
        ))
    ])
    GridSearchCV_DecisionTree.fit(X_train,y_train)



    # traning Model
    models = {
        "Logistic" : LogisticModel,
        "SVM" : svmModel,
        "DecisionTree" : DecisionTreeModel,
        "RandomForest" : rfModel,
        "AdaBoosting" : adaModel,
        "XGBoost" : XGmodel,
        "KNN" : KnnModel,
        "Naive Bayes" : NBmodel,
        "GridSearchTree" : GridSearchCV_DecisionTree
    }

    return models