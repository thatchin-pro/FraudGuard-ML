from sklearn.metrics import accuracy_score, classification_report

def modelEvaluation(X_test,y_test,models):
    results = []

    for name, model in models.items():

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "Model": name,
            "Accuracy": accuracy,
        })

    return results