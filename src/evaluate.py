from sklearn.metrics import mean_squared_error, r2_score

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)

    mse = mean_squared_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    return mse, r2