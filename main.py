from src.preprocess import load_data, preprocess
from src.train import train_models
from src.evaluate import evaluate

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load
df = load_data("data/student-por.csv")

# Preprocess
X, y = preprocess(df)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train
models = train_models(X_train, y_train)

# Evaluate
for name, model in models.items():
    mse, r2 = evaluate(model, X_test, y_test)
    print(f"{name}: MSE={mse:.3f}, R2={r2:.3f}")