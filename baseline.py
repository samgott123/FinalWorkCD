import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import time

np.random.seed(42)

T = 5*365
t = np.linspace(0, 2*np.pi, T)

def generate_group(base_signal, noise_level=0.05):
    return [
        base_signal + noise_level * np.random.randn(T)
        for _ in range(3)
    ]

def build_lagged_dataset(series_list, p):
    X, y = [], []
    T = len(series_list[0])

    for t in range(p, T):
        features = []
        for s in series_list:
            features.extend(s[t-p:t])
        X.append(features)
        y.append(series_list[0][t])  # target: primera serie

    return np.array(X), np.array(y)

def train_rf_for_group(series_group, p=7):
    X, y = build_lagged_dataset(series_group, p)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )

    model.fit(X, y)
    y_pred = model.predict(X)

    mse = mean_squared_error(y, y_pred)
    return model, mse


# Grupo 1: seno
group_sin = generate_group(np.sin(t))

# Grupo 2: coseno
group_cos = generate_group(np.cos(t))

# Grupo 3: seno * coseno
group_sin_cos = generate_group(np.sin(t) * np.cos(t))

t0 = time.perf_counter()

model_sin, mse_sin = train_rf_for_group(group_sin)
model_cos, mse_cos = train_rf_for_group(group_cos)
model_sin_cos, mse_sin_cos = train_rf_for_group(group_sin_cos)

t1 = time.perf_counter()

print(f"Training time: {(t1 - t0):.5f} s") 

print(f"MSE Grupo Seno: {mse_sin:.5f}")
print(f"MSE Grupo Coseno: {mse_cos:.5f}")
print(f"MSE Grupo Seno*Coseno: {mse_sin_cos:.5f}")
