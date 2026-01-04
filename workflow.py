import parsl
from parsl.config import Config
from parsl.executors import HighThroughputExecutor
from parsl.monitoring import MonitoringHub
from parsl.providers import LocalProvider
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
from parsl import python_app
import time


config = Config(
    executors=[
        HighThroughputExecutor(
            label="local_htex",
            cores_per_worker=2,
            max_workers_per_node=4,
            provider=LocalProvider(
                init_blocks=1,
                max_blocks=1,
            ),
        )
    ],
    monitoring=MonitoringHub(
        hub_address="localhost",
        hub_port=55055,
        monitoring_debug=False,
        resource_monitoring_interval=1,
    ),
    run_dir="runinfo",
)



np.random.seed(42)

T = 5*365
t = np.linspace(0, 2*np.pi, T)

def generate_group(base_signal, noise_level=0.05):
    return [
        base_signal + noise_level * np.random.randn(T)
        for _ in range(3)
    ]

@python_app
def train_rf_app(series_group, p):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error

    def build_lagged_dataset(series_list, p):
        X, y = [], []
        T = len(series_list[0])

        for t in range(p, T):
            features = []
            for s in series_list:
                features.extend(s[t-p:t])
            X.append(features)
            y.append(series_list[0][t])

        return np.array(X), np.array(y)

    X, y = build_lagged_dataset(series_group, p)

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs= 2
    )

    model.fit(X, y)
    y_pred = model.predict(X)

    mse = mean_squared_error(y, y_pred)
    return mse

if __name__== "__main__":
    parsl.load(config)
    # Grupo 1: seno
    group_sin = generate_group(np.sin(t))

    # Grupo 2: coseno
    group_cos = generate_group(np.cos(t))

    # Grupo 3: seno * coseno
    group_sin_cos = generate_group(np.sin(t) * np.cos(t))



    t0 = time.perf_counter()

    future_sin = train_rf_app(group_sin, 7)
    future_cos = train_rf_app(group_cos, 7)
    future_sin_cos = train_rf_app(group_sin_cos, 7)

    # Esperar resultados
    parsl.wait_for_current_tasks()

    mse_sin = future_sin.result()
    mse_cos = future_cos.result()
    mse_sin_cos = future_sin_cos.result()

    t1 = time.perf_counter()
    print(f"Training time: {(t1 - t0):.5f} s") 

    print(f"MSE Seno: {mse_sin:.5f}")
    print(f"MSE Coseno: {mse_cos:.5f}")
    print(f"MSE Seno*Coseno: {mse_sin_cos:.5f}")
    parsl.dfk().cleanup()