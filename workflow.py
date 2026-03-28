import os

os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numba
numba.set_num_threads(1)


import parsl
from parsl.config import Config
from parsl.executors import HighThroughputExecutor
from parsl.monitoring import MonitoringHub
from parsl.providers import LocalProvider
from parsl import python_app

import numpy as np
import pandas as pd
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.clustering import TimeSeriesKMeans, silhouette_score
from tslearn.utils import to_time_series_dataset
import time


config = Config(
    executors=[
        HighThroughputExecutor(
            label="local_htex",
            cores_per_worker=6,
            max_workers_per_node=4,
            provider=LocalProvider(
                init_blocks=1,
                max_blocks=1,
            ),
        )
    ],
)

def get_best_score(scores):
    best = max(scores, key=lambda x: x[1])  # maximize by score
    return best[1], best[2] 

def group_by_cluster(X, labels):
    n_clusters = len(set(labels))
    clusters = [[] for _ in range(n_clusters)]
    
    for i, label in enumerate(labels):
        clusters[label].append(X[i])
    
    return clusters


@python_app
def train_test(X):
    from xgboost import XGBRegressor
    import numpy as np
    import time 

    t_ini = time.perf_counter()
    def train_test_split_series(series, train_ratio=0.8):
        split_idx = int(len(series) * train_ratio)
        
        train = series[:split_idx]
        test = series[split_idx:]
    
        return train, test
    
    def create_lag_features(series, lags=3):
        X, y = [], []
        
        for i in range(lags, len(series)):
            X.append(series[i-lags:i])
            y.append(series[i])
        
        return np.array(X), np.array(y)


    X_train, X_test, y_train, y_test = [], [], [], []
    
    for serie in X:
        train, test = train_test_split_series(serie)
        
        xtrain, ytrain = create_lag_features(train)
        xtest, ytest = create_lag_features(test)
        
        X_train.append(xtrain)
        X_test.append(xtest)
        y_train.append(ytrain)
        y_test.append(ytest)

    X_train = np.vstack(X_train)
    X_train = X_train.reshape(X_train.shape[0],-1)

    y_train = np.hstack(y_train)
    y_train = y_train.ravel()
    
    X_test = np.vstack(X_test)
    X_test = X_test.reshape(X_test.shape[0],-1)

    y_test = np.hstack(y_test)
    y_test = y_test.ravel()

    model = XGBRegressor(n_estimators=100,
                            max_depth=6,
                            learning_rate=0.05,
                            random_state=42
                        )

                    
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    resultado = y_test - y_pred

    t_fin = time.perf_counter()
    return {
        "resultado": resultado,
        "tiempo": t_fin - t_ini
    }

if __name__== "__main__":
    parsl.load(config)

    n = np.random.seed(42)
    year = 365
    labels = np.load("labels.npy")


    path = 'daily_data.csv'
    df = pd.read_csv(path)
    df = df[['station_name_niwa','date','rainfall']]
    df["date"] = pd.to_datetime(df["date"])

    full_df = []
    for station, group in df.groupby("station_name_niwa"):
        group = group.set_index("date").asfreq("D")
        group["station_name_niwa"] = station
        full_df.append(group)
    df_full = pd.concat(full_df).reset_index()
    grouped = df_full.groupby('station_name_niwa')
    series_list = []

    for _, group in grouped:
        ts = group["rainfall"].iloc[:year*5].values
        series_list.append(ts)

    X = to_time_series_dataset(series_list)

    scaler = TimeSeriesScalerMeanVariance()

    X_scaled = scaler.fit_transform(X)

    scores = []

    clusters = group_by_cluster(X,labels)


    futures = [train_test(cluster) for cluster in clusters]
    
    p_ini = time.perf_counter()
    # Esperar resultados
    parsl.wait_for_current_tasks()

    erros = [f.result() for f in futures]

    p_fin = time.perf_counter()

    print("Parallel training time :", p_fin - p_ini, "sec")

    tiempos = [e["tiempo"] for e in erros]

    print('time for train each model',tiempos)
    
    resultados = [e["resultado"] for e in erros]

    pd.DataFrame(resultados,columns=None).T.to_csv('erros_parsl.csv')

    print('-- END--')

    parsl.dfk().cleanup()