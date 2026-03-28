import numpy as np
import pandas as pd
from tslearn.utils import to_time_series_dataset
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.clustering import TimeSeriesKMeans, silhouette_score
from xgboost import XGBRegressor
import time

def timing(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        
        result = func(*args, **kwargs)
        
        end = time.perf_counter()
        print(f"{func.__name__} took {end - start:.5f} seconds")
        
        return result
    return wrapper


def get_best_score(scores):
    best = max(scores, key=lambda x: x[1])  # maximize by score
    return best[1], best[2] 

def group_by_cluster(X, labels):
    n_clusters = len(set(labels))
    clusters = [[] for _ in range(n_clusters)]
    
    for i, label in enumerate(labels):
        clusters[label].append(X[i])
    
    return clusters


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

def split_data(X):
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

        return X_train, X_test, y_train, y_test

@timing
def train_test(X):
    X_train, X_test, y_train, y_test = split_data(X)
    
    model = XGBRegressor(n_estimators=100,
                            max_depth=6,
                            learning_rate=0.05,
                            random_state=42
                        )

                    
    model.fit(X_train, y_train)

    return model



if __name__=='__main__':
    
    n = np.random.seed(42)
    year = 365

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

    model_global = train_test(X)
    l3 = [0, 0, 1, 0, 1, 0, 1, 0, 2, 1, 2, 1, 1, 2, 0, 0, 2, 1, 2, 2, 1, 0, 1, 2, 1, 1, 1, 0, 0, 2]
    l4 = [0, 3, 1, 3, 1, 0, 1, 3, 2, 1, 0, 1, 1, 2, 3, 0, 0, 1, 0, 2, 1, 3, 3, 2, 1, 3, 1, 0, 0, 0]
    l5 = [0, 3, 1, 4, 1, 4, 1, 3, 2, 1, 0, 1, 1, 2, 3, 0, 0, 1, 0, 2, 1, 4, 3, 2, 1, 4, 1, 0, 0, 0]

    labels = [l3,l4,l5]
    k=3
    for label in labels:
        clusters = group_by_cluster(X,label)
        erros = []
        for cluster in clusters:
            _, X_test, _, y_test = split_data(cluster)
            pred = model_global.predict(X_test)
            erro = y_test - pred
            erros.append(erro)
        pd.DataFrame(erros,columns=None).T.to_csv(f'erro_global_{k}.csv')  
        k = k+1

    print('-- END--')