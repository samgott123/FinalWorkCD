import numpy as np
import pandas as pd
from tslearn.utils import to_time_series_dataset
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from tslearn.metrics import cdist_dtw
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score
import time


def get_best_score(scores):
    best = max(scores, key=lambda x: x[1])  # maximize by score
    return best[1], best[2] 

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

D = cdist_dtw(X, n_jobs=-1)

scores = []

t0 = time.perf_counter()

for k in range(2,10):
    model = KMedoids(n_clusters=k,
                        metric="precomputed",
                        random_state=n)
    
    label = model.fit_predict(D)
    score = silhouette_score(D, label, metric="precomputed")
    scores.append((k,score,label))

print([(k, score) for k, score, _ in scores])

tf = time.perf_counter()

_ , labels = get_best_score(scores)

print(labels)

print("Tiempo de clustering :", tf - t0, "segundos")

np.save('labels.npy',labels)
