from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import numpy as np
from sklearn.metrics import pairwise_distances

# Works no matter which folder you run it from
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "datasets" / "student_engagement_500.csv")
features = ["attendance_rate", "assignment_submission_rate", "platform_sessions_per_week",
            "quiz_avg_score", "forum_posts_per_week", "late_submissions"]
x = StandardScaler().fit_transform(df[features])

distance = pairwise_distances(x)
# Start with 3 real students, each far from the ones already chosen
medoids = [int(distance.sum(axis=1).argmin())]
while len(medoids) < 3:
    medoids.append(int(distance[:, medoids].min(axis=1).argmax()))
medoids = np.array(medoids)

for step in range(50):
    labels = distance[:, medoids].argmin(axis=1)
    old = medoids.copy()
    for group in range(3):
        members = np.where(labels == group)[0]
        costs = distance[np.ix_(members, members)].sum(axis=1)
        medoids[group] = members[costs.argmin()]
    if np.array_equal(old, medoids):
        break
labels = distance[:, medoids].argmin(axis=1)
print("Representative students:")
print(df.iloc[medoids])
df["cluster"] = labels

print("K-Medoids")
print("Students per cluster:", df["cluster"].value_counts().sort_index().to_dict())
print(df.groupby("cluster")[features].mean().round(1))
clustered = labels != -1  # leave noise out of the score
print("Silhouette score:", round(silhouette_score(x[clustered], labels[clustered]), 3))
df.to_csv(RESULTS / "02_kmedoids.csv", index=False)

plt.scatter(df["attendance_rate"], df["platform_sessions_per_week"], c=df["cluster"], s=35)
plt.xlabel("Attendance rate (%)")
plt.ylabel("Platform sessions per week")
plt.title("K-Medoids")
plt.savefig(RESULTS / "02_kmedoids.png", dpi=150)
plt.show()
