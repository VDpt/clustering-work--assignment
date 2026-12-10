from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import SpectralClustering

# Works no matter which folder you run it from
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "datasets" / "student_engagement_500.csv")
features = ["attendance_rate", "assignment_submission_rate", "platform_sessions_per_week",
            "quiz_avg_score", "forum_posts_per_week", "late_submissions"]
x = StandardScaler().fit_transform(df[features])

labels = SpectralClustering(n_clusters=3, affinity="nearest_neighbors",
                            n_neighbors=15, random_state=42).fit_predict(x)
df["cluster"] = labels

print("Spectral")
print("Students per cluster:", df["cluster"].value_counts().sort_index().to_dict())
print(df.groupby("cluster")[features].mean().round(1))
clustered = labels != -1  # leave noise out of the score
print("Silhouette score:", round(silhouette_score(x[clustered], labels[clustered]), 3))
df.to_csv(RESULTS / "08_spectral.csv", index=False)

plt.scatter(df["attendance_rate"], df["platform_sessions_per_week"], c=df["cluster"], s=35)
plt.xlabel("Attendance rate (%)")
plt.ylabel("Platform sessions per week")
plt.title("Spectral")
plt.savefig(RESULTS / "08_spectral.png", dpi=150)
plt.show()
