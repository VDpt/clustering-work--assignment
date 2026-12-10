from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

# Works no matter which folder you run it from
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "datasets" / "student_engagement_500.csv")
features = ["attendance_rate", "assignment_submission_rate", "platform_sessions_per_week",
            "quiz_avg_score", "forum_posts_per_week", "late_submissions"]
x = StandardScaler().fit_transform(df[features])

model = GaussianMixture(n_components=3, random_state=42, n_init=5)
labels = model.fit_predict(x)
print("Membership probabilities (first 5 students):")
print(model.predict_proba(x)[:5].round(2))
df["cluster"] = labels

print("Gaussian Mixture")
print("Students per cluster:", df["cluster"].value_counts().sort_index().to_dict())
print(df.groupby("cluster")[features].mean().round(1))
clustered = labels != -1  # leave noise out of the score
print("Silhouette score:", round(silhouette_score(x[clustered], labels[clustered]), 3))
df.to_csv(RESULTS / "07_gaussian_mixture.csv", index=False)

plt.scatter(df["attendance_rate"], df["platform_sessions_per_week"], c=df["cluster"], s=35)
plt.xlabel("Attendance rate (%)")
plt.ylabel("Platform sessions per week")
plt.title("Gaussian Mixture")
plt.savefig(RESULTS / "07_gaussian_mixture.png", dpi=150)
plt.show()
