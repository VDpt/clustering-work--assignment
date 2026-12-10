from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT    = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT     = RESULTS / "sample_all_algorithms.png"

files = [
    ("01_kmeans.png",         "1. K-Means"),
    ("02_kmedoids.png",       "2. K-Medoids"),
    ("03_agglomerative.png",  "3. Agglomerative"),
    ("04_divisive.png",       "4. Divisive"),
    ("05_dbscan.png",         "5. DBSCAN"),
    ("06_hdbscan.png",        "6. HDBSCAN"),
    ("07_gaussian_mixture.png","7. Gaussian Mixture"),
    ("08_spectral.png",       "8. Spectral"),
]

fig, axes = plt.subplots(2, 4, figsize=(20, 9))
fig.patch.set_facecolor("#1a2f5e")
fig.suptitle(
    "Student Engagement Clustering — All 8 Algorithms (500 students)",
    fontsize=16, fontweight="bold", color="white", y=0.98
)

for ax, (fname, title) in zip(axes.flat, files):
    img = mpimg.imread(str(RESULTS / fname))
    ax.imshow(img)
    ax.set_title(title, fontsize=11, fontweight="bold",
                 color="white", pad=5)
    ax.axis("off")
    for spine in ax.spines.values():
        spine.set_edgecolor("#2e5fa3")
        spine.set_linewidth(1.5)

plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=0.6, w_pad=0.4)
plt.savefig(str(OUT), dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print("Saved:", OUT)
