| | |
|---|---|
| **Name** | Seid Dereje |
| **ID** | 1707/16 |
| **Section** | B |

---

# Student Engagement Profiles: All Clustering Families

500 synthetic student records clustered using 8 algorithms across 5 algorithm families.

## Dataset

**File:** `datasets/student_engagement_500.csv`  
**Records:** 500 students  
**Features used for clustering:**

| Feature | Description |
|---|---|
| `attendance_rate` | Percentage of classes attended |
| `assignment_submission_rate` | Percentage of assignments submitted |
| `platform_sessions_per_week` | Number of platform logins per week |
| `quiz_avg_score` | Average score across all quizzes |
| `forum_posts_per_week` | Discussion forum posts per week |
| `late_submissions` | Count of late assignment submissions |

## How to Run

**1. Install dependencies (once):**
```
pip install -r requirements.txt
```

**2. Run each algorithm script:**
```
py algorithms/01_kmeans.py
py algorithms/02_kmedoids.py
py algorithms/03_agglomerative.py
py algorithms/04_divisive.py
py algorithms/05_dbscan.py
py algorithms/06_hdbscan.py
py algorithms/07_gaussian_mixture.py
py algorithms/08_spectral.py
```

Each script prints cluster counts and silhouette score to the terminal, then saves a chart (PNG) and a labelled CSV to the `results/` folder. Close the chart window for the script to finish.

## Algorithm Families

| Family | Algorithms |
|---|---|
| Centroid-based | K-Means, K-Medoids |
| Hierarchical | Agglomerative, Divisive (Bisecting K-Means) |
| Density-based | DBSCAN, HDBSCAN |
| Model-based | Gaussian Mixture |
| Graph-based | Spectral |

**Centroid-based** algorithms represent each cluster by a center point (K-Means) or an actual data point from the dataset (K-Medoids).  
**Hierarchical** algorithms build clusters by merging the closest groups step by step (Agglomerative) or by repeatedly splitting the largest group (Divisive).  
**Density-based** algorithms find clusters as dense regions of points; isolated points are marked as noise (label `-1`).  
**Model-based** clustering fits a statistical model — here a mixture of Gaussians — so each student gets a probability of belonging to each cluster rather than a hard assignment.  
**Graph-based** clustering connects similar students in a graph and then partitions it, which can capture non-spherical cluster shapes.

## Results

| Algorithm | Clusters | Noise points | Silhouette |
|---|---|---|---|
| K-Means | 3 | 0 | 0.598 |
| K-Medoids | 3 | 0 | 0.598 |
| Agglomerative | 3 | 0 | 0.593 |
| Divisive | 3 | 0 | 0.597 |
| DBSCAN | 2 | 4 | 0.552 |
| HDBSCAN | 2 | 1 | 0.549 |
| Gaussian Mixture | 3 | 0 | 0.598 |
| Spectral | 3 | 0 | 0.598 |

> Silhouette scores for DBSCAN and HDBSCAN exclude noise points.

## Student Profiles (K-Means)

| Profile | Attendance | Submission | Sessions/week | Quiz avg | Forum posts | Late submissions |
|---|---|---|---|---|---|---|
| Highly engaged | ~88% | ~90% | ~8 | ~85 | ~4 | ~1 |
| Attends but passive online | ~85% | ~58% | ~1.5 | ~65 | ~1 | ~4 |
| Irregular participation | ~57% | ~52% | ~3.5 | ~55 | ~1.5 | ~6 |

## Questions and Answers

**1. What is the goal?**  
To group students with similar engagement patterns so that support needs can be explored more easily.

**2. Which features are used, and why scale them?**  
Attendance rate, assignment submission rate, platform sessions per week, quiz average score, forum posts per week, and late submissions. Features are scaled with StandardScaler so that no single feature dominates the distance calculation due to its units or range.

**3. What are the algorithm families?**  
- **Centroid-based (K-Means, K-Medoids):** each cluster is represented by a center or a real data point.  
- **Hierarchical (Agglomerative, Divisive):** clusters are built by merging or splitting step by step.  
- **Density-based (DBSCAN, HDBSCAN):** clusters are dense regions; outliers become noise points.  
- **Model-based (Gaussian Mixture):** a probabilistic model assigns each student a likelihood of belonging to each cluster.  
- **Graph-based (Spectral):** a similarity graph is built and then partitioned.

**4. Why do DBSCAN and HDBSCAN find only 2 clusters?**  
With the chosen settings they detect two dense regions — the highly engaged students form one, and the remaining two profiles overlap enough to merge into another. Tuning `eps` or `min_cluster_size` can produce different results.

**5. Which algorithm is best here?**  
K-Means is a practical choice: it is simple, fast, produces 3 clear profiles, and ties for the highest silhouette score. K-Medoids, Gaussian Mixture, and Spectral yield the same grouping on this dataset.

**6. What are the limitations?**  
The data is synthetic. Cluster labels describe patterns in the data, not ability or potential. They should not be used to make judgements about individual students.
