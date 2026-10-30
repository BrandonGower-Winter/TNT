import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
import pandas as pd


# ==========================================
# This code was used to generate Figure (3)
# ==========================================

n_trials = 100  # Number of times to repeat the experiment
max_drifts = 25  # Max number of drift events (d) to simulate
concept_duration = 50  # Samples per concept
variance = 1.0  # Unit variance for Gaussians
signal_strength = 2.0  # Distance between class means in a stationary concept
drift_variance = 5.0  # How drastically the means shift during a drift event

results = []

print(f"Running {n_trials} trials up to {max_drifts} drifts...")

for d in range(1, max_drifts + 1):
    for trial in range(n_trials):
        X_stream = []
        y_stream = []
        concept_mis = []

        for concept_idx in range(d):
            # A drift event occurs: we sample a new random center for the feature space
            # This simulates a shift in P(X|Y) while keeping local class separability constant
            center = np.random.normal(0, drift_variance)
            sig1 = np.random.uniform(-signal_strength, signal_strength)
            sig2 = np.random.uniform(-signal_strength, signal_strength)
            mu_0 = center + sig1
            mu_1 = center + sig2

            # Generate instances for this concept (balanced classes)
            n_per_class = concept_duration // 2
            X_0 = np.random.normal(mu_0, np.sqrt(variance), n_per_class)
            X_1 = np.random.normal(mu_1, np.sqrt(variance), n_per_class)
            y_0 = np.zeros(n_per_class)
            y_1 = np.ones(n_per_class)

            X_concept = np.concatenate([X_0, X_1])
            y_concept = np.concatenate([y_0, y_1])

            # Calculate Local MI for this concept: I(X; Y | t=concept_idx)
            # random_state ensures deterministic KNN neighbor selection in the estimator
            local_mi = mutual_info_classif(X_concept.reshape(-1, 1), y_concept, random_state=42)[0]
            concept_mis.append(local_mi)

            X_stream.append(X_concept)
            y_stream.append(y_concept)

        # Concatenate into the full stream
        X_stream = np.concatenate(X_stream)
        y_stream = np.concatenate(y_stream)

        # Calculate Global MI for the entire stream: I(X; Y)
        global_mi = mutual_info_classif(X_stream.reshape(-1, 1), y_stream, random_state=42)[0]

        # Log results
        results.append({
            'Drifts (d)': d,
            'MI Type': 'Global MI: $I_{\\bar{P}}(X; Y)$',
            'Mutual Information (nats)': global_mi
        })
        results.append({
            'Drifts (d)': d,
            'MI Type': 'Expected MI: $\\mathbb{E}_t[I(X; Y | t)]$',
            'Mutual Information (nats)': np.mean(concept_mis)
        })

df_results = pd.DataFrame(results)

# Plot results
sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
plt.figure(figsize=(9, 3))

# Plot lineplot with 95% confidence intervals across the 100 trials
ax = sns.lineplot(
    data=df_results,
    x='Drifts (d)',
    y='Mutual Information (nats)',
    hue='MI Type',
    style='MI Type',
    markers=True,
    dashes=False,
    linewidth=2.5,
    markersize=8,
    palette=['#e74c3c', '#2980b9']  #  Red/Blue contrast
)

# Formatting
plt.xlabel("Number of Drift Events ($|\\mathcal{D}|$)", fontweight='bold')
plt.ylabel("Mutual Information (nats)", fontweight='bold')
plt.xticks(np.arange(1, max_drifts + 1, step=2))  # Clean up X-axis ticks
plt.ylim(bottom=0)  # MI cannot be negative

# Customize Legend
plt.legend(title=None, frameon=True, fancybox=True, shadow=True, loc='center right')

plt.tight_layout()
plt.savefig("mutual_information_collapse.pdf", format='pdf', dpi=300)
plt.show()