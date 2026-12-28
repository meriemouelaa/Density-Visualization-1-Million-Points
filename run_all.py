import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("🚀 Démarrage du script...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PRESENTATION_DIR = os.path.join(BASE_DIR, "presentation")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PRESENTATION_DIR, exist_ok=True)

print(f"📁 Dossier : {BASE_DIR}")

np.random.seed(42)
n = 1_000_000

x1 = np.random.normal(0, 1, n // 3)
y1 = np.random.normal(0, 1, n // 3)
x2 = np.random.normal(3, 1.5, n // 3)
y2 = np.random.normal(3, 1.5, n // 3)
x3 = np.random.normal(-2, 2, n // 3)
y3 = np.random.normal(4, 1, n // 3)

x = np.concatenate([x1, x2, x3])
y = np.concatenate([y1, y2, y3])

df = pd.DataFrame({'x': x, 'y': y})

csv_path = os.path.join(DATA_DIR, "dataset_1M.csv")
df.to_csv(csv_path, index=False)
print(f"✅ CSV créé : {csv_path}")
print(f"📊 Taille : {os.path.getsize(csv_path) / (1024*1024):.2f} Mo")

print("📈 Préparation des visualisations...")
visualization_rng = np.random.default_rng(42)
scatter_indices = visualization_rng.choice(x.size, size=min(x.size, 100_000), replace=False)
kde_indices = visualization_rng.choice(x.size, size=min(x.size, 10_000), replace=False)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle("Visualisation densité - 1M points", fontsize=18, fontweight='bold')

axes[0, 0].scatter(x[scatter_indices], y[scatter_indices], s=0.5, alpha=0.1, color='#0145AC')
axes[0, 0].set_title(
    f"1. Scatter Plot (sample: {scatter_indices.size:,} points)",
    color='red',
    fontweight='bold',
)
axes[0, 0].set_xlim(-8, 8)
axes[0, 0].set_ylim(-4, 8)

hb = axes[0, 1].hist2d(x, y, bins=100, cmap='viridis', norm=plt.cm.colors.LogNorm())
axes[0, 1].set_title("2. 2D Histogram (Log)", color='green', fontweight='bold')
fig.colorbar(hb[3], ax=axes[0, 1])
axes[0, 1].set_xlim(-8, 8)
axes[0, 1].set_ylim(-4, 8)

hb2 = axes[1, 0].hexbin(x, y, gridsize=50, cmap='plasma', mincnt=1)
axes[1, 0].set_title("3. Hexbin", color='green', fontweight='bold')
fig.colorbar(hb2, ax=axes[1, 0])
axes[1, 0].set_xlim(-8, 8)
axes[1, 0].set_ylim(-4, 8)

sns.kdeplot(
    x=x[kde_indices],
    y=y[kde_indices],
    ax=axes[1, 1],
    cmap='coolwarm',
    fill=True,
    thresh=0.05,
    levels=50,
    gridsize=100,
)
axes[1, 1].set_title(
    f"4. KDE (sample: {kde_indices.size:,} points)",
    color='green',
    fontweight='bold',
)
axes[1, 1].set_xlim(-8, 8)
axes[1, 1].set_ylim(-4, 8)

plt.tight_layout(rect=[0, 0, 1, 0.96])

img_path = os.path.join(PRESENTATION_DIR, "comparison_4_methods.png")
plt.savefig(img_path, dpi=150, bbox_inches='tight')
print(f"✅ Image créée : {img_path}")

print("\n🎉 SUCCÈS !")
print("ℹ️ Fermez la fenêtre des graphiques pour terminer le script.")
plt.show()
