import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("out/results.csv")

octaves_values = sorted(df["octaves"].unique())
persistence_values = sorted(df["persistence"].unique())
lacunarity_values = sorted(df["lacunarity"].unique())

print(f"Octaves: {octaves_values}")
print(f"Persistence: {persistence_values}")
print(f"Lacunarity: {lacunarity_values}")


fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(
    "Dimensión Fractal (D) - Interaction Plots", fontsize=16, fontweight="bold"
)


max_octaves = octaves_values[-1]
df_filtered = df[df["octaves"] == max_octaves]

colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(persistence_values)))


for idx, pers in enumerate(persistence_values):
    subset = df_filtered[df_filtered["persistence"] == pers].sort_values("lacunarity")
    axes[0].plot(
        subset["lacunarity"],
        subset["D"],
        marker="o",
        label=f"Persistence={pers}",
        color=colors[idx],
        linewidth=2,
        markersize=6,
    )

axes[0].set_xlabel("Lacunarity", fontsize=11)
axes[0].set_ylabel("D (Dimensión Fractal)", fontsize=11)
axes[0].set_title(
    f"D vs Lacunarity\n(Octaves={max_octaves})", fontsize=12, fontweight="bold"
)
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=9)


colors2 = plt.cm.cool(np.linspace(0, 1, len(lacunarity_values)))

for idx, lac in enumerate(lacunarity_values):
    subset = df_filtered[df_filtered["lacunarity"] == lac].sort_values("persistence")
    axes[1].plot(
        subset["persistence"],
        subset["D"],
        marker="s",
        label=f"Lacunarity={lac}",
        color=colors2[idx],
        linewidth=2,
        markersize=6,
    )

axes[1].set_xlabel("Persistence", fontsize=11)
axes[1].set_ylabel("D (Dimensión Fractal)", fontsize=11)
axes[1].set_title(
    f"D vs Persistence\n(Octaves={max_octaves})", fontsize=12, fontweight="bold"
)
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=9)


colors3 = plt.cm.autumn(np.linspace(0, 1, len(persistence_values)))

for idx, pers in enumerate(persistence_values):
    subset = df[df["persistence"] == pers].sort_values("octaves")
    axes[2].plot(
        subset["octaves"],
        subset["D"],
        marker="^",
        label=f"Persistence={pers}",
        color=colors3[idx],
        linewidth=2,
        markersize=6,
    )

axes[2].set_xlabel("Octaves", fontsize=11)
axes[2].set_ylabel("D (Dimensión Fractal)", fontsize=11)
axes[2].set_title("D vs Octaves\n(Lacunarity=2.0)", fontsize=12, fontweight="bold")
axes[2].grid(True, alpha=0.3)
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig("out/plots/plot.png", dpi=300, bbox_inches="tight")

plt.show()
