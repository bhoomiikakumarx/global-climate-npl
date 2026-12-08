import os
import matplotlib.pyplot as plt
import pandas as pd

# 1. Load the reports tagged by your ML model
df = pd.read_csv("data/global_reports_with_themes.csv")

# 2. Replace these placeholders with short names based on your printed keywords
THEME_LABELS = {
    1: "Urban Climate & Cities",
    2: "Stormwater & Drainage",
    3: "River Basins & Land",
    4: "Water, Agriculture and Livelihoods",
    5: "Climate Finance & Mitigation",
}
df["theme"] = df["theme_id"].map(THEME_LABELS)

# 3. Standardise World Bank regions (merge split Africa sub-regions; rename "Other")
region_map = {
    "Eastern and Southern Africa": "Africa",
    "Western and Central Africa": "Africa",
    "Africa": "Africa",
    "Other": "Global / Multi-Region",
}
df["region_clean"] = df["region"].fillna(
    "Global / Multi-Region").replace(region_map)

# Keep regions with at least 10 reports so tiny groups do not skew percentages
region_counts = df["region_clean"].value_counts()
major_regions = region_counts[region_counts >= 10].index
df_plot = df[df["region_clean"].isin(major_regions)]

# 4. Compute % share of each theme within each region
pct_table = pd.crosstab(df_plot["region_clean"],
                        df_plot["theme"], normalize="index") * 100

# Sort so the region with the most reports appears at the top
region_order = region_counts[region_counts >= 10].index[::-1]
pct_table = pct_table.loc[region_order]
pct_table.index = [f"{r} (n={region_counts[r]})" for r in pct_table.index]

print("Theme Share (%) by Region:")
print(pct_table.round(1).to_string())

# 5. Plot a 100% stacked horizontal bar chart
ax = pct_table.plot(
    kind="barh",
    stacked=True,
    figsize=(10, 5.5),
    colormap="Set2",
    edgecolor="white",
)

# Add percentage labels inside segments that are wide enough (>= 10%)
for container in ax.containers:
    labels = [f"{v:.0f}%" if v >= 10 else "" for v in container.datavalues]
    ax.bar_label(container, labels=labels, label_type="center", fontsize=9)

ax.set_title(
    "Global Climate Policy Focus by World Region (World Bank Reports)", pad=14)
ax.set_xlabel("Share of Regional Reports (%)")
ax.set_ylabel("")
ax.set_xlim(0, 100)
ax.legend(title="Discovered Theme", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()

# 6. Save the chart for GitHub
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/global_climate_themes.png", dpi=150)
print("\nChart saved to outputs/global_climate_themes.png")
