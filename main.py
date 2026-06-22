"""
Titanic Dataset — Exploratory Data Analysis
============================================
Covers:
  1. Dataset overview & shape
  2. Missing value audit
  3. Statistical summary
  4. Univariate distributions  (survival, class, sex, age, fare)
  5. Bivariate analysis        (survival vs key features)
  6. Correlation heatmap
  7. Feature engineering preview
  8. Key insights summary

Run:  python titanic_eda.py
Output: titanic_eda_report.png  (multi-page figure grid)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

# ── 0. Config ────────────────────────────────────────────────────────────────
DATA_PATH   = "Titanic-Dataset.csv"   # adjust if needed
OUTPUT_PATH = "titanic_eda_report.png"
PALETTE     = {"0": "#e74c3c", "1": "#2ecc71"}  # red = died, green = survived

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   11,
    "axes.labelsize":   10,
})

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv("Titanic-Dataset.csv")

# ── 2. Overview ───────────────────────────────────────────────────────────────
print("=" * 60)
print("TITANIC EDA REPORT")
print("=" * 60)

print(f"\n[1] Shape:  {df.shape[0]} rows × {df.shape[1]} columns")
print("\n[2] Column data-types:")
print(df.dtypes.to_string())

print("\n[3] Missing values:")
miss = df.isnull().sum()
miss_pct = (miss / len(df) * 100).round(1)
miss_df = pd.DataFrame({"Count": miss, "Pct (%)": miss_pct})
print(miss_df[miss_df["Count"] > 0].to_string())

print("\n[4] Statistical summary (numeric):")
print(df.describe().round(2).to_string())

# ── 3. Feature engineering (used in plots) ───────────────────────────────────
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child\n(≤12)", "Teen\n(13-18)", "Young Adult\n(19-35)",
            "Middle Aged\n(36-60)", "Senior\n(60+)"],
)
df["FareBand"] = pd.cut(
    df["Fare"],
    bins=[0, 10, 30, 100, 600],
    labels=["Budget\n(<£10)", "Economy\n(£10-30)", "Premium\n(£30-100)", "Luxury\n(£100+)"],
)
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"]   = (df["FamilySize"] == 1).astype(int)
df["Title"]     = df["Name"].str.extract(r",\s*([^\.]+)\.")
df["Title"]     = df["Title"].replace(
    {"Mme": "Mrs", "Ms": "Miss", "Mlle": "Miss",
     "Lady": "Rare", "Countess": "Rare", "Capt": "Rare",
     "Col": "Rare", "Don": "Rare", "Dr": "Rare",
     "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
     "Jonkheer": "Rare", "Dona": "Rare"}
)

# ── 4. Build figure ───────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 28), constrained_layout=True)
fig.suptitle("Titanic Dataset — Exploratory Data Analysis", fontsize=18,
             fontweight="bold", y=1.01)

gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.45, wspace=0.35)

# helper
def surv_pct(grp_col):
    """Return DataFrame with survival rate per group."""
    return (df.groupby(grp_col)["Survived"]
              .agg(["sum", "count"])
              .rename(columns={"sum": "Survived", "count": "Total"})
              .assign(Rate=lambda x: x["Survived"] / x["Total"] * 100)
              .reset_index())

# ── Row 0: univariate distributions ──────────────────────────────────────────
# 0-0  Survival count
ax00 = fig.add_subplot(gs[0, 0])
vc = df["Survived"].value_counts()
print(vc)
bars = ax00.bar(["Died (0)", "Survived (1)"], vc.values,        # type: ignore
                color=[PALETTE["0"], PALETTE["1"]], edgecolor="white", width=0.5)
for bar, val in zip(bars, vc.values):
    ax00.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
              f"{val}\n({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=9)
ax00.set_title("Survival Distribution")
ax00.set_ylabel("Passengers")
ax00.set_ylim(0, 650)

# 0-1  Class count
ax01 = fig.add_subplot(gs[0, 1])
vc2 = df["Pclass"].value_counts().sort_index()
ax01.bar([f"Class {i}" for i in vc2.index], vc2.values,      # type: ignore
         color=["#3498db", "#9b59b6", "#e67e22"], edgecolor="white", width=0.5)
for i, (x, v) in enumerate(zip([f"Class {i}" for i in vc2.index], vc2.values)):
    ax01.text(i, v + 5, str(v), ha="center", va="bottom", fontsize=9)
ax01.set_title("Passenger Class Distribution")
ax01.set_ylabel("Passengers")

# 0-2  Sex count
ax02 = fig.add_subplot(gs[0, 2])
vc3 = df["Sex"].value_counts()
ax02.bar(vc3.index, vc3.values, color=["#2980b9", "#e91e8c"], edgecolor="white", width=0.4)     # type: ignore
for i, (x, v) in enumerate(zip(vc3.index, vc3.values)):
    ax02.text(i, v + 5, str(v), ha="center", va="bottom", fontsize=9)
ax02.set_title("Sex Distribution")
ax02.set_ylabel("Passengers")

# ── Row 1: age & fare distributions ──────────────────────────────────────────
# 1-0  Age histogram
ax10 = fig.add_subplot(gs[1, 0])
survived = df[df["Survived"] == 1]["Age"].dropna()
died     = df[df["Survived"] == 0]["Age"].dropna()
ax10.hist(died,     bins=30, alpha=0.65, color=PALETTE["0"], label="Died",     edgecolor="white")
ax10.hist(survived, bins=30, alpha=0.65, color=PALETTE["1"], label="Survived", edgecolor="white")
ax10.axvline(df["Age"].median(), color="navy", linestyle="--", lw=1.5, label=f"Median {df['Age'].median():.0f}")
ax10.set_title("Age Distribution by Survival")
ax10.set_xlabel("Age")
ax10.set_ylabel("Count")
ax10.legend(fontsize=8)

# 1-1  Fare distribution (log)
ax11 = fig.add_subplot(gs[1, 1])
ax11.hist(np.log1p(df[df["Survived"]==0]["Fare"]), bins=30, alpha=0.65,
          color=PALETTE["0"], label="Died",     edgecolor="white")
ax11.hist(np.log1p(df[df["Survived"]==1]["Fare"]), bins=30, alpha=0.65,
          color=PALETTE["1"], label="Survived", edgecolor="white")
ax11.set_title("Fare Distribution by Survival (log scale)")
ax11.set_xlabel("log(Fare + 1)")
ax11.set_ylabel("Count")
ax11.legend(fontsize=8)

# 1-2  Family size vs survival
ax12 = fig.add_subplot(gs[1, 2])
fam = surv_pct("FamilySize")
ax12.bar(fam["FamilySize"].astype(str), fam["Rate"],
         color="#5dade2", edgecolor="white")
ax12.axhline(df["Survived"].mean()*100, color="red", linestyle="--", lw=1.5,
             label=f"Overall {df['Survived'].mean()*100:.1f}%")
ax12.set_title("Survival Rate by Family Size")
ax12.set_xlabel("Family Size (self + relatives)")
ax12.set_ylabel("Survival Rate (%)")
ax12.legend(fontsize=8)

# ── Row 2: bivariate – survival by group ─────────────────────────────────────
# 2-0  Sex vs survival
ax20 = fig.add_subplot(gs[2, 0])
sex_surv = surv_pct("Sex")
bars = ax20.bar(sex_surv["Sex"], sex_surv["Rate"],
                color=["#2980b9", "#e91e8c"], edgecolor="white", width=0.4)
for bar, rate in zip(bars, sex_surv["Rate"]):
    ax20.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
              f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)
ax20.axhline(df["Survived"].mean()*100, color="red", linestyle="--", lw=1.5,
             label=f"Overall {df['Survived'].mean()*100:.1f}%")
ax20.set_title("Survival Rate by Sex")
ax20.set_ylabel("Survival Rate (%)")
ax20.set_ylim(0, 100)
ax20.legend(fontsize=8)

# 2-1  Class vs survival
ax21 = fig.add_subplot(gs[2, 1])
cls_surv = surv_pct("Pclass")
bars = ax21.bar([f"Class {c}" for c in cls_surv["Pclass"]],
                cls_surv["Rate"],
                color=["#3498db", "#9b59b6", "#e67e22"], edgecolor="white", width=0.5)
for bar, rate in zip(bars, cls_surv["Rate"]):
    ax21.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
              f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)
ax21.axhline(df["Survived"].mean()*100, color="red", linestyle="--", lw=1.5)
ax21.set_title("Survival Rate by Passenger Class")
ax21.set_ylabel("Survival Rate (%)")
ax21.set_ylim(0, 90)

# 2-2  Embarkation vs survival
ax22 = fig.add_subplot(gs[2, 2])
emb_map = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
df_emb = df.copy()
df_emb["Embarked"] = df_emb["Embarked"].map(emb_map)
emb_surv = surv_pct("Embarked")
emb_surv["Embarked"] = emb_surv["Embarked"].map(emb_map).fillna(emb_surv["Embarked"])
bars = ax22.bar(emb_surv["Embarked"], emb_surv["Rate"],
                color=["#27ae60", "#f39c12", "#8e44ad"], edgecolor="white", width=0.4)
for bar, rate in zip(bars, emb_surv["Rate"]):
    ax22.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
              f"{rate:.1f}%", ha="center", va="bottom", fontsize=9)
ax22.axhline(df["Survived"].mean()*100, color="red", linestyle="--", lw=1.5)
ax22.set_title("Survival Rate by Port of Embarkation")
ax22.set_ylabel("Survival Rate (%)")
ax22.set_ylim(0, 80)

# ── Row 3: age group, fare band, title ───────────────────────────────────────
# 3-0  Age group vs survival
ax30 = fig.add_subplot(gs[3, 0])
ag_surv = surv_pct("AgeGroup")
ax30.bar(ag_surv["AgeGroup"].astype(str), ag_surv["Rate"],
         color="#5dade2", edgecolor="white")
ax30.axhline(df["Survived"].mean()*100, color="red", linestyle="--", lw=1.5,
             label=f"Overall {df['Survived'].mean()*100:.1f}%")
ax30.set_title("Survival Rate by Age Group")
ax30.set_xlabel("Age Group")
ax30.set_ylabel("Survival Rate (%)")
ax30.legend(fontsize=8)
ax30.tick_params(axis="x", labelsize=8)

# 3-1  Fare band vs survival
ax31 = fig.add_subplot(gs[3, 1])
fb_surv = surv_pct("FareBand")
ax31.bar(fb_surv["FareBand"].astype(str), fb_surv["Rate"],
         color="#a29bfe", edgecolor="white")
ax31.axhline(df["Survived"].mean()*100, color="red", linestyle="--", lw=1.5)
ax31.set_title("Survival Rate by Fare Band")
ax31.set_xlabel("Fare Band")
ax31.set_ylabel("Survival Rate (%)")
ax31.tick_params(axis="x", labelsize=8)

# 3-2  Title vs survival
ax32 = fig.add_subplot(gs[3, 2])
title_surv = surv_pct("Title").sort_values("Rate", ascending=True)
ax32.barh(title_surv["Title"], title_surv["Rate"], color="#fd79a8", edgecolor="white")
ax32.axvline(df["Survived"].mean()*100, color="navy", linestyle="--", lw=1.5)
ax32.set_title("Survival Rate by Title (Name-Derived)")
ax32.set_xlabel("Survival Rate (%)")
ax32.tick_params(axis="y", labelsize=8)

# ── Row 4: heatmaps ───────────────────────────────────────────────────────────
# 4-0  Correlation heatmap
ax40 = fig.add_subplot(gs[4, 0:2])
numeric_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare",
                "FamilySize", "IsAlone"]
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=ax40, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, linewidths=0.5, annot_kws={"size": 8},
            cbar_kws={"shrink": 0.6})
ax40.set_title("Correlation Heatmap (Numeric Features)")
ax40.tick_params(axis="x", rotation=30, labelsize=8)
ax40.tick_params(axis="y", rotation=0, labelsize=8)

# 4-2  Class × Sex survival pivot
ax42 = fig.add_subplot(gs[4, 2])
pivot = df.pivot_table("Survived", index="Sex", columns="Pclass", aggfunc="mean") * 100
sns.heatmap(pivot, ax=ax42, annot=True, fmt=".1f", cmap="YlGn",
            linewidths=0.5, annot_kws={"size": 10},
            cbar_kws={"label": "Survival Rate (%)"})
ax42.set_title("Survival Rate (%)\nSex × Passenger Class")
ax42.set_xlabel("Passenger Class")
ax42.set_ylabel("Sex")

plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
print(f"\n[5] Figure saved → {OUTPUT_PATH}")
plt.close()

# ── 5. Key Insights ───────────────────────────────────────────────────────────
overall_rate = df["Survived"].mean() * 100
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)

female_rate = df[df["Sex"]=="female"]["Survived"].mean()*100
male_rate   = df[df["Sex"]=="male"  ]["Survived"].mean()*100
print(f"\n► Gender gap:  Female {female_rate:.1f}% vs Male {male_rate:.1f}% survival")
print(  f"  Women survived at {female_rate/male_rate:.1f}x the rate of men.")

for cls in [1, 2, 3]:
    r = df[df["Pclass"]==cls]["Survived"].mean()*100
    print(f"► Class {cls} survival: {r:.1f}%")

print(f"\n► Children (≤12) survival: "
      f"{df[df['Age']<=12]['Survived'].mean()*100:.1f}%  "
      f"(overall {overall_rate:.1f}%)")

print(f"\n► Solo travellers survival: "
      f"{df[df['IsAlone']==1]['Survived'].mean()*100:.1f}%  "
      f"vs families: {df[df['IsAlone']==0]['Survived'].mean()*100:.1f}%")

high_fare_surv = df[df["Fare"] > 100]["Survived"].mean()*100
low_fare_surv  = df[df["Fare"] < 10 ]["Survived"].mean()*100
print(f"\n► High fare (>£100) survival: {high_fare_surv:.1f}%  "
      f"vs Low fare (<£10): {low_fare_surv:.1f}%")

print(f"\n► Missing Age:    {df['Age'].isnull().sum()} / {len(df)} "
      f"({df['Age'].isnull().mean()*100:.1f}%) — impute with median by Pclass+Sex")
print(f"► Missing Cabin:  {df['Cabin'].isnull().sum()} / {len(df)} "
      f"({df['Cabin'].isnull().mean()*100:.1f}%) — drop or encode as has_cabin flag")
print(f"► Missing Embarked: {df['Embarked'].isnull().sum()} rows — fill with mode ('S')")

print("\n► Top correlated features with Survived (abs):")
corr_surv = df[numeric_cols].corr()["Survived"].drop("Survived").abs().sort_values(ascending=False)
for feat, val in corr_surv.items():
    print(f"   {feat:15s}  r = {val:.3f}")

print("\n[Done] EDA complete.")