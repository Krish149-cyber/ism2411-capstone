"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Krish Patel
Date: December 6, 2026

Business Questions:
1. How does the default rate change as borrowers' credit scores decrease?
2. Which industries generate the most profit for the bank, and which generate the largest losses?
3. Do riskier borrowers pay enough extra interest to compensate for loan losses?
4. What percentage of total lending and default losses comes from the largest 10% of loans?

AI Disclosure: UsedAI to look up pandas and matplotlib syntax
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from math import ceil

# --- 1. LOAD ---

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "capstone_finance.csv"
CHARTS = BASE / "charts"
CHARTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print(df["Industry"].value_counts())
print("Duplicate rows:", df.duplicated().sum())

# Data quality observations:
# 5000 rows, 11 columns, 40 exact duplicates.
# Application dates have mixed formats, blanks and invalid entries.
# Region and credit score have missing values.
# Loan amount and profit contain currency symbols and commas.
# Industry names contain inconsistent formatting and misspellings.
# Three employee counts are recorded as 9999, a placeholder.
# Negative profits represent real default losses.

# --- 2. CLEAN ---

# Standardize column names for consistent references.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicates to avoid counting loans twice.
df = df.drop_duplicates().copy()

# Parse mixed date formats, then remove dates that cannot be recovered.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
df = df.dropna(subset=["application_date"]).copy()

# Convert currency text to numbers for financial calculations.
for column in ["loan_amount", "profit"]:
    df[column] = df[column].str.replace("$", "", regex=False)
    df[column] = df[column].str.replace(",", "", regex=False).astype(float)

# Keep negative profits because they represent default losses.

# Remove placeholder employee counts to avoid distorted statistics.
df = df[df["employees"] != 9999].copy()

# Preserve valid financial records even if their region is unknown.
df["region"] = df["region"].fillna("Unknown")

# Flag missing scores before filling with the median, so estimated
# scores can be excluded from credit-risk comparisons.
df["credit_score_missing"] = df["credit_score"].isna()
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Standardize industry names so all eight industries group correctly.
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({
        "Resturants": "Restaurants", "Constrction": "Construction"
})

print("\nClean shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("Remaining duplicate rows:", df.duplicated().sum())

# --- 3. DERIVED COLUMNS ---

# Group actual scores into four analytical credit bands.
df["credit_band"] = pd.cut(
    df["credit_score"], bins=[299, 619, 679, 739, 850],
    labels=["Below 620", "620-679", "680-739", "740+"]
)
df["credit_band"] = df["credit_band"].astype(str)
df.loc[df["credit_score_missing"], "credit_band"] = "Unknown"

df["is_default"] = df["loan_status"].eq("Default")
df["positive_profit"] = df["profit"].clip(lower=0)
df["default_loss"] = (-df["profit"]).where(df["is_default"], 0).clip(lower=0)

known_scores = df[~df["credit_score_missing"]].copy()
credit_order = ["Below 620", "620-679", "680-739", "740+"]

# --- 4. DESCRIPTIVE SUMMARY ---

print("\nClean descriptive statistics:")
print(df.describe())
print("\nLoan status counts:")
print(df["loan_status"].value_counts())
print("Total lending: $" + f"{df['loan_amount'].sum():,.2f}")
print("Net profit: $" + f"{df['profit'].sum():,.2f}")
print("Loans with original credit scores:", len(known_scores))

sns.set_theme(style="whitegrid")

# --- 5. BUSINESS QUESTION 1 ---
# How does the default rate change as borrowers' credit scores decrease?

default_rates = known_scores.groupby("credit_band")["is_default"].mean()
default_rates = default_rates.reindex(credit_order) * 100
print("\nQuestion 1 - Default rate (%):")
print(default_rates.round(2))

plt.figure(figsize=(8, 4.5))
bars = plt.bar(default_rates.index, default_rates.values, color="#315B81")
plt.bar_label(bars, fmt="%.1f%%", padding=3)
plt.ylim(0, default_rates.max() * 1.2)
plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit score band")
plt.ylabel("Default rate (%)")
plt.tight_layout()
plt.savefig(CHARTS / "01_default_rates.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: The observed default rate was 26.75% below 620 versus 3.39% at 740+.

# --- 6. BUSINESS QUESTION 2 ---
# Which industries generate the most profit and the largest losses?

industry_profit = df.groupby("industry")["profit"].sum().sort_values()
print("\nQuestion 2 - Net profit by industry ($):")
print(industry_profit.round(2))

profit_millions = industry_profit / 1000000
colors = ["#B64B4B" if value < 0 else "#26806A" for value in profit_millions]
plt.figure(figsize=(8, 4.5))
plt.barh(profit_millions.index, profit_millions.values, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Net Loan Profit by Industry")
plt.xlabel("Net profit ($ millions)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig(CHARTS / "02_industry_profit.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: Technology earned $1.92 million while restaurants lost $4.56 million net.

# --- 7. BUSINESS QUESTION 3 ---
# Do riskier borrowers pay enough extra interest to compensate for loan losses?

risk_summary = known_scores.groupby("credit_band").agg(
    average_rate=("interest_rate", "mean"),
    total_lending=("loan_amount", "sum"),
    positive_profit=("positive_profit", "sum"),
    default_loss=("default_loss", "sum"),
    net_profit=("profit", "sum")
).reindex(credit_order)

# Normalize by dollars lent to compare differently sized credit groups.
risk_summary["profit_pct"] = 100 * risk_summary["positive_profit"] / risk_summary["total_lending"]
risk_summary["loss_pct"] = 100 * risk_summary["default_loss"] / risk_summary["total_lending"]
risk_summary["net_pct"] = 100 * risk_summary["net_profit"] / risk_summary["total_lending"]
print("\nQuestion 3 - Average annual rate and profit/loss to date:")
print(risk_summary.round(2).to_string())

ax = risk_summary[["profit_pct", "loss_pct"]].plot.bar(
    figsize=(8, 4.5), color=["#26806A", "#B64B4B"], rot=0
)
ax.legend(["Positive profit", "Default losses"])
plt.title("Profit and Default Losses by Credit Score")
plt.xlabel("Credit score band (average annual interest rate)")
plt.xticks(range(len(credit_order)), [
    f"{band}\n{risk_summary.loc[band, 'average_rate']:.2f}%" for band in credit_order
])
plt.ylabel("Dollars per $100 lent")
plt.tight_layout()
plt.savefig(CHARTS / "03_risk_vs_return.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: Below-620 borrowers averaged 13.77% interest but lost $6.75 net
# per $100 lent to date, versus $2.16 net profit for scores of 740+.
# Contractual annual rates are not realized returns; open loans may change.

# --- 7A. BUSINESS QUESTION 4 ---
# What share of lending and default losses comes from the largest 10% of loans?

# Round up to a whole loan; use loan ID to break equal-amount ties.
top_count = ceil(len(df) * 0.10)
largest_loans = df.sort_values(
        ["loan_amount", "loan_id"], ascending=[False, True]
).head(top_count)

lending_share = 100 * largest_loans["loan_amount"].sum() / df["loan_amount"].sum()
loss_share = 100 * largest_loans["default_loss"].sum() / df["default_loss"].sum()
print("\nQuestion 4 - Largest loans:", top_count)
print(f"Lending share: {lending_share:.2f}%")
print(f"Default loss share: {loss_share:.2f}%")
print(f"Top loan amount cutoff: ${largest_loans['loan_amount'].min():,.0f}")

shares = pd.DataFrame({
    "Largest 10%": [lending_share, loss_share],
    "Remaining loans": [100 - lending_share, 100 - loss_share]
}, index=["Total lending", "Default losses"])
ax = shares.plot.barh(stacked=True, figsize=(8, 4), color=["#315B81", "#B9C9D6"])
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", label_type="center")
plt.title("Loan Portfolio Concentration")
plt.xlabel("Share of portfolio total (%)")
plt.ylabel("Measure")
plt.xlim(0, 100)
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
plt.tight_layout()
plt.savefig(CHARTS / "04_loan_concentration.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: The 491 largest loans represent 30.11% of lending and 28.33% of default losses.

# --- 8. SAVE CLEAN DATA ---

df.to_csv(BASE / "data" / "clean_data.csv", index=False)
print("\nCapstone complete. Clean data and four charts saved.")