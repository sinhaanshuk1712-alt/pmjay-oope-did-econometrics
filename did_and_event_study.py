"""
Evaluating Public Health Insurance in India:
Two-Way Fixed Effects (TWFE) Difference-in-Differences & Event-Study Analysis
of Ayushman Bharat (PM-JAY) and State-Level Out-of-Pocket Expenditure (2014-2024)

Author: Anshuk Sinha
GitHub: https://github.com/sinhaanshuk1712-alt/pmjay-oope-did-econometrics
"""

import os
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

DATA_PATH = "nha_state_panel_2014_2024.csv"
ALT_DATA_PATH = os.path.join("data", "nha_state_panel_2014_2024.csv")
FIG_PATH = os.path.join("figures", "event_study_oope.png")
TREND_FIG_PATH = os.path.join("figures", "parallel_trends_raw.png")
OUT_TXT = os.path.join("outputs", "regression_results.txt")


def load_and_validate_data() -> pd.DataFrame:
    path = DATA_PATH if os.path.exists(DATA_PATH) else ALT_DATA_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}' or '{ALT_DATA_PATH}'. "
            "Place nha_state_panel_2014_2024.csv in the root or data/ directory."
        )

    df = pd.read_csv(path)
    required_cols = [
        "state", "fiscal_year", "year_start", "treated", "post",
        "oope_per_capita_inr", "oope_pct_the",
        "ghe_per_capita_inr", "gsdp_per_capita_inr"
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    numeric_cols = [
        "year_start", "treated", "post",
        "oope_per_capita_inr", "oope_pct_the",
        "ghe_per_capita_inr", "gsdp_per_capita_inr"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["oope_per_capita_inr", "year_start", "treated", "post"]).copy()
    if len(df) == 0:
        print("[ERROR] No valid numeric rows found in dataset.")
        sys.exit(1)

    df["treated_post"] = df["treated"] * df["post"]
    df["ln_oope"] = np.log(df["oope_per_capita_inr"])

    if df["ghe_per_capita_inr"].notna().all():
        df["ln_ghe"] = np.log(df["ghe_per_capita_inr"])
    if df["gsdp_per_capita_inr"].notna().all():
        df["ln_gsdp_pc"] = np.log(df["gsdp_per_capita_inr"])

    # Event time relative to FY 2017-18 (year_start = 2017, last full pre-PM-JAY year)
    df["event_time"] = df["year_start"] - 2017
    return df


def fit_twfe_clustered(formula: str, data: pd.DataFrame):
    """Fits Two-Way Fixed Effects OLS with state-clustered standard errors."""
    model = smf.ols(formula=formula, data=data)
    return model.fit(cov_type="cluster", cov_kwds={"groups": data["state"]})


def plot_raw_trends(df: pd.DataFrame, out_path: str):
    summary = (
        df.groupby(["year_start", "treated"], as_index=False)["oope_per_capita_inr"]
        .mean()
    )
    plt.figure(figsize=(8.5, 4.5), dpi=300)
    for grp, label, color, marker in [
        (1, "PM-JAY States (Treated, n=17)", "#1f4e79", "o"),
        (0, "Non-PM-JAY States (Control: Odisha & West Bengal, n=2)", "#c0392b", "s"),
    ]:
        sub = summary[summary["treated"] == grp]
        plt.plot(
            sub["year_start"], sub["oope_per_capita_inr"],
            label=label, color=color, marker=marker, linewidth=2
        )
    plt.axvline(2017.5, color="black", linestyle="--", linewidth=1.2, label="PM-JAY Launch (Sept 2018)")
    plt.title("Mean Per-Capita OOPE (INR): PM-JAY vs. Control States (FY 2014–15 to 2023–24)", fontsize=10.5, fontweight="bold")
    plt.xlabel("Fiscal Year Start (e.g., 2018 = FY 2018–19)")
    plt.ylabel("Mean Per-Capita OOPE (INR)")
    plt.grid(alpha=0.25)
    plt.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def run_event_study(df: pd.DataFrame, use_controls: bool, out_path: str):
    """
    Estimates dynamic treatment effects relative to FY 2017-18 (event_time = 0)
    to inspect parallel pre-trends and post-launch dynamics.
    """
    es_df = df.copy()
    event_times = sorted(es_df["event_time"].unique())
    ref_time = 0  # FY 2017-18

    term_names = []
    for k in event_times:
        if k == ref_time:
            continue
        col_name = f"ev_m{abs(k)}" if k < 0 else f"ev_p{k}"
        es_df[col_name] = ((es_df["event_time"] == k) & (es_df["treated"] == 1)).astype(int)
        term_names.append((k, col_name))

    rhs_terms = " + ".join([name for _, name in term_names])
    controls = " + ln_gsdp_pc + ln_ghe" if (use_controls and "ln_gsdp_pc" in es_df and "ln_ghe" in es_df) else ""
    formula = f"ln_oope ~ {rhs_terms}{controls} + C(state) + C(year_start)"
    res = fit_twfe_clustered(formula, es_df)

    plot_rows = [{"event_time": ref_time, "coef": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}]
    for k, name in term_names:
        coef = res.params[name]
        se = res.bse[name]
        plot_rows.append({
            "event_time": k,
            "coef": coef,
            "se": se,
            "ci_low": coef - 1.96 * se,
            "ci_high": coef + 1.96 * se,
        })
    es_results = pd.DataFrame(plot_rows).sort_values("event_time")

    plt.figure(figsize=(8.5, 4.2), dpi=300)
    plt.axhline(0, color="gray", linestyle="-", linewidth=1)
    plt.axvline(0.5, color="#c0392b", linestyle="--", linewidth=1.2, label="PM-JAY Launch (FY 2018–19)")
    plt.errorbar(
        es_results["event_time"],
        es_results["coef"],
        yerr=1.96 * es_results["se"],
        fmt="o-",
        color="#1f4e79",
        ecolor="#5b84b1",
        elinewidth=1.5,
        capsize=4,
        linewidth=2,
        label="Event-Study Estimate (95% CI, State-Clustered)"
    )
    plt.title("Event-Study Estimates: ln(Per-Capita OOPE) Relative to FY 2017–18", fontsize=10.5, fontweight="bold")
    plt.xlabel("Years Relative to FY 2017–18 (0 = Last Pre-Treatment Year)")
    plt.ylabel("Estimated Effect on ln(Per-Capita OOPE)")
    plt.xticks(es_results["event_time"])
    plt.grid(alpha=0.25)
    plt.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

    return res, es_results


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    df = load_and_validate_data()
    has_controls = ("ln_gsdp_pc" in df.columns) and ("ln_ghe" in df.columns)

    # Model 1: Baseline TWFE DiD (2014-24)
    m1 = fit_twfe_clustered("ln_oope ~ treated_post + C(state) + C(year_start)", df)

    # Model 2: TWFE DiD + Macro/Fiscal Controls (2014-24)
    m2 = None
    if has_controls:
        m2 = fit_twfe_clustered(
            "ln_oope ~ treated_post + ln_gsdp_pc + ln_ghe + C(state) + C(year_start)",
            df.dropna(subset=["ln_gsdp_pc", "ln_ghe"])
        )

    # Model 3: Robustness Check Excluding COVID-19 Shock Year (FY 2020-21)
    df_nocovid = df[df["year_start"] != 2020].copy()
    f3 = (
        "ln_oope ~ treated_post + ln_gsdp_pc + ln_ghe + C(state) + C(year_start)"
        if has_controls else
        "ln_oope ~ treated_post + C(state) + C(year_start)"
    )
    m3 = fit_twfe_clustered(f3, df_nocovid)

    # Model 4: Secondary Outcome (OOPE % of Total Health Expenditure)
    m4 = None
    if df["oope_pct_the"].notna().all():
        f4 = (
            "oope_pct_the ~ treated_post + ln_gsdp_pc + ln_ghe + C(state) + C(year_start)"
            if has_controls else
            "oope_pct_the ~ treated_post + C(state) + C(year_start)"
        )
        m4 = fit_twfe_clustered(f4, df)

    # Model 5 & 6: NSS-75 Survey-Consistent Subsample (FY 2017-18 to FY 2023-24)
    df_nss75 = df[df["year_start"] >= 2017].copy()
    f5 = (
        "ln_oope ~ treated_post + ln_gsdp_pc + ln_ghe + C(state) + C(year_start)"
        if has_controls else
        "ln_oope ~ treated_post + C(state) + C(year_start)"
    )
    m5 = fit_twfe_clustered(f5, df_nss75)

    f6 = (
        "oope_pct_the ~ treated_post + ln_gsdp_pc + ln_ghe + C(state) + C(year_start)"
        if has_controls else
        "oope_pct_the ~ treated_post + C(state) + C(year_start)"
    )
    m6 = fit_twfe_clustered(f6, df_nss75)

    # Plots & Event Study
    plot_raw_trends(df, TREND_FIG_PATH)
    _, es_table = run_event_study(df, use_controls=has_controls, out_path=FIG_PATH)

    # Export readable summary
    lines = []
    lines.append("=== PM-JAY TWFE DIFFERENCE-IN-DIFFERENCES RESULTS ===\n")
    lines.append(f"Sample observations: {len(df)} | States: {df['state'].nunique()}\n")
    for label, mod in [
        ("Model 1: Baseline TWFE (2014-24, ln OOPE)", m1),
        ("Model 2: TWFE + Macro/GHE Controls (2014-24, ln OOPE)", m2),
        ("Model 3: Excl. COVID Year 2020-21 (ln OOPE)", m3),
        ("Model 4: Secondary Outcome (2014-24, OOPE % THE)", m4),
        ("Model 5: NSS-75 Consistent (2017-24, ln OOPE)", m5),
        ("Model 6: NSS-75 Consistent (2017-24, OOPE % THE)", m6),
    ]:
        if mod is None:
            continue
        b = mod.params["treated_post"]
        se = mod.bse["treated_post"]
        p = mod.pvalues["treated_post"]
        lines.append(f"{label}:")
        lines.append(f"  beta_DiD = {b:.4f} | Clustered SE = {se:.4f} | p-value = {p:.4f} | R2 = {mod.rsquared:.4f} | N = {int(mod.nobs)}\n")

    lines.append("\n=== EVENT-STUDY COEFFICIENTS (REF: FY 2017-18) ===\n")
    lines.append(es_table.to_string(index=False))

    output_text = "\n".join(lines)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(output_text)
    print(f"\nSaved figures to {FIG_PATH} and {TREND_FIG_PATH}")
    print(f"Saved regression summary to {OUT_TXT}")


if __name__ == "__main__":
    main()
