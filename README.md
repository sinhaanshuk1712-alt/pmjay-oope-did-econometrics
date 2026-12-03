# Evaluating Public Health Insurance in India: A Difference-in-Differences Analysis of Ayushman Bharat (PM-JAY) and Out-of-Pocket Expenditure (2013–2023)

**Author:** Anshuk Sinha  
**Repository:** `github.com/sinhaanshuk1712-alt/pmjay-oope-did-econometrics`

## Overview
This independent econometrics project evaluates the incremental causal effect of India's federal public health insurance program, **Ayushman Bharat – Pradhan Mantri Jan Arogya Yojana (PM-JAY)** (launched September 23, 2018), on state-level **Out-of-Pocket Health Expenditure (OOPE)** from **FY 2013–14 to FY 2022–23**.

## Natural Experiment & Identification Strategy
- **Pre-Treatment Window:** FY 2013–14 through FY 2017–18 (5 fiscal years)
- **Post-Treatment Window:** FY 2018–19 through FY 2022–23 (5 fiscal years)
- **Treated Group:** Major Indian states that implemented PM-JAY upon launch in 2018.
- **Control Group:** **Odisha, West Bengal, and NCT of Delhi**, which did not implement federal PM-JAY during the 2018–2023 period. *(Telangana is excluded from the clean 2018 baseline because it adopted PM-JAY mid-panel in May 2021.)*
- **Policy Nuance:** Because Odisha and West Bengal operated parallel state-funded health schemes during this window, the Difference-in-Differences estimator isolates the **incremental effect of federal PM-JAY adoption** relative to state-run alternatives.

## Econometric Specification
We estimate a Two-Way Fixed Effects (TWFE) Difference-in-Differences model with state-clustered standard errors:

```text
ln(OOPE_st) = alpha_s + gamma_t + beta_DiD * (Treated_s * Post_t) + delta * X_st + epsilon_st
```

Where `alpha_s` are state fixed effects, `gamma_t` are fiscal-year fixed effects, and `X_st` includes log Per-Capita NSDP (constant prices) and log State Government Health Expenditure (GHE). Parallel pre-trends are evaluated via a dynamic event-study regression anchored to **FY 2017–18** (`event_time = 0`).

## Data Sources (Public & Verifiable)
1. **National Health Accounts (NHA) Estimates for India (FY 2013–14 to FY 2022–23)** — National Health Systems Resource Centre (NHSRC), Ministry of Health & Family Welfare (`nhsrcindia.org/national-health-accounts-records`). Extract state-wise Per-Capita OOPE, OOPE % of THE, and Per-Capita GHE from *Key Health Financing Indicators for Select States*.
2. **Reserve Bank of India (RBI) Handbook of Statistics on Indian States** (`rbi.org.in`). Extract state-wise Per-Capita Net State Domestic Product (NSDP) at constant prices.

## How to Run
```bash
pip install -r requirements.txt
# 1. Populate official NHA and RBI numbers in data/nha_state_panel_2013_2023.csv
# 2. Run the TWFE DiD and Event-Study script:
python src/did_and_event_study.py
```

Outputs are automatically written to:
- `outputs/regression_results.txt`
- `figures/parallel_trends_raw.png`
- `figures/event_study_oope.png`
