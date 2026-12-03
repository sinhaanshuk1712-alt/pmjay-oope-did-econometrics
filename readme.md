# Evaluating Public Health Insurance in India: A Difference-in-Differences Analysis of Ayushman Bharat (PM-JAY) and Out-of-Pocket Expenditure (2014–2024)

**Author:** Anshuk Sinha  
**Repository:** `github.com/sinhaanshuk1712-alt/pmjay-oope-did-econometrics`

## Overview
This independent econometrics project evaluates the incremental causal effect of India's federal public health insurance program, **Ayushman Bharat – Pradhan Mantri Jan Arogya Yojana (PM-JAY)** (launched September 23, 2018), on state-level **Out-of-Pocket Health Expenditure (OOPE)** from **FY 2014–15 to FY 2023–24** ($N = 188$ state-year observations across 19 major states).

## Natural Experiment & Identification Strategy
- **Pre-Treatment Window:** FY 2014–15 through FY 2017–18 (`event_time` from `-3` to `0`)
- **Post-Treatment Window:** FY 2018–19 through FY 2023–24 (`event_time` from `+1` to `+6`)
- **Treated Group:** 17 major Indian states that implemented PM-JAY upon launch in 2018. *(Telangana is excluded from the clean 2018 baseline because it adopted PM-JAY mid-panel in May 2021, and Jammu & Kashmir is excluded due to its 2019 reorganization.)*
- **Control Group:** **Odisha and West Bengal**, which did not implement federal PM-JAY during the 2018–2024 window covered by the NHA series. *(NCT of Delhi is omitted from NHA Table A.6 state OOPE tables.)*
- **Policy Nuance:** Because Odisha and West Bengal operated parallel state-funded health schemes during this window (such as Odisha's *Biju Swasthya Kalyan Yojana* and West Bengal's *Swasthya Sathi*), the Difference-in-Differences estimator isolates the **incremental effect of federal PM-JAY adoption** relative to state-run alternatives.

## Econometric Specification
We estimate a Two-Way Fixed Effects (TWFE) Difference-in-Differences model with state-clustered standard errors:

```text
ln(OOPE_st) = alpha_s + gamma_t + beta_DiD * (Treated_s * Post_t) + delta_1 * ln(GSDP per Capita_st) + delta_2 * ln(GHE per Capita_st) + epsilon_st
```

Where `alpha_s` are state fixed effects, `gamma_t` are fiscal-year fixed effects, and state-level per-capita GSDP and per-capita Government Health Expenditure (GHE) control for income growth and public health spending. Parallel pre-trends are evaluated via a dynamic event-study regression anchored to **FY 2017–18** (`event_time = 0`), alongside robustness checks excluding the FY 2020–21 COVID-19 shock year and isolating the NSS-75-consistent subsample (`FY 2017–18` to `FY 2023–24`).

## Data Sources (Public & Verifiable)
- **National Health Accounts (NHA) Estimates for India (FY 2014–15 through FY 2023–24)** — National Health Systems Resource Centre (NHSRC), Ministry of Health & Family Welfare (`nhsrcindia.org/national-health-accounts-records`). State-wise Per-Capita OOPE, OOPE % of THE, Per-Capita GHE, Population, and GSDP are compiled directly from **Table A.6** (*Key Health Financing Indicators for Select States*) across all ten annual NHA reports.

## How to Run
```bash
pip install -r requirements.txt
python did_and_event_study.py
```

Outputs are automatically written to:
- `outputs/regression_results.txt`
- `figures/parallel_trends_raw.png`
- `figures/event_study_oope.png`