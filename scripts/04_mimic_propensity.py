#!/usr/bin/env python3
"""
Phase 1D: MIMIC-IV propensity-score matched NNT computation.

Computes NNTs for 15 ICU interventions using propensity-score matching on
MIMIC-IV data (45.9 GB DuckDB). For each intervention:
  1. Build treatment/control cohort via SQL on MIMIC-IV
  2. Extract covariates (age, gender, admission type, comorbidities, ICU LOS)
  3. Estimate propensity scores via logistic regression
  4. 1:1 nearest-neighbor matching within caliper
  5. Check covariate balance (SMD < 0.1)
  6. Compute ARR, NNT, 95% CI
  7. Rosenbaum sensitivity analysis

Outputs:
  - data/tier3b_mimic/mimic_nnt.csv
  - data/tier3b_mimic/cohort_summaries.json
  - data/tier3b_mimic/balance_diagnostics/ (per-intervention SMDs)
  - data/gates/gate_04.json
  - data/nnt-paper.duckdb (mimic_nnt table)
"""

import json
import csv
import math
import sys
import traceback
from pathlib import Path
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.spatial import KDTree
from scipy.special import expit  # logistic function


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TIER3B_DIR = DATA_DIR / "tier3b_mimic"
BALANCE_DIR = TIER3B_DIR / "balance_diagnostics"
DB_PATH = DATA_DIR / "nnt-paper.duckdb"
MIMIC_PATH = Path(os.environ.get(
    "MIMIC_IV_PATH",
    "C:/Users/Shuha/projects/mimic-research/mimic_iv.duckdb"
))

# ---------------------------------------------------------------------------
# Comorbidity SQL fragment (Elixhauser-lite)
# Returns one row per hadm_id with binary flags for 7 comorbidity groups.
# ---------------------------------------------------------------------------
COMORBIDITY_CTE = """
comorbidities AS (
    SELECT
        hadm_id,
        MAX(CASE WHEN (icd_version = 9 AND icd_code LIKE '428%')
                   OR (icd_version = 10 AND icd_code LIKE 'I50%') THEN 1 ELSE 0 END) AS cm_chf,
        MAX(CASE WHEN (icd_version = 9 AND icd_code LIKE '250%')
                   OR (icd_version = 10 AND icd_code LIKE 'E11%') THEN 1 ELSE 0 END) AS cm_diabetes,
        MAX(CASE WHEN (icd_version = 9 AND icd_code LIKE '585%')
                   OR (icd_version = 10 AND icd_code LIKE 'N18%') THEN 1 ELSE 0 END) AS cm_renal,
        MAX(CASE WHEN (icd_version = 9 AND icd_code LIKE '571%')
                   OR (icd_version = 10 AND (icd_code LIKE 'K70%' OR icd_code LIKE 'K74%')) THEN 1 ELSE 0 END) AS cm_liver,
        MAX(CASE WHEN (icd_version = 9 AND icd_code LIKE '496%')
                   OR (icd_version = 10 AND icd_code LIKE 'J44%') THEN 1 ELSE 0 END) AS cm_copd,
        MAX(CASE WHEN (icd_version = 9 AND icd_code >= '140' AND icd_code < '240')
                   OR (icd_version = 10 AND icd_code >= 'C00' AND icd_code < 'C98') THEN 1 ELSE 0 END) AS cm_cancer,
        MAX(CASE WHEN (icd_version = 9 AND icd_code LIKE '401%')
                   OR (icd_version = 10 AND icd_code LIKE 'I10%') THEN 1 ELSE 0 END) AS cm_hypertension
    FROM mimic.main.diagnoses_icd
    GROUP BY hadm_id
)
"""

# Covariate column names (must match what build_cohort returns)
COVARIATE_COLS = [
    "age", "gender_m",
    "adm_emergency", "adm_elective", "adm_urgent",
    "cm_chf", "cm_diabetes", "cm_renal", "cm_liver",
    "cm_copd", "cm_cancer", "cm_hypertension",
    "icu_los",
]

# ---------------------------------------------------------------------------
# Sepsis / Septic-shock diagnosis filters
# ---------------------------------------------------------------------------
SEPSIS_ICD_FILTER = """
(
    (icd_version = 10 AND icd_code IN ('A419','R6521','R6520','A4151','A4189','A4101','A4159',
                                        'A400','A401','A403','A408','A409','A4150','A4102'))
    OR (icd_version = 9 AND icd_code IN ('99591','99592','78552'))
)
"""

SEPTIC_SHOCK_ICD_FILTER = """
(
    (icd_version = 10 AND icd_code IN ('R6521'))
    OR (icd_version = 9 AND icd_code IN ('78552','99592'))
)
"""

AF_ICD_FILTER = """
(
    (icd_version = 10 AND icd_code LIKE 'I48%')
    OR (icd_version = 9 AND icd_code = '42731')
)
"""

AKI_ICD_FILTER = """
(
    (icd_version = 10 AND icd_code LIKE 'N17%')
    OR (icd_version = 9 AND (icd_code LIKE '584%' OR icd_code = '5849'))
)
"""

ARDS_ICD_FILTER = """
(
    (icd_version = 10 AND icd_code = 'J80')
    OR (icd_version = 9 AND icd_code IN ('51881','5185'))
)
"""

# ---------------------------------------------------------------------------
# Antibiotic drug names (case-insensitive LIKE patterns)
# ---------------------------------------------------------------------------
ANTIBIOTIC_PATTERNS = [
    "%ceftriaxone%", "%vancomycin%", "%piperacillin%", "%meropenem%",
    "%levofloxacin%", "%cefepime%", "%azithromycin%", "%ciprofloxacin%",
    "%metronidazole%", "%ampicillin%", "%ceftazidime%", "%cefazolin%",
    "%linezolid%", "%daptomycin%", "%ertapenem%", "%imipenem%",
    "%gentamicin%", "%tobramycin%", "%amikacin%", "%trimethoprim%",
    "%doxycycline%", "%clindamycin%",
]

# Statin drug names
STATIN_PATTERNS = [
    "%atorvastatin%", "%simvastatin%", "%rosuvastatin%",
    "%pravastatin%", "%lovastatin%", "%fluvastatin%", "%pitavastatin%",
]

# Enteral nutrition itemids (from inputevents, category 'Nutrition - Enteral')
ENTERAL_ITEMIDS = [
    228351, 225936, 229296, 229009, 229297, 229011, 229014, 229013,
    229295, 229010, 225970, 227695, 228135, 226880, 228367, 229012,
    227975,
]


# ===================================================================
# Intervention definitions
# ===================================================================

def _like_or(col: str, patterns: list[str]) -> str:
    """Build a SQL OR chain of LIKE clauses."""
    clauses = [f"LOWER({col}) LIKE '{p}'" for p in patterns]
    return "(" + " OR ".join(clauses) + ")"


INTERVENTIONS = [
    # ------------------------------------------------------------------
    # 1. Early antibiotics (<1h) vs late (>3h) in sepsis
    # ------------------------------------------------------------------
    {
        "name": "Early antibiotics for sepsis",
        "condition": "Sepsis",
        "outcome": "Hospital mortality",
        "query": f"""
WITH sepsis_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {SEPSIS_ICD_FILTER}
),
first_abx AS (
    SELECT p.hadm_id, MIN(p.starttime) AS abx_time
    FROM mimic.main.prescriptions p
    WHERE {_like_or('p.drug', ANTIBIOTIC_PATTERNS)}
      AND p.route IN ('IV','IVPB','IV DRIP','IM')
    GROUP BY p.hadm_id
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        EXTRACT(EPOCH FROM (fab.abx_time - a.admittime)) / 3600.0 AS hours_to_abx,
        CASE WHEN EXTRACT(EPOCH FROM (fab.abx_time - a.admittime)) / 3600.0 <= 1 THEN 1
             WHEN EXTRACT(EPOCH FROM (fab.abx_time - a.admittime)) / 3600.0 > 3 THEN 0
             ELSE NULL END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN sepsis_pts sp ON a.hadm_id = sp.hadm_id
    JOIN first_abx fab ON a.hadm_id = fab.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE treated IS NOT NULL AND icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 2. Vasopressin added vs norepinephrine alone in septic shock
    # ------------------------------------------------------------------
    {
        "name": "Vasopressin added for septic shock",
        "condition": "Septic shock",
        "outcome": "Hospital mortality",
        "query": f"""
WITH shock_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {SEPTIC_SHOCK_ICD_FILTER}
),
norepi_pts AS (
    SELECT DISTINCT ie.hadm_id
    FROM mimic.main.inputevents ie
    JOIN mimic.main.d_items di ON ie.itemid = di.itemid
    WHERE LOWER(di.label) LIKE '%norepinephrine%'
),
vaso_pts AS (
    SELECT DISTINCT ie.hadm_id
    FROM mimic.main.inputevents ie
    JOIN mimic.main.d_items di ON ie.itemid = di.itemid
    WHERE LOWER(di.label) LIKE '%vasopressin%'
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN vp.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN shock_pts sp ON a.hadm_id = sp.hadm_id
    JOIN norepi_pts np ON a.hadm_id = np.hadm_id
    LEFT JOIN vaso_pts vp ON a.hadm_id = vp.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 3. Corticosteroids for septic shock
    # ------------------------------------------------------------------
    {
        "name": "Corticosteroids for septic shock",
        "condition": "Septic shock",
        "outcome": "Hospital mortality",
        "query": f"""
WITH shock_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {SEPTIC_SHOCK_ICD_FILTER}
),
steroid_pts AS (
    SELECT DISTINCT p.hadm_id
    FROM mimic.main.prescriptions p
    WHERE LOWER(p.drug) LIKE '%hydrocortisone%'
       OR LOWER(p.drug) LIKE '%methylprednisolone%'
       OR LOWER(p.drug) LIKE '%dexamethasone%'
       OR LOWER(p.drug) LIKE '%prednisone%'
       OR LOWER(p.drug) LIKE '%prednisolone%'
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN st.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN shock_pts sp ON a.hadm_id = sp.hadm_id
    LEFT JOIN steroid_pts st ON a.hadm_id = st.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 4. Low tidal volume ventilation (ARDS + mech vent)
    #    Use chartevents itemid 224685 (Tidal Volume observed).
    #    Treatment = median TV/kg PBW <= 6 ml/kg (approximate via TV <= 450ml)
    #    vs > 8 ml/kg (TV > 550ml). Simplification: no PBW data, use absolute
    #    thresholds 6 * ~70kg = 420 as cut for low vs > 560 for high.
    # ------------------------------------------------------------------
    {
        "name": "Low tidal volume ventilation for ARDS",
        "condition": "ARDS, mechanically ventilated",
        "outcome": "Hospital mortality",
        "query": f"""
WITH ards_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {ARDS_ICD_FILTER}
),
vent_pts AS (
    SELECT DISTINCT pe.hadm_id
    FROM mimic.main.procedureevents pe
    WHERE pe.itemid = 225792
),
tv_data AS (
    SELECT ce.hadm_id,
           PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ce.valuenum) AS median_tv
    FROM mimic.main.chartevents ce
    WHERE ce.itemid = 224685
      AND ce.valuenum > 100 AND ce.valuenum < 1500
    GROUP BY ce.hadm_id
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN tv.median_tv <= 420 THEN 1
             WHEN tv.median_tv >= 560 THEN 0
             ELSE NULL END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN ards_pts ap ON a.hadm_id = ap.hadm_id
    JOIN vent_pts vp ON a.hadm_id = vp.hadm_id
    JOIN tv_data tv ON a.hadm_id = tv.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE treated IS NOT NULL AND icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 5. Prone positioning (ARDS)
    #    MIMIC-IV has no reliable structured prone positioning data.
    # ------------------------------------------------------------------
    {
        "name": "Prone positioning for ARDS",
        "condition": "ARDS",
        "outcome": "Hospital mortality",
        "query": None,  # Not feasible
        "skip_reason": "No structured prone positioning data in MIMIC-IV.",
    },
    # ------------------------------------------------------------------
    # 6. Restrictive vs liberal transfusion (ICU patients)
    #    Liberal: >= 4 PRBC units during stay. Restrictive: 1-2 units.
    #    Compare among ICU patients who received any PRBC.
    # ------------------------------------------------------------------
    {
        "name": "Restrictive vs liberal transfusion",
        "condition": "ICU patients receiving PRBC",
        "outcome": "Hospital mortality",
        "query": f"""
WITH prbc_counts AS (
    SELECT ie.hadm_id, COUNT(*) AS prbc_units
    FROM mimic.main.inputevents ie
    WHERE ie.itemid = 225168
    GROUP BY ie.hadm_id
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN pc.prbc_units BETWEEN 1 AND 2 THEN 1
             WHEN pc.prbc_units >= 4 THEN 0
             ELSE NULL END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN prbc_counts pc ON a.hadm_id = pc.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE treated IS NOT NULL AND icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 7. Early RRT (<24h from ICU admit) vs late (>48h) in AKI
    # ------------------------------------------------------------------
    {
        "name": "Early RRT for AKI",
        "condition": "AKI Stage 3",
        "outcome": "Hospital mortality",
        "query": f"""
WITH aki_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {AKI_ICD_FILTER}
),
first_rrt AS (
    SELECT pe.hadm_id, MIN(pe.starttime) AS rrt_start
    FROM mimic.main.procedureevents pe
    WHERE pe.itemid IN (225441, 225802, 225803, 225809, 225955)
    GROUP BY pe.hadm_id
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        EXTRACT(EPOCH FROM (rrt.rrt_start - ic.intime)) / 3600.0 AS hours_to_rrt,
        CASE WHEN EXTRACT(EPOCH FROM (rrt.rrt_start - ic.intime)) / 3600.0 <= 24 THEN 1
             WHEN EXTRACT(EPOCH FROM (rrt.rrt_start - ic.intime)) / 3600.0 > 48 THEN 0
             ELSE NULL END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN aki_pts ak ON a.hadm_id = ak.hadm_id
    JOIN first_rrt rrt ON a.hadm_id = rrt.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE treated IS NOT NULL AND icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 8. Beta-blockers for AF with sepsis
    # ------------------------------------------------------------------
    {
        "name": "Beta-blockers for AF with sepsis",
        "condition": "Atrial fibrillation with sepsis",
        "outcome": "Hospital mortality",
        "query": f"""
WITH sepsis_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {SEPSIS_ICD_FILTER}
),
af_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {AF_ICD_FILTER}
),
bb_pts AS (
    SELECT DISTINCT p.hadm_id
    FROM mimic.main.prescriptions p
    WHERE LOWER(p.drug) LIKE '%metoprolol%'
       OR LOWER(p.drug) LIKE '%labetalol%'
       OR LOWER(p.drug) LIKE '%atenolol%'
       OR LOWER(p.drug) LIKE '%esmolol%'
       OR LOWER(p.drug) LIKE '%propranolol%'
       OR LOWER(p.drug) LIKE '%carvedilol%'
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN bb.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN sepsis_pts sp ON a.hadm_id = sp.hadm_id
    JOIN af_pts afp ON a.hadm_id = afp.hadm_id
    LEFT JOIN bb_pts bb ON a.hadm_id = bb.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 9. Heparin prophylaxis in ICU patients
    #    Treatment: SC heparin. Control: no heparin of any kind.
    #    Exclude patients on therapeutic (IV) heparin.
    # ------------------------------------------------------------------
    {
        "name": "Heparin prophylaxis in ICU",
        "condition": "ICU patients",
        "outcome": "Hospital mortality",
        "query": f"""
WITH sc_heparin AS (
    SELECT DISTINCT p.hadm_id
    FROM mimic.main.prescriptions p
    WHERE LOWER(p.drug) LIKE '%heparin%'
      AND p.route = 'SC'
      AND LOWER(p.drug) NOT LIKE '%flush%'
      AND LOWER(p.drug) NOT LIKE '%dwell%'
      AND LOWER(p.drug) NOT LIKE '%lock%'
),
iv_heparin AS (
    SELECT DISTINCT p.hadm_id
    FROM mimic.main.prescriptions p
    WHERE LOWER(p.drug) LIKE '%heparin%'
      AND p.route IN ('IV','IVPB','IV DRIP')
      AND LOWER(p.drug) NOT LIKE '%flush%'
      AND LOWER(p.drug) NOT LIKE '%dwell%'
      AND LOWER(p.drug) NOT LIKE '%lock%'
),
any_heparin AS (
    SELECT DISTINCT p.hadm_id
    FROM mimic.main.prescriptions p
    WHERE LOWER(p.drug) LIKE '%heparin%'
      AND LOWER(p.drug) NOT LIKE '%flush%'
      AND LOWER(p.drug) NOT LIKE '%dwell%'
      AND LOWER(p.drug) NOT LIKE '%lock%'
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN sch.hadm_id IS NOT NULL THEN 1
             WHEN ah.hadm_id IS NULL THEN 0
             ELSE NULL END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    LEFT JOIN sc_heparin sch ON a.hadm_id = sch.hadm_id
    LEFT JOIN iv_heparin ivh ON a.hadm_id = ivh.hadm_id
    LEFT JOIN any_heparin ah ON a.hadm_id = ah.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
    WHERE ivh.hadm_id IS NULL
)
SELECT * FROM base
WHERE treated IS NOT NULL AND icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 10. PPI for ICU stress ulcer prophylaxis
    # ------------------------------------------------------------------
    {
        "name": "PPI for stress ulcer prophylaxis",
        "condition": "ICU patients",
        "outcome": "Hospital mortality",
        "query": f"""
WITH ppi_pts AS (
    SELECT DISTINCT p.hadm_id
    FROM mimic.main.prescriptions p
    WHERE LOWER(p.drug) LIKE '%pantoprazole%'
       OR LOWER(p.drug) LIKE '%omeprazole%'
       OR LOWER(p.drug) LIKE '%esomeprazole%'
       OR LOWER(p.drug) LIKE '%lansoprazole%'
       OR LOWER(p.drug) LIKE '%rabeprazole%'
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN pp.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    LEFT JOIN ppi_pts pp ON a.hadm_id = pp.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 11. Insulin infusion (tight glycemic control) in ICU
    #     Treatment: received continuous insulin infusion (inputevents itemid 223258)
    #     Control: no insulin infusion during ICU stay
    # ------------------------------------------------------------------
    {
        "name": "Insulin infusion for ICU hyperglycemia",
        "condition": "ICU patients",
        "outcome": "Hospital mortality",
        "query": f"""
WITH insulin_infusion_pts AS (
    SELECT DISTINCT ie.hadm_id
    FROM mimic.main.inputevents ie
    WHERE ie.itemid = 223258
      AND ie.ordercategorydescription = 'Continuous Med'
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN iip.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    LEFT JOIN insulin_infusion_pts iip ON a.hadm_id = iip.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 12. Sedation interruption (daily wake-up trial)
    #     Not reliably identifiable in MIMIC-IV structured data.
    # ------------------------------------------------------------------
    {
        "name": "Daily sedation interruption",
        "condition": "Mechanically ventilated",
        "outcome": "Hospital mortality",
        "query": None,
        "skip_reason": "Daily sedation interruption protocols cannot be reliably identified from MIMIC-IV structured data.",
    },
    # ------------------------------------------------------------------
    # 13. Albumin resuscitation in sepsis
    # ------------------------------------------------------------------
    {
        "name": "Albumin resuscitation for sepsis",
        "condition": "Sepsis",
        "outcome": "Hospital mortality",
        "query": f"""
WITH sepsis_pts AS (
    SELECT DISTINCT d.hadm_id
    FROM mimic.main.diagnoses_icd d
    WHERE {SEPSIS_ICD_FILTER}
),
albumin_pts AS (
    SELECT DISTINCT ie.hadm_id
    FROM mimic.main.inputevents ie
    WHERE ie.itemid IN (220862, 220864)
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN alb.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    JOIN sepsis_pts sp ON a.hadm_id = sp.hadm_id
    LEFT JOIN albumin_pts alb ON a.hadm_id = alb.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 14. Early enteral nutrition in ICU
    #     Treatment: enteral nutrition started within 48h of ICU admission
    #     Control: no enteral nutrition within 48h (or none at all)
    # ------------------------------------------------------------------
    {
        "name": "Early enteral nutrition in ICU",
        "condition": "ICU patients",
        "outcome": "Hospital mortality",
        "query": f"""
WITH first_enteral AS (
    SELECT ie.hadm_id, MIN(ie.starttime) AS enteral_start
    FROM mimic.main.inputevents ie
    WHERE ie.itemid IN ({','.join(str(x) for x in ENTERAL_ITEMIDS)})
    GROUP BY ie.hadm_id
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN fe.hadm_id IS NOT NULL
                  AND EXTRACT(EPOCH FROM (fe.enteral_start - ic.intime)) / 3600.0 <= 48 THEN 1
             WHEN fe.hadm_id IS NULL THEN 0
             ELSE NULL END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    LEFT JOIN first_enteral fe ON a.hadm_id = fe.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE treated IS NOT NULL AND icu_los IS NOT NULL AND age >= 18
""",
    },
    # ------------------------------------------------------------------
    # 15. Statin continuation in ICU
    #     Treatment: received statin during ICU stay
    #     Control: no statin during ICU stay
    # ------------------------------------------------------------------
    {
        "name": "Statin continuation in ICU",
        "condition": "ICU patients",
        "outcome": "Hospital mortality",
        "query": f"""
WITH statin_pts AS (
    SELECT DISTINCT p.hadm_id
    FROM mimic.main.prescriptions p
    WHERE {_like_or('p.drug', STATIN_PATTERNS)}
),
{COMORBIDITY_CTE},
base AS (
    SELECT
        a.hadm_id,
        pat.anchor_age AS age,
        CASE WHEN pat.gender = 'M' THEN 1 ELSE 0 END AS gender_m,
        CASE WHEN a.admission_type LIKE '%EMERGENCY%' THEN 1 ELSE 0 END AS adm_emergency,
        CASE WHEN a.admission_type LIKE '%ELECTIVE%' THEN 1 ELSE 0 END AS adm_elective,
        CASE WHEN a.admission_type LIKE '%URGENT%' THEN 1 ELSE 0 END AS adm_urgent,
        COALESCE(cm.cm_chf, 0) AS cm_chf,
        COALESCE(cm.cm_diabetes, 0) AS cm_diabetes,
        COALESCE(cm.cm_renal, 0) AS cm_renal,
        COALESCE(cm.cm_liver, 0) AS cm_liver,
        COALESCE(cm.cm_copd, 0) AS cm_copd,
        COALESCE(cm.cm_cancer, 0) AS cm_cancer,
        COALESCE(cm.cm_hypertension, 0) AS cm_hypertension,
        ic.los AS icu_los,
        a.hospital_expire_flag AS outcome,
        CASE WHEN stp.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS treated
    FROM mimic.main.admissions a
    JOIN mimic.main.patients pat ON a.subject_id = pat.subject_id
    JOIN mimic.main.icustays ic ON a.hadm_id = ic.hadm_id
    LEFT JOIN statin_pts stp ON a.hadm_id = stp.hadm_id
    LEFT JOIN comorbidities cm ON a.hadm_id = cm.hadm_id
)
SELECT * FROM base
WHERE icu_los IS NOT NULL AND age >= 18
""",
    },
]


# ===================================================================
# Core statistical functions
# ===================================================================

def get_mimic_connection():
    """Return a DuckDB connection with MIMIC-IV attached read-only."""
    con = duckdb.connect(str(DB_PATH))
    con.execute(f"ATTACH '{MIMIC_PATH}' AS mimic (READ_ONLY)")
    return con


def build_cohort(con, intervention: dict) -> pd.DataFrame | None:
    """Execute the cohort query and return a DataFrame with covariates + treatment + outcome."""
    query = intervention.get("query")
    if query is None:
        return None

    try:
        df = con.execute(query).fetchdf()
    except Exception as e:
        print(f"    SQL error: {e}")
        return None

    if df is None or len(df) == 0:
        return None

    # Keep only one ICU stay per hadm_id (first stay)
    df = df.drop_duplicates(subset=["hadm_id"], keep="first")

    # Ensure numeric types
    for col in COVARIATE_COLS + ["treated", "outcome"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing covariates or outcome
    essential_cols = [c for c in COVARIATE_COLS if c in df.columns] + ["treated", "outcome"]
    df = df.dropna(subset=essential_cols)

    return df


def compute_propensity_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Fit logistic regression on covariates to estimate propensity scores."""
    available_covs = [c for c in COVARIATE_COLS if c in df.columns]
    X = df[available_covs].values.astype(float)
    y = df["treated"].values.astype(int)

    # Standardize continuous covariates for better convergence
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1  # avoid division by zero for constant columns
    X_scaled = (X - means) / stds

    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        C=1.0,
        random_state=42,
    )
    model.fit(X_scaled, y)

    df = df.copy()
    df["ps"] = model.predict_proba(X_scaled)[:, 1]

    # Logit of PS for matching
    ps_clipped = np.clip(df["ps"].values, 1e-6, 1 - 1e-6)
    df["logit_ps"] = np.log(ps_clipped / (1 - ps_clipped))

    return df


def match_cohorts(df: pd.DataFrame, caliper_factor: float = 0.2) -> pd.DataFrame | None:
    """1:1 nearest-neighbor matching on logit(PS) without replacement.

    Returns a DataFrame with matched pairs (treatment + control rows).
    """
    treated_df = df[df["treated"] == 1].reset_index(drop=True)
    control_df = df[df["treated"] == 0].reset_index(drop=True)

    if len(treated_df) == 0 or len(control_df) == 0:
        return None

    # Caliper = 0.2 * std(logit_ps)
    logit_std = df["logit_ps"].std()
    if logit_std == 0 or np.isnan(logit_std):
        return None
    caliper = caliper_factor * logit_std

    # Build KDTree on control logit_ps
    control_logit = control_df["logit_ps"].values.reshape(-1, 1)
    treated_logit = treated_df["logit_ps"].values.reshape(-1, 1)
    tree = KDTree(control_logit)

    matched_treated_idx = []
    matched_control_idx = []
    used_controls = set()

    # Match each treated unit to nearest available control within caliper
    # Sort treated by logit_ps to reduce bias
    treated_order = np.argsort(treated_logit.ravel())

    for t_idx in treated_order:
        dist, c_idx = tree.query(treated_logit[t_idx], k=min(10, len(control_logit)))

        # Handle single result vs array
        if isinstance(dist, float):
            dist = [dist]
            c_idx = [c_idx]
        else:
            dist = dist.ravel()
            c_idx = c_idx.ravel()

        found = False
        for d, ci in zip(dist, c_idx):
            if d <= caliper and ci not in used_controls:
                matched_treated_idx.append(t_idx)
                matched_control_idx.append(ci)
                used_controls.add(ci)
                found = True
                break

    if len(matched_treated_idx) == 0:
        return None

    matched = pd.concat([
        treated_df.iloc[matched_treated_idx].assign(pair_id=range(len(matched_treated_idx))),
        control_df.iloc[matched_control_idx].assign(pair_id=range(len(matched_control_idx))),
    ], ignore_index=True)

    return matched


def check_balance(matched_df: pd.DataFrame) -> dict:
    """Compute Standardized Mean Differences for all covariates.

    Returns dict with covariate -> SMD and overall max SMD.
    """
    available_covs = [c for c in COVARIATE_COLS if c in matched_df.columns]
    treated = matched_df[matched_df["treated"] == 1]
    control = matched_df[matched_df["treated"] == 0]

    smds = {}
    for cov in available_covs:
        t_mean = treated[cov].mean()
        c_mean = control[cov].mean()
        t_var = treated[cov].var()
        c_var = control[cov].var()

        pooled_std = math.sqrt((t_var + c_var) / 2)
        if pooled_std > 0:
            smd = abs(t_mean - c_mean) / pooled_std
        else:
            smd = 0.0

        smds[cov] = round(smd, 4)

    max_smd = max(smds.values()) if smds else 0.0
    all_balanced = bool(max_smd < 0.1)

    return {
        "covariate_smds": smds,
        "max_smd": round(float(max_smd), 4),
        "all_balanced": all_balanced,
    }


def compute_nnt(matched_df: pd.DataFrame) -> dict:
    """Compute ARR, NNT, and 95% CI from matched cohort.

    ARR = control_rate - treated_rate  (positive = treatment beneficial)
    NNT = 1 / |ARR|
    """
    treated = matched_df[matched_df["treated"] == 1]
    control = matched_df[matched_df["treated"] == 0]

    t_n = len(treated)
    c_n = len(control)
    t_events = int(treated["outcome"].sum())
    c_events = int(control["outcome"].sum())
    t_rate = t_events / t_n if t_n > 0 else 0
    c_rate = c_events / c_n if c_n > 0 else 0

    arr = c_rate - t_rate  # positive = treatment reduces mortality
    if abs(arr) < 1e-10:
        nnt = float("inf")
        direction = "none"
        ci_low = None
        ci_high = None
    else:
        nnt = abs(1.0 / arr)
        direction = "benefit" if arr > 0 else "harm"

        # 95% CI via Wald method
        se_arr = math.sqrt(
            t_rate * (1 - t_rate) / max(t_n, 1)
            + c_rate * (1 - c_rate) / max(c_n, 1)
        )
        if se_arr > 0:
            arr_low = arr - 1.96 * se_arr
            arr_high = arr + 1.96 * se_arr
            # Convert ARR CI to NNT CI
            # Handle sign crossing (CI includes zero)
            if arr_low * arr_high > 0:
                # CI does not cross zero
                ci_vals = sorted([abs(1.0 / arr_low), abs(1.0 / arr_high)])
                ci_low = ci_vals[0]
                ci_high = ci_vals[1]
            else:
                # CI crosses zero — NNT CI is unbounded
                ci_low = nnt
                ci_high = float("inf")
        else:
            ci_low = None
            ci_high = None

    return {
        "treated_n": t_n,
        "control_n": c_n,
        "treated_events": t_events,
        "control_events": c_events,
        "treated_rate": round(t_rate, 6),
        "control_rate": round(c_rate, 6),
        "arr": round(arr, 6),
        "nnt": round(nnt, 2) if nnt != float("inf") else None,
        "direction": direction,
        "ci_low": round(ci_low, 2) if ci_low is not None and ci_low != float("inf") else None,
        "ci_high": round(ci_high, 2) if ci_high is not None and ci_high != float("inf") else None,
    }


def rosenbaum_sensitivity(matched_df: pd.DataFrame) -> float | None:
    """Simplified Rosenbaum bounds sensitivity analysis.

    Finds the gamma value at which the treatment effect loses significance
    at alpha=0.05. Uses McNemar-style test on matched pairs.

    Returns the critical gamma, or None if not computable.
    """
    treated = matched_df[matched_df["treated"] == 1].sort_values("pair_id")
    control = matched_df[matched_df["treated"] == 0].sort_values("pair_id")

    if len(treated) != len(control):
        return None

    t_outcomes = treated["outcome"].values.astype(int)
    c_outcomes = control["outcome"].values.astype(int)

    # Count discordant pairs
    # a = treated success (death), control failure (alive) — treatment worse
    # b = treated failure (alive), control success (death) — treatment better
    a = int(np.sum((t_outcomes == 1) & (c_outcomes == 0)))  # T died, C lived
    b = int(np.sum((t_outcomes == 0) & (c_outcomes == 1)))  # T lived, C died

    n_discordant = a + b
    if n_discordant < 5:
        return None

    # McNemar test statistic under null
    # Under hidden bias gamma, the test statistic changes
    # We find gamma such that the p-value just crosses 0.05
    from scipy.stats import norm

    def p_value_at_gamma(gamma: float) -> float:
        """P-value of treatment effect under hidden bias gamma (one-sided)."""
        # Under Rosenbaum bounds, the expected number of "b" type pairs
        # (treatment better) under worst case is:
        e_b = n_discordant * gamma / (1 + gamma)
        var_b = n_discordant * gamma / (1 + gamma) ** 2
        if var_b <= 0:
            return 1.0
        z = (b - e_b) / math.sqrt(var_b)
        return 1 - norm.cdf(z)

    # Binary search for critical gamma
    lo, hi = 1.0, 10.0
    p_lo = p_value_at_gamma(lo)

    if p_lo >= 0.05:
        # Not even significant at gamma=1
        return 1.0

    for _ in range(50):
        mid = (lo + hi) / 2
        p_mid = p_value_at_gamma(mid)
        if p_mid < 0.05:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.01:
            break

    return round(lo, 2)


# ===================================================================
# DuckDB output
# ===================================================================

def load_into_duckdb(results: list[dict]):
    """Create/replace mimic_nnt table in the analysis DuckDB."""
    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS mimic_nnt")
    con.execute("""
        CREATE TABLE mimic_nnt (
            id INTEGER PRIMARY KEY,
            intervention TEXT NOT NULL,
            condition TEXT NOT NULL,
            outcome TEXT NOT NULL,
            treated_n INTEGER NOT NULL,
            control_n INTEGER NOT NULL,
            treated_events INTEGER NOT NULL,
            control_events INTEGER NOT NULL,
            treated_rate FLOAT NOT NULL,
            control_rate FLOAT NOT NULL,
            arr FLOAT NOT NULL,
            nnt FLOAT,
            direction TEXT NOT NULL,
            ci_low FLOAT,
            ci_high FLOAT,
            ps_smd_max FLOAT,
            ps_covariates_balanced BOOLEAN,
            rosenbaum_gamma FLOAT,
            tier INTEGER DEFAULT 4,
            notes TEXT
        )
    """)

    for i, r in enumerate(results, 1):
        con.execute(
            """INSERT INTO mimic_nnt VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                i,
                r["intervention"],
                r["condition"],
                r["outcome"],
                r["treated_n"],
                r["control_n"],
                r["treated_events"],
                r["control_events"],
                r["treated_rate"],
                r["control_rate"],
                r["arr"],
                r["nnt"],
                r["direction"],
                r["ci_low"],
                r["ci_high"],
                r["ps_smd_max"],
                r["ps_covariates_balanced"],
                r["rosenbaum_gamma"],
                4,
                r.get("notes", ""),
            ],
        )
    con.close()


# ===================================================================
# Gate 4 checks
# ===================================================================

def run_gate_4(results: list[dict], skipped: list[dict]) -> dict:
    """Gate 4 auto-checks. This is a HUMAN gate — present results for review."""
    gate = {
        "gate": 4,
        "timestamp": datetime.now().isoformat(),
        "type": "human",
        "checks": {},
        "passed": None,  # human must decide
    }

    successful = [r for r in results if r["nnt"] is not None]
    balanced = [r for r in successful if r["ps_covariates_balanced"]]

    # CHECK 1: At least 8 successful interventions
    gate["checks"]["minimum_interventions"] = {
        "passed": len(successful) >= 8,
        "successful": len(successful),
        "total_attempted": len(results) + len(skipped),
        "skipped": len(skipped),
    }

    # CHECK 2: All successful have balanced covariates (SMD < 0.1)
    gate["checks"]["covariate_balance"] = {
        "passed": len(balanced) == len(successful),
        "balanced": len(balanced),
        "total_successful": len(successful),
    }

    # CHECK 3: NNT values are clinically plausible (1 < NNT < 10000)
    if successful:
        nnt_vals = [r["nnt"] for r in successful]
        implausible = sum(1 for v in nnt_vals if v < 1 or v > 10000)
        gate["checks"]["plausible_nnts"] = {
            "passed": implausible == 0,
            "implausible_count": implausible,
            "min_nnt": round(min(nnt_vals), 1),
            "max_nnt": round(max(nnt_vals), 1),
            "median_nnt": round(sorted(nnt_vals)[len(nnt_vals) // 2], 1),
        }
    else:
        gate["checks"]["plausible_nnts"] = {"passed": False, "reason": "No successful interventions"}

    # CHECK 4: At least 50 matched pairs per intervention
    if successful:
        min_pairs = min(r["treated_n"] for r in successful)
        gate["checks"]["minimum_pairs"] = {
            "passed": min_pairs >= 50,
            "min_pairs": min_pairs,
        }
    else:
        gate["checks"]["minimum_pairs"] = {"passed": False, "reason": "No successful interventions"}

    # CHECK 5: Rosenbaum gamma > 1.0 for at least half
    if successful:
        gamma_vals = [r["rosenbaum_gamma"] for r in successful if r["rosenbaum_gamma"] is not None]
        robust = sum(1 for g in gamma_vals if g > 1.0)
        gate["checks"]["sensitivity_robust"] = {
            "passed": robust >= len(successful) / 2,
            "robust_count": robust,
            "total_with_gamma": len(gamma_vals),
        }
    else:
        gate["checks"]["sensitivity_robust"] = {"passed": False}

    # Summary table
    gate["summary"] = {
        "interventions_attempted": len(results) + len(skipped),
        "interventions_successful": len(successful),
        "interventions_skipped": len(skipped),
        "interventions_failed": len(results) - len(successful),
        "results": [
            {
                "intervention": r["intervention"],
                "nnt": r["nnt"],
                "direction": r["direction"],
                "matched_pairs": r["treated_n"],
                "smd_max": r["ps_smd_max"],
                "gamma": r["rosenbaum_gamma"],
            }
            for r in successful
        ],
        "skipped": [s["name"] + ": " + s.get("skip_reason", "unknown") for s in skipped],
    }

    # Auto-pass assessment (human will override)
    auto_checks = [c["passed"] for c in gate["checks"].values() if c["passed"] is not None]
    gate["auto_assessment"] = "PASS" if all(auto_checks) else "NEEDS REVIEW"

    return gate


# ===================================================================
# Main
# ===================================================================

def main():
    """Run propensity-score matching for all interventions."""
    print("=" * 70)
    print("Phase 1D: MIMIC-IV Propensity-Score Matched NNTs")
    print("=" * 70)

    # Create output directories
    TIER3B_DIR.mkdir(parents=True, exist_ok=True)
    BALANCE_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "gates").mkdir(parents=True, exist_ok=True)

    # Connect to databases
    print(f"\nConnecting to DuckDB (analysis: {DB_PATH})")
    print(f"Attaching MIMIC-IV ({MIMIC_PATH})")
    con = get_mimic_connection()

    results = []
    cohort_summaries = {}
    skipped = []
    succeeded = 0
    failed = 0

    for idx, intervention in enumerate(INTERVENTIONS, 1):
        name = intervention["name"]
        condition = intervention["condition"]
        outcome = intervention["outcome"]

        print(f"\n{'-' * 60}")
        print(f"[{idx}/{len(INTERVENTIONS)}] {name}")
        print(f"  Condition: {condition}")
        print(f"  Outcome:   {outcome}")

        # Check if skipped
        if intervention.get("query") is None:
            reason = intervention.get("skip_reason", "No query defined")
            print(f"  SKIPPED: {reason}")
            skipped.append(intervention)
            cohort_summaries[name] = {"status": "skipped", "reason": reason}
            continue

        try:
            # Step 1: Build cohort
            print("  Building cohort...", end=" ", flush=True)
            df = build_cohort(con, intervention)
            if df is None or len(df) < 100:
                n = len(df) if df is not None else 0
                print(f"FAILED (only {n} patients)")
                failed += 1
                cohort_summaries[name] = {"status": "failed", "reason": f"Too few patients ({n})"}
                continue

            n_treated = int((df["treated"] == 1).sum())
            n_control = int((df["treated"] == 0).sum())
            print(f"N={len(df):,} (treated={n_treated:,}, control={n_control:,})")

            if n_treated < 50 or n_control < 50:
                print(f"  FAILED: Insufficient group sizes (treated={n_treated}, control={n_control})")
                failed += 1
                cohort_summaries[name] = {
                    "status": "failed",
                    "reason": f"Insufficient group sizes (T={n_treated}, C={n_control})",
                    "total_n": len(df),
                }
                continue

            # Step 2: Propensity scores
            print("  Computing propensity scores...", end=" ", flush=True)
            df = compute_propensity_scores(df)
            ps_treated = df[df["treated"] == 1]["ps"]
            ps_control = df[df["treated"] == 0]["ps"]
            print(f"PS range: [{df['ps'].min():.3f}, {df['ps'].max():.3f}]")
            print(f"    Treated PS:  mean={ps_treated.mean():.3f}, std={ps_treated.std():.3f}")
            print(f"    Control PS:  mean={ps_control.mean():.3f}, std={ps_control.std():.3f}")

            # Step 3: Match
            print("  Matching cohorts...", end=" ", flush=True)
            matched = match_cohorts(df)
            if matched is None or len(matched) < 100:
                n_matched = len(matched) // 2 if matched is not None else 0
                print(f"FAILED (only {n_matched} pairs)")
                failed += 1
                cohort_summaries[name] = {
                    "status": "failed",
                    "reason": f"Too few matched pairs ({n_matched})",
                    "total_n": len(df),
                    "treated_n": n_treated,
                    "control_n": n_control,
                }
                continue

            n_pairs = len(matched) // 2
            print(f"{n_pairs:,} matched pairs")

            # Step 4: Balance check
            print("  Checking balance...", end=" ", flush=True)
            balance = check_balance(matched)
            max_smd = balance["max_smd"]
            balanced = balance["all_balanced"]
            status = "BALANCED" if balanced else f"IMBALANCED (max SMD={max_smd:.3f})"
            print(status)

            # Save balance diagnostics
            balance_path = BALANCE_DIR / f"{name.replace(' ', '_').replace('/', '_')}.json"
            with open(balance_path, "w") as f:
                json.dump(balance, f, indent=2, cls=NumpyEncoder)

            # Step 5: Compute NNT
            nnt_result = compute_nnt(matched)
            print(f"  NNT Results:")
            print(f"    Treated:  {nnt_result['treated_events']}/{nnt_result['treated_n']} "
                  f"({nnt_result['treated_rate']:.4f})")
            print(f"    Control:  {nnt_result['control_events']}/{nnt_result['control_n']} "
                  f"({nnt_result['control_rate']:.4f})")
            print(f"    ARR:      {nnt_result['arr']:.4f}")
            if nnt_result["nnt"] is not None:
                ci_str = ""
                if nnt_result["ci_low"] is not None and nnt_result["ci_high"] is not None:
                    ci_str = f" (95% CI: {nnt_result['ci_low']:.1f} to {nnt_result['ci_high']:.1f})"
                print(f"    NNT:      {nnt_result['nnt']:.1f} ({nnt_result['direction']}){ci_str}")
            else:
                print(f"    NNT:      Not computable (ARR ~0)")

            # Step 6: Rosenbaum sensitivity
            print("  Rosenbaum sensitivity...", end=" ", flush=True)
            gamma = rosenbaum_sensitivity(matched)
            if gamma is not None:
                print(f"gamma = {gamma:.2f}")
            else:
                print("not computable")

            # Collect result
            notes = ""
            if not balanced:
                notes = f"Covariates imbalanced (max SMD={max_smd:.3f})"

            result = {
                "intervention": name,
                "condition": condition,
                "outcome": outcome,
                "treated_n": nnt_result["treated_n"],
                "control_n": nnt_result["control_n"],
                "treated_events": nnt_result["treated_events"],
                "control_events": nnt_result["control_events"],
                "treated_rate": nnt_result["treated_rate"],
                "control_rate": nnt_result["control_rate"],
                "arr": nnt_result["arr"],
                "nnt": nnt_result["nnt"],
                "direction": nnt_result["direction"],
                "ci_low": nnt_result["ci_low"],
                "ci_high": nnt_result["ci_high"],
                "ps_smd_max": max_smd,
                "ps_covariates_balanced": balanced,
                "rosenbaum_gamma": gamma,
                "notes": notes,
            }
            results.append(result)

            cohort_summaries[name] = {
                "status": "success",
                "total_n": len(df),
                "treated_n": n_treated,
                "control_n": n_control,
                "matched_pairs": n_pairs,
                "max_smd": max_smd,
                "all_balanced": balanced,
                "nnt": nnt_result["nnt"],
                "direction": nnt_result["direction"],
                "rosenbaum_gamma": gamma,
                "balance": balance["covariate_smds"],
            }

            succeeded += 1
            print(f"  SUCCESS")

        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            failed += 1
            cohort_summaries[name] = {"status": "error", "reason": str(e)}
            continue

    con.close()

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total interventions:  {len(INTERVENTIONS)}")
    print(f"  Succeeded:            {succeeded}")
    print(f"  Skipped (infeasible): {len(skipped)}")
    print(f"  Failed:               {failed}")

    successful_results = [r for r in results if r["nnt"] is not None]
    if successful_results:
        print(f"\n  Successful NNTs:")
        for r in successful_results:
            ci_str = ""
            if r["ci_low"] is not None and r["ci_high"] is not None:
                ci_str = f" [{r['ci_low']:.1f}, {r['ci_high']:.1f}]"
            gamma_str = f" (gamma={r['rosenbaum_gamma']:.2f})" if r["rosenbaum_gamma"] else ""
            bal_str = "balanced" if r["ps_covariates_balanced"] else "IMBALANCED"
            print(f"    {r['intervention']}: NNT={r['nnt']:.1f} ({r['direction']}){ci_str} "
                  f"[{r['treated_n']} pairs, {bal_str}{gamma_str}]")

    # ---------------------------------------------------------------
    # Save outputs
    # ---------------------------------------------------------------

    # 1. CSV
    if results:
        csv_path = TIER3B_DIR / "mimic_nnt.csv"
        fieldnames = [
            "intervention", "condition", "outcome", "treated_n", "control_n",
            "treated_events", "control_events", "treated_rate", "control_rate",
            "arr", "nnt", "direction", "ci_low", "ci_high",
            "ps_smd_max", "ps_covariates_balanced", "rosenbaum_gamma", "notes",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"\n  CSV saved to {csv_path}")

    # 2. Cohort summaries JSON
    summaries_path = TIER3B_DIR / "cohort_summaries.json"
    with open(summaries_path, "w", encoding="utf-8") as f:
        json.dump(cohort_summaries, f, indent=2, cls=NumpyEncoder)
    print(f"  Cohort summaries saved to {summaries_path}")

    # 3. DuckDB table
    if successful_results:
        load_into_duckdb(successful_results)
        print(f"  DuckDB table 'mimic_nnt' updated with {len(successful_results)} rows")

    # 4. Gate 4
    gate = run_gate_4(results, skipped)
    gate_path = DATA_DIR / "gates" / "gate_04.json"
    with open(gate_path, "w", encoding="utf-8") as f:
        json.dump(gate, f, indent=2, cls=NumpyEncoder)

    print(f"\n{'=' * 70}")
    print("GATE 4 RESULTS (HUMAN GATE -- review required)")
    print("=" * 70)
    for name, check in gate["checks"].items():
        status = "PASS" if check.get("passed") else "FAIL/REVIEW"
        print(f"  {name}: {status}")
        for k, v in check.items():
            if k != "passed":
                print(f"    {k}: {v}")
    print(f"\n  Auto-assessment: {gate['auto_assessment']}")
    print(f"  Gate evidence saved to {gate_path}")

    if skipped:
        print(f"\n  Skipped interventions:")
        for s in skipped:
            print(f"    - {s['name']}: {s.get('skip_reason', 'N/A')}")

    return gate


if __name__ == "__main__":
    main()
