"""Paths, NHANES file names, variable roles and cut-offs in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # downloaded NHANES files, never committed
SYNTH_DIR = ROOT / "data" / "synthetic"  # small synthetic population for the demo
OUT_DIR = ROOT / "out"                   # demo output, never committed
RESULTS_DIR = ROOT / "results"           # aggregate results only

# NHANES August 2021 - August 2023 (file suffix _L)
NHANES_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.xpt"
NHANES_FILES = ("DEMO_L", "DIQ_L", "GHB_L", "BPQ_L", "BMX_L", "BPXO_L", "TCHOL_L")
NHANES_STRATA = tuple(range(173, 188))  # SDMVSTRA, 2 PSUs each (DEMO_L codebook)

# What a recipient knows about the patient
TWIN_KNOWLEDGE = ("age", "sex")                           # what the twin's bound assumes
RICH_KNOWLEDGE = TWIN_KNOWLEDGE + ("income", "bp_pills")  # what a recipient may also know
KNOWLEDGE_SETS = (TWIN_KNOWLEDGE, RICH_KNOWLEDGE)         # the model bank fits both

# Yes/no indicators the twin may release
INDICATORS = ("bmi_over_30", "high_bp", "high_chol")
RECIPIENTS = ("insurer", "health_app", "family_member")

# Leakage limit: 1 bit means the recipient's odds may at most double
DEFAULT_LIMIT_BITS = 1.0

# Definition: docs/method.md §1
ADULT_AGE = 20               # adults: RIDAGEYR >= 20
DIABETES_HBA1C = 6.5         # LBXGH (%) at or above this counts as diabetes
BMI_CUTOFF = 30.0            # BMXBMI (kg/m2) at or above this: bmi_over_30 = 1
SYSTOLIC_CUTOFF = 140.0      # mean of BPXOSY1-3 (mmHg) at or above: high_bp = 1
DIASTOLIC_CUTOFF = 90.0      # mean of BPXODI1-3 (mmHg) at or above: high_bp = 1
CHOL_CUTOFF = 240.0          # LBXTC (mg/dL) at or above: high_chol = 1
INCOME_LOW = 1.3             # INDFMPIR below this: income_group "low"
INCOME_HIGH = 3.5            # INDFMPIR at or above this: income_group "high"
INCOME_GROUPS = ("low", "middle", "high")

# Definition: docs/method.md §1
# Age bands (years, inclusive) crossed with sex give 10 age x sex cells.
AGE_BANDS = ((20, 39), (40, 49), (50, 59), (60, 69), (70, 80))
OLD_AGE = 60                 # "old" flag: age >= 60, used in release interactions

# Definition: docs/method.md §6
SYNTH_N = 20_000             # people in the synthetic demo population
SYNTH_SEED = 20231           # fixed seed for the synthetic draws
