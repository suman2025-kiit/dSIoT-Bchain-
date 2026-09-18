# Validation and running guide of "dSIoT-Bchain" -
Distributed Social Behaviour for SIoT using Blockchain network 

#**To excute the application please consider the following steps-**

1. Create an isolated environment (recommended)

python3 -m venv .venv
source .venv/bin/activate               # Linux / macOS
# .venv\Scripts\activate                 # Windows (PowerShell)

2. Install the following dependencies

pip install --upgrade pip
pip install -r requirements.txt

Install following requirements as well.
networkx>=3.3
numpy>=1.26
scikit-learn>=1.5
matplotlib>=3.9
jupyterlab>=4.2

3.Launch Jupyter and run the notebook

jupyter lab dSIoT_BChain.ipynb

Select “Run ▸ Run All Cells”

The notebook will:

Generate a synthetic SIoT network (20 random devices).

Cluster devices with DBSCAN in 11-D feature space.

Compute intrinsic & reputation trust scores.

Plot cluster evolution and trust-score convergence.

Print summary metrics (avg latency, false-alarm rate, energy/tx).

Figures are saved automatically to figures/ as PNG/JPG files.

4. Typical troubleshooting
   
| Symptom                               | Fix                                                                                 |
|---------------------------------------|-------------------------------------------------------------------------------------|
| `ModuleNotFoundError`                 | `pip install` the missing package (see list above).                                 |
| `ImportError: cannot import name ...` | Make sure **scikit-learn ≥ 1.5** (older builds changed DBSCAN’s import path).       |
| Blank plots / backend errors          | Add `matplotlib` to the venv; on servers set `MPLBACKEND=Agg` before running.       |
| Very long runtime                     | Lower `NUM_DEVICES` in the first code cell or run on Python ≥ 3.10 for faster numpy |


5. Regenerating paper artefacts

 | Artefact (paper section) | How to reproduce |
|--------------------------|------------------|
| **Fig. 2 – Architecture** | Static SVG (`assets/architecture.svg`) – committed. |
| **Fig. 4/5 – Cluster Evolution** | Run notebook; outputs `figures/cluster_iter_1.png`, `cluster_iter_5.png`. |
| **Table V – Cluster stats** | Automatically printed to console and stored as `outputs/cluster_stats.csv`. |
| **Equation (3) & (10)** | Implemented in `calculate_trust_score()` inside notebook (no extra steps). |

6. Unit tests (if Required)
pytest tests/

tests/test_trust_model.py checks weight coefficients and that hit-time isolation triggers when expected.

7. One-liner demo (if required)

python - <<'PY'
from dSIoT_BChain import UnsupervisedSIoTNetwork
net = UnsupervisedSIoTNetwork()
for i in range(10): net.add_device(f"dev{i}", "sensor")
net.run_simulation(steps=5)
print("Average trust:", net.get_average_trust())
PY

# Sample Simulation output for 5 different Interactions of  'dSIoT-Bchain'  -


![1](https://github.com/user-attachments/assets/4f5e3e10-a0d3-4dd9-8c36-6ca40c6dc18f)

![2](https://github.com/user-attachments/assets/b4502df0-b82e-4743-9181-c3f23d9e3bbc)
![3](https://github.com/user-attachments/assets/ca7b1ac8-6560-450a-861f-43b31e809201)
![4](https://github.com/user-attachments/assets/46af1752-b740-4f46-b043-9cfb49382225)
![5](https://github.com/user-attachments/assets/641dc8ba-ca14-45c5-9ba1-361b44ff62ea)

# Sample Simulation output for 1st  Interactions at background of  'dSIoT-Bchain'  -


![1s](https://github.com/user-attachments/assets/db96c171-f2bf-4ec5-826a-31997ebbe5ba)

Here you go—clear run + validate steps for **sensor\_validation.py**.

### 1) Setup

```bash
python -V                 # any 3.9+
pip install numpy
```

### 2) Run the built-in demo

```bash
python sensor_validation.py
```

You should see three `ValidationResult` lines (DHT22, MQ-135, PIR) plus their Reliability/ISR numbers.

### 3) Use in your pipeline

```python
from sensor_validation import (
    validate_dht22, validate_mq135, validate_pir,
    make_reliability_from_validation, make_isr_from_validation)

vr_dht = validate_dht22("dht_12", [25.1, 25.4, None, 26.0, 80.5], [56.0, 55.4, 55.2, None, 54.9])
R_dht  = make_reliability_from_validation(vr_dht)
ISR_dht= make_isr_from_validation(vr_dht)
```

### 4) Quick validation checks (synthetic)

* **Gaps handled:** `None` values increase `gap_ratio` and lower scores.
* **RoC guard:** Large jumps are clipped (e.g., DHT22 >1 °C/sample).
* **Outliers removed:** IQR mask lowers `outlier_ratio` toward 0 on clean data.
* **Drift (MQ-135):**

```python
from sensor_validation import validate_mq135
x = [400]*60 + [700]*60         # clear shift
vr = validate_mq135("mq", x, drift_win=50, drift_thresh=0.15)
print(vr.drift_flag)  # True
```

* **PIR debouncing:** Short bursts are merged; improbable high rates reduce score if `max_event_rate_hz` is set.

### 5) Expected ranges

* `validation_score` ∈ \[0,1]; higher is better.
* `gap_ratio` ∈ \[0,1]; lower is better.
* `ok_rate` tracks fraction of kept samples.
* MQ-135 drift: `rel_shift ≥ drift_thresh` ⇒ `drift_flag=True` and soft score penalty.

**File:** [sensor\_validation.py](sandbox:/mnt/data/sensor_validation.py)

Consumer-SIoT-Chain: Tables VII–IX, Table XVI, and Figure 6

This repository contains reproducibility code and manuscript-ready LaTeX for:

Table VII — scalability under the common experimental environment;

Table VIII — A1–A7 ablation analysis;

Table IX — one-factor-at-a-time parameter sensitivity;

Table XVI — unlinkability under four attacker views; and

Figure 6 — scalability and ablation outputs corresponding to Tables VII and VIII.

Important evidence status

The supplied manuscript reports Tables VII and VIII as measured summaries. Its present Tables IX and XVI are explicitly illustrative. Accordingly, the repository does not represent their example values as measured evidence. Table IX is generated only after complete run-level results are supplied. Replace Table XVI's example CSV with measurements before changing its caption from “Illustrative” to “Measured.”

Experimental protocol

The manuscript environment uses an Intel Core i7-12700H (14 cores), 32-GB RAM, Ubuntu 22.04, Python 3.10.12, scikit-learn 1.3.2, Hyperledger Indy 1.16.0, and four validators. Each configuration uses five excluded warm-up runs and 30 measured executions: seeds {11,23,37,51,79}, six executions per seed. The replay workload uses 100 events/s, malicious-node ratios {5,10,15,20}%, mean degrees {4,8,12}, and Gaussian noise N(0,0.05²).

Installation

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

Generate all available outputs

python scripts/generate_all.py

Generated files are placed in outputs/:

table_vii.tex
table_viii.tex
table_ix.tex                 # only after complete run-level data exist
table_ix_README.txt          # otherwise explains missing measurements
table_xvi.tex
figure6_scalability_ablation.png
figure6_scalability_ablation.pdf

Table IX: required sensitivity executions

Use the complete A7 framework and vary exactly one parameter at a time:

epsilon:     0.2, 0.4, 0.6, 0.8, 1.0
minPts:      3, 5, 8, 10
lambda:      0.1, 0.3, 0.5, 0.7, 0.9
gamma:       0.1, 0.3, 0.5, 0.7, 0.9
rho_m:       0, 0.1, 0.2, 0.3, 0.4
mean_degree: 4, 8, 16, 32
tau_c:       1, 5, 10, 20
tau_a:       1, 5, 10, 20

For every tested value, keep all remaining parameters frozen, perform five excluded warm-ups, and record 30 measured executions. Duplicate each row in data/table_ix_sensitivity_template.csv for seeds {11,23,37,51,79} and repeats 1–6; fill F1, FAR, convergence epochs, complete-epoch latency, and linkability. The generator computes the sample SD and two-sided 95% Student-t CI:

mean ± t(0.975,n-1) × SD/sqrt(n)

Do not derive sensitivity values from Table VIII.

Table XVI: unlinkability experiment

Populate data/unlinkability_runs_template.csv with run-level attacker accuracy, AUC, NMI, and linkability L for external-observer, validator, gateway, and compromised-edge views. Use the same 30-execution protocol. Replace table_xvi_unlinkability_example.csv with the aggregated run-derived results before making empirical privacy claims.

Overleaf integration

Add the following packages:

\usepackage{booktabs}
\usepackage{adjustbox}
\usepackage[table]{xcolor}
\usepackage{graphicx}

Then insert the generated tables using \input{outputs/table_vii.tex} and corresponding filenames. Insert Figure 6 with:

\begin{figure*}[!t]
\centering
\includegraphics[width=\textwidth]{outputs/figure6_scalability_ablation.pdf}
\caption{Scalability and ablation outputs of the Consumer-SIoT-Chain framework under the common experimental environment.}
\label{fig:scalability_ablation_output}
\end{figure*}

Timing boundary

Table VII and Figure 6 use complete-epoch latency. The separately reported 5.02±0.18 ms [4.95,5.09] value is per-event edge latency at n=100 and must not replace the complete-epoch result 74.8±2.7 ms [73.79,75.81]<img width="1674" height="925" alt="Tabular_output_1 (1)" src="https://github.com/user-attachments/assets/f700bd09-6953-425f-8d6e-667d144611a7" />

