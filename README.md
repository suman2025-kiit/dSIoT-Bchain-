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

# Consumer-SIoT-Chain: reproducible research prototype

This repository implements the **off-chain algorithms and evaluation workflow** described in the 9 December 2026 manuscript. It is a runnable reference implementation, not a reproduction of the manuscript's reported measurements or a deployed security product. It **does not contain private physical traces, an AnonCreds issuer, an Indy validator network, or the authors' original run-level logs**. Do not cite the synthetic demonstration outputs as physical, replay-of-physical, privacy, or attack-resistance results.

## Included

| Manuscript component | Code |
| --- | --- |
| Algorithm 1: uniqueness check, proof of possession, duplicate and revoked enrollment | `identity.py` (local **simulation** with Ed25519 and issuer HMAC; no anonymous credential) |
| Algorithm 2: closed-loop sensor/actuator score, nonce/freshness checks, feedback and optional redundant sensor | `validation.py` |
| Eqs. (18), (25)--(29): frozen 11D features, Euclidean DBSCAN, directed transitions, sampled truncated hitting times, bounded input/reputation/final trust | `features.py`, `graph.py`, `trust.py` |
| Algorithm 4: admission, per-epoch trust and policy, batch integrity hashes and ledger receipts | `experiment.py`, `ledger.py` |
| Reviewer-requested full-minus-one ablations | `Mask` and `ablate_case()`; **new runs only**, no reuse of historical Table IX rows |
| Eqs. (22)--(23): class counts, TP/FN/FP/TN, P/Q/F1/FAR/FRR | `metrics.py`, per-run JSONL decisions |
| Grouped uncertainty and paired effect | `stats.py` (five seed means are the inference units, not 30 presumed independent observations) |
| Eight attack definitions and injections | `attacks.py`, **synthetic software checks**, not measured resistance |
| Table XVIII linkage protocol | `privacy.py`, on **supplied identity/traffic traces only**; NMI and mutual-information L remain unset |
| Optional service boundary | `external.py`, HTTPS clients for a separately deployed credential verifier and ledger service |

## Install and try it

Python 3.10 or newer is required. Create a virtual environment and install the package:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
```

Generate a **synthetic** five-device case and execute the pipeline:

```bash
consumer-siot demo --output results/demo --seed 11
consumer-siot verify-ledger --input results/demo/full/local_audit.jsonl
consumer-siot ablate --input results/demo/synthetic_case.json --output results/ablation
consumer-siot attack-demo --output results/attack-demo --seed 11
```

Inspect `results/demo/full/decisions.jsonl`, `summary.json`, and the local audit receipt. In this demonstration, the threshold `0.6`, input profiles, attacks, and device signing keys are **synthetic fixtures**. The real paper's decision threshold has not been provided in the PDF; calibrate it on validation data rather than copying `0.6` into a manuscript result.

## Use actual research data

1. Format your five-device event templates as a case JSON with keys `provenance`, `devices`, `enrollments`, `approved_attestations`, `attack_manifest`, `epochs`, `scaler`, and `decision_threshold`. The synthetic case generated above is a complete schema example. Set `provenance` to `physical` only if the input really comes from physical logs and preserve the source trace IDs. The prespecified manifest lists attacker IDs and active epochs; the runner rejects ground-truth labels that disagree with it. Each epoch has events (`src`, `dst`, `weight`, `kind`, `timestamp`, `event_id`), optional `validation` samples, independently annotated `malicious` device IDs, and separately annotated ordinary `faults`. The labels do not enter the trust pipeline.
2. Freeze the feature bounds using training data only. Provide one JSONL record per training device-epoch with all 11 keys `R,E,L,C,S,G,J,V,U,A,P`:

   ```bash
   consumer-siot fit-scaler --training-jsonl training_features.jsonl --output frozen_scaler.json
   ```

   Paste the resulting object into `case["scaler"]`. Select an explicit, independently measured privacy proxy for `P`; **do not compute it from an unmeasured mutual-information linkability value**. Missing values use the *training* median and are reported in the run summary.
3. Produce validation-only scores and labels, one JSON object per line: `{"score": 0.41, "malicious": true}`. Choose the decision threshold before testing:

   ```bash
   consumer-siot calibrate --validation-jsonl validation_scores.jsonl --output threshold.json
   ```

   Copy `decision_threshold` into the case JSON and freeze it. The deterministic tie rule chooses the smallest threshold among equal validation F1 scores.
4. Set a **private, random** issuer key before processing non-synthetic data. The simulator's fixed demo key is refused for physical or replay-provenance cases:

   ```bash
   export SIOT_ISSUER_KEY_HEX="$(python -c 'import secrets; print(secrets.token_hex(32))')"
   consumer-siot run --input case.json --output results/run-11 --seed 11
   ```

   This key is used **only** by the local issuer simulator. Use the external AnonCreds verifier for real presentations. No key or protected wallet should be committed to Git.

The `case.json` can specify `parameters` with `walks_per_pair`, `horizon`, `kappa`, and the frozen values from `TrustParameters`. The code implements one explicit intrinsic/context choice: intrinsic is the mean of normalized `R,E,L,C`, and contextual is the mean of `S,G,J,U,A,P`; `V` comes from closed-loop validation. **The manuscript does not fully fix these subscore formulas**, so freeze and justify this choice before asserting a numerical match to its tables.

### Logical replay and paired ablations

Create logical nodes by resampling a five-device template. The topology, Gaussian perturbation, identities, attack labels, event streams, and cloned actuator acknowledgments are *generated*; cloned `ack_verified` flags are simulation inputs, not real signatures from new devices. A synthetic source remains `synthetic`; a documented physical template produces `replay` provenance and still represents logical nodes, not physical deployment:

```bash
consumer-siot generate-replay --template results/demo/synthetic_case.json \
  --nodes 100 --epochs 3 --degree 4 --malicious-ratio 0.10 \
  --noise-sigma 0.05 --seed 11 --output results/replay100.json
consumer-siot run --input results/replay100.json --output results/replay100
```

For grouped, paired experiments (potentially **computationally expensive** at 1,000 nodes because hitting-time work scales with ordered within-cluster pairs):

```bash
consumer-siot sweep --template results/demo/synthetic_case.json --nodes 10 \
  --epochs 3 --seeds 11 23 37 51 79 --repetitions 6 \
  --walks 4 --horizon 8 --output results/sweep
consumer-siot compare --records results/sweep/sweep_records.jsonl \
  --reference full --variant minus_validation --metric f1 \
  --output results/paired_validation.json
```

The generated sweep is **synthetic**. Replace its generator with genuine frozen physical templates and attack manifest before reporting experimental conclusions. The `--walks 4 --horizon 8` settings are a resource-conscious example, **not** the manuscript's measured implementation. For each paired case the full and five minus-one variants use identical events, graph, roster, revocation states, threshold, and epoch boundary. The program asserts that removing audit writes or changing only the identity presentation cannot change trust scores in the absence of a feedback path. In particular, it will not fabricate the A6--A7 F1 difference printed in Table IX.

### Privacy traces

`privacy-eval` consumes a JSONL trace with 100 real identities, ten epochs per identity, and one record per attacker view and condition. Same-identity and different-identity test pairs have matched epoch gaps. A record looks like:

```json
{"condition":"fixed","view":"external","identity":"hidden-truth-001","epoch":1,"public_id":"observed-id","metadata":{"traffic_timing":0.12,"packet_size":192,"ledger_metadata":0.4}}
```

Use `rotating` for the matched pseudonym condition and the other view-specific numeric features named in `privacy.py`. The sealed `identity` field is for pair sampling and evaluation, not a model input. The routine splits identities 50/20/30 into training/validation/test, chooses a pair-linkage threshold on validation identities, and reports balanced test accuracy and ROC--AUC. Specify the observed epoch duration and whether identifiers are actually public to that attacker:

```bash
consumer-siot privacy-eval --input real_linkage_traces.jsonl \
  --view external --condition fixed --epoch-seconds 5 \
  --public-ids-visible --output results/privacy-fixed.json
```

Repeat for each view and for the rotating condition with matched identities/traffic, and across **independent identity and traffic realizations** for uncertainty. This tool does not estimate NMI or Eq. (8)/(36) mutual-information linkability `L`; the corresponding JSON fields are `null`. It does not provide a privacy claim from a protocol alone.

### Attack manifest and units

`attack-demo` injects Sybil (invalid admission attempt), replay (duplicate event), on--off (alternating malicious epochs), bad-mouthing (negative feedback about a benign target), ballot stuffing (positive feedback about a malicious target), trust inflation (reciprocal high-weight interactions), whitewashing (re-enrollment after revocation), and collusion (coordinated false evidence). It writes **synthetic** per-attack traces and operational success definitions. The attempt-level rate for Sybil/replay/whitewashing is separate from device-epoch FAR. Supply a real attack schedule, targets, signed events, and source traces before claiming detection rates against those threats. The synthetic injector exercises software pathways and is not a substitute for the eight requested experiments.

## Boundaries and deployment adapters

- `LocalAuditLedger` is a tamper-evident local JSONL hash chain. It does **not** implement a decentralized ledger, four RBFT validators, consensus, finality, or Indy transactions. The manuscript's `842 ± 35 ms` submission time is not measured or asserted here. `BatchAnchor` retains a batch until a writer returns a receipt.
- `DemoIssuer` checks an Ed25519 enrollment signature, issuer-scoped uniqueness, and revocation, then emits demonstration identifiers. Its rotating IDs are **linkable by the issuer** and are **not AnonCreds presentations or zero-knowledge proofs**. `minus_anonymous_presentation` uses authenticated static IDs with fresh signed challenges while keeping the same roster and revocations.
- For a separately deployed verifier and ledger bridge, pass `--presentation-service https://... --ledger-service https://...` to `consumer-siot run`. The first endpoint must implement `POST /v1/presentations/verify` and return `{ "verified": true, "revoked": false }` **only after cryptographic proof, nonce, and revocation verification**. Supply `case["presentations"][epoch][device_id]`. The second implements `POST /v1/anchors` with `{ "kind": ..., "payload_hash": ... }` and returns `{ "accepted": true, "receipt": "..." }` after ledger submission. Use an authenticated bearer token via `SIOT_SERVICE_TOKEN`. These services and the Indy transaction formats are **not** in this repository; `external.py` only sends requests. The simulated admission snapshot still needs replacing for production.
- Sensor/actuator `ack_verified` is a trusted input from a separate signature verifier. The code also enforces nonce uniqueness and freshness. Never accept an unverified boolean supplied by an untrusted device in a deployment.
- The measured timing in `summary.json` is local **edge epoch** wall time on the machine executing the code. It excludes blockchain confirmation, authentic credential issuance, network jitter, and physical I/O. It will not reproduce the paper's `5.02 ms` per-event or `74.8 ms` complete-epoch values merely by running the fixture.

The official [scikit-learn 1.3.2 DBSCAN API](https://scikit-learn.org/1.3/modules/generated/sklearn.cluster.DBSCAN.html) documents the Euclidean `eps`/`min_samples` call. The [AnonCreds-rs project](https://github.com/anoncreds/anoncreds-rs) implements the AnonCreds v1.0 **specification**; its Python package version is a separate number. The [Indy node project](https://github.com/hyperledger-indy/indy-node) documents its ledger and RBFT heritage. No claim is made that a local JSONL file is an Indy ledger.

## Outputs and manuscript verification

Every run saves the declared provenance, decision threshold, seed, mask, parameters, class counts and TP/FN/FP/TN, scores and labels for each device-epoch, missing-feature flags, per-epoch timing, and audit commitments. A ratio with a zero denominator is JSON `null`. To substantiate a revision, supply the physical acquisition log and fault annotations, numerical validation threshold, the actual injection manifest, 30 trace-level run records, matched ablation configurations, independent seed-group uncertainty, external credential and ledger receipts, and measured privacy/stress/attack traces. **None of these is synthesized by this repository as if observed.**

## Reproducibility and contributions

Run `python -m unittest discover -s tests -v` before pushing. The GitHub Actions workflow runs the same tests on Python 3.10. Please add an explicit license and research-data access policy before publishing; none is assumed here. For the manuscript, cite the recorded commit SHA, environment lockfile, input trace hashes, and exact commands, and keep any personal data, wallets, private keys, and raw protected telemetry outside the repository.



Table VII and Figure 6 use complete-epoch latency. The separately reported 5.02±0.18 ms [4.95,5.09] value is per-event edge latency at n=100 and must not replace the complete-epoch result 74.8±2.7 ms [73.79,75.81]<img width="1674" height="925" alt="Tabular_output_1 (1)" src="https://github.com/user-attachments/assets/f700bd09-6953-425f-8d6e-667d144611a7" />

