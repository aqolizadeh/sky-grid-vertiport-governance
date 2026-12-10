# Replication Package: Resolving Constraint-Orphaning Governance Risks at Electrified Urban Air Mobility Hubs

This repository contains the simulation code, computational policy-text diagnostics, and processed datasets accompanying the manuscript:

> **Resolving constraint-orphaning governance risks at electrified urban air mobility hubs**  
> Ali Gholizadeh, Yi Peng\*, and Saba Saneinia  
> School of Government, Nanjing University, Nanjing, China  
> \*Corresponding author: `pengyi@nju.edu.cn`

---

## Repository Contents

All datasets and scripts can be placed in a single root directory or organized into `data/` and `scripts/` subdirectories (both scripts accept `--data-dir` and `--output-dir` arguments).

```text
.
├── base-case-profiles.csv            # 24-h aggregate demand profiles (1,440 x 26; Fig. 4a)
├── base-case-peak-loads.csv          # 1,000-day peak loads and overload durations (1,000 x 8; Fig. 4b,c)
├── sensitivity-sweep-results.csv     # 2D sensitivity grid (Nf x Pch, 15 x 20; Fig. 4d,e; Table S10)
├── document-term-matrix.csv          # Harmonized 15-document x 140-term count matrix (47,488 tokens)
├── document-topic-distributions.csv  # Document-level ThetaE and ThetaU intensities (15 x 25; Table 2; Fig. 5)
├── topic-word-distributions.csv      # Top-10 weighted tokens for K = 10 LDA topics (100 x 12; Table S12)
├── bilingual-domain-glossary.csv     # 140-term Chinese-English harmonization dictionary (140 x 10)
├── vertiport-monte-carlo.py          # Monte Carlo feeder-loading simulation, BESS benchmark, and sweep
├── policy-lda-analysis.py            # Bilingual preprocessing, K = 10 LDA, and robustness diagnostics
├── requirements.txt                  # Pinned Python 3.11 package versions
└── README.md                         # Repository documentation
```

---

## Mapping Between Manuscript Outputs, Scripts, and Data

| Manuscript / SI Output | Generating Script | Primary Data File(s) |
| :--- | :--- | :--- |
| **Fig. 4a** (24-h diurnal demand profiles) | `vertiport-monte-carlo.py` | `base-case-profiles.csv` |
| **Fig. 4b,c** (Peak-load distribution and CDF; $\mathrm{SC}_{1,v}$) | `vertiport-monte-carlo.py` | `base-case-peak-loads.csv` |
| **Fig. 4d,e and Table S10** ($N_f \times P_{\mathrm{ch}}$ sensitivity) | `vertiport-monte-carlo.py` | `sensitivity-sweep-results.csv` |
| **Table 2 and Fig. 5a,b** ($\Theta^E$–$\Theta^U$ polarization) | `policy-lda-analysis.py` | `document-topic-distributions.csv` |
| **Table S11** (Dual-threshold and borderline-topic robustness) | `policy-lda-analysis.py` | `document-topic-distributions.csv`, `document-term-matrix.csv` |
| **Table S12** ($K = 10$ LDA topic-word structure) | `policy-lda-analysis.py` | `topic-word-distributions.csv`, `bilingual-domain-glossary.csv` |
| **Supplementary Fig. S2c** (Facility stress-test benchmark) | `vertiport-monte-carlo.py` | `base-case-peak-loads.csv` |

---

## Environment Setup

All scripts were developed and verified in **Python 3.11**. To recreate the environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducing the Analyses

### 1. Monte Carlo Vertiport Feeder-Loading Simulation

`vertiport-monte-carlo.py` simulates $R = 1,000$ independent 24-hour realizations at 1-minute resolution ($\Delta t = 1\text{ min}$, $M = 1,440$ steps) for a 12-stand urban vertiport ($P_{\mathrm{ch}} = 350\text{ kW}$ per stand, $P_v^{\mathrm{aux}} = 200\text{ kW}$, dedicated feeder limit $P_{\max,v} = 3,000\text{ kW}$, EMS threshold $2,700\text{ kW}$, $N_f = 500$ daily flights, bimodal commuter arrivals at 08:00 and 18:00 with $\sigma_{\mathrm{peak}} = 45\text{ min}$, truncated-normal session energy $\mathcal{N}_{\mathrm{trunc}}(70, 15^2; [40, 100])\text{ kWh}$, and two-stage CC/taper charging with $\alpha_{\mathrm{CC}} = 0.80$, $\gamma_{\mathrm{taper}} = 0.40$, $\eta_{\mathrm{ch}} = 0.95$).

```bash
# Run base case + 15-scenario sensitivity sweep
python vertiport-monte-carlo.py --output-dir ./outputs

# Run base case only (reproduces base-case-profiles.csv and base-case-peak-loads.csv)
python vertiport-monte-carlo.py --base-only --output-dir ./outputs

# Run five-seed robustness check and export diagnostic figure
python vertiport-monte-carlo.py --base-only --multi-seed --plot --output-dir ./outputs
```

Key base-case verification targets (`seed = 17`, $R = 1,000$ days):
* **Unmanaged FCFS baseline:** $\hat{p}_{\mathrm{over}} = 0.288$ ($288 / 1,000$ days exceeding $3,000\text{ kW}$), mean peak $2,848.94\text{ kW}$, $P_{\mathrm{peak}}^{95} = 3,630.00\text{ kW}$.
* **EMS–UTM coordinated (JEUP):** $\hat{p}_{\mathrm{over}} = 0.000$ ($0 / 1,000$ days exceeding $3,000\text{ kW}$), $P_{\mathrm{peak}}^{95} = 2,720.00\text{ kW}$, $0\%$ deferral for emergency and medical missions.
* **Five-seed check (`17, 29, 41, 53, 67`):** Unmanaged $\hat{p}_{\mathrm{over}} \in [0.243, 0.298]$; coordinated $\hat{p}_{\mathrm{over}} = 0.000$ across all five seeds.

### 2. Governance Corpus LDA Topic Modeling and Robustness Diagnostics

`policy-lda-analysis.py` validates cross-file consistency across the 15-document harmonized corpus (`DOC_01`–`DOC_15`; 11 Chinese statutes/plans and 4 English international comparator texts aligned via `bilingual-domain-glossary.csv`), fits Variational Bayes LDA ($K = 10$, `seed = 42`) using `gensim` (when installed) or `scikit-learn`, evaluates dual-threshold integrated-zone occupancy across $\theta \in \{0.10, 0.20, 0.25, 0.30, 0.40, 0.50\}$, and executes borderline-topic reassignment (`Topics 2, 7, 8`), lexicon-majority (`2, 3, 4` hits), and multi-$K$ ($K \in \{5, 8, 10, 12, 15, 20\}$) robustness checks.

```bash
# Core verification, K = 10 VB-LDA refit, and Table S11 / Note S3 diagnostics
python policy-lda-analysis.py --data-dir . --output-dir ./lda-outputs

# Include multi-K coherence and polarization sweep
python policy-lda-analysis.py --data-dir . --output-dir ./lda-outputs --run-k-sweep

# Export two-panel institutional polarization diagnostic figure
python policy-lda-analysis.py --data-dir . --output-dir ./lda-outputs --plot
```

Key corpus verification targets:
* **Integrated-zone occupancy ($\Theta^E > \theta \wedge \Theta^U > \theta$):** $0 / 15$ documents across every tested threshold $\theta \in [0.10, 0.50]$, across all borderline-topic reassignment scenarios, and across all $K \in \{5, 8, 10, 12, 15, 20\}$.
* **Clause-level safety-constraint coverage (`SC1`–`SC5`):** $0 / 75$ document–clause pairs covered.

*Note on primary legal texts:* All 15 regulatory statutes, technical standards, and policy guidelines are publicly available official texts issued by their respective authorities (full titles, issuing bodies, and publication years are listed in Table 2 and Supplementary Table S8). To respect third-party redistribution terms, this archive provides the processed document–term matrix, harmonized bilingual glossary, and model outputs rather than redistributing full-text PDFs.

---

## Citation & License

If you use the code or processed datasets from this repository, please cite the accompanying article and data archive.

* **Code:** MIT License  
* **Processed Datasets:** Creative Commons Attribution 4.0 International (CC BY 4.0)