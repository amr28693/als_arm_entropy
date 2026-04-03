# als_arm_entropy
Repository associated with the preprint 'Shannon Entropy Trajectories Reveal Between-Arm Distributional Structure Invisible to Standard Endpoint Analysis in Pooled ALS Clinical Trials' by Anderson M. Rodriguez∗ and the Pooled Resource Open-Access ALS Clinical Trials Consortium†


# Overview
This repository contains the analysis code for computing Shannon entropy from item-level ALSFRS score distributions in the PRO-ACT database, stratified by treatment arm, and testing for between-arm divergence via permutation testing.
The standard ALS clinical trial endpoint sums ordinal item scores into a total score and compares linear slopes between arms. This analysis demonstrates that the distributional information discarded by that summation contains statistically significant between-arm structure (p < 0.001, 7.5σ above the permutation null), including a five-month delay in peak distributional spread in the Fine Motor domain.
Scripts

entropy_arm_divergence.py — Main analysis script. Computes per-arm entropy trajectories, divergence metrics (IAD, peak timing), and runs the permutation test (1,000 permutations). Generates all figures and tables.
sensitivity_min_n.py — Sensitivity analysis. Runs the full permutation test at minimum-n thresholds of 20, 30, and 50 to verify robustness of results to the observation floor.

# Usage
bashpython entropy_arm_divergence.py F_PROACT_ALSFRS.csv F_PROACT_TREATMENT.csv
python sensitivity_min_n.py F_PROACT_ALSFRS.csv F_PROACT_TREATMENT.csv

# Requirements
numpy
scipy
pandas
matplotlib

# Reference
Rodriguez AM (2026). An entropy-initiated coupled-trait ODE framework for modeling longitudinal cohort dynamics. PLoS ONE 21(3): e0344090. https://doi.org/10.1371/journal.pone.0344090














Corresponding author. Email: amr28693@uga.edu. ORCID: 0009-0007-5179-9341.
Data used in the preparation of this article were obtained from the Pooled Resource Open- Access ALS Clinical Trials (PRO-ACT) Database. As such, the following organizations and individuals within the PRO-ACT Consortium contributed to the design and implementation of the PRO-ACT Database and/or provided data, but did not participate in the analysis of the data or the writing of this report: Alexion Pharmaceuticals, Inc.; ALS Therapy Alliance; Amylyx Pharmaceuticals, Inc.; Apellis Pharmaceuticals, Inc.; Cytokinetics, Inc.; Knopp Bio- sciences; Neuraltus Pharmaceuticals, Inc.; Neurological Clinical Research Institute, MGH; Northeast ALS Consortium; Novartis; Orion Corporation; Prize4Life Israel; Regeneron Phar- maceuticals, Inc.; Sanofi; Teva Pharmaceutical Industries, Ltd.; The ALS Association; The Sean M. Healey & AMG Center for ALS at Massachusetts General Hospital.
