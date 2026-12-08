# TIHM real-world validation (Section V-I)

Data: TIHM (Palermo et al., Scientific Data 10:606, 2023), Zenodo doi:10.5281/zenodo.7622128, CC BY 4.0.
Download TIHM_Dataset.zip from https://zenodo.org/records/7622128 and unzip it.
Please acknowledge the Surrey and Borders Partnership NHS Foundation Trust in any publication.

    python tihm_prepare.py /path/to/TIHM_Dataset/Dataset   # -> data_tihm/ (41 residents)
    python tihm_run.py 0 2 & python tihm_run.py 1 2         # PRABE + baselines, ~1 h on 2 CPUs (resumable)
    python tihm_evaluate.py                                 # -> outputs_tihm/tables, ../outputs_v2/figures/FigH_tihm_pr_auc

The analysis plan (features, splits, day score, thresholds, targets) is documented at the top of each script.
