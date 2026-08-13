# Revision analyses (manuscript jz-2026-02241e)

Scripts and data supporting the Supporting Information Sections S7, S8, and S10 added during revision.

Run order:

```bash
python reproduce_sampling.py      # SI S7: fine-tuning coordinates (n = 10, 20)
python corrugation_analysis.py    # SI S8: corrugation-resolved MoS2 error tables
python fourier_baseline.py        # SI S10: same-budget Fourier-harmonic baseline
python heldout_normalized.py PATH # SI S8: 42 held-out stackings (needs full label table, see script header)
```

`data/` holds the MoS2 reference grid, the n = 10 APGNN prediction grids, the transfer-scan metrics, and the monolayer reference energies. `results/` holds the outputs used in the Supporting Information; all are regenerated exactly by the scripts above (Python 3 with numpy, scipy, pandas).
