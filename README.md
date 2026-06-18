# APGNN for Interlayer Potential-Energy Surfaces

Source code for the paper **"Atom-Pair Graph Neural Networks for Interlayer Potential-Energy Surfaces of Two-Dimensional Bilayers"**.

An atom-pair graph neural network (APGNN) that predicts interlayer potential-energy surfaces (PESs) of two-dimensional bilayers. Interlayer atom pairs, selected by a cutoff based on van der Waals radii, serve as graph nodes, so the representation is built directly on the interface geometry and elemental identity. Multi-material pretraining followed by low-data fine-tuning transfers across bilayer chemistries and reduces the first-principles cost of constructing interlayer PESs.

Authors: Suyun Wang, Zheng Wu, Bing Yu, Jun Wang, Fengqi Song, Jinlan Wang, Jianguo Wan.

## Repository structure

The pipeline is organized as numbered stages:

| Directory | Purpose |
|---|---|
| `01_filter_material/` | Select bilayer materials from 2DMatPedia and build stacking structures |
| `02_data_engineering/` | Extract VASP energies, build and filter graph datasets |
| `03_hpo/` | Hyperparameter optimization with cross-validation |
| `04_training/` | Pretrain the APGNN model |
| `05_transfer/` | Transfer learning / fine-tuning on held-out materials |
| `06_predict/` | Predict interlayer PESs |
| `07_valid/` | DFT vs GNN validation (e.g. MoS2) |
| `08_toc/` | Generate the table-of-contents graphic |
| `vasp_script/` | VASP input templates and job scripts |

## Installation

```bash
pip install -r requirements.txt
```

Main dependencies include PyTorch, PyTorch Geometric, ASE, and pymatgen (see `requirements.txt` for the full list).

## Data

- Bilayer structures are derived from the publicly available [2DMatPedia](http://www.2dmatpedia.org) database (CC BY 4.0; please cite Zhou et al., *Sci. Data* **6**, 86 (2019)). A snapshot used for material filtering is provided at `01_filter_material/utils/db.json`.
- Large intermediate datasets (graph tensors, grid energies, prediction data) are not included here due to their size. They can be regenerated with the scripts in `02_data_engineering/`, or are available from the corresponding authors upon reasonable request.

## Workflow

Run the stages in order; each stage has its own `README.md` with details.

1. `01_filter_material`: build bilayer stacking structures
2. `02_data_engineering`: generate graph datasets from DFT energies
3. `03_hpo`: optimize hyperparameters
4. `04_training`: pretrain the model
5. `05_transfer`: fine-tune on held-out materials
6. `06_predict`: predict PESs
7. `07_valid`: validate against DFT

## Citation

If you use this code, please cite the associated paper (full citation to be updated upon publication).

## License

The source code in this repository is released under the MIT License (see `LICENSE`).

The bundled structural snapshot `01_filter_material/utils/db.json` originates from the [2DMatPedia](http://www.2dmatpedia.org) database, which is distributed under CC BY 4.0; please cite Zhou et al., *Sci. Data* **6**, 86 (2019) when using it.
