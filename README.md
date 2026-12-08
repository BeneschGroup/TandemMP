<h1 align="center">TandemMP</h1>
<p align="center"><em>A Python-based Mass Photometry analysis package for pair matching and particle tracking</em></p>

<p align="center">
  <!-- <a href="PYPI_LINK"><img src="https://img.shields.io/pypi/v/PYPI_NAME?logo=pypi&amp;logoColor=white" alt="PyPI"></a> -->
  <a href="https://github.com/BeneschGroup/TandemMP/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python->=3.10-green?logo=python&amp;logoColor=white" alt="Python >=3.10"></a>
  <a href="https://github.com/BeneschGroup/TandemMP/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-important" alt="MIT License"></a>
  <a href="https://doi.org/10.5281/zenodo.24833692"><img src="https://zenodo.org/badge/github/1326748258.svg" alt="DOI"></a>
</p>

<p align="center">
  <a href="https://www.biorxiv.org/content/10.64898/2026.11.14.766467v2">Paper</a> ·
  <a href="#requirements">Requirements</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#entry-points">Entry points</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <picture>
  	<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BeneschGroup/TandemMP/main/assets/schematic_dark_bg.png">
    <img src="https://raw.githubusercontent.com/BeneschGroup/TandemMP/main/assets/schematic.png" width="980" alt="TandemMP schematic">
  </picture>
</p>

## Installation

**From a release wheel** (Windows, Linux; Python >= 3.10):
```bash
pip install <wheel>
```

**Editable installation** (Windows, Linux; Python >= 3.10):
```bash
pip install -e <repo>
```
*C++ build tools/Rust compiler may be required depending on your system configuration.*

## Requirements
`numpy`, `scipy`, `matplotlib`, `scikit-learn`, `tqdm`, `opencv-python`, `h5py`, `tensorflow`.

## Workflow

TandemMP does not find events itself.

1. Find events in the raw `.mp` movie with DiscoverMP and export them as a `.csv`.
2. Run an entry point below and select the `.mp` and its `.csv`. The two file
   names must match (ie. `sample1.mp` and `sample1.csv`).

Drift is estimated from the raw movie frames, and the same drift vector corrects
the event positions.

**Calibration.** Masses use a linear contrast-to-mass calibration. Pass a
DiscoverMP `.mc` file (or a `.json` / `.pkl` with `c2kDa` and `intercept`) as
`calibration=`; see `tandemmp.io.calibration.load_calibration`. Without one, a
default calibration applies.

## Entry points

- **`src/tandemmp/pipeline/batch.py`** — main entry point for particle
  tracking analysis. Runs the full tracking and pair-matching pipeline over one
  or many movies with their events CSVs (`process_movie` / `batch_process`).
- **`src/tandemmp/pipeline/drift_correction.py`** — estimates a movie's drift
  vector without running a full analysis (`run_drift_correction`), saved as
  JSON or as a pickled `DriftCorrectionFunction` (`save_drift_vector` /
  `save_correction_function`) that can correct coordinates or a whole movie.
- **`src/tandemmp/pipeline/pair_matching.py`** — loads a movie and its events
  CSV, drift-corrects them, and matches binding/unbinding event pairs
  (`run_pair_matching`) without running the full PSF-fit-based tracking
  pipeline. Returns a `PairMatchingResult`; plotting is left for the caller to
  wire up.

## Citation

If you use TandemMP in your research, please cite
[*Super-resolved mass photometry reveals the dissociation pathways of individual protein complexes*](https://www.biorxiv.org/content/10.64898/2026.11.14.766467v2):

```bibtex
@article {O{\textquoteright}Shea2026.11.14.766467,
	author = {O{\textquoteright}Shea, Alexander R. and Bishop, Josh L. and Sendker, Franziska L. and Bardzil, Jack and Patel, Mahi and Peters, Jack S. and Hantke, Max F. and Suekawa, Masahiro and Torisu, Tetsuo and Uchiyama, Susumu and Hochberg, Georg K.A. and Kukura, Philipp and Benesch, Justin L.P.},
	title = {Super-resolved mass photometry reveals the dissociation pathways of individual protein complexes},
	year = {2026},
	doi = {10.64898/2026.11.14.766467},
}
```
