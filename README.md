# ReefVision

Computer vision and 3D geometric analysis for monitoring coral reef health over time.

ReefVision aims to combine structural change detection, image-based coral bleaching classification, and environmental analysis to better understand reef damage and recovery. 

| Phase | Objective | Status |
| --- | --- | --- |
| 1 | 3D registration, structural change detection and complexity analysis | Implemented |
| 2 | Image-based coral bleaching classification | Planned |
| 3 | Associate reef health with environmental conditions | Planned |

## Phase 1 — 3D structural change detection

The pipeline analyzes five coral reefs (C1–C5) from the [Reefs4D dataset](https://zenodo.org/records/14616671), reconstructed from underwater imagery in Eilat, Israel, before a major storm (2019), after the storm (2020), and during recovery (2022).

### Methods

```mermaid
flowchart LR
    A[3D reef meshes] --> B[Surface sampling & preprocessing]
    B --> C[FPFH + RANSAC]
    C --> D[Point-to-plane ICP]
    D --> E[Registered meshes]
    E --> F[Structural change]
    E --> G[Structural complexity]
```

- **Preprocessing:** Surface points are sampled with probability proportional to triangle area and downsampled using voxel-based centroid aggregation. Surface normals are estimated using local PCA and consistently oriented using the original mesh normals. A coarse-to-fine representation balances computational efficiency with registration precision.

- **Registration:** Custom Fast Point Feature Histograms (FPFH) characterize local surface geometry, and nearest-neighbor searches in the 33-dimensional descriptor space establish initial correspondences. A custom RANSAC algorithm rejects geometrically inconsistent and degenerate samples before estimating rigid transformations using SVD. The algorithm adaptively adjusts its iteration budget and refines the best transformation using all consensus inliers. A custom point-to-plane ICP algorithm further refines alignment while rejecting correspondences with excessive spatial distances or inconsistent surface normals. All surveys are registered to their respective reef's 2019 reference frame.

- **Change detection:** Structural changes are quantified by computing bidirectional point-to-mesh distances using 500,000 surface samples per direction. A distance threshold of 0.02 coordinate units identifies unmatched geometry and enables spatial localization of potential structural loss and growth. Global surface area measurements complement these local comparisons to characterize net structural changes and recovery over time.

- **Structural complexity:** Effective fractal dimension measures space-filling complexity and is estimated from the slope of the log-log relationship between occupied voxel count and inverse voxel size. Rugosity measures surface irregularity and is calculated by dividing the total mesh surface area by the union area of its triangles projected onto the horizontal plane. Normal dispersion measures surface orientation variability through eigenvalue decomposition of an area-weighted normal orientation tensor. Multiscale lacunarity characterizes the distribution of gaps and spatial heterogeneity by computing the normalized variance of surface sample counts across voxels, including empty voxels. A shared spatial grid and consistent sampling density across survey years enable direct temporal comparisons. 

The core registration and complexity algorithms are implemented in Python/NumPy, with SciPy, Open3D and Shapely supporting geometric operations.

### Registration validation — C5

C5 was the initial development and validation reef. The following controlled temporal registration benchmark compares the custom coarse RANSAC implementation with Open3D RANSAC.

| Survey pair | Custom alignment RMSE | Open3D alignment RMSE | Custom RMSE reduction from initial alignment |
| --- | ---: | ---: | ---: |
| 2020 → 2019 | 0.04750 | 0.05175 | 65.0% |
| 2022 → 2019 | 0.03183 | 0.03271 | 78.0% |
| 2022 → 2020 | 0.03399 | 0.03551 | 32.7% |

The custom RANSAC stage was approximately **2.2× faster on average** (0.123 s vs. 0.266 s) in this benchmark, while achieving lower alignment RMSE for all three pairs. This comparison concerns the RANSAC stage, not total pipeline runtime.

<p align="center">
  <img src="results/geometry/registration/C5/figures/2020_to_2019_residuals.png" width="760" alt="C5 bidirectional registration residuals after ICP">
</p>

*Final alignment residuals for C5, 2020 versus 2019. Blue indicates closely aligned surfaces, while warmer colors indicate larger geometric discrepancies. Most of the substantial discrepancies are concentrated around the seabed, with strong alignment across the main reef structure. Residuals reflect actual structural changes as well as registration and reconstruction uncertainty.*

The same pipeline was applied to all five reefs (15 meshes, 10 reference-frame registrations). All ten registrations were reviewed and accepted using geometric diagnostics and visual inspection. Registration quality varied across reefs, with larger residuals generally associated with substantial structural changes between survey years. For the more severely changed C1 reef, hyperparameter and region-restricted registration experiments found little improvement over the original solution, while approximately 85% of squared residual error was concentrated in the lower reef region.

[All registration diagnostics](results/geometry/registration/) · [Pipeline quality reports](results/geometry/pipeline_status/)

### Structural change across reefs

The full registered meshes reveal substantial differences in storm impact and subsequent recovery. These are changes in reconstructed surface area, rather than direct estimates of living coral cover.

| Reef | Net area change, 2019–2020 | Net area change, 2020–2022 |
| --- | ---: | ---: |
| C1 | −33.3% | +0.2% |
| C2 | −33.7% | +4.9% |
| C3 | **−49.1%** | +3.6% |
| C4 | −8.7% | +14.1% |
| C5 | −29.1% | **+22.8%** |

C3 experienced the largest net loss, with 63.3% of its 2019 surface samples unmatched in 2020. In contrast, C5 regained approximately **55% of its initial net surface area loss** by 2022.

<p align="center">
  <img src="results/geometry/quantification/C3/figures/2019_2020_change_oblique.png" width="49%" alt="C3 post-storm structural change">
  <img src="results/geometry/quantification/C5/figures/2019_2020_change_oblique.png" width="49%" alt="C5 post-storm structural change">
</p>

*Post-storm structural change in C3 and C5. Gray: matched surfaces; red: unmatched earlier geometry (candidate loss); green: unmatched later geometry (candidate gain).*
### Structural complexity and recovery

Recovery is not necessarily the replacement of lost surface area. Changes in geometric complexity provide additional insight into how reef structures develop following disturbance. Across all five reefs, fractal dimension and rugosity decreased following the storm and exhibited varying degrees of recovery between 2020 and 2022.

| Reef | Fractal dimension loss (2019–2020) | Fractal dimension gain (2020–2022) | Rugosity loss (2019–2020) | Rugosity gain (2020–2022) |
|---|---:|---:|---:|---:|
| C1 | −1.31% | +1.19% | −15.74% | +15.12% |
| C2 | −1.30% | +0.76% | −24.53% | +2.44% |
| C3 | −2.75% | +1.32% | −32.40% | +8.25% |
| C4 | −4.07% | +2.13% | −23.01% | +20.56% |
| C5 | −2.73% | +2.32% | −24.14% | +23.58% |

While C3 and C4 experienced the greatest reductions in rugosity and fractal dimension, respectively, C5 exhibited the largest subsequent percentage increases in both metrics. C1 presents a particularly interesting case: despite almost no net surface area recovery, it regained approximately **89% of its initial fractal dimension decrease and 81% of its rugosity decrease** by 2022.

<p align="center">
  <img src="results/geometry/complexity/C1/temporal_complexity.png" width="760" alt="C1 structural complexity across the three surveys">
</p>

*Temporal evolution of structural complexity in C1. Fractal dimension and rugosity exhibit substantial recovery by 2022, despite negligible net surface area recovery, while normal dispersion partially returns toward its pre-storm value.*

These findings illustrate the complementary roles of spatial change detection and complexity analysis. Structural complexity measurements capture geometric changes that would otherwise be overlooked by surface area measurements alone. The observed trends are consistent with the general loss-and-recovery pattern reported in the [original reef study](https://doi.org/10.1016/j.scitotenv.2023.164629).

**Limitations:** unmatched geometry can arise from physical damage, growth, sediment displacement, differences in reconstruction coverage, or residual alignment error. No independent ground-truth temporal transformations are available. The measurements therefore describe geometric change, not confirmed biological loss or growth.

## Reproduce the results

Python 3.11; NumPy, SciPy, Open3D, Shapely, pandas and Matplotlib. Download the C1–C5 survey meshes from Reefs4D and place them under `data/raw/<reef>/` using the original dataset filenames.

```bash
conda activate reef-vision
python -u -m scripts.geometry.run_all --reef all
```

To regenerate the measurements and figures using existing registered meshes:

```bash
python -u -m scripts.geometry.run_all --reef all --skip-registration-pipeline --archive-existing
```

Optional flags: `--segment-seabed`, `--isolate-reef`.

Final numerical results and figures are organized under [`results/geometry/`](results/geometry/): registration diagnostics, structural change, structural complexity, and pipeline quality reports. Supporting validation and ablation experiments are maintained in `experiments/geometry/` and their outputs in `outputs/`.
