# ReefVision

### Computer vision and 3D geometric analysis for monitoring coral reef health over time.

ReefVision is a multi-phase coral reef monitoring project that combines temporal 3D reconstruction analysis, deep learning-based coral bleaching classification, and full-image spatial bleaching mapping. The project investigates both structural reef change and biological reef health, with an emphasis on building practical computer vision tools for underwater imagery.

<p align="center">
  <img src="results/bleaching/heatmaps/MAI-B2504_2019_08_bleaching_heatmap.png" width="85%" alt="Spatial bleaching map for MAI-B2504">
</p>

<p align="center">
  <img src="results/bleaching/heatmaps/MAI-B2466_2019_06_bleaching_heatmap.png" width="85%" alt="Spatial bleaching map for MAI-B2466">
</p>

<p align="center">
  <img src="results/geometry/quantification/C3/figures/2019_2020_change_oblique.png" width="49%" alt="C3 structural change">
  <img src="results/geometry/quantification/C5/figures/2019_2020_change_oblique.png" width="49%" alt="C5 structural change">
</p>

Top: DINOv3 spatial coral bleaching predictions. Bottom: 3D structural change detection for reefs C3 and C5 following a major storm.


## Project summary

ReefVision currently consists of three implemented components:

- **Phase 1:** 3D registration, structural change detection, and structural complexity analysis
- **Phase 2:** Image-based coral bleaching classification using CNNs and vision transformers 
- **Phase 3:** Full-resolution spatial bleaching mapping via sliding-window inference

### Highlights

- Registered 15 reef reconstructions across 5 reefs and 3 survey years using a custom geometric pipeline based on FPFH, RANSAC, and ICP
- Quantified storm-driven structural loss and post-storm recovery using surface change and structural complexity metrics
- Fine-tuned EfficientNet-B0 and DINOv3 Small on 58,472 NOAA CoralNet image patches
- Achieved 96.50% test accuracy and 84.94% macro F1 with the best bleaching classifier (DINOv3 Small with center pooling)
- Extended the patch classifier to produce segmentation-like spatial bleaching heatmaps on full-resolution reef photographs using overlapping sliding-window inference
- Evaluated model behavior through augmentation ablations, pooling comparisons, and Grad-CAM / attention-based visualizations

## Phase 1: 3D structural change detection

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

Three 3D reconstructions of reef C5, captured in 2019, 2020, and 2022, were registered across three year pairs: 2020 → 2019, 2022 → 2019, and 2022 → 2020. The custom RANSAC implementation was benchmarked against Open3D RANSAC to compare alignment accuracy and computational efficiency.

| Survey pair | Custom RMSE | Open3D RMSE | Custom time (s) | Open3D time (s) |
| --- | ---: | ---: | ---: | ---: | 
| 2020 → 2019 | 0.04750 | 0.05175 | 0.0892 | 0.2582 | 
| 2022 → 2019 | 0.03183 | 0.03271 | 0.1297 | 0.2728 | 
| 2022 → 2020 | 0.03399 | 0.03551 | 0.1486 | 0.2660 |

The custom RANSAC algorithm was ~2.2× faster on average than the Open3D algorithm, while achieving lower alignment RMSE for all three pairs. 

<p align="center">
  <img src="results/geometry/registration/C5/figures/2020_to_2019_residuals.png" width="760" alt="C5 bidirectional registration residuals after ICP">
</p>

*Final alignment residuals for C5, 2020 versus 2019. Cool colors indicate closely aligned surfaces, while warm colors indicate larger geometric discrepancies. Most of the substantial discrepancies are concentrated around the seabed, with strong alignment across the main reef structure. Residuals reflect actual structural changes as well as registration and reconstruction uncertainty.*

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

### Findings and limitations

All five reefs exhibited reductions in surface area, fractal dimension, and rugosity following the 2020 storm, with varying degrees of recovery by 2022. C3 experienced the greatest surface area loss (49.1%), while C5 recovered approximately 55% of its initial surface area loss. Notably, C1 recovered 89% of its fractal dimension decrease and 81% of its rugosity decrease despite negligible surface area recovery, demonstrating that geometric complexity captures structural changes beyond overall surface area. Registration was challenging for heavily altered reefs; in C1, approximately 85% of squared alignment residual error was concentrated in the lower reef region, and additional registration experiments yielded little improvement. Limitations include incomplete reconstruction coverage, sensitivity to change-detection thresholds, and the difficulty of distinguishing genuine structural changes from sediment movement or reconstruction artifacts. Without independent ground-truth transformations or biological annotations, these results characterize geometric change rather than confirmed coral damage or regrowth.

## Phase 2: Coral bleaching classification

This phase develops an image-based classifier to identify healthy coral, bleached coral, and other benthic material from underwater survey imagery. Unlike whole-image classification, the task is point-centered: each prediction describes the coral or substrate at a specific annotated location, requiring the model to distinguish the target region from surrounding reef structures.

### Dataset and evaluation

The dataset consists of 58,472 annotated image patches derived from NOAA CoralNet reef surveys, with each annotation centered on a 224 × 224 RGB patch. The data include surveys from the Main and Northwestern Hawaiian Islands.

| Split      | Annotations |                                   
| ---------- | ----------: | 
| Training   |      38,872 |
| Validation |       9,740 | 
| Test       |       9,860 |

The original NOAA training/test separation was preserved. Within the original training partition, images were further divided into training and validation sets using a site-level split, ensuring that photographs from the same survey site did not appear in both subsets. The test set contains 986 photographs from 35 held-out survey sites, enabling evaluation of generalization across locations without image-level or site-level overlap.

The dataset is strongly imbalanced toward the *other* class. Of the 38,872 training annotations, 29,312 are *other*, compared with 5,639 healthy and 3,921 bleached. This imbalance motivated a rotating undersampling strategy during training, described below.

### Methods

The classification pipeline uses pretrained convolutional and vision transformer backbones, followed by task-specific fine-tuning.

- **CNN baselines:** EfficientNet-B0 was fine-tuned directly on the NOAA annotations. A separate experiment pretrained EfficientNet-B0 on ReefNet data before fine-tuning on NOAA.
- **DINOv3:** DINOv3 Small (ViT-S/16, approximately 21.6M parameters) was fully fine-tuned with a three-class linear classification head. The model processes 224 × 224 patches as a 14 × 14 grid of spatial tokens. 
- **Spatial pooling:** Because NOAA annotations identify a specific point rather than the entire image, the classifier must identify the coral or substrate at the center of each patch, even when surrounding regions contain different classes. Standard CLS-token pooling produces a global image representation that may emphasize surrounding features rather than the annotated target. To address this, center-token pooling was introduced, averaging the four central spatial tokens to emphasize the annotation location while retaining contextual information through transformer self-attention. Both approaches were evaluated to test whether spatially targeted pooling improves bleaching classification.
- **Class imbalance:** Rotating majority-class undersampling retains all healthy (5,639) and bleached (3,921) training annotations while randomly selecting 5,639 *other* annotations per epoch. This produces 15,199 samples per epoch, exposes the model to different majority-class examples over training, and avoids permanently discarding most of the dataset. Validation and test distributions remain unchanged to reflect the original class frequencies.
- **Color augmentation:** Standard brightness, contrast, saturation, flip, and rotation augmentations were applied, and later compared with stronger saturation perturbations and independent RGB-channel gain adjustments to test robustness to underwater color variability.

DINOv3 experiments used AdamW (learning rate 2 × 10⁻⁵, weight decay 10⁻⁴), batch size 16, a ReduceLROnPlateau scheduler, early stopping, and up to 25 epochs. Models were selected using validation macro F1. Models were trained and evaluated on Google Colab using an NVIDIA Tesla T4 GPU. 

### Model comparison

Initial CNN experiments established reference performance before DINOv3 fine-tuning.

| Model | Test accuracy | Test macro F1 | Bleached accuracy |
| --- | ---: | ---: | ---: |
| EfficientNet-B0 | 95.27% | 81.30% | 65.31% |
| EfficientNet-B0 + ReefNet pretraining | 95.80% | 82.06% | 64.94% |
| DINOv3 Small, CLS pooling | 96.35% | 83.64% | 64.58% |
| **DINOv3 Small, center pooling** | 96.50% | **84.94** | 68.27% |
| CoralNet (reference) | **96.72%** | 84.76% | **70.48%** |

DINOv3 improved macro F1 over the convolutional baselines, demonstrating the value of pretrained transformer representations for coral patch classification.

Subsequent ablations examined the independent and combined effects of pooling strategy and color augmentation:

| Pooling    | Augmentation   | Validation macro F1 | Test macro F1 | Test bleached accuracy |
| ---------- | -------------- | ------------------: | ------------: | -------------------: |
| CLS        | Original       |              89.83% |        83.64% |               64.58% |
| CLS        | Stronger color |              90.01% |        83.26% |               65.31% |
| **Center** | **Original**   |              89.85% |    **84.94%** |           **68.27%** |
| Center     | Stronger color |          **90.05%** |        84.75% |               66.42% |

<p align="center">
  <img src="results/bleaching/figures/dinov3_ablation.png" width="900" alt="DINOv3 model comparison and CoralNet benchmark">
</p>

*Comparison of DINOv3 configurations and CoralNet. Left: training, validation, and test macro F1. Right: per-class test accuracy. CoralNet results are shown for reference; its training conditions differ from ReefVision.*

The best-performing configuration, **DINOv3 with center-token pooling and original augmentations**, achieved 96.50% test accuracy, 84.94% macro F1, and 70.34% bleached-class F1. For reference, CoralNet's predictions on the same annotations achieved 84.76% macro F1 and 70.48% bleached recall.

### Visualizing Model Attention and Spatial Attribution 

To investigate the effect of spatial pooling, class-specific Grad-CAM attribution and transformer attention maps were compared across CLS and center-pooled DINOv3 models. These visualizations revealed differences in how the models emphasize annotated regions and surrounding context, providing qualitative insight into the observed improvements in bleaching classification.

- **Grad-CAM:** Class-specific gradients at the penultimate transformer layer estimate which spatial features provide positive evidence for healthy and bleached predictions.
- **Self-attention:** Final-layer attention maps visualize how the CLS token or the four central spatial tokens aggregate information from other image patches.

<p align="center">
  <img src="results/bleaching/interpretability_center/example_07_test_1060.png" width="950" alt="Comparison of healthy and bleached Grad-CAM maps and transformer attention for CLS and center-pooled DINOv3">
</p>

*Example of a bleached annotation misclassified as healthy by CLS pooling but correctly identified by center pooling. Class-specific Grad-CAM maps highlight differences in spatial evidence for healthy and bleached predictions, while attention maps illustrate how each pooling strategy aggregates spatial information. Yellow markers indicate the annotation center and a 64 × 64 reference region.*

Qualitative analysis revealed differences in how CLS and center-pooled models distributed attention across coral patches.  Grad-CAM attribution patterns were often similar between the two models, suggesting that both relied on similar spatial evidence despite differences in attention distribution. CLS-token attention was frequently concentrated near the annotation center, whereas center-token attention was often more spatially distributed across surrounding regions. One hypothesis is that, because center pooling directly extracts features from the annotated region, its attention mechanism can focus on gathering additional contextual information from surrounding patches. In contrast, CLS pooling may need to allocate more attention to locating the annotated region itself. This could help explain the observed improvements in bleaching classification, although these visualizations alone cannot establish the underlying mechanism.

These visualizations provide insight into the models' internal computations but do not establish that individual highlighted regions causally determine their predictions. More examples of these visualizations can be found [here](results/bleaching/interpretability_center/).

### Findings and Limitations
Center-token pooling achieved the strongest bleaching classification performance, despite nearly identical validation macro F1 to CLS pooling, while stronger color augmentation did not consistently improve generalization. Limitations include class imbalance, relatively few held-out bleached annotations, potential domain shifts across survey sites, and ambiguity between healthy, pale, and partially bleached coral. Repeated comparisons on the same test set also limit confidence in small performance differences. Additionally, the full-image bleaching maps are interpolated patch-level predictions rather than validated pixel-level segmentation, so their boundaries and estimated spatial coverage should be interpreted cautiously. Overall, the results demonstrate the potential of fine-tuned vision transformers for point-centered coral bleaching classification and qualitative spatial mapping.

## Phase 3: Full-resolution spatial bleaching mapping

To extend point-level classification to entire reef photographs, the best-performing DINOv3 Small model (center-token pooling, original augmentation) was applied using overlapping sliding-window inference. Each 224 × 224 image patch is classified as healthy coral, bleached coral, or other. Predictions are generated across the original-resolution photograph and spatially interpolated to produce a class prediction map and continuous bleaching-probability heatmap. Unlike a supervised segmentation model, this approach produces segmentation-like visualizations without additional training or pixel-level annotations.

### Qualitative results

The following examples illustrate the model's ability to localize bleaching patterns across underwater reef photographs.

<p align="center">
  <img src="results/bleaching/heatmaps/MAI-B2504_2019_08_bleaching_heatmap.png" width="850" alt="Coral bleaching heatmap showing extensive pale coral regions">
</p>

*Example 1 — Extensive bleaching: Predicted bleaching regions correspond visually to prominent pale coral structures in the photograph.*

<p align="center">
  <img src="results/bleaching/heatmaps/MAI-B2466_2019_06_bleaching_heatmap.png" width="850" alt="Localized bleaching predictions">
</p>

*Example 2 — Spatial localization: The model distinguishes several bleached-looking coral structures from surrounding substrate.*

Additional examples demonstrate different reef conditions:

| Photograph | Description | Visualization |
| --- | --- | --- |
| KUR-B008_2019_14 | Healthy and bleached coral contrast | [View](results/bleaching/KUR-B008_2019_14_bleaching_heatmap.png) |
| KUR-B008_2019_11 | Mixed coral and substrate regions | [View](results/bleaching/KUR-B008_2019_11_bleaching_heatmap.png) |
| OAH-B3029_2019_26 | Minimal predicted bleaching | [View](results/bleaching/OAH-B3029_2019_26_bleaching_heatmap.png) |

#### Sliding-window inference efficiency

A stride-size experiment examined the tradeoff between computational efficiency and spatial sampling density. Both configurations used original-resolution photographs, 224 × 224 patches, batch size 16, and the same DINOv3 center-pooling checkpoint.

| Metric | Stride 64 | Stride 128 |
| --- | ---: | ---: |
| Predictions per photograph | 4,845 | 1,204 |
| Total patch predictions | 96,900 | 24,080 |
| Mean processing time | 43.52 s | 27.84 s |
| Processing-time range | 42.17–47.38 s | 26.12–28.90 s |

Increasing stride from 64 to 128 reduced the number of patch predictions by 75.1% and decreased average end-to-end processing time by 36.0%, corresponding to a 1.56× speedup. However, the larger stride produced coarser spatial sampling, with some loss of visual detail in class boundaries and localized bleaching patterns. Stride 64 was therefore retained for the final heatmaps, prioritizing spatial detail over processing speed.

Processing times include model initialization, checkpoint loading, inference, visualization, and output generation, rather than GPU inference alone. The measurements were collected on a Google Colab NVIDIA Tesla T4 GPU.

### Findings and Limitations

Sliding-window inference successfully extended the point-centered DINOv3 classifier to full-resolution spatial bleaching maps across 20 NOAA photographs, producing visually coherent bleaching predictions without additional segmentation training. The maps rely on interpolated patch-level probabilities rather than pixel-level predictions, so boundaries may not accurately represent individual coral colonies or bleaching extent. Predictions may also be affected by mixed-class patches, visually similar pale substrate, and variations in underwater lighting. Without dense ground-truth segmentation masks, spatial accuracy and bleaching coverage cannot be quantitatively validated, making these maps qualitative estimates rather than precise measurements of coral bleaching.
