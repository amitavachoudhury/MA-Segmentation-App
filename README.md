# Aachen–Heerlen M–A segmentation: selective remote-data pipeline

PyTorch pipeline for binary semantic segmentation of martensite–austenite (M–A) constituents in SEM micrographs. It supports **selective extraction directly from the Zenodo ZIP using HTTP byte-range requests**. The complete 1.2 GB archive is not downloaded when the Zenodo file endpoint honours HTTP Range requests.

## Dataset and provenance

- Curated Zenodo record: https://zenodo.org/records/24402746
- Archive: `Aachen-Heerlen.zip` (listed as approximately 1.2 GB)
- Record DOI: `10.5281/zenodo.24402746`
- Original Aachen–Heerlen dataset paper: Iren et al. (2021), *Scientific Data* 8, 140. https://doi.org/10.1038/s41597-021-00926-7
- Original dataset DOI: https://doi.org/10.6084/m9.figshare.c.5185004.v1

The original dataset paper describes 1,705 SEM images and 8,909 expert-annotated M–A polygons. The curated Zenodo release supplies paired image/mask files and predefined splits. Inspect sample masks and the curator's documentation before treating them as definitive ground truth.

## Quick start in Google Colab

1. Download this project ZIP from the ChatGPT response and upload it to Colab.
2. Open `aachen_heerlen_colab.ipynb` and run the cells from top to bottom.
3. The notebook installs dependencies, opens the Zenodo archive remotely, inspects its file list, and fetches only selected image/mask members.
4. The default pilot fetch is 300 training + up to 85 validation + up to 100 test pairs. Files are cached under `/content/Aachen-Heerlen`; rerunning the fetch reuses existing files.
5. Inspect image/mask examples, then train U-Net, Attention U-Net, and DeepLabV3+ and evaluate on the selected test subset.

### Change how much data is fetched

```python
from src.remote_data import fetch_dataset
from pathlib import Path

# Small pipeline check
DATA_ROOT = fetch_dataset(Path('/content/Aachen-Heerlen'),
                          max_train=80, max_val=20, max_test=20, seed=42)

# Larger experiment (0 means all available pairs in that split)
# DATA_ROOT = fetch_dataset(Path('/content/Aachen-Heerlen'),
#                           max_train=0, max_val=0, max_test=0, seed=42)
```

The script reads the ZIP central directory first and then transfers only selected members. It prints the estimated compressed size of the selected members. `remotezip` requires the Zenodo file endpoint to support HTTP Range requests. If Range is unavailable, the script **stops rather than silently downloading the full archive**. In that case use the standard full-download fallback only if you are comfortable downloading the complete archive.

For persistent caching across Colab runtime resets, set `out_dir` to a folder on mounted Google Drive. Otherwise, `/content` is faster but temporary.

## Training and evaluation

```bash
python -m src.train --data /content/Aachen-Heerlen --model UNet --epochs 40 --batch-size 4
python -m src.train --data /content/Aachen-Heerlen --model AttentionUNet --epochs 40 --batch-size 4
python -m src.train --data /content/Aachen-Heerlen --model DeepLabV3Plus --epochs 40 --batch-size 4

python -m src.evaluate --data /content/Aachen-Heerlen --checkpoint outputs/models/UNet_best.pth
python -m src.evaluate --data /content/Aachen-Heerlen --checkpoint outputs/models/AttentionUNet_best.pth
python -m src.evaluate --data /content/Aachen-Heerlen --checkpoint outputs/models/DeepLabV3Plus_best.pth
```

The notebook includes visual inspection, model training, test evaluation, 600-DPI plots, and instructions to launch the Streamlit inference/quantification app.

## Important research safeguards

- A pilot subset is for checking the pipeline, not for claiming final model performance. Use all eligible pairs for the final experiment, or justify a statistically sound subset.
- Keep train/validation/test splits fixed. Check specimen identity across splits before claiming specimen-independent generalisation.
- Review image-mask overlays, mask encoding, image orientation, and file pairing. The loader treats every non-zero mask pixel as M–A foreground.
- Expert polygons/masks have annotation uncertainty; report this limitation.
- Physical units require microscope calibration in µm/pixel. Otherwise report pixel-based measurements.
- Connected-component counts can merge touching islands; consider watershed or instance segmentation if individual island count is central.
- The Streamlit demo produces predictions at the model's 512-pixel letterboxed input size; map measurements back to original image coordinates and calibrate before reporting physical dimensions.
- No training has been run and no performance results are included in this project.

## Citation

Cite both the original Aachen–Heerlen dataset paper and the Zenodo curated mask release when using its images/masks. Also cite the relevant original dataset source and describe the exact split, subset size, and preprocessing used.
