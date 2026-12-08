# Satellite Image Normalisation

A PyQt5 desktop application for comparing and adjusting radiometric normalisation between satellite images. It brings file selection, normalisation controls, previews and histograms into one interface for colleagues without a programming background.

Windowed raster access and cached whole-image histograms allow selected regions to be inspected without loading each complete image into the preview.

![Normalisation workflow: select reference and target rasters, compute mappings from cached original histograms, inspect three patch previews, then export a georeferenced raster.](docs/images/overview.svg)

*Illustrative workflow for the checked-in implementation.*

## Main capabilities

- Compare original, normalised and reference image patches side by side.
- Change the preview window size and navigate through image regions.
- Configure histogram smoothing and clipping percentiles.
- Apply optional cloud and shadow masks.
- Handle raster masks and missing-data values during computation and export.
- Review reference, target and normalised histograms.
- Save normalised imagery as a tiled, compressed GeoTIFF.

## Setup

Run commands from the repository root in a desktop Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

The interface uses PyQt5 and pyqtgraph. Rasterio reads the imagery; NumPy and SciPy perform the histogram and mapping calculations. CuPy is optional: histogram computation uses it when importable and falls back to NumPy otherwise.

The repository does not include sample rasters. Supply a reference image and a target image with corresponding band meanings.

## Typical workflow

1. Select the **Reference Image** and **Target Image**. Add cloud and shadow masks if needed.
2. Set **Window Size**, **Gaussian σ**, and the clipping percentiles.
3. Choose an output path and click **Compute Parameters**.
4. Open **Show Preview** to compare the original, normalised and reference patches.
5. Click a preview panel to select it, then use the arrow keys to navigate. The original and normalised panels move together; the reference can be positioned separately.
6. Open **Show Histograms** to compare the distributions.
7. Click **Apply Normalization** to write the output raster.

The application saves the current file paths and controls to `user_config.json` when it closes. **Load Config** restores a saved configuration.

## How it works

`Compute.py` builds histograms from raster windows, excludes invalid pixels and derives a mapping between the target and reference cumulative distributions. Original-image histograms are cached as `.npz` files in `histograms/`. The preview applies the mapping only to the selected target window.

`Normalisation.py` contains the interface and worker threads. Export processes the target in windows and retains its georeferencing. The current output is a compressed, tiled `uint16` GeoTIFF.

## Current implementation notes

- Preview size is capped at 512 pixels and at the dimensions of the input rasters.
- Histogram cache filenames use the image basename. Use separate cache directories or clear the relevant cache when inputs or histogram settings change.
- Whole-raster normalised histogram calculation still scans raster windows in this version. Initial computation and final export are separate from interactive patch navigation.
- Band matching is by index. The histogram display currently uses fixed labels for the first six bands, so check that these correspond to your imagery.

These notes describe the checked-in implementation; dataset-specific configuration belongs in the user configuration rather than the application code.
