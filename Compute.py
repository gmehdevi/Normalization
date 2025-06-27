#!/usr/bin/env python3
import os
import json
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

nodata_value = 0

def load_mask(mask_path, shape):
    if mask_path and os.path.isfile(mask_path):
        with rasterio.open(mask_path) as src:
            data = src.read(1)
            return (data == 0)
    else:
        return np.ones(shape, dtype=bool)

def compute_histograms(
    image, masks, window_size, sigma, clip_min, clip_max,
    window=None, log_callback=None
):
    log = log_callback or print
    log(f"Using {'GPU' if GPU_AVAILABLE else 'CPU'} for histogram computations.")

    # build tile list
    if window:
        wins = [window]
    else:
        nrows, ncols = image.height, image.width
        wins = [
            rasterio.windows.Window(co, ro,
                min(window_size, ncols - co),
                min(window_size, nrows - ro))
            for ro in range(0, nrows, window_size)
            for co in range(0, ncols, window_size)
            if ro < nrows and co < ncols
        ]

    # determine bins/range
    dt = image.dtypes[0]
    if dt.startswith('uint8'):
        bins, rmin, rmax = 256, 0, 255
    elif dt.startswith('uint16'):
        bins, rmin, rmax = 65536, 0, 65535
    elif dt.startswith('float'):
        bins, rmin, rmax = 256, 0.0, 1.0
    else:
        bins, rmin, rmax = 256, 0, 255

    # accumulate raw histogram
    acc = {b+1: np.zeros(bins, dtype=np.float64) for b in range(image.count)}
    combined = np.logical_and.reduce(masks)

    for win in tqdm(wins, desc="Computing histograms"):
        ro, co, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        try:
            data = image.read(window=win)
            mask = combined[ro:ro+h, co:co+w]
            for b in range(data.shape[0]):
                band = data[b]
                valid = (band != nodata_value) & mask
                vals = band[valid]
                if vals.size == 0:
                    continue
                if GPU_AVAILABLE:
                    vg = cp.asarray(vals)
                    hg = cp.histogram(vg, bins=bins, range=(rmin, rmax))[0]
                    hist = cp.asnumpy(hg)
                else:
                    hist, _ = np.histogram(vals, bins=bins, range=(rmin, rmax))
                acc[b+1] += hist
        except Exception as e:
            log(f"Error processing window {win}: {e}")
            continue

    # smooth + cdf + clip
    out = {}
    breaks = np.linspace(rmin, rmax, bins)
    for band, raw in acc.items():
        sm = gaussian_filter1d(raw, sigma=sigma)
        cdf = np.cumsum(sm)
        total = cdf[-1] if cdf[-1] != 0 else 1
        cdfn = cdf / total
        lo = int(np.interp(clip_min/100.0, cdfn, breaks))
        hi = int(np.interp(clip_max/100.0, cdfn, breaks))
        out[f'band_{band}'] = {
            'histogram': sm.tolist(),
            'cdf':       cdfn.tolist(),
            'v_min':     lo,
            'v_max':     hi,
        }
    return out

def load_or_compute_histogram(image_path, hist_dir, suffix, args, masks=None, log_callback=None):
    """
    Cache the per-image histogram as NPZ file in hist_dir.
    """
    os.makedirs(hist_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    npz  = os.path.join(hist_dir, f"{base}_{suffix}.npz")

    log = log_callback or print
    if os.path.isfile(npz):
        log(f"Loading histogram from '{npz}'")
        data = np.load(npz, allow_pickle=True)
        return data['parameters'].item()
    else:
        log(f"Computing histogram for '{image_path}'")
        with rasterio.open(image_path) as img:
            shape = (img.height, img.width)
            mask  = masks if masks is not None else np.ones(shape, dtype=bool)
            params = compute_histograms(
                img, [mask],
                args['window_size'],
                args['sigma'],
                args['clip_min'],
                args['clip_max'],
                log_callback=log
            )
        np.savez(npz, parameters=params)
        log(f"Saved histogram to '{npz}'")
        return params

def create_mapping_functions(ref_params, tgt_params, log_callback=None):
    log = log_callback or print
    mapping = {}
    for key, r in ref_params.items():
        try:
            cdf_r = np.array(r['cdf'])
            cdf_t = np.array(tgt_params[key]['cdf'])
            if cdf_r[-1] == 0 or cdf_t[-1] == 0:
                lut = np.arange(len(cdf_r))
            else:
                lut = np.interp(cdf_t, cdf_r, np.arange(len(cdf_r)))
            band = int(key.split('_')[1])
            mapping[band] = lut.astype(np.uint16)
        except KeyError as e:
            log(f"Missing key '{e}' for mapping on band '{key}'")
            raise
    return mapping

def apply_mapping_to_window_with_mask(data, window_mask, mapping_functions):
    """
    Remap each pixel in data via mapping_functions
    """
    out = np.full_like(data, nodata_value, dtype=np.uint16)
    for b in range(data.shape[0]):
        band = data[b]
        valid = (band != nodata_value) & window_mask
        if valid.any() and (b+1) in mapping_functions:
            out[b][valid] = mapping_functions[b+1][band[valid]]
    return out

def normalize_image_preview(data, mapping_functions):
    return apply_mapping_to_window_with_mask(
        data,
        np.ones(data.shape[1:], dtype=bool),
        mapping_functions
    )

def compute_normalized_histograms(img, mapping_functions, args, log_callback=None):
    """
    Apply mapping to every tile, accumulate raw hist of the normalized image,
    then smooth + cdf + clip just like compute_histograms().
    """
    from scipy.ndimage import gaussian_filter1d
    log = log_callback or print

    nrows, ncols = img.height, img.width
    ws = args['window_size']
    rows = range(0, nrows, ws)
    cols = range(0, ncols, ws)
    bins, rmin, rmax = 256, 0, 255

    accum = {i+1: np.zeros(bins, dtype=np.float64) for i in range(img.count)}
    total = len(rows) * len(cols)
    pbar  = tqdm(total=total, desc="Computing normalized histograms")

    for ro in rows:
        for co in cols:
            win = rasterio.windows.Window(co, ro,
                min(ws, ncols - co),
                min(ws, nrows - ro)
            )
            data = img.read(window=win)
            corr = apply_mapping_to_window_with_mask(
                data,
                np.ones((win.height, win.width), dtype=bool),
                mapping_functions
            )
            for b in range(corr.shape[0]):
                arr = corr[b]
                valid = (arr != nodata_value)
                if valid.any():
                    h, _ = np.histogram(arr[valid], bins=bins, range=(rmin, rmax))
                    accum[b+1] += h
            pbar.update(1)

    pbar.close()
    out = {}
    breaks = np.linspace(rmin, rmax, bins)
    for band, raw in accum.items():
        sm = gaussian_filter1d(raw, sigma=args['sigma'])
        cdf = np.cumsum(sm)
        total = cdf[-1] if cdf[-1] != 0 else 1
        cdfn = cdf / total
        lo = int(np.interp(args['clip_min']/100.0, cdfn, breaks))
        hi = int(np.interp(args['clip_max']/100.0, cdfn, breaks))
        out[f'band_{band}'] = {
            'histogram': sm.tolist(),
            'cdf':       cdfn.tolist(),
            'v_min':     lo,
            'v_max':     hi,
        }
    return out

def compute_normalization_parameters(args, log_callback=None):
    log = log_callback or print
    os.makedirs(args['hist_dir'], exist_ok=True)

    # reference
    with rasterio.open(args['reference_image']) as ref:
        shape = (ref.height, ref.width)
        cm = load_mask(args['cloud_mask'],  shape)
        sm = load_mask(args['shadow_mask'], shape)
        hist_ref = load_or_compute_histogram(
            args['reference_image'],
            args['hist_dir'], 'orig',
            args,
            masks=np.logical_and(cm, sm),
            log_callback=log
        )

    # target original
    with rasterio.open(args['target_image']) as tgt:
        shape = (tgt.height, tgt.width)
        cm = load_mask(args['cloud_mask'],  shape)
        sm = load_mask(args['shadow_mask'], shape)
        hist_tgt = load_or_compute_histogram(
            args['target_image'],
            args['hist_dir'], 'orig',
            args,
            masks=np.logical_and(cm, sm),
            log_callback=log
        )

        # global_display
        disp = compute_histograms(
            tgt,
            [np.ones((tgt.height, tgt.width), dtype=bool)],
            args['window_size'],
            args['sigma'],
            args['clip_min'],
            args['clip_max'],
            log_callback=log
        )

    global_display = {
        band: {'v_min': p['v_min'], 'v_max': p['v_max']}
        for band, p in disp.items()
    }

    # normalized histograms
    with rasterio.open(args['target_image']) as tgt_img:
        mp = create_mapping_functions(hist_ref, hist_tgt, log_callback=log)
        hist_norm = compute_normalized_histograms(tgt_img, mp, args, log_callback=log)

    # package everything
    out = {
        'reference':       hist_ref,
        'target_orig':     hist_tgt,
        'global_display':  global_display,
        'target_normalized': hist_norm,
        'gpu_enabled':     GPU_AVAILABLE
    }

    os.makedirs(os.path.dirname(args['parameters']), exist_ok=True)
    with open(args['parameters'], 'w') as f:
        json.dump(out, f, indent=2)

    log(f"Saved normalization parameters to '{args['parameters']}'. GPU enabled={GPU_AVAILABLE}")
