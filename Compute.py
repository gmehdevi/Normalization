#!/usr/bin/env python3
import os
import json
import math
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

DEFAULT_NODATA = 0


def resolve_nodata_values(dataset, fallback=DEFAULT_NODATA):
    """Return a list of nodata using metadata for each band"""
    nodata_vals = list(dataset.nodatavals or [])
    if not nodata_vals or all(v is None for v in nodata_vals):
        nodata = dataset.profile.get('nodata')
        nodata_vals = [nodata] * dataset.count
    if len(nodata_vals) < dataset.count and nodata_vals:
        nodata_vals.extend([nodata_vals[-1]] * (dataset.count - len(nodata_vals)))
    cleaned = []
    for val in nodata_vals:
        if val is None:
            cleaned.append(None)
        else:
            cleaned.append(val)
    if not cleaned:
        cleaned = [fallback] * dataset.count
    return cleaned


def nodata_values_from_path(image_path, fallback=DEFAULT_NODATA):
    with rasterio.open(image_path) as ds:
        return resolve_nodata_values(ds, fallback=fallback)


def _valid_from_nodata(arr, nodata):
    if nodata is None:
        return np.ones(arr.shape, dtype=bool)
    if isinstance(nodata, float) and math.isnan(nodata):
        if np.issubdtype(arr.dtype, np.floating):
            return ~np.isnan(arr)
        return np.ones(arr.shape, dtype=bool)
    return arr != nodata


def _expand_window_mask(window_mask, band_count, shape):
    if window_mask is None:
        return np.ones((band_count, *shape), dtype=bool)
    if window_mask.ndim == 2:
        return np.repeat(window_mask[np.newaxis, ...], band_count, axis=0)
    if window_mask.shape[0] != band_count:
        raise ValueError("Window mask band count does not match data")
    return window_mask.astype(bool)

def load_mask(mask_path, shape):
    if mask_path and os.path.isfile(mask_path):
        with rasterio.open(mask_path) as src:
            data = src.read(1)
            return (data == 0)
    else:
        return np.ones(shape, dtype=bool)

def compute_histograms(
    image, masks, window_size, sigma, clip_min, clip_max,
    window=None, log_callback=None, nodata_values=None
):
    log = log_callback or print
    log(f"Using {'GPU' if GPU_AVAILABLE else 'CPU'} for histogram computations.")

    band_count = image.count
    if nodata_values is None:
        nodata_values = [DEFAULT_NODATA] * band_count
    elif len(nodata_values) < band_count:
        nodata_values = nodata_values + [nodata_values[-1]] * (band_count - len(nodata_values))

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
    acc = {b+1: np.zeros(bins, dtype=np.float64) for b in range(band_count)}
    if masks:
        combined = np.logical_and.reduce(masks)
    else:
        combined = np.ones((image.height, image.width), dtype=bool)

    for win in tqdm(wins, desc="Computing histograms"):
        ro, co, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
        try:
            data = image.read(window=win)
            mask = combined[ro:ro+h, co:co+w]
            data_mask = image.read_masks(window=win) > 0
            for b in range(data.shape[0]):
                band = data[b]
                nodata = nodata_values[b] if b < len(nodata_values) else None
                valid = mask & data_mask[b].astype(bool)
                valid &= _valid_from_nodata(band, nodata)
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
    Cache the histogram as NPZ in hist_dir.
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
            nodata_values = resolve_nodata_values(img)
            params = compute_histograms(
                img, [mask],
                args['window_size'],
                args['sigma'],
                args['clip_min'],
                args['clip_max'],
                log_callback=log,
                nodata_values=nodata_values
            )
        np.savez(npz, parameters=params)
        log(f"Saved histogram to '{npz}'")
        return params

def create_mapping_functions(ref_params, tgt_params, log_callback=None):
    log = log_callback or print
    mapping = {}
    ref_keys = set(ref_params.keys())
    tgt_keys = set(tgt_params.keys())
    shared = sorted(ref_keys & tgt_keys)

    missing_in_tgt = sorted(ref_keys - tgt_keys)
    missing_in_ref = sorted(tgt_keys - ref_keys)
    if missing_in_tgt:
        log(f"Skipping bands absent in target: {', '.join(missing_in_tgt)}")
    if missing_in_ref:
        log(f"Skipping bands absent in reference: {', '.join(missing_in_ref)}")

    for key in shared:
        r = ref_params[key]
        t = tgt_params[key]
        cdf_r = np.array(r['cdf'])
        cdf_t = np.array(t['cdf'])
        if cdf_r.size == 0 or cdf_t.size == 0:
            continue
        if cdf_r[-1] == 0 or cdf_t[-1] == 0:
            lut = np.arange(len(cdf_r))
        else:
            lut = np.interp(cdf_t, cdf_r, np.arange(len(cdf_r)))
        band = int(key.split('_')[1])
        mapping[band] = lut.astype(np.uint16)
    return mapping

def apply_mapping_to_window_with_mask(
    data,
    window_mask,
    mapping_functions,
    nodata_values=None,
    fill_value=None
):
    """Remap pixels in data via mapping_functions."""
    band_count = data.shape[0]
    nodata_values = nodata_values or [None] * band_count

    if fill_value is None:
        fill_values = []
        for idx in range(band_count):
            nv = nodata_values[idx] if idx < len(nodata_values) else DEFAULT_NODATA
            if isinstance(nv, float) and math.isnan(nv):
                fill_values.append(DEFAULT_NODATA)
            elif nv is None:
                fill_values.append(DEFAULT_NODATA)
            else:
                fill_values.append(nv)
    else:
        if np.isscalar(fill_value):
            fill_values = [fill_value] * band_count
        else:
            fill_values = list(fill_value)
            if len(fill_values) < band_count:
                fill_values.extend([fill_values[-1]] * (band_count - len(fill_values)))

    out = np.empty_like(data, dtype=np.uint16)
    mask_stack = _expand_window_mask(window_mask, band_count, data.shape[1:])

    for b in range(band_count):
        out[b].fill(fill_values[b])
        band = data[b]
        valid = mask_stack[b]
        nodata = nodata_values[b] if b < len(nodata_values) else None
        valid &= _valid_from_nodata(band, nodata)
        lut = mapping_functions.get(b+1)
        if lut is None or not np.any(valid):
            continue
        idx = np.clip(band[valid].astype(np.int64), 0, len(lut) - 1)
        out[b][valid] = lut[idx]
    return out

def normalize_image_preview(data, mapping_functions, nodata_values=None, window_mask=None):
    mask = window_mask if window_mask is not None else np.ones(data.shape[1:], dtype=bool)
    return apply_mapping_to_window_with_mask(
        data,
        mask,
        mapping_functions,
        nodata_values=nodata_values
    )

def compute_normalized_histograms(img, mapping_functions, args, log_callback=None, nodata_values=None):
    from scipy.ndimage import gaussian_filter1d
    log = log_callback or print

    nrows, ncols = img.height, img.width
    ws = args['window_size']
    rows = range(0, nrows, ws)
    cols = range(0, ncols, ws)
    bins, rmin, rmax = 256, 0, 255

    band_count = img.count
    accum = {i+1: np.zeros(bins, dtype=np.float64) for i in range(band_count)}
    if nodata_values is None:
        nodata_values = resolve_nodata_values(img)
    total = len(rows) * len(cols)
    pbar  = tqdm(total=total, desc="Computing normalized histograms")

    for ro in rows:
        for co in cols:
            win = rasterio.windows.Window(co, ro,
                min(ws, ncols - co),
                min(ws, nrows - ro)
            )
            data = img.read(window=win)
            mask = img.read_masks(window=win) > 0
            corr = apply_mapping_to_window_with_mask(
                data,
                mask,
                mapping_functions,
                nodata_values=nodata_values
            )
            for b in range(corr.shape[0]):
                arr = corr[b]
                nodata = nodata_values[b] if b < len(nodata_values) else None
                valid = _valid_from_nodata(arr, nodata)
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
        nodata_ref = resolve_nodata_values(ref)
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
        nodata_tgt = resolve_nodata_values(tgt)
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
            log_callback=log,
            nodata_values=nodata_tgt
        )

    global_display = {
        band: {'v_min': p['v_min'], 'v_max': p['v_max']}
        for band, p in disp.items()
    }

    # normalized histograms
    mp = create_mapping_functions(hist_ref, hist_tgt, log_callback=log)
    with rasterio.open(args['target_image']) as tgt_img:
        hist_norm = compute_normalized_histograms(
            tgt_img,
            mp,
            args,
            log_callback=log,
            nodata_values=nodata_tgt
        )

    # package everything
    out = {
        'reference':       hist_ref,
        'target_orig':     hist_tgt,
        'global_display':  global_display,
        'target_normalized': hist_norm,
        'gpu_enabled':     GPU_AVAILABLE,
        'nodata_values': {
            'reference': nodata_ref,
            'target': nodata_tgt
        }
    }

    os.makedirs(os.path.dirname(args['parameters']), exist_ok=True)
    with open(args['parameters'], 'w') as f:
        json.dump(out, f, indent=2)

    log(f"Saved normalization parameters to '{args['parameters']}'. GPU enabled={GPU_AVAILABLE}")
