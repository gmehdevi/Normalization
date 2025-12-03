#!/usr/bin/env python3
import math
import os
import json
import numpy as np
import rasterio
from PyQt5.QtWidgets import (
    QApplication, QMainWindow,
    QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QPushButton, QLabel,
    QMessageBox, QFileDialog, QGroupBox,
    QLineEdit, QSpinBox, QDoubleSpinBox,
    QTextEdit, QProgressDialog, QScrollArea,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui  import QPixmap, QImage
import pyqtgraph as pg
from tqdm import tqdm

from Compute import (
    compute_normalization_parameters,
    create_mapping_functions,
    apply_mapping_to_window_with_mask,
    normalize_image_preview,
    compute_normalized_histograms,
    resolve_nodata_values
)


def _valid_pixels(arr, nodata):
    if nodata is None:
        return np.ones(arr.shape, dtype=bool)
    if isinstance(nodata, float) and math.isnan(nodata):
        if np.issubdtype(arr.dtype, np.floating):
            return ~np.isnan(arr)
        return np.ones(arr.shape, dtype=bool)
    return arr != nodata


class ComputeWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, args):
        super().__init__()
        self.args = args

    def run(self):
        try:
            compute_normalization_parameters(self.args, log_callback=self.progress.emit)
            self.progress.emit("Normalization parameters computed.")
        except Exception as e:
            self.progress.emit(f"Error: {e}")
        finally:
            self.finished.emit()


class ApplyWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, args):
        super().__init__()
        self.args = args

    def run(self):
        params_path = self.args['parameters']
        if not os.path.isfile(params_path):
            self.progress.emit("⚠️ Parameters file not found.")
            self.finished.emit()
            return

        with open(params_path, 'r') as pf:
            p = json.load(pf)

        mp = create_mapping_functions(
            p['reference'],
            p['target_orig'],
            log_callback=self.progress.emit
        )

        global_disp = p.get('global_display', {})

        with rasterio.open(self.args['target_image']) as img:
            rows = range(0, img.height, self.args['window_size'])
            cols = range(0, img.width,  self.args['window_size'])
            nodata_values = resolve_nodata_values(img)
            finite_nodata = [nv for nv in nodata_values if nv is not None and not (isinstance(nv, float) and math.isnan(nv))]
            profile_nodata = finite_nodata[0] if finite_nodata else None

            profile = img.profile.copy()
            profile.update(
                dtype=rasterio.uint16,
                compress='deflate',
                predictor=2,
                zlevel=9,
                BIGTIFF='YES',
                tiled=True,
                blockxsize=self.args['window_size'],
                blockysize=self.args['window_size'],
                nodata=profile_nodata
            )

            total_tiles = len(rows) * len(cols)
            pbar = tqdm(total=total_tiles, desc="Applying normalization")

            with rasterio.open(self.args['output'], 'w', **profile) as dst:
                for ro in rows:
                    if self.isInterruptionRequested():
                        pbar.close()
                        self.progress.emit("Apply canceled.")
                        self.finished.emit()
                        return

                    for co in cols:
                        if self.isInterruptionRequested():
                            pbar.close()
                            self.progress.emit("Apply canceled.")
                            self.finished.emit()
                            return

                        win = rasterio.windows.Window(
                            co, ro,
                            min(self.args['window_size'], img.width  - co),
                            min(self.args['window_size'], img.height - ro)
                        )

                        block = img.read(window=win)
                        mask = img.read_masks(window=win) > 0

                        matched = apply_mapping_to_window_with_mask(
                            block,
                            mask,
                            mp,
                            nodata_values=nodata_values
                        )

                        stretched = np.empty_like(matched, dtype=np.uint16)
                        for b in range(matched.shape[0]):
                            nodata = nodata_values[b] if b < len(nodata_values) else None
                            fill = nodata
                            if fill is None or (isinstance(fill, float) and math.isnan(fill)):
                                fill = 0
                            stretched[b].fill(fill)

                            band_mask = mask[b].astype(bool)
                            valid = band_mask & _valid_pixels(matched[b], nodata)
                            if not np.any(valid):
                                continue

                            channel = matched[b].astype(np.float32)
                            gd = global_disp.get(f"band_{b+1}", {})
                            lo = gd.get('v_min', 0)
                            hi = gd.get('v_max', 255)

                            if hi > lo:
                                norm = (channel - lo) / (hi - lo + 1e-6)
                                scaled = np.clip(norm, 0, 1) * 255.0
                                stretched[b][valid] = scaled[valid].astype(np.uint16)
                            else:
                                stretched[b][valid] = matched[b][valid]

                        dst.write(stretched, window=win)
                        pbar.update()

            pbar.close()

        self.progress.emit(f"✅ Saved normalized image → '{self.args['output']}'")
        self.finished.emit()

class PreviewWindow(QWidget):
    def __init__(self, args, mapping_functions, log_callback=None):
        super().__init__()
        self.args    = args
        self.mapping = mapping_functions
        self.log     = log_callback or (lambda m: None)

        p = json.load(open(self.args['parameters']))
        self.global_disp = p.get('global_display', {})

        with rasterio.open(self.args['target_image']) as ds:
            self.tgt_w, self.tgt_h = ds.width, ds.height
            self.target_nodata = resolve_nodata_values(ds)

        with rasterio.open(self.args['reference_image']) as ref:
            self.ref_w, self.ref_h = ref.width, ref.height

        self.size = min(
            self.args['window_size'],
            512,
            self.tgt_w,
            self.tgt_h,
            self.ref_w,
            self.ref_h
        )
        self.step = self.size // 2
        self.off_t   = [0, 0]
        self.off_ref = [0, 0]
        self.active = 'original'

        self.setWindowTitle("Preview")
        self.resize(self.size * 3 + 40, self.size + 40)

        main = QVBoxLayout()
        row  = QHBoxLayout()
        for name in ("Original", "Normalized", "Reference"):
            lbl = QLabel(name)
            pix = QLabel()
            pix.setFixedSize(self.size, self.size)
            pix.setStyleSheet(
                "border:2px solid yellow;" if name.lower() == self.active
                else "border:1px solid black;"
            )
            setattr(self, f"{name.lower()}_pix", pix)
            pix.mousePressEvent = lambda ev, grp=name.lower(): self._set_active(grp)
            col = QVBoxLayout()
            col.addWidget(lbl)
            col.addWidget(pix)
            row.addLayout(col)
        main.addLayout(row)
        self.setLayout(main)
        self._update_pixmaps()

    def _set_active(self, group):
        self.active = group
        for grp, widget in (
            ("original", self.original_pix),
            ("normalized", self.normalized_pix),
            ("reference", self.reference_pix),
        ):
            widget.setStyleSheet(
                "border:2px solid yellow;" if grp == self.active
                else "border:1px solid black;"
            )

    def keyPressEvent(self, ev):
        dx = dy = 0
        if   ev.key() == Qt.Key_Left:  dx = -self.step
        elif ev.key() == Qt.Key_Right: dx = +self.step
        elif ev.key() == Qt.Key_Up:    dy = -self.step
        elif ev.key() == Qt.Key_Down:  dy = +self.step
        else:
            return super().keyPressEvent(ev)

        if self.active in ("original", "normalized"):
            self.off_t[0] = np.clip(self.off_t[0] + dx, 0, self.tgt_w - self.size)
            self.off_t[1] = np.clip(self.off_t[1] + dy, 0, self.tgt_h - self.size)
        else:
            self.off_ref[0] = np.clip(self.off_ref[0] + dx, 0, self.ref_w - self.size)
            self.off_ref[1] = np.clip(self.off_ref[1] + dy, 0, self.ref_h - self.size)

        self._update_pixmaps()

    def _read_tile(self, path, offset):
        with rasterio.open(path) as ds:
            win = rasterio.windows.Window(offset[0], offset[1], self.size, self.size)
            data = ds.read(window=win)
            mask = ds.read_masks(window=win) > 0
            return data, mask

    def _to_rgb_pix(self, arr):
        if arr.shape[0] >= 3:
            rgb = arr[:3].astype(np.float32)
        else:
            rgb = np.repeat(arr[0:1], 3, axis=0).astype(np.float32)

        H, W = rgb.shape[1], rgb.shape[2]
        out = np.empty((H, W, 3), dtype=np.uint8)

        for i in range(3):
            band_key = f"band_{i+1}"
            lo_hi = self.global_disp.get(band_key, {})
            lo = lo_hi.get('v_min')
            hi = lo_hi.get('v_max')
            ch = rgb[i]
            if lo is None or hi is None:
                lo, hi = np.nanpercentile(ch, [2, 98])
            norm = np.clip((ch - lo) / (hi - lo + 1e-6), 0, 1)
            out[..., i] = (norm * 255).astype(np.uint8)

        raw = out.tobytes()
        bpl = W * 3
        qimg = QImage(raw, W, H, bpl, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg).scaled(self.size, self.size, Qt.KeepAspectRatio)

    def _update_pixmaps(self):
        t, t_mask = self._read_tile(self.args['target_image'],    self.off_t)
        r, _      = self._read_tile(self.args['reference_image'], self.off_ref)
        n = normalize_image_preview(
            t,
            self.mapping,
            nodata_values=self.target_nodata,
            window_mask=t_mask
        )

        self.original_pix  .setPixmap(self._to_rgb_pix(t))
        self.normalized_pix.setPixmap(self._to_rgb_pix(n))
        self.reference_pix .setPixmap(self._to_rgb_pix(r))


class HistogramWindow(QMainWindow):
    def __init__(self, hist_data, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Histograms")
        self.resize(1200, 800)

        w = QWidget()
        lay = QVBoxLayout()
        scroll = QScrollArea()
        cont = QWidget()
        vlay = QVBoxLayout()

        colors = {1:'r',2:'g',3:'b',4:'c',5:'m',6:'y'}
        labels = {1:'Coastal',2:'Blue',3:'Green',4:'Red',5:'RedEdge',6:'NIR'}
        bands = sorted({int(k.split('_')[1]) for k in hist_data})

        for kind in ['Reference','Target','Normalized']:
            pw = pg.PlotWidget(title=kind)
            pw.setBackground('w')
            pw.addLegend()
            pw.showGrid(x=True, y=True)
            for b in bands:
                key = f"{kind}_{b}"
                if key in hist_data:
                    pw.plot(
                        hist_data[key],
                        pen=pg.mkPen(color=colors[b], width=2),
                        name=labels.get(b, str(b))
                    )
            vlay.addWidget(pw)

        cont.setLayout(vlay)
        scroll.setWidget(cont)
        scroll.setWidgetResizable(True)
        lay.addWidget(scroll)
        w.setLayout(lay)
        self.setCentralWidget(w)


class NormalizationApp(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("Radiometric Normalization Tool")
        self._build_ui()
        self._load_existing_config()

    def _build_ui(self):
        w = QWidget()
        main = QVBoxLayout()

        cfg = QGroupBox("Configuration")
        g = QGridLayout()

        # Reference image
        g.addWidget(QLabel("Reference Image:"), 0, 0)
        self.ref = QLineEdit(); g.addWidget(self.ref, 0, 1)
        b = QPushButton("Browse"); b.clicked.connect(self._br_ref); g.addWidget(b, 0, 2)

        # Target image
        g.addWidget(QLabel("Target Image:"), 1, 0)
        self.tgt = QLineEdit(); g.addWidget(self.tgt, 1, 1)
        b = QPushButton("Browse"); b.clicked.connect(self._br_tgt); g.addWidget(b, 1, 2)

        # Cloud mask
        g.addWidget(QLabel("Cloud Mask (opt):"), 2, 0)
        self.cl = QLineEdit(); g.addWidget(self.cl, 2, 1)
        b = QPushButton("Browse"); b.clicked.connect(self._br_cl); g.addWidget(b, 2, 2)

        # Shadow mask
        g.addWidget(QLabel("Shadow Mask (opt):"), 3, 0)
        self.sh = QLineEdit(); g.addWidget(self.sh, 3, 1)
        b = QPushButton("Browse"); b.clicked.connect(self._br_sh); g.addWidget(b, 3, 2)

        # Window size
        g.addWidget(QLabel("Window Size:"), 4, 0)
        self.ws = QSpinBox(); self.ws.setRange(128, 1024); g.addWidget(self.ws, 4, 1)

        # Gaussian sigma
        g.addWidget(QLabel("Gaussian σ:"), 5, 0)
        self.sg = QDoubleSpinBox(); self.sg.setRange(0.1, 10); self.sg.setSingleStep(0.1); g.addWidget(self.sg, 5, 1)

        # Clip min
        g.addWidget(QLabel("Clip Min (%):"), 6, 0)
        self.cmin = QDoubleSpinBox(); self.cmin.setRange(0, 99); g.addWidget(self.cmin, 6, 1)

        # Clip max
        g.addWidget(QLabel("Clip Max (%):"), 7, 0)
        self.cmax = QDoubleSpinBox(); self.cmax.setRange(1, 100); g.addWidget(self.cmax, 7, 1)

        # Output file
        g.addWidget(QLabel("Output File:"), 8, 0)
        self.out = QLineEdit(); g.addWidget(self.out, 8, 1)
        b = QPushButton("Browse"); b.clicked.connect(self._br_out); g.addWidget(b, 8, 2)

        # Load config
        b = QPushButton("Load Config"); b.clicked.connect(self._load_config); g.addWidget(b, 9, 0)

        cfg.setLayout(g)
        main.addWidget(cfg)

        # Action buttons
        h = QHBoxLayout()
        for label, slot in [
            ("Compute Parameters", self.compute_parameters),
            ("Apply Normalization", self.apply_normalization),
            ("Show Preview", self.show_preview),
            ("Show Histograms", self.show_histograms),
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            h.addWidget(btn)
        main.addLayout(h)

        # Status log
        self.log = QTextEdit(); self.log.setReadOnly(True)
        main.addWidget(QLabel("Status Log:"))
        main.addWidget(self.log)

        w.setLayout(main)
        self.setCentralWidget(w)

    def _br_ref(self):
        p, _ = QFileDialog.getOpenFileName(self, "Reference", "", "*.tif *.tiff")
        if p:
            self.ref.setText(p);  self.args['reference_image'] = p;  self.log.append(f"Ref: {p}")

    def _br_tgt(self):
        p, _ = QFileDialog.getOpenFileName(self, "Target", "", "*.tif *.tiff")
        if p:
            self.tgt.setText(p);  self.args['target_image'] = p;  self.log.append(f"Tgt: {p}")

    def _br_cl(self):
        p, _ = QFileDialog.getOpenFileName(self, "Cloud Mask", "", "*.tif *.tiff")
        if p:
            self.cl.setText(p);  self.args['cloud_mask'] = p;  self.log.append(f"Cloud: {p}")

    def _br_sh(self):
        p, _ = QFileDialog.getOpenFileName(self, "Shadow Mask", "", "*.tif *.tiff")
        if p:
            self.sh.setText(p);  self.args['shadow_mask'] = p;  self.log.append(f"Shadow: {p}")

    def _br_out(self):
        p, _ = QFileDialog.getSaveFileName(self, "Output", "", "*.tif *.tiff")
        if p:
            self.out.setText(p); self.args['output'] = p;  self.log.append(f"Out: {p}")

    def _load_config(self):
        p, _ = QFileDialog.getOpenFileName(self, "Load Config", "", "*.json")
        if not p:
            return
        cfg = json.load(open(p))
        self.args.update(cfg)
        self._apply_args_to_fields()
        self.log.append(f"Loaded config {p}")

    def _load_existing_config(self):
        if os.path.isfile('user_config.json'):
            cfg = json.load(open('user_config.json'))
            self.args.update(cfg)
            self._apply_args_to_fields()
            self.log.append("Loaded existing user_config.json")

    def _apply_args_to_fields(self):
        self.ref.setText(self.args.get('reference_image', ''))
        self.tgt.setText(self.args.get('target_image',    ''))
        self.cl .setText(self.args.get('cloud_mask',       ''))
        self.sh .setText(self.args.get('shadow_mask',      ''))
        self.ws.setValue(self.args.get('window_size',       256))
        self.sg.setValue(self.args.get('sigma',             1.0))
        self.cmin.setValue(self.args.get('clip_min',        2.0))
        self.cmax.setValue(self.args.get('clip_max',       98.0))
        self.out.setText(self.args.get('output',            ''))

    def save_config(self):
        cfg = {
            'reference_image': self.args.get('reference_image',''),
            'target_image':    self.args.get('target_image',''),
            'cloud_mask':      self.args.get('cloud_mask',''),
            'shadow_mask':     self.args.get('shadow_mask',''),
            'window_size':     self.args.get('window_size',256),
            'sigma':           self.args.get('sigma',1.0),
            'clip_min':        self.args.get('clip_min',2.0),
            'clip_max':        self.args.get('clip_max',98.0),
            'output':          self.args.get('output','')
        }
        json.dump(cfg, open('user_config.json','w'), indent=2)
        self.log.append("Saved user_config.json")

    def update_args(self):
        self.args['reference_image'] = self.ref.text()
        self.args['target_image']    = self.tgt.text()
        self.args['cloud_mask']      = self.cl .text()
        self.args['shadow_mask']     = self.sh .text()
        self.args['window_size']     = self.ws .value()
        self.args['sigma']           = self.sg .value()
        self.args['clip_min']        = self.cmin.value()
        self.args['clip_max']        = self.cmax.value()
        self.args['output']          = self.out .text()

    def compute_parameters(self):
        self.update_args()
        miss = []
        if not os.path.isfile(self.args['reference_image']): miss.append("Reference")
        if not os.path.isfile(self.args['target_image']):    miss.append("Target")
        if miss:
            QMessageBox.critical(self, "Missing Inputs", f"{', '.join(miss)} missing")
            return

        self.compute_worker = ComputeWorker(self.args)
        dlg = QProgressDialog("Computing parameters...", "Cancel", 0, 0, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.canceled.connect(self.compute_worker.terminate)
        dlg.canceled.connect(lambda: self.log.append("Compute canceled"))
        self.compute_worker.progress.connect(self.log.append)
        self.compute_worker.finished.connect(dlg.close)
        self.compute_worker.finished.connect(lambda: self.log.append("Compute done"))
        dlg.show()
        self.compute_worker.start()

    def apply_normalization(self):
        self.update_args()
        miss = []
        if not os.path.isfile(self.args['parameters']): miss.append("Parameters")
        if not os.path.isfile(self.args['target_image']): miss.append("Target")
        if miss:
            QMessageBox.critical(self, "Missing Inputs", f"{', '.join(miss)} missing")
            return

        self.apply_worker = ApplyWorker(self.args)
        dlg = QProgressDialog("Applying normalization...", "Cancel", 0, 0, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.canceled.connect(self.apply_worker.terminate)
        dlg.canceled.connect(lambda: self.log.append("Apply canceled"))
        self.apply_worker.progress.connect(self.log.append)
        self.apply_worker.finished.connect(dlg.close)
        self.apply_worker.finished.connect(lambda: self.log.append("Apply done"))
        dlg.show()
        self.apply_worker.start()

    def show_preview(self):
        self.update_args()
        if not os.path.isfile(self.args['parameters']):
            QMessageBox.warning(self, "Warning", "Compute parameters first")
            return
        p = json.load(open(self.args['parameters']))
        if not p.get('reference') or not p.get('target_orig'):
            QMessageBox.warning(self, "Warning", "Normalization parameters incomplete")
            return
        mp = create_mapping_functions(p['reference'], p['target_orig'], log_callback=self.log.append)
        pw = PreviewWindow(self.args, mp, log_callback=self.log.append)
        pw.show()

    def show_histograms(self):
        self.update_args()
        params_path = self.args.get('parameters')
        if not os.path.isfile(params_path):
            QMessageBox.warning(self, "Warning", "Compute parameters first")
            return

        with open(params_path) as f:
            p = json.load(f)

        ref = p.get('reference')
        tgt = p.get('target_orig')
        nor = p.get('target_normalized')

        if not ref or not tgt:
            QMessageBox.warning(self, "Warning", "Normalization parameters incomplete")
            return

        if not nor:
            QMessageBox.warning(
                self,
                "Warning",
                "Normalized histograms not found.\n"
                "Please apply normalization first (so that they get computed once)."
            )
            return

        # build histogram data dictionary
        hist_data = {}
        for k, v in tgt.items():
            hist_data[f"Target_{k.split('_')[1]}"] = v['histogram']
        for k, v in ref.items():
            hist_data[f"Reference_{k.split('_')[1]}"] = v['histogram']
        for k, v in nor.items():
            hist_data[f"Normalized_{k.split('_')[1]}"] = v['histogram']

        if not hist_data:
            QMessageBox.warning(self, "Warning", "No histogram data available")
            return

        hw = HistogramWindow(hist_data, parent=self)
        hw.show()

    def closeEvent(self, ev):
        self.save_config()
        super().closeEvent(ev)
