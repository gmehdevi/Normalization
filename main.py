#!/usr/bin/env python3
import sys, os
from PyQt5.QtWidgets import QApplication
from Normalisation import NormalizationApp

def main():
    args = {
        'reference_image': '',
        'target_image':    '',
        'cloud_mask':      '',
        'shadow_mask':     '',
        'parameters':      os.path.abspath('histograms/normalization_parameters.json'),
        'output':          os.path.abspath('normalized_image.tif'),
        'window_size':     256,
        'sigma':           1.0,
        'clip_min':        2.0,
        'clip_max':        98.0,
        'hist_dir':        os.path.abspath('histograms')
    }
    os.makedirs(args['hist_dir'], exist_ok=True)

    app = QApplication(sys.argv)
    win = NormalizationApp(args)
    win.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
