import os
import warnings
# import mne
from matplotlib import pyplot as plt

__all__ = ["io", "pls", "utils", "plot", "features", "utils", "prep", "viz"]

_here = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(_here, 'notebook.mplstyle'))
# mne.set_log_level('CRITICAL')

warnings.filterwarnings('ignore')