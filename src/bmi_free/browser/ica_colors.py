"""Compute a representative color for each ICA component from its channel weights plus the channel colormap."""
import numpy as np
from mne.preprocessing import read_ica


def compute_ica_colors(fif_path, ica_names, ch_colors,
                       power=2.0, gamma=2.2, boost=1.3):
    """
    fif_path  : path to the ICA .fif file
    ica_names : ICA channel names in the bdf (in order; the i-th matches the i-th component)
    ch_colors : {channel: (R,G,B) 0~255}, i.e. load_colors(CHANNEL_CMAP_PATH)
    Returns (colors, labels):
      colors {original component name: (R,G,B)}, labels {original component name: display name}
    """
    ica = read_ica(str(fif_path), verbose="ERROR")
    A = ica.get_components()                          # (n_channels, n_components)
    ch_names = [c.strip() for c in ica.ch_names]
    n_comp = A.shape[1]

    if len(ica_names) != n_comp:
        print(f"[ICA] Warning: {len(ica_names)} ICA channels in the bdf but "
              f"{n_comp} components in the fif; matching only the first {min(len(ica_names), n_comp)} in order")

    idx = [i for i, c in enumerate(ch_names) if c in ch_colors]
    if not idx:
        print("[ICA] No overlap between fif channel names and the colormap; please check the channel names")
        return {}, {}
    chs = [ch_names[i] for i in idx]
    C = np.array([ch_colors[c] for c in chs], dtype=float) / 255.0
    Cl = C ** gamma                                   # linear space

    colors, labels = {}, {}
    for k, name in enumerate(ica_names[:n_comp]):
        w = np.abs(A[idx, k]) ** power
        if not np.isfinite(w).all() or w.sum() <= 0:
            continue
        w = w / w.sum()

        rgb = (w @ Cl) ** (1.0 / gamma)               # weighted-average color
        gray = rgb.mean()
        rgb = np.clip(gray + boost * (rgb - gray), 0, 1)   # boost saturation
        n = name.strip()
        colors[n] = tuple(int(round(255 * v)) for v in rgb)

        labels[n] = f"{n}"
    return colors, labels