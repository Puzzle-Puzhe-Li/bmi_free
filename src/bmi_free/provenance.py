# -*- coding: utf-8 -*-
"""
Processing parameter log shared by the browser and the notebooks.

Every block keeps one JSON file under ``data/logs`` that records the resolved
hyperparameters of each processing action. Re-running an action overwrites its
entry, so the file always describes the parameters behind the current derived
files. The entry names are the processing steps of the browser's 处理 menu.
"""

import json
from datetime import datetime
from importlib import metadata

from bmi_free.io import path

# Processing steps of the browser 处理 menu, in menu order.
ACTIONS = ("pre_ica", "ica_fit", "blink_select", "post_ica", "sync",
           "miss", "kinematics", "peaks")


def process_log_path(block: str):
    """
    Path of the per-block processing parameter log.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.

    Returns
    -------
    pathlib.Path
        ``data/logs/process_<block>.json``.
    """
    return path['logs'] / f'process_{block}.json'


def _versions() -> dict:
    """Installed versions of the packages that shape the derived files."""
    versions = {}
    for name in ('bmi_free', 'mne', 'scipy', 'numpy'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _jsonable(value):
    """Convert numpy scalars (and anything else not serializable) for JSON."""
    if hasattr(value, 'item'):
        return value.item()
    return str(value)


def log_process(block: str, action: str, params: dict = None):
    """
    Record the hyperparameters of one processing run for a block.

    Parameters
    ----------
    block : str
        Block identifier, e.g. 'A00'.
    action : str
        Processing step, one of `ACTIONS`.
    params : dict, optional
        Resolved hyperparameters of this run, with defaults expanded.

    Returns
    -------
    pathlib.Path
        The log file that was updated.
    """
    target = process_log_path(block)
    data = {'block': block, 'versions': _versions(), 'actions': {}}
    if target.exists():
        try:
            data.update(json.loads(target.read_text(encoding='utf-8')))
        except (OSError, json.JSONDecodeError):
            pass                       # rebuild the file from this run
    data['block'] = block
    data['versions'] = _versions()
    data['updated'] = datetime.now().astimezone().isoformat(timespec='seconds')
    data.setdefault('actions', {})[action] = {
        'time': data['updated'], 'params': dict(params or {})}

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                 default=_jsonable), encoding='utf-8')
    return target
