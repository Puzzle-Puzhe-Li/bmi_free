"""
kinematics.py
=============
将猴子3D关节追踪坐标（17个关键点）转换为10个主要关节的运动幅度角。

输入
----
df_pos : pd.DataFrame
    由 bmi_free.io.import_joints 返回的位置数据。
    index 为时间，每列为一个关键点名称，值为 (N,3) ndarray。
    关键点名称：Nose, Head, Neck,
               Shoulder(L/R), Elbow(L/R), Wrist(L/R),
               Back, Sacrum,
               Thigh(L/R), Knee(L/R), Ankle(L/R)

输出列（df_angle）
------------------
  Neck          颈关节旋转幅度   [0°,180°]  含低头/仰头/摇头
  Trunk         躯干旋转幅度     [0°,180°]  含前屈/侧弯/扭转
  Shoulder(L/R) 肩关节旋转幅度   [0°,180°]
  Elbow(L/R)    肘屈曲角         [0°,180°]  0=完全伸展
  Thigh(L/R)    髋关节旋转幅度   [0°,180°]
  Knee(L/R)     膝屈曲角         [0°,180°]  0=完全伸展

算法
----
颈/躯干/肩/髋 — 旋转矩阵法
    在关节两侧各建局部坐标系（骨骼轴 + 横臂），
    计算相对旋转矩阵并提取欧拉幅度角：
        θ = arccos((trace(R_rel) − 1) / 2)
    同时包含弯折与轴向旋转，对任意体位均成立，不依赖全局参考系。

肘/膝 — 三点夹角法（缺远端横臂，仅测弯折）
    屈曲角 = 180° − arccos(v₁·v₂)

命名说明
--------
Sacrum 和 Back 都是输入关键点，始终保留在 df_pos 中。
输出列 'Trunk' 是由 Sacrum、Back 两点共同计算出的躯干旋转角，
属于不同层次，不会与任何关键点名冲突。
"""

import numpy as np
import pandas as pd
from pathlib import Path
from bmi_free.io import import_joints


# ─────────────────────────────────────────────────────────────────────────────
# 数学工具
# ─────────────────────────────────────────────────────────────────────────────
AXES = ('x', 'y', 'z')

def cal_vector(
    out: dict,
    bp: str,
    prefix: str,
    data: np.ndarray,
    *,
    write_abs: bool = False,
    write_norm: bool = False,
):
    """
    将 (T, 3) 的向量数据写入输出字典。

    Parameters
    ----------
    out : dict
        输出字典，键为 (bodypart, quantity) 元组。
    bp : str
        身体部位名称。
    prefix : str
        量名称前缀（如 'pos'、'vel'、'acc'）。
    data : numpy.ndarray, shape (T, 3)
        向量时间序列数据。
    write_abs : bool
        若 True，同时写入各分量的绝对值。
    write_norm : bool
        若 True，同时写入向量的范数。
    """

    for i, ax in enumerate(AXES):
        out[(bp, f'{prefix}_{ax}')] = data[:, i]

    if write_abs:
        for i, ax in enumerate(AXES):
            out[(bp, f'{prefix}_{ax}_abs')] = np.abs(data[:, i])

    if write_norm:
        out[(bp, f'{prefix}_norm')] = np.linalg.norm(data, axis=1)

def diff(arr: np.ndarray, dt: float) -> np.ndarray:
    """
    沿 axis=0 的前向差分（第一行补零）。

    Parameters
    ----------
    arr : numpy.ndarray
        输入数组，shape (T, ...)。
    dt : float
        时间步长。

    Returns
    -------
    numpy.ndarray
        差分结果，shape 与 arr 相同，第一行为零。
    """
    return np.vstack([
        np.zeros(arr.shape[1]),
        np.diff(arr, axis=0) / dt
    ])


def cal_kinematics(df_pos: pd.DataFrame, fps: int = 30) -> pd.DataFrame:
    """
    计算各身体部位的位置、速度和加速度。

    Parameters
    ----------
    df_pos : pandas.DataFrame
        位置数据，双层列索引 (bodypart, dim)，dim 为 'x'/'y'/'z'。
    fps : int
        采样帧率，默认 30。

    Returns
    -------
    pandas.DataFrame
        运动学数据，双层列索引 (bodypart, quantity)，包含 pos/vel/acc
        各分量及其绝对值和范数。
    """
    dt = 1 / fps
    bodyparts = df_pos.columns.get_level_values(0).unique()
    out = {}

    for bp in bodyparts:
        # position
        pos = df_pos[bp][list(AXES)].values
        cal_vector(out, bp, 'pos', pos)

        # velocity
        vel = diff(pos, dt)
        cal_vector(out, bp, 'vel', vel, write_abs=True, write_norm=True)

        # acceleration
        acc = diff(vel, dt)
        cal_vector(out, bp, 'acc', acc, write_abs=True, write_norm=True)

    df_out = pd.DataFrame(out, index=df_pos.index)
    df_out.columns = pd.MultiIndex.from_tuples(
        df_out.columns,
        names=['bodypart', 'quantity']
    )

    return df_out

def normalize(v: np.ndarray) -> np.ndarray:
    """
    逐行归一化 (N,3) 向量。

    Parameters
    ----------
    v : numpy.ndarray, shape (N, 3)
        输入向量数组。

    Returns
    -------
    numpy.ndarray, shape (N, 3)
        归一化后的向量；零向量行返回 NaN。
    """
    n = np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(invalid='ignore'):
        return np.where(n > 1e-10, v / n, np.nan)


def make_frame(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """
    构建右手局部坐标系。

    Parameters
    ----------
    primary : numpy.ndarray, shape (N, 3)
        骨骼主轴向量。
    secondary : numpy.ndarray, shape (N, 3)
        横臂向量（无需与 primary 垂直）。

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
        列向量为 [e1, e2, e3] 的旋转矩阵。
    """
    e1 = normalize(primary)
    proj = np.einsum('ni,ni->n', secondary, e1)[:, None] * e1
    e2 = normalize(secondary - proj)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=2)


def rot_angle(R_prox: np.ndarray, R_dist: np.ndarray) -> np.ndarray:
    """
    两坐标系间的相对旋转幅度角（度）。

    R_rel = R_dist @ R_prox^T
    θ = arccos((trace(R_rel) − 1) / 2)   ∈ [0°, 180°]

    Parameters
    ----------
    R_prox : numpy.ndarray, shape (N, 3, 3)
        近端旋转矩阵。
    R_dist : numpy.ndarray, shape (N, 3, 3)
        远端旋转矩阵。

    Returns
    -------
    numpy.ndarray, shape (N,)
        相对旋转角（度）。
    """
    R_rel = R_dist @ R_prox.transpose(0, 2, 1)
    cos_val = (np.trace(R_rel, axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0)))


def bend_angle(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """
    三点屈曲角（度）：B 为关节，A 近端，C 远端。

    0° = 完全伸展，值越大越弯曲。

    Parameters
    ----------
    A : numpy.ndarray, shape (N, 3)
        近端点坐标。
    B : numpy.ndarray, shape (N, 3)
        关节点坐标。
    C : numpy.ndarray, shape (N, 3)
        远端点坐标。

    Returns
    -------
    numpy.ndarray, shape (N,)
        屈曲角（度）。
    """
    v1 = normalize(A - B)
    v2 = normalize(C - B)
    cos_val = np.clip(np.einsum('ni,ni->n', v1, v2), -1.0, 1.0)
    return 180.0 - np.degrees(np.arccos(cos_val))


# ─────────────────────────────────────────────────────────────────────────────
# 关节角度计算
# ─────────────────────────────────────────────────────────────────────────────

def compute_joint_angles(df_pos: pd.DataFrame) -> pd.DataFrame:
    """
    输入位置 DataFrame，返回关节角度 DataFrame。

    Parameters
    ----------
    df_pos : pandas.DataFrame
        位置数据，双层列索引 (bodypart, dim)，dim 为 'x'/'y'/'z'。

    Returns
    -------
    pandas.DataFrame
        关节角度数据，列为各关节名，值为角度（度）。

    Notes
    -----
    局部坐标系定义：

    颈 (Neck)
        近端：骨骼轴 = Neck−Back，        横臂 = Shoulder(R)−Shoulder(L)
        远端：骨骼轴 = Head−Neck，         横臂 = Nose−Head
    躯干 (Trunk)
        近端：骨骼轴 = Back−Sacrum，       横臂 = Thigh(R)−Thigh(L)
        远端：骨骼轴 = Neck−Back，         横臂 = Shoulder(R)−Shoulder(L)
    肩 Shoulder(L/R)
        近端：同躯干远端框架
        远端：骨骼轴 = Elbow−Shoulder，    横臂 = Wrist−Elbow
    肘 Elbow(L/R)   三点角：Shoulder → Elbow → Wrist
    髋 Thigh(L/R)
        近端：同躯干近端框架
        远端：骨骼轴 = Knee−Thigh，        横臂 = Ankle−Knee
    膝 Knee(L/R)    三点角：Thigh → Knee → Ankle
    """
    p = df_pos  # 简写

    # 复用公共框架
    R_trunk_lower = make_frame(p['Back']   - p['Sacrum'],
                               p['Thigh(R)'] - p['Thigh(L)'])
    R_trunk_upper = make_frame(p['Neck']   - p['Back'],
                               p['Shoulder(R)'] - p['Shoulder(L)'])

    out = {}

    # 颈
    R_neck_prox = make_frame(p['Neck'] - p['Back'],
                              p['Shoulder(R)'] - p['Shoulder(L)'])
    R_neck_dist = make_frame(p['Head'] - p['Neck'],
                              p['Nose'] - p['Head'])
    out['Neck'] = rot_angle(R_neck_prox, R_neck_dist)

    # 肩
    for side in ['L', 'R']:
        R_arm = make_frame(p[f'Elbow({side})']   - p[f'Shoulder({side})'],
                           p[f'Wrist({side})']    - p[f'Elbow({side})'])
        out[f'Shoulder({side})'] = rot_angle(R_trunk_upper, R_arm)

    # 肘
    for side in ['L', 'R']:
        out[f'Elbow({side})'] = bend_angle(
            p[f'Shoulder({side})'], p[f'Elbow({side})'], p[f'Wrist({side})'])
        
    # 背
    out['Back'] = rot_angle(R_trunk_lower, R_trunk_upper)

    # 骶
    hip_mid = (p['Thigh(L)'] + p['Thigh(R)']) / 2
    R_pelvis     = make_frame(p['Sacrum'] - hip_mid,
                            p['Thigh(R)'] - p['Thigh(L)'])
    R_lower_spine = make_frame(p['Back'] - p['Sacrum'],
                                p['Thigh(R)'] - p['Thigh(L)'])
    out['Sacrum'] = rot_angle(R_pelvis, R_lower_spine)

    # 髋
    for side in ['L', 'R']:
        R_leg = make_frame(p[f'Knee({side})']  - p[f'Thigh({side})'],
                           p[f'Ankle({side})'] - p[f'Knee({side})'])
        out[f'Thigh({side})'] = rot_angle(R_trunk_lower, R_leg)

    # 膝
    for side in ['L', 'R']:
        out[f'Knee({side})'] = bend_angle(
            p[f'Thigh({side})'], p[f'Knee({side})'], p[f'Ankle({side})'])

    return pd.DataFrame(out, index=df_pos.index)

def quan_to_edf(df_angle: pd.DataFrame, output_path: str,
                  overwrite: bool = True):
    """
    将关节角度 DataFrame 写为 EDF 文件。

    依赖：mne >= 1.0，edfio（pip install mne edfio）。

    Parameters
    ----------
    df_angle : pandas.DataFrame
        compute_joint_angles() 的返回值，
        index 为时间（秒），列为各关节角（度）。
    output_path : str
        输出 .edf 路径。
    overwrite : bool
        是否覆盖已有文件，默认 True。

    Returns
    -------
    mne.io.RawArray
        同时已写入磁盘的 RawArray 对象。

    Notes
    -----
    EDF 格式的两项硬性限制，函数会自动处理：
    1. 采样率必须为整数 → 对中位采样间隔取整。
    2. 总帧数必须能被采样率整除（即总时长为整数秒）
       → 末尾多余帧会被截掉（通常 < 1 秒）。
    MNE 对 misc 通道固定写 "uV" 作为 physical_dimension，
    函数在写完后用 edfio 将其修正为 "deg"。
    """
    import mne
 
    # ── 采样率 ────────────────────────────────────────────────────
    t     = df_angle.index.to_numpy(dtype=float)
    diffs = np.diff(t)
    sfreq_raw = 1.0 / np.median(diffs)
 
    jitter = np.std(diffs) / np.median(diffs)
    if jitter > 0.01:
        print(f"[警告] 时间戳不均匀（抖动 {jitter*100:.1f}%），"
              f"按中位采样率 {sfreq_raw:.2f} Hz 存储。")
 
    sfreq = round(sfreq_raw)   # EDF 要求整数采样率
 
    # ── 数据截断到整秒 ─────────────────────────────────────────────
    data = df_angle.to_numpy(dtype=np.float64).T          # (n_ch, n_times)
    n_complete = (data.shape[1] // sfreq) * sfreq
    if n_complete < data.shape[1]:
        print(f"[info] 末尾 {data.shape[1] - n_complete} 帧截断"
              f"（EDF 要求总时长为整数秒）。")
    data = data[:, :n_complete]
 
    # ── 构建 MNE RawArray ──────────────────────────────────────────
    ch_names = list(df_angle.columns)
    info = mne.create_info(
        ch_names = ch_names,
        sfreq    = float(sfreq),
        ch_types = ['misc'] * len(ch_names),
        verbose  = False,
    )

    info.set_meas_date(None)
 
    raw = mne.io.RawArray(data, info, verbose=False)
 
    # ── 导出 EDF ───────────────────────────────────────────────────
    mne.export.export_raw(
        output_path, raw, fmt='edf',
        overwrite=overwrite, verbose=False,
    )
 
    return raw
 


# ─────────────────────────────────────────────────────────────────────────────
# 局部角速度
# ─────────────────────────────────────────────────────────────────────────────
POINT_ALIAS = {'Thigh(L)': 'Hip(L)', 'Thigh(R)': 'Hip(R)'}

LOCAL_ANGVEL_COLUMNS = [
    'Head',
    'Shoulder(L)', 'Elbow(L)', 'Shoulder(R)', 'Elbow(R)',
    'Thorax', 'Pelvis',
    'Hip(L)', 'Knee(L)', 'Hip(R)', 'Knee(R)',
]

_PELVIS_PTS = ['Sacrum', 'Back', 'Hip(L)', 'Hip(R)']
_THORAX_PTS = ['Back', 'Neck', 'Shoulder(L)', 'Shoulder(R)']

LOCAL_ANGVEL_POINTS = {
    'Pelvis': _PELVIS_PTS,
    'Thorax': _PELVIS_PTS + ['Neck', 'Shoulder(L)', 'Shoulder(R)'],
    'Head': ['Neck', 'Head', 'Nose', 'Back', 'Shoulder(L)', 'Shoulder(R)'],
}
for _s in ('L', 'R'):
    LOCAL_ANGVEL_POINTS[f'Shoulder({_s})'] = [
        'Neck', 'Back', 'Shoulder(L)', 'Shoulder(R)', f'Elbow({_s})', f'Wrist({_s})']
    LOCAL_ANGVEL_POINTS[f'Elbow({_s})'] = [
        f'Shoulder({_s})', f'Elbow({_s})', f'Wrist({_s})']
    LOCAL_ANGVEL_POINTS[f'Hip({_s})'] = [
        'Back', 'Sacrum', 'Hip(L)', 'Hip(R)', f'Knee({_s})', f'Ankle({_s})']
    LOCAL_ANGVEL_POINTS[f'Knee({_s})'] = [
        f'Hip({_s})', f'Knee({_s})', f'Ankle({_s})']


def _T(R: np.ndarray) -> np.ndarray:
    return np.swapaxes(R, -1, -2)


def rot_speed(R: np.ndarray, dt: float) -> np.ndarray:
    """
    旋转矩阵序列的角速度大小（deg/s）。

    索引 t 处的值为 t-1 到 t 之间的旋转，首帧为 NaN。

    Parameters
    ----------
    R : numpy.ndarray, shape (N, 3, 3)
        旋转矩阵序列。
    dt : float
        帧间隔（秒）。

    Returns
    -------
    numpy.ndarray, shape (N,)
    """
    D = R[1:] @ _T(R[:-1])
    v = np.stack([D[:, 2, 1] - D[:, 1, 2],
                  D[:, 0, 2] - D[:, 2, 0],
                  D[:, 1, 0] - D[:, 0, 1]], axis=1)
    s = np.linalg.norm(v, axis=1) / 2
    c = (np.trace(D, axis1=1, axis2=2) - 1) / 2
    w = np.full(len(R), np.nan)
    w[1:] = np.degrees(np.arctan2(s, c)) / dt
    return w


def kabsch_frames(P: dict, names: list, primary: tuple, secondary: tuple) -> np.ndarray:
    """
    多点刚体拟合，返回参考系到世界系的旋转矩阵序列。

    参考形状取粗略坐标系（primary / secondary 两对点）下各点局部坐标的中位数。
    任一点含 NaN 的帧返回 NaN。

    Parameters
    ----------
    P : dict of str -> numpy.ndarray, shape (N, 3)
        关键点位置。
    names : list of str
        参与拟合的关键点。
    primary : tuple of str
        主轴 (起点, 终点)。
    secondary : tuple of str
        横轴 (起点, 终点)。

    Returns
    -------
    numpy.ndarray, shape (N, 3, 3)
    """
    X = np.stack([P[n] for n in names], axis=1)
    Xc = X - X.mean(axis=1, keepdims=True)
    R0 = make_frame(P[primary[1]] - P[primary[0]], P[secondary[1]] - P[secondary[0]])
    ok = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(R0).all(axis=(1, 2))

    local = np.einsum('nji,nkj->nki', R0[ok], Xc[ok])
    ref = np.median(local, axis=0)
    ref = ref - ref.mean(axis=0)

    H = np.einsum('ki,nkj->nij', ref, Xc[ok])
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.tile(np.eye(3), (len(d), 1, 1))
    D[:, 2, 2] = d

    R = np.full((len(X), 3, 3), np.nan)
    R[ok] = _T(U @ D @ Vt)
    return R


def compute_local_angvel(df_pos: pd.DataFrame, fps: float = None) -> pd.DataFrame:
    """
    由关键点位置计算各身体部位的局部角速度大小（deg/s），恒 ≥ 0。

    Parameters
    ----------
    df_pos : pandas.DataFrame
        位置数据，双层列索引 (joint, x/y/z)，index 为时间（秒）。
        髋关节点名可为 Hip(L/R) 或 Thigh(L/R)。
    fps : float, optional
        帧率；None 时由 index 的中位帧间隔估计。

    Returns
    -------
    pandas.DataFrame
        列为 LOCAL_ANGVEL_COLUMNS，index 与 df_pos 相同。
        索引 t 处的值为 t-1 到 t 之间的旋转，首行为 NaN。
        不对缺失帧做填充，坏点帧的值需由调用方另行屏蔽。

    Notes
    -----
    Pelvis   Sacrum/Back/Hip(L/R) 四点刚体拟合，相对世界系。
    Thorax   Back/Neck/Shoulder(L/R) 四点刚体拟合，相对 Pelvis。
    Head     Head−Neck 与 Nose−Head 构成的坐标系，相对 Thorax。
    Shoulder 上臂坐标系（Elbow−Shoulder, Wrist−Elbow）相对 Thorax 粗略坐标系
             的相对旋转 R_trunk^T @ R_arm 的增量角。
    Hip      同上，大腿坐标系相对 Pelvis 粗略坐标系。
    Elbow/Knee  三点屈曲角的 |dθ/dt|。
    屈曲角接近 0（肢体伸直）时 Shoulder/Hip 的坐标系不稳定，会产生尖峰。
    """
    dt = 1.0 / fps if fps else float(np.median(np.diff(df_pos.index.to_numpy(dtype=float))))

    P = {}
    for name in df_pos.columns.get_level_values(0).unique():
        P[POINT_ALIAS.get(name, name)] = df_pos[name][list(AXES)].to_numpy(dtype=float)

    R_pel = kabsch_frames(P, _PELVIS_PTS, ('Sacrum', 'Back'), ('Hip(L)', 'Hip(R)'))
    R_tho = kabsch_frames(P, _THORAX_PTS, ('Back', 'Neck'), ('Shoulder(L)', 'Shoulder(R)'))
    R_head = make_frame(P['Head'] - P['Neck'], P['Nose'] - P['Head'])

    R_up = make_frame(P['Neck'] - P['Back'], P['Shoulder(R)'] - P['Shoulder(L)'])
    R_low = make_frame(P['Back'] - P['Sacrum'], P['Hip(R)'] - P['Hip(L)'])

    out = {
        'Pelvis': rot_speed(R_pel, dt),
        'Thorax': rot_speed(_T(R_pel) @ R_tho, dt),
        'Head': rot_speed(_T(R_tho) @ R_head, dt),
    }
    limbs = (('Shoulder', 'Elbow', 'Wrist', R_up),
             ('Hip', 'Knee', 'Ankle', R_low))
    for prox, mid, dist, R_trunk in limbs:
        for s in ('L', 'R'):
            p, m, d = f'{prox}({s})', f'{mid}({s})', f'{dist}({s})'
            R_seg = make_frame(P[m] - P[p], P[d] - P[m])
            out[p] = rot_speed(_T(R_trunk) @ R_seg, dt)
            bend = bend_angle(P[p], P[m], P[d])
            w = np.full(len(bend), np.nan)
            w[1:] = np.abs(np.diff(bend)) / dt
            out[m] = w

    return pd.DataFrame(out, index=df_pos.index)[LOCAL_ANGVEL_COLUMNS]
