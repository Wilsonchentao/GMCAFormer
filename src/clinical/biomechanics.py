"""生物力学计算与效度统计（B 篇核心）。

角度约定（本文件是唯一的角度定义来源，由 scripts/test_biomechanics.py 单元测试锁定）：

身体坐标系（每帧构造）：
    origin = 髋中点；x = 髋连线（指向受试者左侧）；y = 骨盆→胸廓（上方）；
    z = x × y（指向前方）。

两类角度，定义上互不混淆：
  (A) 关节内禀角度 —— 与世界朝向无关
      * 膝屈曲  knee_flexion : 矢状面内股骨-胫骨夹角，180° 伸直、0° 完全屈曲
      * 膝外翻  knee_valgus  : **胫骨偏离股骨所在矢状面的角度**（文献中的
                              knee abduction angle 约定：股骨-胫骨在额状面的张角，
                              0 为伸直）。矢状面折叠不污染该量，故对所有构型稳定。
      * 肘屈曲  elbow_flexion: 三维上臂-前臂夹角，180° 伸直
  (B) 重力参考角度 —— 需要数据集级重力方向 up
      * 髋屈曲  hip_flexion  : 矢状面内大腿轴与重力的夹角（站立 0°）
      * 躯干前倾 trunk_flexion : 矢状面内躯干轴与重力的夹角
      * 躯干侧倾 trunk_lateral_tilt : 额状面内躯干轴与重力的夹角（带符号）
      * 肩外展  shoulder_abduction : 额状面内上臂轴与重力的夹角（自然下垂 0°）

重力方向由数据集级估计：up = 归一化(所有帧的 (头-骨盆) 方向均值)，
在已标定且重力对齐的采集坐标中有效；由 scripts/test_biomechanics.py 与
scripts/verify_gravity.py 校验。

事件帧判据：
    初始触地 initial_contact : 踝部沿重力方向的位移由下降转为上升的帧
                               （取最接近踝部最低点的符号翻转点）
    最大膝屈曲 max_knee_flexion : 膝屈曲角最大帧
    冲击 impact : 腕部速度最大帧

效度统计：ICC(2,1)（McGraw & Wong, 1996）、Bland–Altman 一致性界限。
COCO-17 协议不含前臂旋转自由度，故前臂旋前/旋后及依赖该自由度的指标不在计算范围。
"""

from __future__ import annotations

import numpy as np

J_PELVIS = 0
J_HIP_R, J_KNEE_R, J_ANKLE_R = 1, 2, 3
J_HIP_L, J_KNEE_L, J_ANKLE_L = 4, 5, 6
J_SPINE, J_THORAX, J_NECK, J_HEAD = 7, 8, 9, 10
J_SHO_L, J_ELB_L, J_WRI_L = 11, 12, 13
J_SHO_R, J_ELB_R, J_WRI_R = 14, 15, 16


def body_frame(poses: np.ndarray):
    """构造身体坐标系：origin=髋中点，x=髋连线（指向左），y=骨盆->胸廓（向上）。"""
    mid_hip = 0.5 * (poses[..., J_HIP_R, :] + poses[..., J_HIP_L, :])
    mid_shoulder = 0.5 * (poses[..., J_SHO_R, :] + poses[..., J_SHO_L, :])
    x = poses[..., J_HIP_L, :] - poses[..., J_HIP_R, :]
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    y = mid_shoulder - mid_hip
    y = y - (y * x).sum(-1, keepdims=True) * x
    y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-8)
    z = np.cross(x, y)
    return mid_hip, x, y, z


def estimate_gravity(pose_arrays) -> np.ndarray:
    """估计数据集级重力上方向 up（世界系，单位向量）。

    以"头 - 骨盆"方向在全部帧上的平均作为"上"的估计：头相对骨盆的方向
    受躯干侧倾/前倾的影响远小于躯干轴本身，故比 thorax-pelvis 更稳健。
    """
    acc = []
    for P in pose_arrays:
        P = np.asarray(P, dtype=np.float64)
        v = P[..., J_HEAD, :] - P[..., J_PELVIS, :]
        v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
        acc.append(v.reshape(-1, 3).mean(axis=0))
    up = np.mean(acc, axis=0)
    return up / max(float(np.linalg.norm(up)), 1e-9)


def _angle_2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """两条二维向量夹角（度，0-180）。"""
    denom = np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8)
    cos = (a * b).sum(-1) / denom
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _signed_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """带符号夹角（度）：正值表示 b 相对 a 逆时针。"""
    ang = _angle_2d(a, b)
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return ang * np.sign(cross)


def _project_out(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """去掉 v 沿 axis 方向的分量（投影到垂直于 axis 的平面）。"""
    return v - (v * axis).sum(-1, keepdims=True) * axis


def joint_angles(poses: np.ndarray, up: np.ndarray | None = None) -> dict:
    """计算 ISB 约定的关节角（度）。

    参数
    ----
    poses : (..., 17, 3)
    up    : 数据集级重力上方向（世界系）。为 None 时只输出关节内禀角度，
            重力参考项以 *_approx 后缀给出（仅供诊断，不用于报告）。
    """
    _, xa, ya, za = body_frame(poses)
    tv = poses[..., J_THORAX, :] - poses[..., J_PELVIS, :]
    out = {}
    for side, (hip, knee, ankle, sho, elb, wri) in {
        "R": (J_HIP_R, J_KNEE_R, J_ANKLE_R, J_SHO_R, J_ELB_R, J_WRI_R),
        "L": (J_HIP_L, J_KNEE_L, J_ANKLE_L, J_SHO_L, J_ELB_L, J_WRI_L),
    }.items():
        thigh = poses[..., knee, :] - poses[..., hip, :]
        shank = poses[..., ankle, :] - poses[..., knee, :]

        # --- (A) 关节内禀角度 ---
        # 矢状面分量（y=上下, z=前后）
        t_sag = np.stack([(thigh * ya).sum(-1), (thigh * za).sum(-1)], -1)
        s_sag = np.stack([(shank * ya).sum(-1), (shank * za).sum(-1)], -1)
        # 额状面分量（x=左右, y=上下）
        t_fra = np.stack([(thigh * xa).sum(-1), (thigh * ya).sum(-1)], -1)
        s_fra = np.stack([(shank * xa).sum(-1), (shank * ya).sum(-1)], -1)
        # 膝屈曲：矢状面内股骨-胫骨夹角（180 为伸直）
        out[f"knee_flexion_{side}"] = 180.0 - _angle_2d(t_sag, s_sag)
        # 膝外翻：**胫骨偏离股骨所在矢状面的角度**（0 为无额状面张开）。
        # 该定义对所有构型稳定：
        #   * 矢状面屈曲（矢状面内折叠）-> 0（不会像"额状面投影夹角"那样跳到 180）
        #   * 额状面外翻 -> 等于外翻角
        #   * 股骨沿前后轴（高抬腿）-> 退化为内外侧分量
        t3 = thigh / np.maximum(np.linalg.norm(thigh, axis=-1, keepdims=True), 1e-9)
        s3 = shank / np.maximum(np.linalg.norm(shank, axis=-1, keepdims=True), 1e-9)
        n = np.cross(t3, za)                      # 股骨与前后轴所成平面的法向
        n_len = np.linalg.norm(n, axis=-1, keepdims=True)
        n = np.where(n_len > 1e-6, n / np.maximum(n_len, 1e-9), xa)
        dev = np.abs((s3 * n).sum(-1))
        out[f"knee_valgus_{side}"] = np.degrees(np.arcsin(np.clip(dev, 0.0, 1.0)))
        # 肘屈曲：三维上臂-前臂夹角（180 为伸直）
        ua = poses[..., elb, :] - poses[..., sho, :]
        fa = poses[..., wri, :] - poses[..., elb, :]
        ua3 = np.stack([(ua * xa).sum(-1), (ua * ya).sum(-1), (ua * za).sum(-1)], -1)
        fa3 = np.stack([(fa * xa).sum(-1), (fa * ya).sum(-1), (fa * za).sum(-1)], -1)
        out[f"elbow_flexion_{side}"] = 180.0 - _angle_2d(ua3, fa3)

        if up is not None:
            # --- (B) 重力参考角度 ---
            # 投影到"垂直于内外侧轴"的平面（矢状面）：与躯干是否倾斜无关，
            # 且保留重力在解剖平面内的真实分量。
            u = np.asarray(up, dtype=np.float64)
            up_s = _project_out(u, xa)
            up_s = up_s / np.maximum(np.linalg.norm(up_s, axis=-1, keepdims=True), 1e-8)
            th_s = _project_out(thigh, xa)
            th_s = th_s / np.maximum(np.linalg.norm(th_s, axis=-1, keepdims=True), 1e-8)
            sh_s = _project_out(shank, xa)
            sh_s = sh_s / np.maximum(np.linalg.norm(sh_s, axis=-1, keepdims=True), 1e-8)
            # 髋屈曲：大腿轴与重力的矢状面夹角（站立 0°）
            out[f"hip_flexion_{side}"] = 180.0 - _angle_2d(th_s, up_s)
            # 小腿相对重力的倾角（踝姿态代理；垂直为 0°）
            out[f"shank_tilt_{side}"] = 180.0 - _angle_2d(sh_s, up_s)
            # 肩外展：上臂轴与躯干纵轴在额状面（垂直于前后轴）内的夹角
            ua_f = _project_out(ua, za)
            ua_f = ua_f / np.maximum(np.linalg.norm(ua_f, axis=-1, keepdims=True), 1e-8)
            tv_f = _project_out(tv, za)
            tv_f = tv_f / np.maximum(np.linalg.norm(tv_f, axis=-1, keepdims=True), 1e-8)
            out[f"shoulder_abduction_{side}"] = 180.0 - _angle_2d(ua_f, tv_f)

    tv = poses[..., J_THORAX, :] - poses[..., J_PELVIS, :]
    if up is not None:
        u = np.asarray(up, dtype=np.float64)
        # 躯干前倾：躯干轴与重力在矢状面（垂直于内外侧轴）内的夹角
        tv_s = _project_out(tv, xa)
        up_s = _project_out(u, xa)
        out["trunk_flexion"] = _angle_2d(tv_s, up_s)
        # 躯干侧倾：躯干轴与重力在额状面（垂直于前后轴）内的夹角（带符号）
        tv_f = _project_out(tv, za)
        up_f = _project_out(u, za)
        out["trunk_lateral_tilt"] = _signed_angle(up_f, tv_f)
    else:
        out["trunk_flexion_approx"] = np.degrees(np.arctan2(
            (tv * za).sum(-1), np.maximum((tv * ya).sum(-1), 1e-6)))
        out["trunk_lateral_tilt_approx"] = np.degrees(np.arctan2(
            (tv * xa).sum(-1), np.maximum((tv * ya).sum(-1), 1e-6)))
    return out


def event_frames(poses: np.ndarray, fps: float = 50.0,
                 up: np.ndarray | None = None) -> dict:
    """事件帧判据（返回帧索引）。up 给出时按重力方向判定初始触地。"""
    if up is None:
        height = poses[:, [J_ANKLE_L, J_ANKLE_R], 1].mean(axis=1)
    else:
        u = np.asarray(up, dtype=np.float64)
        height = (poses[:, [J_ANKLE_L, J_ANKLE_R], :] * u).sum(-1).mean(axis=1)
    vel = np.diff(height, axis=-1, prepend=height[:1])
    sign = np.sign(vel)
    cross = np.where((sign[:-1] <= 0) & (sign[1:] > 0))[0]
    lowest = int(np.argmin(height))
    ic = int(cross[np.argmin(np.abs(cross - lowest))]) if cross.size else lowest
    ang = joint_angles(poses, up=up)
    knee = np.minimum(ang["knee_flexion_L"], ang["knee_flexion_R"])
    mk = int(np.argmax(knee))
    wrist = poses[..., [J_WRI_L, J_WRI_R], :]
    wspeed = np.linalg.norm(np.diff(wrist, axis=0), axis=-1).mean(axis=1)
    impact = int(np.argmax(wspeed))
    return {"initial_contact": np.array([ic]), "max_knee_flexion": np.array([mk]),
            "impact": np.array([impact]), "n_frames": np.array([poses.shape[0]]),
            "fps": np.array([fps])}


# --------------------------------------------------------------------------- #
# 效度统计
# --------------------------------------------------------------------------- #
def _icc_2_1_point(a: np.ndarray, b: np.ndarray) -> float:
    """ICC(2,1) 点估计（McGraw & Wong, 1996）：双向随机效应、绝对一致、单次测量。"""
    n = a.size
    k = 2
    X = np.stack([a, b], axis=1)                      # (n, k)
    grand = X.mean()
    row_means = X.mean(axis=1)
    col_means = X.mean(axis=0)
    ss_rows = k * ((row_means - grand) ** 2).sum()
    ss_cols = n * ((col_means - grand) ** 2).sum()
    ss_total = ((X - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / denom) if denom > 0 else float("nan")


def icc_2_1(a: np.ndarray, b: np.ndarray, n_boot: int = 500, seed: int = 0) -> dict:
    """ICC(2,1) 及其 95% 置信区间（帧级 bootstrap）。

    点估计沿用 McGraw & Wong (1996) 的 ICC(A,1) 闭式解；
    **置信区间用 bootstrap 重采样**——旧实现抄的解析式在 Fj 很大时退化为
    ``≈ -k·F_lower/n``，n=25191、k=2 时稳定给出 -8e-5 这种无意义负数
    （ICC=0.966 却报出 CI [-0.00008, -0.00008]），投稿会被直接质疑。

    口径说明：本模块的 ICC 把「帧」当作观测单位（与 B 篇表 2 一致），
    因此 bootstrap 也是帧级重采样；帧间存在时间相关性，CI 会比按被试重采样略窄，
    论文中应在表注写明这一点。
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = a.size
    if n < 3:
        return {"icc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "n": int(n), "ci_method": "none"}
    point = _icc_2_1_point(a, b)

    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[i] = _icc_2_1_point(a[idx], b[idx])
    vals = vals[np.isfinite(vals)]
    if vals.size < 10:
        ci_lo = ci_hi = float("nan")
    else:
        ci_lo, ci_hi = (float(x) for x in np.percentile(vals, [2.5, 97.5]))
    return {"icc": float(point), "ci_lo": ci_lo, "ci_hi": ci_hi, "n": int(n),
            "ci_method": "frame-level bootstrap", "n_boot": int(vals.size)}


def bland_altman(a: np.ndarray, b: np.ndarray) -> dict:
    """Bland–Altman 一致性分析。"""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    diff = a - b
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1)) if diff.size > 1 else 0.0
    lo = bias - 1.96 * sd
    hi = bias + 1.96 * sd
    return {"bias": bias, "sd": sd, "loa_lower": float(lo), "loa_upper": float(hi),
            "mean": float((a.mean() + b.mean()) / 2), "n": int(a.size)}


def angle_validity(pred_poses: np.ndarray, gt_poses: np.ndarray,
                   up: np.ndarray | None = None) -> dict:
    """姿态预测与真值的关节角效度：逐角度 MAE / ICC / Bland–Altman。

    pred_poses / gt_poses: (N, T, 17, 3) 或 (T, 17, 3)（N=1）。
    """
    pa = joint_angles(pred_poses, up=up)
    ga = joint_angles(gt_poses, up=up)
    out = {}
    for k in sorted(ga.keys()):
        p = np.asarray(pa[k]).ravel()
        g = np.asarray(ga[k]).ravel()
        mae = float(np.abs(p - g).mean())
        icc = icc_2_1(p, g)
        ba = bland_altman(p, g)
        out[k] = {"MAE_deg": mae, "bias_deg": ba["bias"], "loa_lower": ba["loa_lower"],
                  "loa_upper": ba["loa_upper"], "icc": icc["icc"], "icc_ci_lo": icc["ci_lo"],
                  "icc_ci_hi": icc["ci_hi"], "n": icc["n"],
                  "corr": float(np.corrcoef(p, g)[0, 1]) if p.size > 2 else float("nan")}
    return out
