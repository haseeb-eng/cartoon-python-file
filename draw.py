import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path
from matplotlib.animation import FuncAnimation


# ============================================================
# Fast Pure-NumPy Image & Blur Utilities
# ============================================================
def box_blur_1d(arr, r, axis):
    if r <= 0:
        return arr
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (r, r)
    p = np.pad(arr, pad, mode='reflect')
    cs = np.cumsum(p, axis=axis, dtype=np.float64)
    zshape = list(arr.shape)
    zshape[axis] = 1
    cs = np.concatenate([np.zeros(zshape, dtype=np.float64), cs], axis=axis)
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(2 * r + 1, None)
    sl_lo[axis] = slice(0, -(2 * r + 1))
    return ((cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) / (2 * r + 1)).astype(np.float32)


def blur(img, radius):
    r = max(1, int(round(radius * 0.75)))
    out = img.astype(np.float32, copy=True)
    for _ in range(3):
        out = box_blur_1d(out, r, 0)
        out = box_blur_1d(out, r, 1)
    return out


def hex_to_rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def catmull_rom(points, closed=False, samples=10):
    pts = np.asarray(points, dtype=float)
    if closed:
        pts = np.vstack([pts[-1], pts, pts[0], pts[1]])
    else:
        pts = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for t in np.linspace(0, 1, samples, endpoint=False):
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    out.append(tuple(pts[-2]))
    return np.array(out)


def mirror_x(pts):
    arr = np.asarray(pts, dtype=float).copy()
    arr[:, 0] = -arr[:, 0]
    return arr


def poly_mask(X, Y, pts, soft=0.0):
    path = Path(np.asarray(pts))
    m = path.contains_points(np.column_stack([X.ravel(), Y.ravel()]))
    m = m.reshape(X.shape).astype(np.float32)
    if soft > 0:
        m = blur(m, soft)
    return m


def ellipse_gauss(X, Y, cx, cy, rx, ry, power=2.0):
    d2 = ((X - cx) / max(rx, 1e-4)) ** 2 + ((Y - cy) / max(ry, 1e-4)) ** 2
    return np.exp(-0.5 * (d2 ** (power * 0.5)))


def alpha_blend(dst_rgb, src_rgb, src_a):
    a = np.clip(src_a, 0.0, 1.0)[..., None]
    return dst_rgb * (1.0 - a) + src_rgb * a


def make_rgba_layer(rgb_arr, alpha_arr):
    layer = np.zeros((*alpha_arr.shape, 4), dtype=np.float32)
    if rgb_arr.ndim == 3:
        layer[..., :3] = np.clip(rgb_arr, 0.0, 1.0)
    else:
        layer[..., :3] = np.clip(rgb_arr[..., None], 0.0, 1.0)
    layer[..., 3] = np.clip(alpha_arr, 0.0, 1.0)
    return layer


# ============================================================
# Main 10-Second Pencil-First Watercolor Spider-Man Renderer
# ============================================================
def main(out_file="spiderman.png"):
    FPS = 30
    TOTAL_FRAMES = 300  # 10.0 seconds @ 30 FPS

    W, H = 560, 560
    xs = np.linspace(-5.0, 5.0, W, dtype=np.float32)
    ys = np.linspace(-5.0, 5.0, H, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    rng = np.random.default_rng(77)

    # Multi-scale watercolor & pencil grain noise
    n_coarse = blur(rng.normal(0, 1, (H, W)).astype(np.float32), 24)
    n_coarse /= (np.std(n_coarse) + 1e-6)
    n_mid = blur(rng.normal(0, 1, (H, W)).astype(np.float32), 8)
    n_mid /= (np.std(n_mid) + 1e-6)

    # ============================================================
    # 1. WATERCOLOR BACKGROUND CLOUDS & SPLATTERS
    # ============================================================
    bg_rgb = np.ones((H, W, 3), dtype=np.float32)
    bg_a = np.zeros((H, W), dtype=np.float32)

    def add_wash(cx, cy, rx, ry, hex_col, strength, noise_w=0.42):
        nonlocal bg_rgb, bg_a
        col = hex_to_rgb(hex_col)
        blob = ellipse_gauss(X, Y, cx, cy, rx, ry, power=1.7)
        blob = np.clip(blob * (1.0 + noise_w * n_coarse + 0.18 * n_mid), 0.0, 1.0)
        edge = np.clip(blob - blur(blob, 8), 0.0, 1.0) * 0.5
        a = np.clip((blob ** 1.15) * strength + edge * strength * 0.35, 0.0, 0.85)
        bg_rgb = alpha_blend(bg_rgb, col[None, None, :], a)

    # Cyan / turquoise upper aura
    add_wash(0.1, 2.1, 3.1, 2.5, '#43c4e8', 0.62)
    add_wash(1.6, 2.4, 2.4, 2.0, '#5cd2ed', 0.55)
    add_wash(-1.4, 2.3, 2.1, 1.8, '#6b8ce0', 0.42)
    # Magenta / pink side clouds
    add_wash(-2.7, 0.9, 2.0, 2.2, '#f04b9e', 0.72)
    add_wash(-3.0, -0.4, 1.8, 1.9, '#ff6cb4', 0.65)
    add_wash(2.8, 0.6, 2.1, 2.3, '#e84298', 0.72)
    add_wash(3.1, -0.6, 1.8, 2.0, '#ff74ba', 0.62)
    # Lavender / purple bridge
    add_wash(-1.1, 3.1, 1.6, 1.3, '#9d6ee3', 0.48)
    add_wash(-1.9, -1.3, 1.7, 1.5, '#c95aa8', 0.45)

    vignette = np.clip(((X / 4.55) ** 4 + ((Y - 0.1) / 4.35) ** 4) - 0.72, 0.0, 1.0)
    vignette = blur(vignette, 14)
    bg_a = np.clip(1.0 - vignette * 1.15, 0.0, 1.0) * bg_a
    L_bg = make_rgba_layer(bg_rgb, bg_a)

    # Paint splatters
    splat_rgb = np.zeros((H, W, 3), dtype=np.float32)
    splat_a = np.zeros((H, W), dtype=np.float32)

    def add_splat(x0, y0, r0, col_hex, alpha0):
        nonlocal splat_rgb, splat_a
        col = hex_to_rgb(col_hex)
        d = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2)
        m = np.clip((r0 - d) / max(r0 * 0.35, 0.015), 0.0, 1.0)
        m = blur(m, max(0.6, r0 * 2.5))
        splat_rgb = alpha_blend(splat_rgb, col[None, None, :], m * alpha0)
        splat_a = np.clip(splat_a + m * alpha0, 0.0, 1.0)

    for _ in range(52):
        sx = -2.9 + rng.normal(0, 0.80)
        sy = 3.45 + rng.normal(0, 0.60)
        sr = rng.uniform(0.018, 0.072)
        c = ['#d42848', '#e84f72', '#be1b36', '#f26a8e'][int(rng.integers(0, 4))]
        add_splat(sx, sy, sr, c, rng.uniform(0.55, 0.92))

    for _ in range(26):
        sx = 3.25 + rng.normal(0, 0.62)
        sy = -1.85 + rng.normal(0, 0.70)
        sr = rng.uniform(0.015, 0.052)
        c = ['#e0488c', '#d1326e', '#f06aa8'][int(rng.integers(0, 3))]
        add_splat(sx, sy, sr, c, rng.uniform(0.45, 0.85))

    for _ in range(16):
        sx = -3.15 + rng.normal(0, 0.52)
        sy = 0.45 + rng.normal(0, 0.82)
        sr = rng.uniform(0.015, 0.045)
        c = ['#eb5e9c', '#d93b7c'][int(rng.integers(0, 2))]
        add_splat(sx, sy, sr, c, rng.uniform(0.35, 0.75))

    L_splat = make_rgba_layer(splat_rgb, splat_a)

    # ============================================================
    # 2. ANATOMICAL MASKS (V-TAPER BUST, MUSCLES, HEAD)
    # ============================================================
    sil_right_ctrl = [
        (0.08, 1.42), (0.46, 1.36), (0.72, 1.12), (1.42, 1.04),
        (2.15, 0.94), (2.68, 0.68), (2.94, 0.18), (3.02, -0.52),
        (3.04, -1.35), (2.86, -2.25), (2.35, -2.75), (2.02, -2.35),
        (1.82, -1.35), (1.56, -2.15), (1.12, -2.85), (0.08, -2.95),
    ]
    r_sil = catmull_rom(sil_right_ctrl, samples=10)
    l_sil = mirror_x(r_sil)[::-1]
    torso_poly = np.vstack([r_sil, l_sil])

    head_right_ctrl = [
        (0.08, 3.66), (0.54, 3.54), (0.84, 3.14), (0.91, 2.56),
        (0.81, 1.98), (0.54, 1.52), (0.08, 1.32),
    ]
    h_r = catmull_rom(head_right_ctrl, samples=10)
    h_l = mirror_x(h_r)[::-1]
    head_poly = np.vstack([h_r, h_l])

    mask_torso = poly_mask(X, Y, torso_poly, soft=1.5)
    mask_head = poly_mask(X, Y, head_poly, soft=1.5)
    mask_full = np.clip(np.maximum(mask_torso, mask_head), 0.0, 1.0)

    # Feathered watercolor bottom dissolve
    fade_bottom = smoothstep((Y - (-2.95)) / 0.95)
    fade_noise = np.clip(0.86 + 0.16 * n_mid + 0.12 * n_coarse, 0.55, 1.0)
    suit_dissolve = np.clip(fade_bottom * fade_noise, 0.0, 1.0)
    mask_suit = mask_full * suit_dissolve

    # Red vs Blue regions
    chest_red_r = [
        (0.08, 1.44), (1.45, 1.06), (2.15, 0.94), (2.74, 0.66),
        (2.95, 0.18), (2.62, 0.08), (2.28, 0.42),
        (1.78, 0.22), (1.22, 0.01), (0.62, -0.06), (0.08, 0.04)
    ]
    cr = catmull_rom(chest_red_r, samples=9)
    cl = mirror_x(cr)[::-1]
    mask_chest_red = poly_mask(X, Y, np.vstack([cr, cl]), soft=1.4)

    abs_r_ctrl = [
        (0.08, 0.06), (0.64, -0.04), (0.68, -1.10),
        (0.62, -2.85), (0.08, -2.95)
    ]
    ar = catmull_rom(abs_r_ctrl, samples=8)
    al = mirror_x(ar)[::-1]
    mask_abs_red = poly_mask(X, Y, np.vstack([ar, al]), soft=1.3)

    mask_red = np.clip(np.maximum.reduce([mask_head, mask_chest_red, mask_abs_red]), 0.0, 1.0) * suit_dissolve
    mask_blue = np.clip(mask_suit - mask_red, 0.0, 1.0)

    # Inner arm crevice shadow
    crevice_arm_r = catmull_rom([
        (2.12, 0.42), (1.88, -0.25), (1.82, -1.35), (1.98, -2.25)
    ], samples=8)
    crevice_arm_l = mirror_x(crevice_arm_r)
    mask_arm_gap = np.zeros((H, W), dtype=np.float32)
    for cpts in (crevice_arm_r, crevice_arm_l):
        for i in range(0, len(cpts) - 1, 2):
            d = np.sqrt((X - cpts[i, 0]) ** 2 + (Y - cpts[i, 1]) ** 2)
            mask_arm_gap = np.maximum(mask_arm_gap, np.exp(-0.5 * (d / 0.17) ** 2))

    # ============================================================
    # 3. 3D MUSCLE SHADING & HIGHLIGHTS
    # ============================================================
    red_base = hex_to_rgb('#c61922')[None, None, :] * np.ones((H, W, 1), dtype=np.float32)
    blue_base = hex_to_rgb('#0a56be')[None, None, :] * np.ones((H, W, 1), dtype=np.float32)

    red_rgb = np.clip(red_base * (1.0 + 0.06 * n_coarse[..., None] + 0.04 * n_mid[..., None]), 0, 1)
    blue_rgb = np.clip(blue_base * (1.0 + 0.07 * n_coarse[..., None] + 0.05 * n_mid[..., None]), 0, 1)

    # Red shadows
    sh_neck = ellipse_gauss(X, Y, 0.08, 1.22, 0.52, 0.34) * 0.88
    sh_head_r = ellipse_gauss(X, Y, 0.62, 2.08, 0.42, 0.85) * 0.82
    sh_head_bot = ellipse_gauss(X, Y, 0.12, 1.50, 0.55, 0.32) * 0.55
    sh_eye_l = ellipse_gauss(X, Y, -0.34, 2.34, 0.34, 0.26) * 0.65
    sh_eye_r = ellipse_gauss(X, Y, 0.52, 2.34, 0.34, 0.26) * 0.65
    sh_pec_l = (ellipse_gauss(X, Y, -1.15, -0.02, 0.72, 0.20) +
                ellipse_gauss(X, Y, -1.75, 0.24, 0.48, 0.22)) * 0.78
    sh_pec_r = (ellipse_gauss(X, Y, 1.25, -0.02, 0.72, 0.20) +
                ellipse_gauss(X, Y, 1.85, 0.24, 0.48, 0.22)) * 0.78
    sh_stern = ellipse_gauss(X, Y, 0.08, 0.44, 0.20, 0.56) * 0.68
    sh_delt_l = ellipse_gauss(X, Y, -2.42, 0.16, 0.55, 0.24) * 0.65
    sh_delt_r = ellipse_gauss(X, Y, 2.52, 0.16, 0.55, 0.24) * 0.65
    sh_abs_side = (ellipse_gauss(X, Y, -0.58, -1.25, 0.18, 1.15) +
                   ellipse_gauss(X, Y, 0.68, -1.25, 0.18, 1.15)) * 0.85
    sh_abs_grooves = np.zeros((H, W), dtype=np.float32)
    for yg in [-0.22, -0.72, -1.22, -1.72, -2.22]:
        d = np.abs(Y - (yg + 0.06 * np.cos(X * 1.6)))
        sh_abs_grooves = np.maximum(sh_abs_grooves, np.exp(-0.5 * (d / 0.075) ** 2) * 0.75)

    red_shadow_strength = np.clip(
        sh_neck + sh_head_r + sh_head_bot + sh_eye_l + sh_eye_r +
        sh_pec_l + sh_pec_r + sh_stern + sh_delt_l + sh_delt_r +
        sh_abs_side + sh_abs_grooves, 0.0, 0.94
    )
    dark_maroon = hex_to_rgb('#3b0307')
    red_rgb = alpha_blend(red_rgb, dark_maroon[None, None, :], red_shadow_strength)

    # Red warm orange-red highlights
    hi_forehead_l = ellipse_gauss(X, Y, -0.30, 2.86, 0.34, 0.54) * 0.86
    hi_nose = ellipse_gauss(X, Y, 0.04, 2.28, 0.14, 0.38) * 0.55
    hi_pec_l = ellipse_gauss(X, Y, -0.95, 0.56, 0.52, 0.28) * 0.74
    hi_pec_r = ellipse_gauss(X, Y, 1.08, 0.56, 0.52, 0.28) * 0.74
    hi_delt_l = ellipse_gauss(X, Y, -2.35, 0.72, 0.42, 0.24) * 0.68
    hi_delt_r = ellipse_gauss(X, Y, 2.45, 0.72, 0.42, 0.24) * 0.68
    hi_abs_c = np.exp(-0.5 * ((X - 0.08) / 0.24) ** 2) * smoothstep((0.2 - Y) / 0.4) * smoothstep((Y + 2.7) / 0.5) * 0.78
    for yb in [-0.45, -0.95, -1.45, -1.95]:
        hi_abs_c += ellipse_gauss(X, Y, 0.08, yb, 0.22, 0.16) * 0.35

    red_hi_strength = np.clip(
        hi_forehead_l + hi_nose + hi_pec_l + hi_pec_r +
        hi_delt_l + hi_delt_r + hi_abs_c, 0.0, 0.88
    )
    bright_orange = hex_to_rgb('#ff5638')
    hot_coral = hex_to_rgb('#ff865c')
    red_rgb = alpha_blend(red_rgb, bright_orange[None, None, :], red_hi_strength * 0.85)
    red_rgb = alpha_blend(red_rgb, hot_coral[None, None, :], (hi_forehead_l + hi_abs_c * 0.6) * 0.45)

    # Blue shadows & cyan highlights
    bsh_underpec = (
        ellipse_gauss(X, Y, -1.55, -0.18, 0.85, 0.42) +
        ellipse_gauss(X, Y, 1.62, -0.18, 0.85, 0.42)
    ) * 0.88
    bsh_arm_crev = (
        ellipse_gauss(X, Y, -1.98, -0.85, 0.32, 1.25) +
        ellipse_gauss(X, Y, 2.06, -0.85, 0.32, 1.25)
    ) * 0.90
    bsh_abs_crease = (
        ellipse_gauss(X, Y, -0.72, -1.25, 0.24, 1.15) +
        ellipse_gauss(X, Y, 0.82, -1.25, 0.24, 1.15)
    ) * 0.85
    bsh_arm_outer = (
        ellipse_gauss(X, Y, -2.95, -1.2, 0.35, 1.15) +
        ellipse_gauss(X, Y, 3.02, -1.2, 0.35, 1.15)
    ) * 0.65
    bsh_delt_under = (
        ellipse_gauss(X, Y, -2.55, 0.12, 0.45, 0.22) +
        ellipse_gauss(X, Y, 2.62, 0.12, 0.45, 0.22)
    ) * 0.72
    blue_shadow = np.clip(
        bsh_underpec + bsh_arm_crev + bsh_abs_crease + bsh_arm_outer + bsh_delt_under,
        0.0, 0.95
    )
    dark_navy = hex_to_rgb('#021030')
    blue_rgb = alpha_blend(blue_rgb, dark_navy[None, None, :], blue_shadow)

    bhi_bicep_l = ellipse_gauss(X, Y, -2.48, -0.62, 0.36, 0.78) * 0.88
    bhi_bicep_r = ellipse_gauss(X, Y, 2.58, -0.62, 0.36, 0.78) * 0.88
    bhi_lat_l = ellipse_gauss(X, Y, -1.28, -0.58, 0.38, 0.62) * 0.74
    bhi_lat_r = ellipse_gauss(X, Y, 1.35, -0.58, 0.38, 0.62) * 0.74
    blue_hi = np.clip(bhi_bicep_l + bhi_bicep_r + bhi_lat_l + bhi_lat_r, 0.0, 0.92)

    cyan_bright = hex_to_rgb('#2cb8ff')
    cyan_core = hex_to_rgb('#9cf2ff')
    blue_rgb = alpha_blend(blue_rgb, cyan_bright[None, None, :], blue_hi * 0.88)
    blue_rgb = alpha_blend(
        blue_rgb, cyan_core[None, None, :],
        (bhi_bicep_l + bhi_bicep_r) ** 1.5 * 0.55
    )

    suit_rgb = np.ones((H, W, 3), dtype=np.float32)
    suit_rgb = alpha_blend(suit_rgb, red_rgb, mask_red)
    suit_rgb = alpha_blend(suit_rgb, blue_rgb, mask_blue)
    suit_rgb = alpha_blend(suit_rgb, hex_to_rgb('#080c1a')[None, None, :], mask_arm_gap * 0.75)
    suit_alpha = np.clip(mask_red + mask_blue, 0.0, 1.0)

    # ============================================================
    # 4. EYE LENSES LAYER
    # ============================================================
    left_eye_ctrl = [
        (-0.62, 2.38), (-0.42, 2.58), (-0.22, 2.62),
        (-0.08, 2.18), (-0.28, 2.08), (-0.52, 2.18)
    ]
    right_eye_ctrl = [
        (0.24, 2.18), (0.44, 2.64), (0.64, 2.60),
        (0.82, 2.38), (0.70, 2.18), (0.46, 2.08)
    ]
    left_eye_poly = catmull_rom(left_eye_ctrl, closed=True, samples=8)
    right_eye_poly = catmull_rom(right_eye_ctrl, closed=True, samples=8)

    eye_mask = np.clip(
        poly_mask(X, Y, left_eye_poly, soft=0.9) +
        poly_mask(X, Y, right_eye_poly, soft=0.9), 0.0, 1.0
    )

    lens_rgb = np.ones((H, W, 3), dtype=np.float32)
    lens_blue_shade = (
        ellipse_gauss(X, Y, -0.50, 2.44, 0.28, 0.22) +
        ellipse_gauss(X, Y, 0.68, 2.44, 0.28, 0.22)
    )
    lens_rgb = alpha_blend(lens_rgb, hex_to_rgb('#8ad4f5')[None, None, :],
                           np.clip(lens_blue_shade * 0.85, 0.0, 1.0))
    lens_white = (
        ellipse_gauss(X, Y, -0.28, 2.28, 0.18, 0.14) +
        ellipse_gauss(X, Y, 0.44, 2.28, 0.18, 0.14)
    )
    lens_rgb = alpha_blend(lens_rgb, np.ones(3)[None, None, :], np.clip(lens_white * 0.9, 0, 1))

    # ============================================================
    # 5. FINAL WHITE MIST LAYER
    # ============================================================
    mist_rgb = np.ones((H, W, 3), dtype=np.float32)
    mist_field = smoothstep((-1.95 - Y) / 1.25) * 0.95
    mist_clouds = ellipse_gauss(X, Y, -1.2, -2.75, 2.6, 1.15) * 0.85
    mist_clouds += ellipse_gauss(X, Y, 1.3, -2.80, 2.6, 1.15) * 0.85
    mist_clouds *= np.clip(0.85 + 0.25 * n_coarse + 0.12 * n_mid, 0.3, 1.3)
    mist_alpha = np.clip(mist_field + mist_clouds * smoothstep((-1.4 - Y) / 1.2), 0.0, 0.96)
    side_mist = (
        ellipse_gauss(X, Y, -4.35, -1.2, 1.15, 2.2) +
        ellipse_gauss(X, Y, 4.45, -1.2, 1.15, 2.2) +
        ellipse_gauss(X, Y, 0.0, -3.85, 3.8, 0.85)
    ) * 0.75
    mist_alpha = np.clip(mist_alpha + side_mist, 0.0, 0.98)
    L_mist = make_rgba_layer(mist_rgb, mist_alpha)

    # ============================================================
    # 6. MATPLOTLIB SETUP + PENCIL BORDER STROKES
    # ============================================================
    fig, ax = plt.subplots(figsize=(9, 9), dpi=150)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.set_xlim(-5.0, 5.0)
    ax.set_ylim(-5.0, 5.0)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    canvas = np.ones((H, W, 3), dtype=np.float32)
    im = ax.imshow(
        canvas, extent=[-5.0, 5.0, -5.0, 5.0],
        origin='lower', interpolation='bilinear', zorder=1
    )

    eye_im = ax.imshow(
        make_rgba_layer(lens_rgb, eye_mask),
        extent=[-5.0, 5.0, -5.0, 5.0],
        origin='lower', interpolation='bilinear', zorder=12
    )
    eye_im.set_alpha(0.0)

    stroke_items = []

    def add_pencil_stroke(xs_arr, ys_arr, lw=2.4, color='#1c1c1c',
                          zorder=18, start_f=0, end_f=40, alpha=0.95,
                          sketchy=True):
        xs_arr = np.asarray(xs_arr, dtype=float)
        ys_arr = np.asarray(ys_arr, dtype=float)
        # Slight graphite double-line sketch effect for borders
        line, = ax.plot(
            xs_arr, ys_arr, color=color, lw=lw, alpha=alpha, zorder=zorder,
            solid_capstyle='round', solid_joinstyle='round'
        )
        line.set_data([], [])
        stroke_items.append((line, xs_arr, ys_arr, start_f, end_f))

        if sketchy and len(xs_arr) > 6:
            # faint offset pencil construction pass
            jx = xs_arr + 0.022 * np.sin(np.linspace(0, 18, len(xs_arr)))
            jy = ys_arr + 0.022 * np.cos(np.linspace(0, 16, len(ys_arr)))
            line2, = ax.plot(
                jx, jy, color='#444444', lw=max(1.0, lw * 0.45),
                alpha=alpha * 0.38, zorder=zorder - 0.5,
                solid_capstyle='round'
            )
            line2.set_data([], [])
            stroke_items.append((line2, jx, jy, start_f + 1, end_f + 2))

    def add_sym_curve(ctrl_pts, **kwargs):
        r_pts = catmull_rom(ctrl_pts, samples=9)
        l_pts = mirror_x(r_pts)[::-1]
        sf = kwargs.get('start_f', 0)
        ef = kwargs.get('end_f', 40)
        add_pencil_stroke(r_pts[:, 0], r_pts[:, 1], **kwargs)
        kw2 = dict(kwargs)
        kw2['start_f'] = sf + 2
        kw2['end_f'] = ef + 2
        add_pencil_stroke(l_pts[:, 0], l_pts[:, 1], **kw2)

    # ------------------------------------------------------------
    # PENCIL BORDER SKETCHING TIMELINE (Frames 0 - 145 = 0s - 4.8s)
    # Ordered so the drawing visibly sketches from head -> shoulders ->
    # torso/arms -> chest/abs borders -> web grid -> spider -> eyes
    # ------------------------------------------------------------
    # 1) Head outline
    head_closed = np.vstack([head_poly, head_poly[0]])
    add_pencil_stroke(head_closed[:, 0], head_closed[:, 1],
                      lw=3.4, zorder=22, start_f=2, end_f=26)

    # 2) Neck & trapezius borders
    add_sym_curve([(0.46, 1.36), (0.68, 1.15), (1.18, 1.06)],
                  lw=2.6, zorder=19, start_f=16, end_f=34)
    add_sym_curve([(0.52, 1.02), (0.76, 0.88), (1.32, 0.86)],
                  lw=2.2, zorder=19, start_f=22, end_f=40)

    # 3) Outer shoulders, arms & torso silhouette
    add_pencil_stroke(r_sil[:, 0], r_sil[:, 1], lw=3.4, zorder=20,
                      start_f=24, end_f=54, alpha=0.92)
    add_pencil_stroke(l_sil[:, 0], l_sil[:, 1], lw=3.4, zorder=20,
                      start_f=28, end_f=58, alpha=0.92)

    # 4) Mask web grid (pencil border lines)
    add_pencil_stroke([0.08, 0.08], [1.34, 3.66], lw=2.2, zorder=17,
                      start_f=20, end_f=38)
    cx_eye, cy_eye = 0.08, 2.04
    mask_rim_targets = [
        (0.42, 3.56), (0.74, 3.22), (0.90, 2.64),
        (0.82, 2.00), (0.56, 1.54)
    ]
    for idx, (tx, ty) in enumerate(mask_rim_targets):
        mx = cx_eye + (tx - cx_eye) * 0.55
        my = cy_eye + (ty - cy_eye) * 0.55
        r_rib = catmull_rom([(cx_eye, cy_eye), (mx, my), (tx, ty)], samples=7)
        l_rib = mirror_x(r_rib)
        sf = 26 + idx * 3
        add_pencil_stroke(r_rib[:, 0], r_rib[:, 1], lw=1.6, zorder=17,
                          start_f=sf, end_f=sf + 16, sketchy=False)
        add_pencil_stroke(l_rib[:, 0], l_rib[:, 1], lw=1.6, zorder=17,
                          start_f=sf + 1, end_f=sf + 17, sketchy=False)

    for idx, y_arc in enumerate([3.45, 3.20, 2.92, 2.66, 1.78, 1.52]):
        width_scale = np.sqrt(max(0.05, 1.0 - ((y_arc - 2.48) / 1.22) ** 2))
        xw = 0.82 * width_scale
        bulge = 0.09 if y_arc > 2.05 else -0.07
        arc_r = catmull_rom([
            (0.08, y_arc), (0.08 + xw * 0.55, y_arc + bulge), (0.08 + xw, y_arc - 0.04)
        ], samples=7)
        arc_l = mirror_x(arc_r)[::-1]
        sf = 34 + idx * 3
        add_pencil_stroke(arc_r[:, 0], arc_r[:, 1], lw=1.4, zorder=16,
                          start_f=sf, end_f=sf + 14, sketchy=False)
        add_pencil_stroke(arc_l[:, 0], arc_l[:, 1], lw=1.4, zorder=16,
                          start_f=sf + 1, end_f=sf + 15, sketchy=False)

    # 5) Pec overhang & deltoid cap seams
    add_sym_curve([
        (0.08, 0.05), (0.64, -0.05), (1.22, 0.01),
        (1.76, 0.21), (2.18, 0.44)
    ], lw=3.5, zorder=21, start_f=46, end_f=68)
    add_sym_curve([
        (2.18, 0.44), (2.52, 0.14), (2.86, 0.18)
    ], lw=2.9, zorder=20, start_f=54, end_f=72)

    # 6) Armpit / inner arm & lat crease
    add_sym_curve([
        (2.14, 0.42), (1.90, -0.25), (1.82, -1.35), (1.96, -2.20)
    ], lw=3.3, zorder=21, start_f=62, end_f=84)

    # 7) Abs vertical side seams & bicep contours
    add_sym_curve([
        (0.64, -0.04), (0.68, -1.10), (0.62, -2.75)
    ], lw=3.0, zorder=20, start_f=74, end_f=94)
    add_sym_curve([
        (2.52, 0.05), (2.46, -0.75), (2.30, -1.55)
    ], lw=1.7, zorder=17, start_f=80, end_f=98, alpha=0.72, sketchy=False)
    add_sym_curve([
        (2.86, -0.35), (2.72, -1.15), (2.45, -1.85)
    ], lw=1.7, zorder=17, start_f=84, end_f=102, alpha=0.65, sketchy=False)

    # 8) Chest & shoulder web grid
    for nx, ny in [(0.34, 1.30), (0.58, 1.14)]:
        add_pencil_stroke([0.08, nx], [1.36, ny], lw=1.5, zorder=17,
                          start_f=72, end_f=84, sketchy=False)
        add_pencil_stroke([0.08, -nx + 0.16], [1.36, ny], lw=1.5, zorder=17,
                          start_f=73, end_f=85, sketchy=False)

    rad_targets_r = [
        (1.20, 0.96), (1.85, 0.88), (2.45, 0.78), (2.88, 0.45),
        (2.75, 0.12), (2.20, 0.36), (1.65, 0.16),
        (1.10, -0.02), (0.65, -0.05)
    ]
    for idx, (tx, ty) in enumerate(rad_targets_r):
        ox, oy = (0.08, 0.85) if idx < 5 else (0.08, 0.45)
        mx = (ox + tx) * 0.52
        my = (oy + ty) * 0.52 + 0.06
        r_rad = catmull_rom([(ox, oy), (mx, my), (tx, ty)], samples=7)
        l_rad = mirror_x(r_rad)
        sf = 76 + idx * 2
        add_pencil_stroke(r_rad[:, 0], r_rad[:, 1], lw=1.55, zorder=16,
                          start_f=sf, end_f=sf + 16, sketchy=False)
        add_pencil_stroke(l_rad[:, 0], l_rad[:, 1], lw=1.55, zorder=16,
                          start_f=sf + 1, end_f=sf + 17, sketchy=False)

    for idx, sc in enumerate([0.45, 0.78, 1.12, 1.48]):
        r_u = catmull_rom([
            (2.45 * sc, 0.92 - 0.12 * sc),
            (1.85 * sc, 0.55 - 0.25 * sc),
            (1.05 * sc, 0.12 - 0.12 * sc),
            (0.08, 0.06)
        ], samples=8)
        l_u = mirror_x(r_u)[::-1]
        sf = 92 + idx * 4
        add_pencil_stroke(r_u[:, 0], r_u[:, 1], lw=1.5, zorder=15,
                          start_f=sf, end_f=sf + 18, sketchy=False)
        add_pencil_stroke(l_u[:, 0], l_u[:, 1], lw=1.5, zorder=15,
                          start_f=sf + 1, end_f=sf + 19, sketchy=False)

    # 9) Abs web segments
    add_pencil_stroke([0.08, 0.08], [0.04, -2.78], lw=2.0, zorder=17,
                      start_f=98, end_f=112, sketchy=False)
    for idx, y_ab in enumerate([-0.28, -0.78, -1.28, -1.78, -2.28]):
        arc_ab_r = catmull_rom([
            (0.08, y_ab - 0.05), (0.38, y_ab + 0.03), (0.64, y_ab + 0.08)
        ], samples=7)
        arc_ab_l = mirror_x(arc_ab_r)[::-1]
        sf = 100 + idx * 3
        add_pencil_stroke(arc_ab_r[:, 0], arc_ab_r[:, 1], lw=1.8, zorder=17,
                          start_f=sf, end_f=sf + 12, sketchy=False)
        add_pencil_stroke(arc_ab_l[:, 0], arc_ab_l[:, 1], lw=1.8, zorder=17,
                          start_f=sf + 1, end_f=sf + 13, sketchy=False)

    # 10) Chest Spider Emblem (pencil borders + fill)
    spider_body_pts = catmull_rom([
        (0.08, -0.02), (0.20, -0.22), (0.21, -0.42),
        (0.08, -0.72), (-0.05, -0.42), (-0.04, -0.22)
    ], closed=True, samples=7)
    spider_body_patch = patches.Polygon(
        spider_body_pts, closed=True, facecolor='#080808',
        edgecolor='#050505', lw=1.2, zorder=24
    )
    spider_body_patch.set_alpha(0.0)
    ax.add_patch(spider_body_patch)

    spider_legs_r = [
        [(0.18, -0.12), (0.52, 0.16), (0.88, 0.08), (1.12, 0.22)],
        [(0.20, -0.24), (0.64, -0.14), (0.98, -0.26), (1.16, -0.16)],
        [(0.20, -0.38), (0.62, -0.46), (0.94, -0.62), (1.08, -0.78)],
        [(0.16, -0.50), (0.46, -0.72), (0.72, -0.92), (0.86, -1.08)],
    ]
    for idx, leg in enumerate(spider_legs_r):
        for sgn in (-1, 1):
            pts = np.array([(0.08 + sgn * (x - 0.08), y) for x, y in leg])
            curve = catmull_rom(pts, samples=7)
            sf = 112 + idx * 3
            add_pencil_stroke(curve[:, 0], curve[:, 1], lw=4.2, color='#070707',
                              zorder=24, start_f=sf, end_f=sf + 12,
                              sketchy=False)

    # 11) Eye thick black rims (sketched last in border stage)
    left_eye_rim = np.vstack([left_eye_poly, left_eye_poly[0]])
    right_eye_rim = np.vstack([right_eye_poly, right_eye_poly[0]])
    add_pencil_stroke(left_eye_rim[:, 0], left_eye_rim[:, 1], lw=8.0,
                      color='#060606', zorder=25, start_f=124, end_f=140,
                      sketchy=False)
    add_pencil_stroke(right_eye_rim[:, 0], right_eye_rim[:, 1], lw=8.0,
                      color='#060606', zorder=25, start_f=128, end_f=144,
                      sketchy=False)

    # Moving pencil tip cursor
    pencil_tip, = ax.plot(
        [], [], marker='o', markersize=5.5,
        markerfacecolor='#222222', markeredgecolor='#ffdf80',
        markeredgewidth=1.2, zorder=60
    )

    # ============================================================
    # 7. 10-SECOND ANIMATION UPDATE
    # ============================================================
    saved_state = {"saved": False}

    r_bg = np.sqrt(((X - 0.0) / 4.8) ** 2 + ((Y - 0.6) / 4.2) ** 2)
    r_bg = np.clip(r_bg + 0.14 * n_coarse, 0.0, 1.5)
    suit_wave = np.clip((3.7 - Y) / 6.2 + 0.12 * n_mid, 0.0, 1.2)
    shade_wave = np.clip(0.55 + 0.25 * n_coarse + 0.18 * (1.0 - np.abs(Y + 0.3) / 3.5), 0.0, 1.3)

    def update(frame):
        t = frame / float(TOTAL_FRAMES)  # 0.0 -> 1.0 over 10s

        # Background watercolor clouds: 0.06 -> 0.42 (0.6s - 4.2s)
        t_bg = smoothstep((t - 0.06) / 0.36)
        reveal_bg = smoothstep((t_bg * 1.55 - r_bg * 0.65) / 0.45)
        a_bg = L_bg[..., 3] * reveal_bg

        # Paint splatters bloom: 0.16 -> 0.52 (1.6s - 5.2s)
        t_sp = smoothstep((t - 0.16) / 0.36)
        a_sp = L_splat[..., 3] * t_sp

        # Suit color wash inside sketched borders: 0.28 -> 0.72 (2.8s - 7.2s)
        t_suit = smoothstep((t - 0.28) / 0.44)
        reveal_suit = smoothstep((t_suit * 1.6 - suit_wave * 0.72) / 0.42)
        a_suit = suit_alpha * reveal_suit

        # 3D muscle shading blends in: 0.42 -> 0.80 (4.2s - 8.0s)
        t_sh = smoothstep((t - 0.42) / 0.38)
        reveal_sh = smoothstep((t_sh * 1.6 - (0.35 + 0.35 * (1.0 - shade_wave) + 0.3 * suit_wave) * 0.75) / 0.45)
        suit_rgb_final = alpha_blend(
            red_rgb * mask_red[..., None] + blue_rgb * (1.0 - mask_red[..., None]) * mask_blue[..., None],
            suit_rgb,
            reveal_sh
        )

        # Composite raster layers
        comp = np.ones((H, W, 3), dtype=np.float32)
        comp = alpha_blend(comp, L_bg[..., :3], a_bg)
        comp = alpha_blend(comp, L_splat[..., :3], a_sp)
        comp = alpha_blend(comp, suit_rgb_final, a_suit * 0.96)

        # Final white mist fades in: 0.78 -> 1.00 (7.8s - 10.0s)
        t_mist = smoothstep((t - 0.78) / 0.22)
        comp = alpha_blend(comp, L_mist[..., :3], L_mist[..., 3] * t_mist)

        im.set_data(np.clip(comp, 0.0, 1.0))

        # Eye lenses reveal after eye rims: 0.46 -> 0.56 (4.6s - 5.6s)
        t_eye = smoothstep((t - 0.46) / 0.10)
        eye_im.set_alpha(t_eye)

        # Spider body fill after legs: 0.42 -> 0.48 (4.2s - 4.8s)
        t_spider = smoothstep((t - 0.42) / 0.06)
        spider_body_patch.set_alpha(t_spider)

        # Progressive pencil strokes + moving pencil tip cursor
        active_tip = None
        for line, xs_arr, ys_arr, sf, ef in stroke_items:
            if frame <= sf:
                line.set_data([], [])
            elif frame >= ef:
                line.set_data(xs_arr, ys_arr)
            else:
                u = (frame - sf) / float(max(1, ef - sf))
                u = smoothstep(u)
                k = max(2, int(u * len(xs_arr)))
                line.set_data(xs_arr[:k], ys_arr[:k])
                active_tip = (xs_arr[k - 1], ys_arr[k - 1])

        if active_tip is not None and frame <= 150:
            pencil_tip.set_data([active_tip[0]], [active_tip[1]])
        else:
            pencil_tip.set_data([], [])

        # Update window title with progress
        try:
            pct = int(round(100 * frame / TOTAL_FRAMES))
            fig.canvas.manager.set_window_title(
                f"Pencil-to-Watercolor Spider-Man — Drawing {pct}% ({frame / FPS:.1f}s / 10.0s)"
            )
        except Exception:
            pass

        if frame >= TOTAL_FRAMES and not saved_state["saved"]:
            saved_state["saved"] = True
            fig.savefig(out_file, dpi=160, facecolor='white')

        return [im, eye_im, pencil_tip]

    anim = FuncAnimation(
        fig, update,
        frames=TOTAL_FRAMES + 1,
        interval=int(1000 / FPS),
        repeat=False,
        blit=False,
        cache_frame_data=False
    )

    plt.show()

    if not saved_state["saved"]:
        fig.savefig(out_file, dpi=160, facecolor='white')


if __name__ == "__main__":
    main()