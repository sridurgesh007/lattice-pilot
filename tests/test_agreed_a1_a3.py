"""Unit tests covering Agreed A1 (P0 fixes), A2 (0-write verify_state), and A3 (FastExecutor + PolicyStore)."""
from __future__ import annotations

import math

import cv2
import numpy as np

from semagent.pipeline import actions as act
from semagent.pipeline.executor import FastExecutor, PolicyStore
from semagent.pipeline.imaging import is_full_resolution, register_and_average, sharpness
from semagent.pipeline.measure import lattice_candidates, lattice_period, pillar_diameter_folded, profile_stripes, stripes
from semagent.pipeline.shapes import envelope_diameter, height_from_tilt, select_clean_strips, square_side, tilt_profile_bands
from semagent.pipeline.verify import verify_state
from semagent.twin.mock import MockClient


def test_is_full_resolution_detects_512x384_pixel_doubling():
    rng = np.random.default_rng(1)
    full = rng.integers(10000, 40000, size=(768, 1024), dtype=np.uint16)
    assert is_full_resolution(full) is True
    half = np.repeat(np.repeat(full[::2, ::2], 2, axis=0), 2, axis=1)
    assert is_full_resolution(half) is False


def test_register_and_average_removes_drift_blur():
    rng = np.random.default_rng(2)
    H, W = 256, 256
    base = np.full((H, W), 15000.0)
    base[:, 100:140] = 45000.0
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    shifts = [(0.0, 0.0), (2.4, -1.3), (-1.8, 2.1), (3.1, 0.7)]
    frames = []
    for dx, dy in shifts:
        m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        shifted = cv2.warpAffine(base.astype(np.float32), m, (W, H), borderMode=cv2.BORDER_REPLICATE)
        noisy = np.clip(shifted + rng.normal(0, 1200, (H, W)), 0, 65535).astype(np.uint16)
        frames.append(noisy)
    reg, est = register_and_average(frames)
    blind = np.mean([f.astype(np.float64) for f in frames], axis=0)
    # Registered stack must have steeper edges (higher gradient peak) than blind average
    reg_grad = float(np.max(np.abs(np.gradient(reg.mean(0)))))
    blind_grad = float(np.max(np.abs(np.gradient(blind.mean(0)))))
    assert reg_grad > blind_grad * 1.15
    assert len(est) == len(frames)


def test_sharpness_rejects_noise_and_charging_streaks():
    rng = np.random.default_rng(3)
    # Pure noise + strong horizontal charging streaks
    noise = rng.normal(30000, 4000, (384, 512))
    streaks = rng.normal(0, 6000, (384, 1))
    bad = np.clip(noise + streaks, 0, 65535).astype(np.uint16)
    s_bad = sharpness(bad, 60)

    # Real sharp vertical bars with the same noise + streaks
    good = bad.astype(np.float64).copy()
    for x in range(40, 480, 40):
        good[:, x:x + 20] += 15000.0
    s_good = sharpness(np.clip(good, 0, 65535).astype(np.uint16), 60)
    assert s_bad < s_good * 0.05


def test_align_gun_converges_in_at_most_9_writes():
    class FakeGunSession:
        def __init__(self):
            self.c = {"gtX": 0.0, "gtY": 0.0, "gsX": 0.0, "gsY": 0.0}
            self.true = {"gtX": -0.25, "gtY": 0.18, "gsX": 0.22, "gsY": -0.14}
            self.writes = 0

        def get(self):
            return dict(self.c)

        def set(self, _reason="", **kw):
            self.writes += 1
            self.c.update(kw)

        def readouts(self):
            d2 = sum((self.c[k] - self.true[k]) ** 2 for k in self.true)
            return {"gunTransmission": math.exp(-d2 / 0.08)}

    s = FakeGunSession()
    got = act.align_gun(s, target=0.95)
    assert got["after"] >= 0.99
    assert s.writes <= 9


def test_lattice_period_feature_px_and_folded_pillar_diameter():
    rng = np.random.default_rng(4)
    H, W = 512, 512
    px = 1e-8
    period_px = 32.0
    diam_px = 14.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u = (xx + period_px / 2) % period_px - period_px / 2
    v = (yy + period_px / 2) % period_px - period_px / 2
    pillars = np.where(np.hypot(u, v) <= diam_px / 2.0, 42000.0, 14000.0)
    pillars = cv2.GaussianBlur(pillars, (0, 0), 0.8)
    noisy = np.clip(pillars + rng.normal(0, 6000, (H, W)), 0, 65535).astype(np.uint16)

    lp = lattice_period(noisy, px)
    assert lp is not None
    assert abs(lp.value / px - period_px) < 0.3
    # A1 fix: feature_px equals full period in px (not period/2)
    assert abs(lp.feature_px - period_px) < 0.5

    pd = pillar_diameter_folded(noisy, px, "bright")
    assert pd is not None
    assert abs(pd.value / px - diam_px) < 0.5


def test_select_clean_strips_drops_asic_checkerboard():
    rng = np.random.default_rng(5)
    H, W = 600, 600
    px = 4e-8
    img = np.full((H, W), 14000.0)
    # Clean vertical tracks (width 22 px, pitch 44 px)
    for x in range(20, W - 20, 44):
        img[:, x:x + 22] = 36000.0
    # Corrupt top 2 strips with a checkerboard/via pattern
    yy, xx = np.mgrid[0:200, 0:W]
    img[:200, :] += 14000.0 * (((yy // 15) + (xx // 15)) % 2)
    img = np.clip(img + rng.normal(0, 1500, (H, W)), 0, 65535).astype(np.uint16)

    clean, info = select_clean_strips(img, n_strips=6)
    assert info["kept"] <= 4
    r = stripes(clean, px, "bright")
    assert r is not None and abs(r.value / px - 22.0) < 0.6


def test_verify_state_catches_all_critical_flags_at_zero_writes():
    rng = np.random.default_rng(6)
    full = rng.integers(12000, 45000, size=(768, 1024), dtype=np.uint16)
    half = np.repeat(np.repeat(full[::2, ::2], 2, axis=0), 2, axis=1)

    good_ro = {"gunTransmission": 0.99, "charging": False, "touchAlarm": False,
               "focus": 0.00991, "pixel": 5e-8, "stage": {"wd": 0.010, "tilt": 0.0, "rot": 0.0}}
    good_ctl = {"res": "1024x768", "srot": 0.0}
    ok_res = verify_state(full, good_ro, good_ctl)
    assert ok_res["ok"] is True

    bad_ro = {"gunTransmission": 0.4, "charging": True, "touchAlarm": False,
              "focus": 0.0115, "pixel": 5e-8, "stage": {"wd": 0.010, "tilt": 0.3, "rot": 1.2}}
    bad_ctl = {"res": "512x384", "srot": 0.0}
    bad_res = verify_state(half, bad_ro, bad_ctl)
    assert bad_res["ok"] is False
    joined = " ".join(bad_res["flags"])
    assert "gun_low" in joined
    assert "charging" in joined
    assert "pixel_doubled" in joined
    assert "focus_off_wd" in joined
    assert "tilted" in joined
    assert "rotated" in joined


def test_fast_executor_end_to_end_on_mock_with_auto_submit_switch(tmp_path):
    store = PolicyStore(tmp_path / "policies.json")
    pol = store.save("mems-electrode-width", {
        "specimen": "mems", "quantity": "width", "phase": "bright",
        "hv": 5000, "detector": "bse", "spot": 3,
        "survey_mag": 100.0, "survey_res": "256x192", "measure_mag": 1600.0,
        "second_mag_ratio": 0.75, "frames": 1, "do_focus_sweep": True,
        "tolerance": 0.03, "max_disagreement": 0.5,
    }, author="claude")

    client = MockClient()
    sess = client.start("mems-electrode-width")
    # Force a hard 512x384 start to verify FastExecutor recovers to 1024x768
    sess.set(res="512x384", mag=300, focus=0.0112)

    # Default auto_submit=False must NOT submit
    ex_dry = FastExecutor(sess, pol, auto_submit=False, is_scored=True)
    ev_dry = ex_dry.run()
    assert ev_dry["confident"] is True
    assert ev_dry["submitted"] is None
    assert ev_dry["verify1"]["ok"] is True
    assert ev_dry["verify2"]["ok"] is True
    assert ev_dry["wall_s"] < 15.0

    # With auto_submit=True on scored run, submits and solves!
    ex_live = FastExecutor(sess, pol, auto_submit=True, is_scored=True)
    ev_live = ex_live.run()
    assert ev_live["confident"] is True
    assert ev_live["submitted"] is not None
    assert ev_live["submitted"]["correct"] is True


def test_a8_2_coarse_spiral_fundamental_and_harmonic_promotion():
    """A8-2: Patterns with <12 periods in view (e.g. 7 spiral turns) and strong 3rd harmonic
    must recover the true fundamental instead of locking onto P/3."""
    rng = np.random.default_rng(7)
    H, W = 512, 512
    px = 5e-8
    period_px = 72.0          # ~7.1 periods in 512 px (< 12! old lo=12 zeroed this out!)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # Build a waveform with strong 3rd harmonic (1/3 period) + real fundamental (period_px)
    sig = 25000.0 + 3500.0 * np.cos(2 * np.pi * xx / period_px) + 6000.0 * np.cos(2 * np.pi * 3 * xx / period_px)
    noisy = np.clip(sig + rng.normal(0, 1500, (H, W)), 0, 65535).astype(np.uint16)

    res, cands = lattice_candidates(noisy, px)
    assert res is not None
    assert abs(res.value / px - period_px) < 1.5, f"got {res.value / px:.2f} px instead of {period_px}"
    assert len(cands) >= 2
    assert any(c["multiple"] == 3 and c["chosen"] for c in cands)

    # profile_stripes must also allow <12 periods and promote the true fundamental
    ps = profile_stripes(noisy, px, "bright")
    assert ps is not None
    assert abs(ps["period_m"] / px - period_px) < 2.0


def test_envelope_diameter_rejects_adjacent_merged_test_lattice_square():
    """RANSAC + radial refinement must recover true disc diameter (<1% error) even when a 60 um square
    sits right beside/touching the 384 um metalens disc."""
    rng = np.random.default_rng(8)
    H, W = 768, 1024
    px = 6.2e-7               # ~200x mag
    true_d_px = 618.0         # ~383.2 um disc
    r_px = true_d_px / 2.0
    cx, cy = 440.0, 384.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.full((H, W), 15000.0)
    # Patterned disc
    disc = np.hypot(xx - cx, yy - cy) <= r_px
    img[disc] = 36000.0 + 4000.0 * np.sin(xx[disc] * 0.9) * np.sin(yy[disc] * 0.9)
    # Adjacent 60 um (~97 px) square literally touching the right edge of the disc!
    sq = (xx >= cx + r_px - 6) & (xx <= cx + r_px + 90) & (yy >= cy - 48) & (yy <= cy + 48)
    img[sq] = 36000.0
    noisy = np.clip(img + rng.normal(0, 2000, (H, W)), 0, 65535).astype(np.uint16)

    res = envelope_diameter(noisy, px, "bright")
    assert res is not None
    rel_err = abs(res.value / px - true_d_px) / true_d_px
    assert rel_err < 0.01, f"envelope_diameter err={rel_err*100:.2f}% (got {res.value/px:.1f} vs {true_d_px})"


def test_square_side_4_side_1d_fit_no_morph_shrinkage():
    """Upgraded square_side must recover the exact outer faint metal boundary (<0.5% error)
    even with a brighter inner passivation opening."""
    rng = np.random.default_rng(9)
    H, W = 768, 1024
    px = 1.6e-7               # ~800x
    outer_px = 540            # 86.4 um outer pad
    inner_px = 420            # brighter passivation opening
    img = np.full((H, W), 14000.0)
    cx, cy = W // 2, H // 2
    img[cy - outer_px // 2:cy + outer_px // 2, cx - outer_px // 2:cx + outer_px // 2] = 24000.0
    img[cy - inner_px // 2:cy + inner_px // 2, cx - inner_px // 2:cx + inner_px // 2] = 46000.0
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    noisy = np.clip(img + rng.normal(0, 1200, (H, W)), 0, 65535).astype(np.uint16)

    res = square_side(noisy, px, "bright", outer=True)
    assert res is not None
    rel_err = abs(res.value / px - outer_px) / outer_px
    assert rel_err < 0.005, f"square_side err={rel_err*100:.2f}% (got {res.value/px:.2f} vs {outer_px})"


def test_tilt_profile_bands_recovers_total_width_and_height():
    """3-level tilted finger profile (dark floor + grey sidewall + bright top) must recover
    W(t) = w cos t + h sin t and direct height h = sidewall / sin t within 1.5%."""
    rng = np.random.default_rng(10)
    px = 5e-8                 # 50 nm/px
    w_true = 3.8e-6           # 3.8 um top width
    h_true = 2.1e-6           # 2.1 um height
    widths, tilts = [], []
    for deg in (0.0, 20.0, 45.0):
        t = math.radians(deg)
        top_w = (w_true * math.cos(t)) / px
        sw_w = (h_true * math.sin(t)) / px
        xs = np.arange(1024, dtype=np.float64)[None, :]
        img = np.full((400, 1024), 12000.0)
        for x0 in (120.0, 420.0, 720.0):
            # Sub-pixel anti-aliased rendering (sigmoid 0.6 px edge) so integer pixel rounding doesn't bias truth
            top_mask = 1.0 / (1.0 + np.exp(-(xs - x0) / 0.6)) - 1.0 / (1.0 + np.exp(-(xs - (x0 + top_w)) / 0.6))
            img += (44000.0 - 12000.0) * top_mask
            if sw_w > 0:
                sw_mask = 1.0 / (1.0 + np.exp(-(xs - (x0 + top_w)) / 0.6)) - 1.0 / (1.0 + np.exp(-(xs - (x0 + top_w + sw_w)) / 0.6))
                img += (25000.0 - 12000.0) * sw_mask
        noisy = np.clip(img + rng.normal(0, 1500, img.shape), 0, 65535).astype(np.uint16)
        tb = tilt_profile_bands(noisy, px, tilt_rad=t if deg > 0 else None, phase="bright")
        assert tb is not None
        widths.append(tb["total_width_m"])
        tilts.append(t)
        if deg == 45.0:
            assert tb["direct_height_m"] is not None
            assert abs(tb["direct_height_m"] - h_true) / h_true < 0.02
    fit = height_from_tilt(widths, tilts)
    assert abs(fit["height_m"] - h_true) / h_true < 0.015
    assert abs(fit["top_width_m"] - w_true) / w_true < 0.015


def test_lattice_candidates_dediagonalizes_square_lattice_11_peak():
    """When a square lattice's (1,1) diagonal FFT peak is stronger than its (1,0)/(0,1) principal-axis peaks,
    lattice_candidates must promote the principal-axis period P instead of returning P / sqrt(2)."""
    rng = np.random.default_rng(11)
    H, W = 512, 512
    px = 2.0e-8               # 20 nm/px
    period_px = 20.5          # 410 nm true principal-axis period (diagonal = 289.9 nm)
    k = 2.0 * np.pi / period_px
    theta = math.radians(17.0)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u = xx * math.cos(theta) + yy * math.sin(theta)
    v = -xx * math.sin(theta) + yy * math.cos(theta)
    # Construct a square lattice where the (1,1) diagonal product term is 2x stronger than the (1,0)/(0,1) axis terms
    img = (
        30000.0
        + 3500.0 * (np.cos(k * u) + np.cos(k * v))
        + 7500.0 * np.cos(k * (u + v))
        + 7500.0 * np.cos(k * (u - v))
    )
    noisy = np.clip(img + rng.normal(0, 1500, (H, W)), 0, 65535).astype(np.uint16)

    res, cands = lattice_candidates(noisy, px)
    assert res is not None
    true_m = period_px * px
    rel_err = abs(res.value - true_m) / true_m
    assert rel_err < 0.015, f"got {res.value*1e9:.1f} nm instead of {true_m*1e9:.1f} nm (diagonal would be {true_m/math.sqrt(2)*1e9:.1f} nm)"


def test_edge_blur_nm_separates_sharp_and_blurred_beams():
    """edge_blur_nm must recover physical 10%-90% edge blur in nm and detect astigmatic anisotropy."""
    from semagent.pipeline.measure import edge_blur_nm
    rng = np.random.default_rng(12)
    px = 5e-8  # 50 nm/px
    H, W = 512, 512
    base = np.full((H, W), 16000.0)
    base[120:392, 120:392] = 42000.0
    # Sharp: sigma = 1.0 px -> 10-90% = 2.56 px = 128 nm
    sharp = cv2.GaussianBlur(base, (0, 0), 1.0)
    sharp_noisy = np.clip(sharp + rng.normal(0, 1200, (H, W)), 0, 65535).astype(np.uint16)
    # Blurred: sigma = 5.0 px -> 10-90% = 12.8 px = 640 nm
    blurred = cv2.GaussianBlur(base, (0, 0), 5.0)
    blurred_noisy = np.clip(blurred + rng.normal(0, 1200, (H, W)), 0, 65535).astype(np.uint16)
    eb_s = edge_blur_nm(sharp_noisy, px)
    eb_b = edge_blur_nm(blurred_noisy, px)
    assert eb_s is not None and eb_b is not None
    assert eb_s["blur_nm"] < 200.0
    assert eb_b["blur_nm"] > 500.0
    assert eb_b["blur_nm"] > 3.0 * eb_s["blur_nm"]





