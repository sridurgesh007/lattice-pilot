"""Shape operations on synthetic pictures with known answers."""
import math

import numpy as np

from semagent.pipeline import shapes as S


def noisy(a, s=1500, seed=0):
    return (a + np.random.default_rng(seed).normal(0, s, a.shape)).clip(0, 65535).astype(np.uint16)


def test_bands_are_found_left_to_right_and_the_fourth_band_is_measured():
    img = np.zeros((600, 1000))
    for i, lvl in enumerate((9000, 16000, 23000, 30000)):
        img[:, i * 250:(i + 1) * 250] = lvl
    for x in range(770, 980, 40):                     # tracks in band 4: 14 px wide
        img[:, x:x + 14] = 52000
    bs = S.bands(noisy(img))
    assert len(bs) == 4 and abs(bs[3][0] - 750) < 15
    r = S.measure_in_band(noisy(img), 1e-8, 4)
    assert r is not None and abs(r.value / 1e-8 - 14) < 1.0


def test_envelope_diameter_of_a_round_field_of_pillars():
    img = np.full((768, 1024), 12000.0)
    yy, xx = np.mgrid[0:768, 0:1024]
    inside = np.hypot(xx - 512, yy - 384) < 300
    pill = ((xx % 12) < 6) & ((yy % 12) < 6)
    img[inside & pill] = 30000
    r = S.envelope_diameter(noisy(img), 1e-7)
    assert r is not None and abs(r.value / 1e-7 - 600) < 15


def test_square_side_uses_the_outer_edge_including_a_faint_rim():
    img = np.full((768, 1024), 10000.0)
    img[184:584, 312:712] = 14000                     # faint metal under the layer: 400 px
    img[234:534, 362:662] = 40000                     # bright opening: 300 px
    out = S.square_side(noisy(img, 800), 1e-7, outer=True)
    inner = S.square_side(noisy(img, 800), 1e-7, outer=False)
    assert out is not None and abs(out.value / 1e-7 - 400) < 8
    assert inner is not None and abs(inner.value / 1e-7 - 300) < 8


def test_visibility_finds_faint_teeth_that_noise_hides():
    img = np.full((400, 600), 20000.0)
    img[:, (np.arange(600) % 20) < 8] += 900           # faint teeth, period 20 px, under heavy noise
    v = S.period_visibility(noisy(img, 6000), period_px=20)
    blank = S.period_visibility(noisy(np.full((400, 600), 20000.0), 6000), period_px=20)
    assert v["snr"] > 8 and abs(v["period_px"] - 20) < 1.5 and blank["snr"] < v["snr"] / 3


def test_height_from_two_tilts():
    w, h = 4e-6, 10e-6
    tilts = [0.0, math.radians(30), math.radians(45)]
    W = [w * math.cos(t) + h * math.sin(t) for t in tilts]
    got = S.height_from_tilt(W, tilts)
    assert abs(got["height_m"] - h) < 1e-9 and abs(got["top_width_m"] - w) < 1e-9
