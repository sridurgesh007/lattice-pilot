"""Real SEM edges can carry a bright rim and a dark shadow. Widths must still come out right."""
import numpy as np

from semagent.pipeline.measure import stripes


def test_stripes_with_rim_and_shadow_are_measured_at_the_half_level():
    px, width, period = 5e-8, 80, 140                    # bright stripes 80 px wide, every 140 px
    rows = np.full(768, 22000.0)
    for top in range(40, 700, period):
        rows[top:top + width] = 26700.0
        rows[top - 3:top] = 15000.0                        # shadow before the rising edge
        rows[top:top + 3] = 30000.0                        # bright rim just inside it
        rows[top + width - 3:top + width] = 30000.0
        rows[top + width:top + width + 3] = 17000.0
    rng = np.random.default_rng(1)
    img = np.clip(rows[:, None] + rng.normal(0, 600, (768, 1024)), 0, 65535).astype(np.uint16)
    r = stripes(img, px, "bright")
    assert r is not None and r.count >= 3
    assert abs(r.value / px - width) < 2.5               # within a few pixels of the drawn width
    assert "half-level" in r.notes


def test_parts_accept_a_box_with_decimal_values():
    from semagent.pipeline import parts
    img = np.full((300, 400), 15000, np.uint16)
    for i, y in enumerate(range(40, 260, 30)):
        x0, x1 = (0, 330) if i % 2 else (70, 399)                   # fingers attached left and right, alternating
        img[y:y + 12, x0:x1] = 25000
    box = [60.4, 30.7, 280.3, 240.6]
    lab = parts.attachment(img, box, parts.stripe_rows(img, box))
    assert lab and all(s["side"] in ("left", "right", "both", "none", "unsure") for s in lab)


def test_grating_pitch_from_stripe_centres_either_orientation():
    from semagent.pipeline.measure import stripe_pitch
    for vertical in (True, False):
        img = np.full((768, 1024), 15000.0)
        for k in range(30):
            c = 20 + k * 37.3
            if vertical:
                img[:, int(c):int(c + 15)] = 26000
            else:
                img[int(c):int(c + 15), :] = 26000
        img += np.random.default_rng(0).normal(0, 800, img.shape)
        r = stripe_pitch(img.astype(np.uint16), 1e-8, "bright")
        assert r is not None and abs(r.value / 1e-8 - 37.3) < 0.3


def test_pattern_period_ignores_pure_noise_and_reads_thin_teeth():
    import numpy as np
    from semagent.pipeline.measure import stripe_pitch
    rng = np.random.default_rng(3)
    noise = rng.normal(20000, 3000, (768, 1024)).clip(0, 65535).astype(np.uint16)
    assert stripe_pitch(noise, 1e-8, "bright") is None
    img = np.full((768, 1024), 15000.0)
    for k in range(80):
        c = 10 + k * 12.5
        img[:, int(c):int(c + 4)] = 19000
    img += rng.normal(0, 3000, img.shape)
    r = stripe_pitch(img.clip(0, 65535).astype(np.uint16), 1e-8, "bright")
    assert r is not None and abs(r.value / 1e-8 - 12.5) < 0.2


def test_duty_cycle_is_tooth_width_over_pitch_from_one_picture():
    import numpy as np
    from semagent.pipeline.measure import duty, measure
    from semagent.pipeline.spec import read_brief
    rng = np.random.default_rng(5)
    img = np.full((600, 1000), 12000.0)
    for k in range(18):
        x0 = 20 + k * 52.0
        img[:, int(x0):int(x0 + 21)] = 34000         # teeth 21 px wide, pitch 52 px: duty 0.404
    img += rng.normal(0, 1500, img.shape)
    r = duty(img.clip(0, 65535).astype(np.uint16), 1e-8, "bright")
    assert r is not None and abs(r.value - 21 / 52) < 0.02 and abs(r.feature_m / 1e-8 - 21) < 1.0
    assert measure(img.clip(0, 65535).astype(np.uint16), 1e-8, "duty", "bright") is not None
    assert read_brief("Measure the duty cycle of the grating coupler teeth.").quantity == "duty"
