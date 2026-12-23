"""Single-bottle image geometry. All coordinates are pixels, never robot poses."""

import math
import cv2
import numpy as np


def angle(axis):
    """Clockwise from image +x, equivalent axes modulo 180 degrees."""
    return round(math.degrees(math.atan2(axis[1], axis[0])) % 180, 2) % 180


def estimate(mask, cfg):
    """Return a 2D proposal and a reason for abstaining when geometry is ambiguous."""
    if mask.ndim != 2:
        raise ValueError("Expected one H x W binary mask")
    binary = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count <= 1:
        return {"status": "empty_mask"}
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(areas.argmax())
    if areas[best] < cfg["min_area_px"]:
        return {"status": "too_small"}
    if areas[best] < cfg["min_main_fraction"] * areas.sum():
        return {"status": "fragmented"}
    x, y, w, h = stats[best + 1, :4]
    if min(x, y, binary.shape[1] - x - w, binary.shape[0] - y - h) <= cfg["border_px"]:
        return {"status": "clipped"}

    region = labels == (best + 1)
    pixels = np.column_stack(np.nonzero(region)[::-1]).astype(np.float64)
    center = pixels.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(pixels.T))
    if values[0] <= 0 or values[1] / values[0] < cfg["min_eigen_ratio"]:
        return {"status": "uncertain_axis"}
    axis = vectors[:, 1]
    normal = np.array([-axis[1], axis[0]])
    relative = pixels - center
    lo, hi = np.percentile(relative @ axis, cfg["axis_percentiles"])
    length = hi - lo

    # Intersect the mask with cross-sections away from the neck and base.
    radius = int(np.ceil(np.abs(relative @ normal).max())) + 1
    across = np.arange(-radius, radius + 1)
    margin = cfg["end_fraction"] * length
    offsets = np.linspace(lo + margin, hi - margin, cfg["sections"])
    origins = center + offsets[:, None] * axis
    samples = np.rint(origins[:, None, :] + across[None, :, None] * normal).astype(int)
    xx, yy = samples[..., 0], samples[..., 1]
    valid = (xx >= 0) & (xx < region.shape[1]) & (yy >= 0) & (yy < region.shape[0])
    inside = np.zeros_like(valid)
    inside[valid] = region[yy[valid], xx[valid]]
    edges = []
    for row in inside:
        indices = across[row]
        if len(indices) < cfg["min_width_px"] or np.any(np.diff(indices) > 1):
            edges.append((np.nan, np.nan))
        else:
            edges.append((indices[0], indices[-1]))
    edges = np.asarray(edges)
    widths = edges[:, 1] - edges[:, 0] + 1
    if np.isfinite(widths).sum() < cfg["min_valid"]:
        return {"status": "no_stable_body"}

    # Prefer a central band with two locally parallel, continuous sides.
    typical = np.nanmedian(widths)
    candidates = []
    span = cfg["band_radius"]
    for i in range(span, len(edges) - span):
        band = edges[i - span : i + span + 1]
        if not np.isfinite(band).all():
            continue
        drift = np.ptp(band, axis=0).max() / typical
        deviation = abs(widths[i] / typical - 1)
        if drift > cfg["max_drift"] or deviation > cfg["max_deviation"]:
            continue
        penalty = (
            drift + deviation + cfg["center_weight"] * abs(i - (len(edges) - 1) / 2)
        )
        candidates.append((penalty, i))
    if not candidates:
        return {"status": "no_stable_body"}

    _, i = min(candidates)
    contacts = origins[i] + edges[i, :, None] * normal
    point = contacts.mean(axis=0)
    px, py = np.rint(point).astype(int)
    if not region[py, px]:
        return {"status": "no_stable_body"}
    return {
        "status": "candidate_2d",
        "center_px": [int(px), int(py)],
        "body_axis_deg": angle(axis),
        "closing_axis_deg": angle(normal),
        "width_px": int(widths[i]),
        "edges_px": np.rint(contacts).astype(int).tolist(),
        "axis_line_px": np.rint(center + np.array([lo, hi])[:, None] * axis)
        .astype(int)
        .tolist(),
    }
