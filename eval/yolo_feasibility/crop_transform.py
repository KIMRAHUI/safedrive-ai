"""Pure coordinate conversion helpers between original image and B1 cropped image."""

from typing import Sequence


def original_to_crop_box(
    box_norm: Sequence[float],
    crop_xyxy: Sequence[float],
    img_w: float,
    img_h: float,
) -> list[int]:
    """Convert normalized [ymin, xmin, ymax, xmax] (0..1000) from original frame to crop frame."""
    ymin, xmin, ymax, xmax = [float(v) for v in box_norm]
    cx1, cy1, cx2, cy2 = [float(v) for v in crop_xyxy]
    cw = max(1.0, cx2 - cx1)
    ch = max(1.0, cy2 - cy1)

    ox1 = (xmin / 1000.0) * img_w
    oy1 = (ymin / 1000.0) * img_h
    ox2 = (xmax / 1000.0) * img_w
    oy2 = (ymax / 1000.0) * img_h

    nx1 = max(0.0, min(1000.0, ((ox1 - cx1) / cw) * 1000.0))
    ny1 = max(0.0, min(1000.0, ((oy1 - cy1) / ch) * 1000.0))
    nx2 = max(0.0, min(1000.0, ((ox2 - cx1) / cw) * 1000.0))
    ny2 = max(0.0, min(1000.0, ((oy2 - cy1) / ch) * 1000.0))
    return [round(ny1), round(nx1), round(ny2), round(nx2)]


def crop_to_original_box(
    crop_box_norm: Sequence[float],
    crop_xyxy: Sequence[float],
    img_w: float,
    img_h: float,
) -> list[int]:
    """Convert normalized [ymin, xmin, ymax, xmax] (0..1000) from crop frame back to original frame."""
    cymin, cxmin, cymax, cxmax = [float(v) for v in crop_box_norm]
    cx1, cy1, cx2, cy2 = [float(v) for v in crop_xyxy]
    cw = max(1.0, cx2 - cx1)
    ch = max(1.0, cy2 - cy1)

    ox1 = cx1 + (cxmin / 1000.0) * cw
    oy1 = cy1 + (cymin / 1000.0) * ch
    ox2 = cx1 + (cxmax / 1000.0) * cw
    oy2 = cy1 + (cymax / 1000.0) * ch

    ny1 = max(0.0, min(1000.0, (oy1 / img_h) * 1000.0))
    nx1 = max(0.0, min(1000.0, (ox1 / img_w) * 1000.0))
    ny2 = max(0.0, min(1000.0, (oy2 / img_h) * 1000.0))
    nx2 = max(0.0, min(1000.0, (ox2 / img_w) * 1000.0))
    return [round(ny1), round(nx1), round(ny2), round(nx2)]
