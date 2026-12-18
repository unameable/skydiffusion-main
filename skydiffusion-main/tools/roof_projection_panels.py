"""Native-resolution RGB comparisons at the midpoints of the annotated roof lines."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


BACKGROUND = (247, 248, 250)
INK = (31, 40, 53)
OUTSIDE = (27, 31, 40)
UNKNOWN = (148, 158, 179)
FAILED = (214, 88, 49)
PASSED = (40, 161, 138)
TRACE = [(255, 213, 65), (118, 202, 255)]


def _font(size):
    for name in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rgb(values, mask=None):
    pixels = np.rint(np.clip(np.nan_to_num(values), 0, 1) * 255).astype(np.uint8)
    if mask is not None:
        pixels[~mask] = OUTSIDE
    return Image.fromarray(pixels)


def _crop_box(line, width, height, crop_w, crop_h):
    x0, y0, x1, y1 = line
    left = int(np.clip(round((x0 + x1 - crop_w) / 2), 0, width - crop_w))
    top = int(np.clip(round((y0 + y1 - crop_h) / 2), 0, height - crop_h))
    return left, top, left + crop_w, top + crop_h


def save_roof_panel(path, sample_id, lines, target, pred_views, pred_valid, gt_views,
                    gt_valid, visible, known, pred_mean, gt_mean, visible_mean=None):
    """Save target, per-camera warps, RGB means and source EXR test masks.

    RGB arrays end in H,W,3 and mask arrays end in H,W. Views and their masks
    have leading A,B,C entries. All tiles share target coordinates. At unknown
    pixels the source depth test is unavailable, even if the RGB warp is valid.
    """
    pred_valid, gt_valid, visible, known = (
        np.asarray(m, dtype=bool) for m in (pred_valid, gt_valid, visible, known)
    )
    h, w = target.shape[:2]
    crop_w, crop_h = min(44, w), min(32, h)
    zoom = 4
    tile_w, tile_h = crop_w * zoom, crop_h * zoom
    gutter, label_w, margin = 8, 118, 18
    overview_w, overview_h = w * 2, h * 2
    row_h = tile_h + 6
    section_h = 52 + 3 * row_h + 12
    first_section_y = 62 + overview_h + 12
    canvas = Image.new("RGB", (max(910, 2 * margin + label_w + 5 * tile_w + 4 * gutter),
                               first_section_y + len(lines) * section_h + margin), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    normal, large, small = _font(17), _font(24), _font(15)
    draw.text((margin, 12), f"{sample_id}  |  Roof-edge projections", font=large, fill=INK)
    target_img = _rgb(target)
    overview = target_img.resize((overview_w, overview_h), Image.Resampling.NEAREST)
    mark = ImageDraw.Draw(overview)
    boxes = []
    for i, line in enumerate(lines):
        box = _crop_box(line, w, h, crop_w, crop_h)
        boxes.append(box)
        left, top, right, bottom = box
        color = TRACE[i % len(TRACE)]
        mark.rectangle((2 * left, 2 * top, 2 * right - 1, 2 * bottom - 1), outline=color, width=2)
        mark.line(tuple(2 * int(c) for c in line), fill=color, width=2)
        mark.text((2 * left + 3, 2 * top + 1), str(i + 1), font=normal,
                  fill=color, stroke_width=1, stroke_fill=OUTSIDE)
    canvas.paste(overview, (margin, 53))
    info_x = margin + overview_w + 24
    draw.text((info_x, 54), "Target with annotated segments and crop windows", font=normal, fill=INK)
    draw.text((info_x, 83), "Crops below use the same target pixels at 4x zoom.", font=small, fill=INK)
    draw.text((info_x, 117), "Source depth check at ground-truth target height", font=normal, fill=INK)
    for j, (color, label) in enumerate([(PASSED, "Depth test passed"), (FAILED, "Depth test failed"),
                                         (UNKNOWN, "Unknown source depth"), (OUTSIDE, "No valid projection")]):
        y = 147 + j * 22
        draw.rectangle((info_x, y + 4, info_x + 13, y + 17), fill=color)
        draw.text((info_x + 22, y), label, font=small, fill=INK)

    pred_tiles = [target_img] + [_rgb(im, m) for im, m in zip(pred_views, pred_valid)]
    pred_tiles.append(_rgb(pred_mean, pred_valid.any(axis=0)))
    gt_tiles = [target_img] + [_rgb(im, m) for im, m in zip(gt_views, gt_valid)]
    gt_tiles.append(_rgb(gt_mean, gt_valid.any(axis=0)))
    masks = []
    for valid_v, known_v, visible_v in zip(gt_valid, known, visible):
        status = np.full((h, w, 3), OUTSIDE, dtype=np.uint8)
        status[valid_v] = UNKNOWN
        status[valid_v & known_v] = FAILED
        status[valid_v & known_v & visible_v] = PASSED
        masks.append(Image.fromarray(status))
    visible_img = (_rgb(visible_mean, (gt_valid & known & visible).any(axis=0))
                   if visible_mean is not None else None)
    columns = ["Target", "A", "B", "C", "RGB mean"]
    for i, (line, box) in enumerate(zip(lines, boxes)):
        section_y = first_section_y + i * section_h
        draw.text((margin, section_y), f"Segment {i + 1}", font=normal, fill=INK)
        for col, label in enumerate(columns):
            x = margin + label_w + col * (tile_w + gutter)
            draw.text((x, section_y + 22), label, font=small, fill=INK)
        traced = target_img.copy()
        ImageDraw.Draw(traced).line(line, fill=TRACE[i % len(TRACE)], width=1)
        status_tiles = [traced, *masks, visible_img]
        for row, (label, tiles) in enumerate([("Pred. height", pred_tiles),
                                              ("GT height", gt_tiles), ("GT depth test", status_tiles)]):
            y = section_y + 47 + row * row_h
            draw.text((margin, y + 3), label, font=small, fill=INK)
            for col, image in enumerate(tiles):
                if image is None:
                    continue
                x = margin + label_w + col * (tile_w + gutter)
                tile = image.crop(box).resize((tile_w, tile_h), Image.Resampling.NEAREST)
                canvas.paste(tile, (x, y))
                if row == 2 and col == 4:
                    draw.text((x + 4, y + 2), "Passing views only", font=small, fill="white",
                              stroke_width=1, stroke_fill=OUTSIDE)
    canvas.save(Path(path))
