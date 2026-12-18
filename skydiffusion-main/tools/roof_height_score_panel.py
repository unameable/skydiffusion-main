"""Draw examples of guided height distributions on the native matching grid."""
import numpy as np
from PIL import Image, ImageDraw

from tools.roof_projection_panels import BACKGROUND, INK, TRACE, _font


MARKERS = [('GT', '#087963'), ('Mean', '#bc590d'), ('Selected', '#9046a0')]
CURVE = '#295397'


def save_height_panel(path, sid, target, lines, band, gt_valid, gt, values, probs,
                      mean, selected, changed, eligible=None):
    """Save illustrative posterior traces. Point selection may use GT for display."""
    h, w = target.shape[:2]
    lh, lw = gt.shape
    values = np.asarray(values)
    probs = np.asarray(probs)
    active = np.ones_like(probs, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    valid = band.astype(bool) & gt_valid.astype(bool) & active.any(axis=0) & np.isfinite(gt)
    peak_bin = np.argmax(np.where(active, probs, -np.inf), axis=0)
    near = np.abs(values[peak_bin] - gt) <= values[1] - values[0]
    error = np.abs(mean - gt)
    # Within each group choose the largest mean-height error. Display a location only once.
    groups = [('Rule activated', changed), ('Peak within one bin of GT', near),
              ('Peak more than one bin from GT', ~near)]
    examples = []
    available = valid.copy()
    for name, group in groups:
        candidates = available & group
        if candidates.any():
            y, x = np.unravel_index(np.argmax(np.where(candidates, error, -np.inf)), error.shape)
            examples.append((name, y, x))
            available[y, x] = False

    width, section_height = 910, 172
    start_y = 274
    canvas = Image.new('RGB', (width, start_y + section_height * len(examples) + 12), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    title, normal, small = _font(23), _font(17), _font(14)
    draw.text((18, 12), sid + '  |  Roof height probabilities', font=title, fill=INK)
    overview_w, overview_h = 384, 192
    rgb = target if target.dtype == np.uint8 else np.rint(np.clip(target, 0, 1)*255).astype(np.uint8)
    overview = Image.fromarray(rgb).resize((overview_w, overview_h), Image.Resampling.NEAREST)
    over = ImageDraw.Draw(overview)
    for i, line in enumerate(lines):
        x0, y0, x1, y1 = line
        over.line(((x0+.5)*overview_w/w, (y0+.5)*overview_h/h,
                   (x1+.5)*overview_w/w, (y1+.5)*overview_h/h), fill=TRACE[i % len(TRACE)], width=1)
    for i, (_, y, x) in enumerate(examples, 1):
        u, v = (x+.5)*overview_w/lw, (y+.5)*overview_h/lh
        over.ellipse((u-4, v-4, u+4, v+4), fill='white', outline=CURVE, width=2)
        over.text((min(overview_w-15, u+5), max(0, v-16)), str(i), font=small,
                  fill='white', stroke_width=1, stroke_fill='black')
    canvas.paste(overview, (18, 56))
    draw.text((422, 56), 'Reading the curves', font=normal, fill=INK)
    notes = ['Each number marks one roof-band grid cell.',
             'From each group, the example with the largest absolute',
             'mean-height error is shown, skipping previous selections.',
             'The peak is the eligible bin with the highest probability.',
             'Each graph scales its vertical axis to its own peak.',
             'GT is used here for diagnosis and point selection.']
    for i, note in enumerate(notes):
        draw.text((422, 84 + i*23), note, font=small, fill=INK)
    if not examples:
        draw.text((20, 253), 'No supported roof-band cell has a valid target height.', font=small, fill=INK)
    for i, (group, y, x) in enumerate(examples):
        top = start_y + section_height*i
        draw.text((18, top), f'{i+1}. {group}    |    grid (x, y) = ({x}, {y})', font=normal, fill=INK)
        left, right, baseline, chart_top = 58, 600, top+133, top+38
        trace = np.where(active[:, y, x], probs[:, y, x], 0)
        peak = float(trace.max())
        limits = (min(float(values[0]), float(gt[y,x])), max(float(values[-1]), float(gt[y,x])))
        def xcoord(z):
            return left + (right-left)*(float(z)-limits[0])/(limits[1]-limits[0])
        def ycoord(p):
            return baseline - (baseline-chart_top)*float(p)/max(peak, 1.e-12)
        draw.line((left, chart_top, left, baseline, right, baseline), fill='#bbc4ce')
        draw.text((8, chart_top-6), f'{peak:.2f}', font=small, fill=INK)
        draw.text((34, baseline-12), '0', font=small, fill=INK)
        draw.text((left, baseline+4), f'{limits[0]:g}', font=small, fill=INK)
        draw.text(((left+right)//2-35, baseline+4), 'World height', font=small, fill=INK)
        draw.text((right-26, baseline+4), f'{limits[1]:g}', font=small, fill=INK)
        draw.line([(xcoord(z), ycoord(p)) for z, p in zip(values, trace)], fill=CURVE, width=2)
        k = int(peak_bin[y, x])
        px, py = xcoord(values[k]), ycoord(trace[k])
        draw.ellipse((px-3, py-3, px+3, py+3), fill=CURVE)
        draw.text((633, chart_top-3), f'Peak    {values[k]:.1f}', font=normal, fill=CURVE)
        for j, ((label, color), z) in enumerate(zip(MARKERS, (gt[y,x], mean[y,x], selected[y,x]))):
            px = xcoord(z)
            # Separate lanes keep coincident choices visible.
            y0 = chart_top + 6 + 25*j
            draw.line((px, y0, px, y0+22), fill=color, width=3)
            draw.text((633, chart_top+23*(j+1)-3), f'{label}    {z:.1f}', font=normal, fill=color)
    canvas.save(path)
