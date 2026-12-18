"""Side-by-side RGB crops from the window and center-only matching experiments."""
from PIL import Image, ImageDraw

from tools.roof_projection_panels import BACKGROUND, INK, TRACE, _crop_box, _font, _rgb


def save_window_panel(path, sid, lines, images):
    """Render identical native-pixel crops for all methods, marking only the overview."""
    columns = [('target', 'Target'), ('guided_window', 'Guided  |  3x3'),
               ('guided_center', 'Guided  |  center'), ('final_window', 'Final  |  3x3'),
               ('final_center', 'Final  |  center')]
    frames = [_rgb(images[key]) for key, _ in columns]
    width, height = frames[0].size
    if any(frame.size != (width, height) for frame in frames):
        raise ValueError('RGB comparisons must share target coordinates and dimensions')
    crop_w, crop_h = min(46, width), min(36, height)
    boxes = [_crop_box(line, width, height, crop_w, crop_h) for line in lines]
    zoom = 4
    tile_w, tile_h = crop_w * zoom, crop_h * zoom
    gap, margin = 10, 20
    tile_x = [margin + col * (tile_w + gap) for col in range(len(columns))]
    overview_size = (width * 2, height * 2)
    columns_y = 54 + overview_size[1] + 20
    first_row = columns_y + 28
    row_h = 28 + tile_h + 14
    canvas = Image.new('RGB', (tile_x[-1] + tile_w + margin,
                               first_row + len(boxes) * row_h + margin), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    normal, title = _font(17), _font(23)
    draw.text((margin, 13), f'{sid}   |   Matching window at the roof edge', font=title, fill=INK)
    overview = frames[0].resize(overview_size, Image.Resampling.NEAREST)
    trace = ImageDraw.Draw(overview)
    for i, (line, (l, t, r, b)) in enumerate(zip(lines, boxes)):
        color = TRACE[i % len(TRACE)]
        trace.line(tuple(2*v for v in line), fill=color, width=2)
        trace.rectangle((2*l, 2*t, 2*r-1, 2*b-1), outline=color, width=2)
    canvas.paste(overview, (margin, 54))
    legend_x = margin + overview_size[0] + 22
    draw.text((legend_x, 72), f'Target overview  |  {width} x {height} pixels', font=normal, fill=INK)
    draw.text((legend_x, 101), 'Boxes locate the crops below. Lines mark traced roof edges.',
              font=normal, fill=INK)
    draw.text((legend_x, 130), 'Crops enlarged 4x by nearest-neighbor sampling.', font=normal, fill=INK)
    for x, (_, label) in zip(tile_x, columns):
        draw.text((x, columns_y), label, font=normal, fill=INK)
    for i, box in enumerate(boxes):
        y = first_row + i * row_h
        draw.rectangle((margin, y+5, margin+12, y+17), fill=TRACE[i % len(TRACE)])
        draw.text((margin+20, y), f'Roof segment {i+1}', font=normal, fill=INK)
        for x, frame in zip(tile_x, frames):
            crop = frame.crop(box).resize((tile_w, tile_h), Image.Resampling.NEAREST)
            canvas.paste(crop, (x, y+26))
    canvas.save(path)
