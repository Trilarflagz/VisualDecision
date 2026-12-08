"""Reconstruct PlotQA bar charts from the native layout and redraw one style factor."""

import math

from PIL import Image, ImageDraw, ImageFont


PALETTES = {
    "plotqa-palette-a-v1": ("#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"),
    "plotqa-palette-b-v1": ("#E41A1C", "#377EB8", "#4DAF4A", "#984EA3"),
}
_TEXT = {"title", "x_axis_label", "y_axis_label", "legend_label", "x_axis_major_labels", "y_axis_major_labels"}


def _components(chart):
    layout = chart["general_figure_info"]
    for kind in ("x_gridlines", "y_gridlines"):
        if kind in layout:
            for box, value in zip(layout[kind]["bboxes"], layout[kind]["values"]):
                yield kind, box, value

    title = layout["title"]
    yield "title", title, title["text"]
    for axis in ("x_axis", "y_axis"):
        info = layout[axis]
        yield axis + "_label", info["label"], info["label"]["text"]
        yield axis + "_rule", info["rule"], None
        for kind in ("major_labels", "major_ticks", "minor_ticks"):
            for box, value in zip(info[kind]["bboxes"], info[kind]["values"]):
                yield axis + "_" + kind, box, value
    for model in chart["models"]:
        for box in model["bboxes"]:
            yield "data_mark", box, model["name"]
    for item in layout.get("legend", {}).get("items", []):
        yield "legend_label", item["label"], item["model"]
        yield "legend_preview", item["preview"], item["model"]


def _text_layer(text, box, vertical, scale):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    available = (height, width) if vertical else (width, height)
    for size in range(48, 7, -1):
        font = ImageFont.load_default(size=size)
        x, y, r, b = font.getbbox(text)
        if 0 < r - x <= available[0] and 0 < b - y <= available[1]:
            if scale != 1:
                font = ImageFont.load_default(size=math.floor(size * scale + 0.5))
                x, y, r, b = font.getbbox(text)
            layer = Image.new("RGBA", (r - x, b - y))
            ImageDraw.Draw(layer).text((-x, -y), text, font=font, fill=(0, 0, 0, 255))
            if vertical:
                layer = layer.transpose(Image.Transpose.ROTATE_90)
            offset = (left + (width - layer.width) // 2, top + (height - layer.height) // 2)
            return layer, offset
    raise ValueError("Text cannot fit its annotation box at size 8.")


def render_plotqa(annotation, size, parameters):
    """Draw the matched control (empty parameters) or one structured style level as an RGB image."""
    grid_width = parameters.get("grid_width", 1)
    font_scale = parameters.get("font_size_scale", 1)
    bar_scale = parameters.get("bar_width_scale", 1)
    models = annotation["models"]
    colors = {m["name"]: m["colors"] for m in models}
    if "palette_id" in parameters:
        palette = PALETTES[parameters["palette_id"]]
        colors = {m["name"]: palette[i] for i, m in enumerate(models)}

    axis = 1 if annotation["type"] == "hbar_categorical" else 0
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    seen = set()
    for component, bounds, meaning in _components(annotation):
        while "bbox" in bounds:
            bounds = bounds["bbox"]
        x, y = bounds["x"], bounds["y"]
        r, b = x + bounds["w"], y + bounds["h"]
        # Repeated native tick labels must only composite their antialiased edges once.
        key = (component, x, y, r, b, meaning)
        if key in seen:
            continue
        seen.add(key)
        cx, cy = round((x + r) / 2), round((y + b) / 2)
        pixels = [math.ceil(x), math.ceil(y), math.floor(r), math.floor(b)]
        if component.endswith("gridlines"):
            if component == "x_gridlines":
                pixels[0] = cx - grid_width // 2
                pixels[2] = pixels[0] + grid_width
            else:
                pixels[1] = cy - grid_width // 2
                pixels[3] = pixels[1] + grid_width
            draw.rectangle((*pixels[:2], pixels[2] - 1, pixels[3] - 1), fill=(192, 192, 192))
        elif component in _TEXT:
            layer, xy = _text_layer(str(meaning), pixels, component == "y_axis_label", font_scale)
            image.paste(layer, xy, layer)
        elif component in {"data_mark", "legend_preview"}:
            if component == "data_mark" and bar_scale != 1:
                low, high = (y, b) if axis == 1 else (x, r)
                center, half = (low + high) / 2, (high - low) * bar_scale / 2
                pixels[axis], pixels[axis + 2] = math.ceil(center - half), math.floor(center + half)
            draw.rectangle((*pixels[:2], pixels[2] - 1, pixels[3] - 1), fill=colors[meaning])
        else:
            vertical = component == "y_axis_rule" or component.startswith("x_axis_") and component != "x_axis_rule"
            draw.line((cx, y, cx, b - 1) if vertical else (x, cy, r - 1, cy), fill="black", width=1)
    return image
