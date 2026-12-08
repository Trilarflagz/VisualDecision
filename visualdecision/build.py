"""Rebuild one version from its source item and resolved recipe.

Production used Pillow 12.3.0 and NumPy 2.5.4. Exact PNG replay uses Python's
stdlib linked to classic zlib and separately rounded float32 blends.
"""

import hashlib
import io
import json
import math
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFile, ImageFilter, ImageOps, PngImagePlugin

from .choices import bind_choices
from .plotqa import render_plotqa


def encode_png(image):
    """Encode Pillow's filtered scanlines using classic zlib settings."""
    filtered = io.BytesIO()
    image.save(filtered, "PNG", compress_level=0, optimize=False)
    png = filtered.getvalue()
    # Replace only the consecutive IDAT chunks. Keep the ancillary chunks and their order.
    pos = 8
    while png[pos + 4:pos + 8] != b"IDAT":
        pos += 12 + int.from_bytes(png[pos:pos + 4], "big")
    result = io.BytesIO()
    result.write(png[:pos])
    blocks = []
    while png[pos + 4:pos + 8] == b"IDAT":
        length = int.from_bytes(png[pos:pos + 4], "big")
        blocks.append(png[pos + 8:pos + 8 + length])
        pos += 12 + length
    encoder = zlib.compressobj(6, zlib.DEFLATED, 15, 9, zlib.Z_FILTERED)
    stream = encoder.compress(zlib.decompress(b"".join(blocks))) + encoder.flush()
    block_size = max(ImageFile.MAXBLOCK, image.width * 4)
    for offset in range(0, len(stream), block_size):
        PngImagePlugin.putchunk(result, b"IDAT", stream[offset:offset + block_size])
    result.write(png[pos:])
    return result.getvalue()


def _blend(enhancer, factor):
    # Pillow's release build rounded the multiply before the add. ARM builds may fuse them.
    start = np.asarray(enhancer.degenerate, dtype=np.float32)
    difference = np.asarray(enhancer.image, dtype=np.float32) - start
    pixels = start + np.float32(factor) * difference
    result = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    result.info.update(enhancer.degenerate.info)
    return result


def _noise(image, recipe, source_bytes):
    # Production used the native case ID before package case IDs were assigned.
    parts = [recipe["generation_seed"], recipe["native_case_id"], recipe["recipe_id"],
             hashlib.sha256(source_bytes).hexdigest()]
    digest = hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode())
    rng = np.random.Generator(np.random.PCG64(int(digest.hexdigest()[:16], 16)))
    pixels = np.asarray(image)
    bands = pixels[..., :3] if image.mode == "RGBA" else pixels
    delta = rng.normal(0.0, recipe["parameters"]["sigma"], size=bands.shape)
    noisy = np.clip(np.rint(bands + delta), 0, 255).astype(np.uint8)
    if image.mode == "RGBA":
        noisy = np.concatenate([noisy, pixels[..., 3:]], axis=2)
    return Image.fromarray(noisy)


def _white_composite(image):
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


def crop_box(evidence, size, margin):
    """Expand the non-context evidence envelope and round outward to whole source pixels."""
    points = []
    for region in evidence:
        if (region.get("kind") == "full_image_context" or region.get("component") == "figure_context"
                or region.get("source_ref", "").endswith("/general_figure_info/figure_info/bbox")):
            continue
        for key in ("box", "bbox", "bounds"):
            if box := region.get(key):
                points.extend((box[:2], box[2:]))
        for key in ("polygon", "points"):
            points.extend(region.get(key) or [])
    xs, ys = zip(*points)
    extra = max(max(xs) - min(xs), max(ys) - min(ys)) * margin
    return (max(0, math.floor(min(xs) - extra)), max(0, math.floor(min(ys) - extra)),
            min(size[0], math.ceil(max(xs) + extra)), min(size[1], math.ceil(max(ys) + extra)))


def _raster(image, recipe, base, source_bytes):
    op, params = recipe["operation"], recipe["parameters"]
    width, height = image.size
    if op in ("pad", "translate"):
        fraction = params["fraction"] if op == "pad" else params["canvas_fraction"]
        x, y = max(1, round(width * fraction)), max(1, round(height * fraction))
        if op == "pad":
            return ImageOps.expand(image, border=(x, y), fill="white")
        canvas = Image.new(image.mode, (width + 2 * x, height + 2 * y), "white")
        canvas.paste(image, (x + round(width * params["offset_x_fraction"]),
                             y + round(height * params["offset_y_fraction"])))
        return canvas
    if op in ("scale", "resolution"):
        size = tuple(max(1, round(n * params["factor"])) for n in image.size)
        scaled = image.resize(size, Image.Resampling.LANCZOS)
        return scaled.resize(image.size, Image.Resampling.LANCZOS) if op == "resolution" else scaled
    if op == "rotate":
        return image.rotate(params["angle"], Image.Resampling.BICUBIC, expand=True, fillcolor="white")
    if op == "crop":
        return image.crop(crop_box(base["evidence"], image.size, params["margin"]))
    if op == "brightness":
        return ImageEnhance.Brightness(image).enhance(params["factor"])
    if op == "contrast":
        return _blend(ImageEnhance.Contrast(image), params["factor"])
    if op == "saturation":
        return _blend(ImageEnhance.Color(image), params["factor"])
    if op == "blur":
        return image.filter(ImageFilter.GaussianBlur(params["radius"]))
    if op == "gamma":
        lut = [round(255 * (v / 255) ** params["gamma"]) for v in range(256)]
        bands = {"L": lut, "RGB": lut * 3, "RGBA": lut * 3 + list(range(256))}
        return image.point(bands[image.mode])
    if op == "noise":
        return _noise(image, recipe, source_bytes)
    if op == "alpha_composite_white_png":
        return _white_composite(image)
    if op == "jpeg":
        rule = recipe["rule_id"]
        if rule == "jpeg_composite_white_v1":
            return _white_composite(image)
        if rule == "jpeg_alpha_drop_opaque_v1":
            return image.convert("RGB")
        return image
    raise ValueError(f"Unknown raster operation {op}")


def build_version(base, recipe):
    """Return encoded image bytes and a closed-choice version row for one resolved recipe."""
    path = Path(base["image_path"])
    data = path.read_bytes()
    operation = recipe["operation"]
    if operation in ("identity", "language_proposal", "choice_reorder"):
        suffix = path.suffix
    else:
        with Image.open(io.BytesIO(data)) as image:
            if operation.startswith("plotqa_"):
                output = render_plotqa(base["source_metadata"]["chart_annotation"], image.size, recipe["parameters"])
            else:
                output = _raster(image, recipe, base, data)
            if operation == "jpeg":
                buffer = io.BytesIO()
                output.save(buffer, "JPEG", quality=recipe["parameters"]["quality"],
                            subsampling=0, optimize=False, progressive=False)
                data = buffer.getvalue()
                suffix = ".jpg"
            else:
                data = encode_png(output)
                suffix = ".png"

    choices, accepted = bind_choices(base, recipe)
    row = {k: recipe[k] for k in ("case_id", "native_case_id", "native_case_group", "variant_id",
                                   "base_variant_id", "parent_variant_id", "variant_axis", "operation")}
    row.update({k: recipe[k] for k in ("parameters", "strength", "transform_family", "paired_control_variant_id",
                                        "renderer_control_variant_id") if k in recipe})
    row.update(dataset=recipe["source"],
               question=recipe["question"] if operation == "language_proposal" else base["question"],
               choices=choices, reference_answers=accepted, gold_choice_id=accepted[0],
               images=[{"path": f"images/{recipe['variant_id']}{suffix}"}])
    return data, row
