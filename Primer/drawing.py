"""Draw colored corner marks and silhouette-clipped hatching on the first frame."""
from __future__ import annotations

import io
import math
from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np
import resvg_py
from PIL import Image, ImageDraw

W, H = 832, 480
ARMS = ("primer",)
cv2.setNumThreads(1)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def fraction(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 1


def pixel_box(bbox):
    require(isinstance(bbox, list) and len(bbox) == 4 and all(map(fraction, bbox)),
            "bbox needs four normalized numbers in [0,1]")
    l, t, r, b = [round(x * dim) for x, dim in zip(bbox, (W, H, W, H))]
    require(r - l >= 3 and b - t >= 3, "box has negative or tiny extent (<3 pixels)")
    return l, t, r, b


def rgb(value):
    require(isinstance(value, list) and len(value) == 3 and
            all(type(i) is int and 0 <= i <= 255 for i in value), "rgb needs three integer channels 0..255")
    return tuple(value)


def evidence(obj, prompt):
    quote = obj.get("prompt_evidence")
    require(isinstance(quote, str) and quote.strip() and quote in prompt,
            "prompt_evidence must be an exact contiguous quote")


def validate(boxes, prompt):
    require(isinstance(boxes, list) and len(boxes) <= 22, "expected a list of up to 22 boxes")
    names = set()
    groups = 0
    for obj in boxes:
        require(isinstance(obj, dict), "expected a box object")
        id_ = obj.get("id")
        require(isinstance(id_, str) and id_.strip() and id_ not in names, "expected unique nonempty id")
        names.add(id_)
        require(isinstance(obj.get("description"), str) and obj["description"].strip(), "missing description")
        require(type(obj.get("group", False)) is bool, "group must be a boolean")
        groups += int(obj.get("group", False))
        require(obj.get("shape", "rectangle") in ("ellipse", "rectangle"), "unsupported shape")
        pixel_box(obj.get("bbox"))
        rgb(obj.get("rgb"))
        evidence(obj, prompt)
        textures = obj.get("textures", [])
        require(isinstance(textures, list), "textures must be a list")
        for tex in textures:
            require(isinstance(tex, dict), "expected a texture object")
            evidence(tex, prompt)
            require(tex.get("axis") in ("horizontal", "vertical", "long", "short"), "unknown texture axis")
            cols = tex.get("colors")
            require(isinstance(cols, list), "colors must be a list")
            for color in cols:
                rgb(color)
            if tex.get("kind") == "band":
                require(len(cols) == 1 and fraction(tex.get("start")) and fraction(tex.get("end"))
                        and tex["start"] < tex["end"], "band requires one color and 0 <= start < end <= 1")
            elif tex.get("kind") == "alternating":
                require(2 <= len(cols) <= 4 and type(tex.get("segments")) is int
                        and tex["segments"] >= 2, "alternating requires 2 to 4 colors and a segment count")
            else:
                raise ValueError("unknown texture kind")
    require(groups <= 6 and len(names) - groups <= 16, "at most 6 groups and 16 individuals")


def silhouette(frame, bounds, shape, settings):
    """GrabCut uses only the original RGB image and the selected box."""
    l, t, r, b = bounds
    x, y = max(0, l - 18), max(0, t - 18)
    patch = frame[y:min(H, b + 18), x:min(W, r + 18)].copy()
    mask = np.zeros(patch.shape[:2], np.uint8)
    try:
        cv2.grabCut(patch, mask, (l - x, t - y, r - l, b - t), None, None,
                    settings["grabcut_iterations"], cv2.GC_INIT_WITH_RECT)
    except cv2.error as exc:
        raise ValueError("segmentation failed") from exc
    fg = (mask[t-y:b-y, l-x:r-x] & 1).astype(bool)
    if shape == "ellipse":
        yy, xx = np.indices(fg.shape)
        fg &= ((xx + 0.5) * 2 / (r - l) - 1) ** 2 + ((yy + 0.5) * 2 / (b - t) - 1) ** 2 <= 1
    require(fg.any(), "empty GrabCut silhouette")
    return fg


def position(ys, xs, axis):
    """Progress across the silhouette. PCA sign chosen toward right or down."""
    if axis in ("horizontal", "vertical"):
        vals = (xs if axis == "horizontal" else ys).astype(float)
    else:
        xy = np.column_stack([xs, ys]).astype(float)
        xy -= xy.mean(axis=0)
        unit = np.linalg.eigh(xy.T @ xy)[1][:, 1 if axis == "long" else 0]
        if unit[np.argmax(np.abs(unit))] < 0:
            unit *= -1
        vals = xy @ unit
    return (vals - vals.min() + .5) / (np.ptp(vals) + 1)


def hatches(fg, box, s):
    """Sparse diagonal dashes clipped to the inferred foreground only."""
    ys, xs = np.nonzero(fg)
    colors = np.tile(np.asarray(box["rgb"], dtype=np.uint8), (len(xs), 1))
    for tex in box.get("textures", []):
        pos = position(ys, xs, tex["axis"])
        if tex["kind"] == "band":
            colors[(pos >= tex["start"]) & (pos < tex["end"])] = tex["colors"][0]
        else:
            pattern = np.asarray(tex["colors"], dtype=np.uint8)
            colors[:] = pattern[(pos * tex["segments"]).astype(int) % len(pattern)]
    ink = (((xs + ys) % s["line_period"]) < s["dash_width"]) & (
        ((xs - ys) % s["dash_period"]) < s["dash_length"])
    require(ink.any(), "no dash fits the segmented object")
    return ys[ink], xs[ink], colors[ink]


def corners(bounds, busy, s):
    l, t, r, b = bounds
    leg = np.clip(round(min(r - l, b - t) * s["leg_fraction"]), s["leg_min"], s["leg_max"])
    stroke, gap = s["stroke"], s["gap"]
    candidates = []
    for x, dx in ((l - gap - 1, 1), (r + gap, -1)):
        for y, dy in ((t - gap - 1, 1), (b + gap, -1)):
            ys, xs = np.indices((leg, leg))
            take = (xs < stroke) | (ys < stroke)
            xx, yy = x + dx * xs[take], y + dy * ys[take]
            if xx.min() < 0 or xx.max() >= W or yy.min() < 0 or yy.max() >= H:
                continue
            if busy[yy, xx].any():
                continue
            candidates.append((yy, xx))
    require(len(candidates) >= 2, "fewer than two clean corners")
    return candidates


def svg_layer(colors, opacity):
    """Encode horizontal runs of the exact masks as SVG subpaths. No raw model SVG."""
    path = {}
    for y in np.flatnonzero(colors[:, :, 3].any(axis=1)):
        row = colors[y]
        starts = np.r_[0, 1 + np.flatnonzero((row[1:] != row[:-1]).any(axis=1)), W]
        for x, end in zip(starts, starts[1:]):
            if row[x, 3]:
                color = '#%02x%02x%02x' % tuple(row[x, :3])
                path.setdefault(color, []).append(f"M{x} {y}h{end-x}v1h{x-end}z")
    return ''.join(f'<path fill="{color}" fill-opacity="{opacity}" d="{"".join(parts)}"/>'
                   for color, parts in path.items())


def composite(image, svg):
    raw = resvg_py.svg_to_bytes(svg_string=svg, skip_system_fonts=True)
    overlay = Image.open(io.BytesIO(raw)).convert("RGBA")
    blended = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    return blended, np.asarray(overlay.getchannel("A")) != 0


@dataclass
class Drawing:
    svg: dict
    report: dict
    diagnostic: Image.Image
    actual: Image.Image


def draw(image, boxes, prompt, s):
    validate(boxes, prompt)
    pixels = np.asarray(image.convert("RGB"))
    require(pixels.shape == (H, W, 3), "unexpected draft dimensions")
    marks = np.zeros((H, W, 4), np.uint8)
    hatch = np.zeros_like(marks)
    accepted, skipped = [], []
    diagnostic = image.copy()
    pen = ImageDraw.Draw(diagnostic)
    for obj in boxes:
        bounds = pixel_box(obj["bbox"])
        l, t, r, b = bounds
        pen.rectangle((l, t, r - 1, b - 1), outline=rgb(obj["rgb"]), width=2)
        try:
            used = cv2.dilate(marks[:, :, 3] | hatch[:, :, 3], np.ones((3, 3), np.uint8)) != 0
            clean = corners(bounds, used, s)
            fg = silhouette(pixels, bounds, obj.get("shape", "rectangle"), s)
            ys, xs, colors = hatches(fg, obj, s)
            select = ~used[t + ys, l + xs]
            require(select.any(), "all hatch pixels collide with earlier cues")
        except ValueError as exc:
            skipped.append({"id": obj["id"], "reason": str(exc)})
            continue
        hatch[t + ys[select], l + xs[select], :3] = colors[select]
        hatch[t + ys[select], l + xs[select], 3] = 255
        for yy, xx in clean:
            marks[yy, xx] = [*obj["rgb"], 255]
        accepted.append(dict(id=obj["id"], extent=bounds, corners=len(clean),
                             silhouette_pixels=int(fg.sum()), hatch_pixels=int(select.sum())))
    hatch_layer = svg_layer(hatch, s["hatch_opacity"])
    corner_layer = svg_layer(marks, s["marker_opacity"])
    svg = {"primer": f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">'
                     f'{corner_layer}{hatch_layer}</svg>'}
    actual, _ = composite(image, svg["primer"])
    return Drawing(svg, dict(accepted=accepted, skipped=skipped), diagnostic, actual)
