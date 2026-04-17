#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import difflib
import html
import json
import math
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

try:
    import pytesseract  # type: ignore
except ImportError:
    pytesseract = None


SEVERITY_RANK = {"P0": 3, "P1": 2, "P2": 1}
PROPERTY_ORDER = {
    "text": 0,
    "image": 1,
    "data": 2,
    "padding": 3,
    "position": 4,
    "size": 5,
    "font-size": 6,
    "font-weight": 7,
    "line-height": 8,
    "letter-spacing": 9,
    "color": 10,
    "background-color": 11,
    "border-color": 12,
    "border-radius": 13,
    "box-shadow": 14,
    "gap": 15,
    "pixel-diff": 16,
    "missing-element": 17,
    "unexpected-element": 18,
}
STYLE_ALIASES = {
    "fontSize": "font-size",
    "font-size": "font-size",
    "fontWeight": "font-weight",
    "font-weight": "font-weight",
    "lineHeight": "line-height",
    "line-height": "line-height",
    "letterSpacing": "letter-spacing",
    "letter-spacing": "letter-spacing",
    "color": "color",
    "fill": "background-color",
    "background": "background-color",
    "backgroundColor": "background-color",
    "background-color": "background-color",
    "borderColor": "border-color",
    "border-color": "border-color",
    "borderRadius": "border-radius",
    "border-radius": "border-radius",
    "boxShadow": "box-shadow",
    "box-shadow": "box-shadow",
    "padding": "padding",
    "paddingTop": "padding-top",
    "paddingRight": "padding-right",
    "paddingBottom": "padding-bottom",
    "paddingLeft": "padding-left",
    "padding-top": "padding-top",
    "padding-right": "padding-right",
    "padding-bottom": "padding-bottom",
    "padding-left": "padding-left",
    "gap": "gap",
    "rowGap": "row-gap",
    "columnGap": "column-gap",
    "row-gap": "row-gap",
    "column-gap": "column-gap",
    "shadow": "box-shadow",
}
PX_STYLE_KEYS = {
    "font-size",
    "line-height",
    "letter-spacing",
    "border-radius",
    "padding",
    "padding-top",
    "padding-right",
    "padding-bottom",
    "padding-left",
    "gap",
    "row-gap",
    "column-gap",
}
COLOR_STYLE_KEYS = {"color", "background-color", "border-color"}
FONT_WEIGHT_MAP = {
    "normal": "400",
    "regular": "400",
    "medium": "500",
    "semibold": "600",
    "bold": "700",
    "heavy": "800",
}
SYSTEM_UI_BANDS = {
    "ios": {"top": 20, "bottom": 5},
    "android": {"top": 24, "bottom": 48},
}
FONT_CANDIDATES = {
    "regular": [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "DejaVuSans.ttf",
    ],
    "bold": [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ],
}


@dataclass(frozen=True)
class NormalizedNode:
    id: str
    name: str
    kind: str
    text: str
    data_ui: str | None
    selector: str | None
    tag: str | None
    role: str | None
    bbox: tuple[int, int, int, int]
    styles: dict[str, str]
    parent_id: str | None
    depth: int
    hierarchy: tuple[str, ...]
    image_ref: str | None
    data_ref: str | None

    @property
    def label(self) -> str:
        return self.name or self.text or self.data_ui or self.selector or self.id

    @property
    def is_text_like(self) -> bool:
        return self.kind.upper() == "TEXT" or bool(self.text)


@dataclass
class MappingRecord:
    mapping_id: str
    figma_node_id: str
    page_node_id: str | None
    status: str
    strategy: str
    confidence: float
    reason: str
    figma_label: str
    page_label: str | None


@dataclass
class IssueRecord:
    id: str
    severity: str
    category: str
    property: str
    title: str
    summary: str
    bbox: dict[str, int]
    expected: str
    actual: str
    delta: str
    mapping_id: str | None
    confidence: float
    css_suggestion: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Figma/design intent against an implementation and generate a pixel-perfect UI acceptance report."
    )
    parser.add_argument("--design", help="Absolute path to the reference design image.")
    parser.add_argument("--actual", help="Absolute path to the implementation screenshot.")
    parser.add_argument("--figma-snapshot-json", help="Normalized Figma snapshot JSON with nodes, tokens, and screenshot path.")
    parser.add_argument("--page-snapshot-json", help="Normalized page snapshot JSON with DOM nodes, computed styles, and screenshot path.")
    parser.add_argument("--output", required=True, help="Directory where the report artifacts will be written.")
    parser.add_argument("--label", default="check-ui acceptance", help="Optional label shown in the report header.")
    parser.add_argument("--color-tolerance", type=float, default=18.0, help="Delta threshold in Lab space.")
    parser.add_argument("--min-region-area", type=int, default=72, help="Suppress diff regions smaller than this.")
    parser.add_argument("--max-side", type=int, default=1800, help="Scale large images down before alignment.")
    parser.add_argument(
        "--pxcompare-json",
        help="Optional path to a pxcompare JSON report. Region boxes are merged into the diff mask and issue ranking.",
    )
    parser.add_argument(
        "--ignore-system-ui",
        choices=("auto", "on", "off"),
        default="auto",
        help="Ignore mobile system UI such as status bars and home/gesture indicators.",
    )
    parser.add_argument(
        "--platform",
        choices=("desktop", "ios", "android"),
        default="desktop",
        help="Target platform used for system UI ignore rules. Mobile compares should pass ios or android explicitly.",
    )
    parser.add_argument(
        "--dpr",
        choices=("1", "2", "3", "auto"),
        default="auto",
        help="Input device pixel ratio. Auto checks metadata or filename hints, otherwise falls back to 1.",
    )
    parser.add_argument(
        "--ocr",
        choices=("auto", "force", "off"),
        default="auto",
        help="Use OCR when Tesseract is available, require it, or disable it entirely.",
    )
    parser.add_argument("--ocr-lang", default="eng", help="OCR language code passed to Tesseract.")
    parser.add_argument("--skip-align", action="store_true", help="Skip feature alignment and only resize the implementation.")
    return parser.parse_args()


def load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_path(raw: str | None, base: Path | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute() and base is not None:
        path = (base / path).resolve()
    return path.expanduser().resolve()


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    alpha = None
    if image.shape[2] == 4:
        alpha = image[:, :, 3].copy()
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image, alpha


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Could not encode image: {path}")
    path.write_bytes(encoded.tobytes())


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def clamp_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def crop_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = clamp_box(box, image.shape[1], image.shape[0])
    return image[y : y + h, x : x + w]


def union_box(boxes: Iterable[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    boxes = list(boxes)
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[0] + box[2] for box in boxes)
    y1 = max(box[1] + box[3] for box in boxes)
    return x0, y0, x1 - x0, y1 - y0


def bbox_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = float((x1 - x0) * (y1 - y0))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union else 0.0


def bbox_similarity(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    iou = bbox_iou(a, b)
    center_distance = math.dist(bbox_center(a), bbox_center(b))
    diagonal = max(math.hypot(a[2], a[3]), 1.0)
    center_score = max(0.0, 1.0 - center_distance / max(40.0, diagonal))
    area_ratio = min(a[2] * a[3], b[2] * b[3]) / max(a[2] * a[3], b[2] * b[3], 1)
    return iou * 0.55 + center_score * 0.25 + area_ratio * 0.20


def scale_bbox(box: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return (
        int(round(x * scale)),
        int(round(y * scale)),
        max(1, int(round(w * scale))),
        max(1, int(round(h * scale))),
    )


def transform_bbox(box: tuple[int, int, int, int], matrix: np.ndarray) -> tuple[int, int, int, int]:
    points = np.array(
        [
            [box[0], box[1]],
            [box[0] + box[2], box[1]],
            [box[0], box[1] + box[3]],
            [box[0] + box[2], box[1] + box[3]],
        ],
        dtype=np.float32,
    )
    transformed = cv2.transform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    x0 = int(round(float(np.min(transformed[:, 0]))))
    y0 = int(round(float(np.min(transformed[:, 1]))))
    x1 = int(round(float(np.max(transformed[:, 0]))))
    y1 = int(round(float(np.max(transformed[:, 1]))))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def normalize_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip()


def slugify(value: str, default: str = "node") -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned or default


def normalize_color(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        if {"r", "g", "b"}.issubset(value):
            red = int(round(float(value["r"]) * 255 if float(value["r"]) <= 1 else float(value["r"])))
            green = int(round(float(value["g"]) * 255 if float(value["g"]) <= 1 else float(value["g"])))
            blue = int(round(float(value["b"]) * 255 if float(value["b"]) <= 1 else float(value["b"])))
            alpha = float(value.get("a", 1.0))
            if alpha < 1.0:
                return f"rgba({red}, {green}, {blue}, {round(alpha, 3)})"
            return f"#{red:02X}{green:02X}{blue:02X}"
        if "hex" in value:
            return str(value["hex"]).upper()
    if isinstance(value, (list, tuple)) and len(value) in {3, 4}:
        red, green, blue = [int(round(float(channel))) for channel in value[:3]]
        if len(value) == 4 and float(value[3]) < 1.0:
            return f"rgba({red}, {green}, {blue}, {round(float(value[3]), 3)})"
        return f"#{red:02X}{green:02X}{blue:02X}"
    text = str(value).strip()
    if not text:
        return ""
    hex_match = re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})", text)
    if hex_match:
        raw = hex_match.group(1)
        if len(raw) == 3:
            raw = "".join(char * 2 for char in raw)
        if len(raw) == 8:
            return f"#{raw[:6].upper()}"
        return f"#{raw.upper()}"
    rgb_match = re.fullmatch(
        r"rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)",
        text,
    )
    if rgb_match:
        red = int(round(float(rgb_match.group(1))))
        green = int(round(float(rgb_match.group(2))))
        blue = int(round(float(rgb_match.group(3))))
        alpha_raw = rgb_match.group(4)
        if alpha_raw is not None and float(alpha_raw) < 1.0:
            return f"rgba({red}, {green}, {blue}, {round(float(alpha_raw), 3)})"
        return f"#{red:02X}{green:02X}{blue:02X}"
    try:
        red, green, blue = ImageColor.getrgb(text)
        return f"#{red:02X}{green:02X}{blue:02X}"
    except ValueError:
        return text


def color_to_bgr(value: str | None) -> np.ndarray | None:
    text = normalize_color(value)
    if not text:
        return None
    if text.startswith("#") and len(text) == 7:
        red = int(text[1:3], 16)
        green = int(text[3:5], 16)
        blue = int(text[5:7], 16)
        return np.array([blue, green, red], dtype=np.float32)
    rgba_match = re.fullmatch(r"rgba\((\d+), (\d+), (\d+), ([0-9.]+)\)", text)
    if rgba_match:
        red = int(rgba_match.group(1))
        green = int(rgba_match.group(2))
        blue = int(rgba_match.group(3))
        return np.array([blue, green, red], dtype=np.float32)
    return None


def normalize_px(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        if re.fullmatch(r"-?\d+(?:\.\d+)?px", text):
            return text
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            number = float(text)
            return f"{int(number)}px" if number.is_integer() else f"{number:.2f}px"
        return text
    if isinstance(value, (int, float)):
        number = float(value)
        return f"{int(number)}px" if number.is_integer() else f"{number:.2f}px"
    return str(value).strip()


def normalize_font_weight(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    if text in FONT_WEIGHT_MAP:
        return FONT_WEIGHT_MAP[text]
    if re.fullmatch(r"\d+", text):
        return text
    return str(value).strip()


def normalize_style_value(key: str, value: Any) -> str:
    if value is None:
        return ""
    if key in COLOR_STYLE_KEYS:
        return normalize_color(value)
    if key == "font-weight":
        return normalize_font_weight(value)
    if key in PX_STYLE_KEYS:
        return normalize_px(value)
    if key == "box-shadow":
        return re.sub(r"\s+", " ", str(value).strip())
    return str(value).strip()


def normalize_styles(raw: dict[str, Any] | None) -> dict[str, str]:
    normalized: dict[str, str] = {}
    if not raw:
        return normalized
    for key, value in raw.items():
        normalized_key = STYLE_ALIASES.get(key)
        if not normalized_key:
            continue
        normalized[normalized_key] = normalize_style_value(normalized_key, value)
    return normalized


def parse_px(value: str | None) -> float | None:
    if not value:
        return None
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)px", value.strip())
    if match:
        return float(match.group(1))
    return None


def parse_box_shorthand(value: str) -> dict[str, float] | None:
    parts = value.split()
    if not parts:
        return None
    numbers = [parse_px(part) for part in parts]
    if any(number is None for number in numbers):
        return None
    if len(numbers) == 1:
        top = right = bottom = left = numbers[0]
    elif len(numbers) == 2:
        top = bottom = numbers[0]
        right = left = numbers[1]
    elif len(numbers) == 3:
        top = numbers[0]
        right = left = numbers[1]
        bottom = numbers[2]
    else:
        top, right, bottom, left = numbers[:4]
    return {"top": top, "right": right, "bottom": bottom, "left": left}


def extract_box_values(styles: dict[str, str], prefix: str) -> dict[str, float] | None:
    shorthand = styles.get(prefix)
    if shorthand:
        parsed = parse_box_shorthand(shorthand)
        if parsed:
            return parsed
    result: dict[str, float] = {}
    for side in ("top", "right", "bottom", "left"):
        value = parse_px(styles.get(f"{prefix}-{side}"))
        if value is not None:
            result[side] = value
    if len(result) == 4:
        return result
    return None


def format_box_values(values: dict[str, float]) -> str:
    order = ("top", "right", "bottom", "left")
    pieces = [values[side] for side in order]
    formatted = [f"{int(piece)}px" if float(piece).is_integer() else f"{piece:.2f}px" for piece in pieces]
    return " ".join(formatted)


def format_delta(value: float, unit: str = "px") -> str:
    rounded = round(float(value), 2)
    if abs(rounded - int(rounded)) < 0.01:
        return f"{int(rounded):+d}{unit}"
    return f"{rounded:+.2f}{unit}"


def normalize_bbox_like(raw: Any) -> tuple[int, int, int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        if {"x", "y", "width", "height"}.issubset(raw):
            return (
                int(round(float(raw["x"]))),
                int(round(float(raw["y"]))),
                max(1, int(round(float(raw["width"])))),
                max(1, int(round(float(raw["height"])))),
            )
        if {"left", "top", "right", "bottom"}.issubset(raw):
            left = int(round(float(raw["left"])))
            top = int(round(float(raw["top"])))
            right = int(round(float(raw["right"])))
            bottom = int(round(float(raw["bottom"])))
            return left, top, max(1, right - left), max(1, bottom - top)
        if "bbox" in raw:
            return normalize_bbox_like(raw["bbox"])
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return (
            int(round(float(raw[0]))),
            int(round(float(raw[1]))),
            max(1, int(round(float(raw[2])))),
            max(1, int(round(float(raw[3])))),
        )
    return None


def normalize_nodes(raw_nodes: list[dict[str, Any]] | None, default_prefix: str) -> list[NormalizedNode]:
    if not raw_nodes:
        return []
    prepared: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_nodes):
        bbox = normalize_bbox_like(raw.get("bbox") or raw)
        if bbox is None:
            continue
        name = str(raw.get("name") or "").strip()
        text = normalize_text(raw.get("text"))
        data_ui = raw.get("data_ui") or raw.get("data-ui")
        identifier = str(raw.get("id") or raw.get("node_id") or slugify(name or text or f"{default_prefix}-{index+1}"))
        parent_id = raw.get("parent_id") or raw.get("parentId")
        kind = str(raw.get("type") or raw.get("kind") or ("TEXT" if text else "FRAME")).upper()
        prepared.append(
            {
                "id": identifier,
                "name": name,
                "text": text,
                "data_ui": str(data_ui).strip() if data_ui else None,
                "selector": str(raw.get("selector")).strip() if raw.get("selector") else None,
                "tag": str(raw.get("tag")).strip().lower() if raw.get("tag") else None,
                "role": str(raw.get("role")).strip().lower() if raw.get("role") else None,
                "bbox": bbox,
                "styles": normalize_styles(raw.get("styles")),
                "parent_id": str(parent_id) if parent_id else None,
                "kind": kind,
                "image_ref": str(raw.get("image_ref")).strip() if raw.get("image_ref") else None,
                "data_ref": str(raw.get("data_ref")).strip() if raw.get("data_ref") else None,
            }
        )
    by_id = {item["id"]: item for item in prepared}

    def build_hierarchy(item: dict[str, Any]) -> tuple[int, tuple[str, ...]]:
        labels: list[str] = []
        depth = 0
        parent_id = item.get("parent_id")
        seen: set[str] = set()
        while parent_id and parent_id in by_id and parent_id not in seen:
            seen.add(parent_id)
            parent = by_id[parent_id]
            labels.append(parent["name"] or parent["data_ui"] or parent["text"] or parent["kind"].lower())
            depth += 1
            parent_id = parent.get("parent_id")
        labels.reverse()
        if item["name"]:
            labels.append(item["name"])
        elif item["data_ui"]:
            labels.append(item["data_ui"])
        elif item["text"]:
            labels.append(item["text"][:32])
        else:
            labels.append(item["kind"].lower())
        return depth, tuple(normalize_text(label).lower() for label in labels if normalize_text(label))

    normalized: list[NormalizedNode] = []
    for item in prepared:
        depth, hierarchy = build_hierarchy(item)
        normalized.append(
            NormalizedNode(
                id=item["id"],
                name=item["name"],
                kind=item["kind"],
                text=item["text"],
                data_ui=item["data_ui"],
                selector=item["selector"],
                tag=item["tag"],
                role=item["role"],
                bbox=item["bbox"],
                styles=item["styles"],
                parent_id=item["parent_id"],
                depth=depth,
                hierarchy=hierarchy,
                image_ref=item["image_ref"],
                data_ref=item["data_ref"],
            )
        )
    return normalized


def resize_to_limit(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / float(max(height, width)))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def build_valid_mask(shape: tuple[int, int], top_ignore: int = 0, bottom_ignore: int = 0) -> np.ndarray:
    height, width = shape
    mask = np.ones((height, width), dtype=np.uint8) * 255
    if top_ignore > 0:
        mask[:top_ignore, :] = 0
    if bottom_ignore > 0:
        mask[height - bottom_ignore :, :] = 0
    return mask


def resolve_dpr(path: Path, requested: str) -> tuple[int, dict[str, Any]]:
    if requested in {"1", "2", "3"}:
        return int(requested), {"source": "cli", "value": int(requested)}
    candidates = [path.with_suffix(path.suffix + ".meta.json"), path.with_suffix(".meta.json"), path.with_suffix(".json")]
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except Exception:
            continue
        value = payload.get("dpr") if isinstance(payload, dict) else None
        if value in (1, 2, 3, "1", "2", "3"):
            return int(value), {"source": f"meta:{candidate.name}", "value": int(value)}
    match = re.search(r"@([123])x(?=\.|$)", path.name)
    if not match:
        match = re.search(r"(?:^|[^0-9])([123])x(?=\.|$)", path.stem)
    if match:
        return int(match.group(1)), {"source": "filename", "value": int(match.group(1))}
    return 1, {"source": "fallback", "value": 1}


def build_pair_valid_mask(
    reference: np.ndarray,
    mode: str,
    platform: str,
    dpr: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if mode == "off":
        return build_valid_mask(reference.shape[:2]), {"enabled": False, "top": 0, "bottom": 0, "mode": mode}
    if platform == "desktop":
        if mode == "on":
            raise ValueError("--platform ios|android is required when --ignore-system-ui on.")
        return build_valid_mask(reference.shape[:2]), {"enabled": False, "top": 0, "bottom": 0, "mode": mode}
    preset = SYSTEM_UI_BANDS[platform]
    top_ignore = int(round(preset["top"] * dpr))
    bottom_ignore = int(round(preset["bottom"] * dpr))
    return build_valid_mask(reference.shape[:2], top_ignore, bottom_ignore), {
        "enabled": True,
        "top": top_ignore,
        "bottom": bottom_ignore,
        "mode": mode,
        "platform": platform,
        "dpr": dpr,
        "logical_top": preset["top"],
        "logical_bottom": preset["bottom"],
    }


def preprocess_for_alignment(image: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.equalizeHist(gray)
    if valid_mask is not None:
        gray = cv2.bitwise_and(gray, gray, mask=valid_mask)
    return gray


def decompose_similarity(matrix: np.ndarray) -> tuple[float, float, float, float]:
    scale = float(math.sqrt(float(matrix[0, 0]) ** 2 + float(matrix[1, 0]) ** 2))
    rotation_deg = float(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))))
    return rotation_deg, scale, float(matrix[0, 2]), float(matrix[1, 2])


def is_safe_similarity(matrix: np.ndarray, shape: tuple[int, int]) -> bool:
    height, width = shape
    rotation_deg, scale, translate_x, translate_y = decompose_similarity(matrix)
    if abs(rotation_deg) > 2.0:
        return False
    if not 0.94 <= scale <= 1.06:
        return False
    if abs(translate_x) > width * 0.12 or abs(translate_y) > height * 0.12:
        return False
    return True


def refine_translation(
    reference: np.ndarray, target: np.ndarray, valid_mask: np.ndarray | None
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    height, width = reference.shape[:2]
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    if valid_mask is not None:
        mask = valid_mask.astype(np.uint8)
        reference_gray = np.where(mask > 0, reference_gray, 0.0)
        target_gray = np.where(mask > 0, target_gray, 0.0)
    else:
        mask = None
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6)
    try:
        ecc_score, warp_matrix = cv2.findTransformECC(
            reference_gray, target_gray, warp_matrix, cv2.MOTION_TRANSLATION, criteria, mask, 3
        )
        translate_x = float(warp_matrix[0, 2])
        translate_y = float(warp_matrix[1, 2])
        if abs(translate_x) > width * 0.08 or abs(translate_y) > height * 0.08:
            return target, {"applied": False}, np.eye(2, 3, dtype=np.float32)
        aligned = cv2.warpAffine(
            target,
            warp_matrix,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        inverse = np.array([[1.0, 0.0, -translate_x], [0.0, 1.0, -translate_y]], dtype=np.float32)
        return aligned, {
            "applied": True,
            "ecc": float(ecc_score),
            "translate_x": round(translate_x, 3),
            "translate_y": round(translate_y, 3),
        }, inverse
    except cv2.error:
        return target, {"applied": False}, np.eye(2, 3, dtype=np.float32)


def compose_affine(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    primary_3 = np.vstack([primary, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    secondary_3 = np.vstack([secondary, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    composed = secondary_3 @ primary_3
    return composed[:2].astype(np.float32)


def align_to_reference(
    reference: np.ndarray, target: np.ndarray, valid_mask: np.ndarray | None, skip_align: bool
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    ref_h, ref_w = reference.shape[:2]
    resized_target = cv2.resize(target, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
    scale_x = ref_w / max(target.shape[1], 1)
    scale_y = ref_h / max(target.shape[0], 1)
    resize_matrix = np.array([[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0]], dtype=np.float32)
    if skip_align:
        return resized_target, {"method": "resize-only", "inliers": 0}, resize_matrix

    ref_gray = preprocess_for_alignment(reference, valid_mask)
    tgt_gray = preprocess_for_alignment(resized_target, valid_mask)
    orb = cv2.ORB_create(nfeatures=5000, fastThreshold=7)
    keypoints_ref, desc_ref = orb.detectAndCompute(ref_gray, valid_mask)
    keypoints_tgt, desc_tgt = orb.detectAndCompute(tgt_gray, valid_mask)
    if desc_ref is not None and desc_tgt is not None and len(keypoints_ref) >= 12 and len(keypoints_tgt) >= 12:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        raw_matches = matcher.knnMatch(desc_tgt, desc_ref, k=2)
        good_matches = []
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < 0.75 * second.distance:
                good_matches.append(first)
        if len(good_matches) >= 12:
            src = np.float32([keypoints_tgt[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst = np.float32([keypoints_ref[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            matrix, inlier_mask = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=4000, confidence=0.995
            )
            if matrix is not None and inlier_mask is not None:
                inliers = int(inlier_mask.sum())
                if inliers >= 10 and is_safe_similarity(matrix, (ref_h, ref_w)):
                    warped = cv2.warpAffine(
                        resized_target,
                        matrix,
                        (ref_w, ref_h),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    refined, translation_meta, translation_matrix = refine_translation(reference, warped, valid_mask)
                    rotation_deg, scale, translate_x, translate_y = decompose_similarity(matrix)
                    meta = {
                        "method": "partial-affine",
                        "inliers": inliers,
                        "matches": len(good_matches),
                        "rotation_deg": round(rotation_deg, 3),
                        "scale": round(scale, 4),
                        "translate_x": round(translate_x, 3),
                        "translate_y": round(translate_y, 3),
                    }
                    composed = compose_affine(resize_matrix, matrix.astype(np.float32))
                    if translation_meta["applied"]:
                        meta["method"] = "partial-affine+translation"
                        meta["translation_refine"] = translation_meta
                        composed = compose_affine(composed, translation_matrix)
                        return refined, meta, composed
                    return warped, meta, composed

    refined, translation_meta, translation_matrix = refine_translation(reference, resized_target, valid_mask)
    if translation_meta["applied"]:
        return refined, {"method": "translation-only", **translation_meta}, compose_affine(resize_matrix, translation_matrix)
    return resized_target, {"method": "resize-fallback", "inliers": 0}, resize_matrix


def detect_component_boxes(
    image: np.ndarray, min_region_area: int, valid_mask: np.ndarray | None = None
) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    if valid_mask is not None:
        edges = cv2.bitwise_and(edges, edges, mask=valid_mask)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    image_area = image.shape[0] * image.shape[1]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < max(min_region_area * 4, 300) or area > image_area * 0.85:
            continue
        if w < 36 or h < 24:
            continue
        boxes.append((x, y, w, h))
    return dedupe_boxes(boxes, overlap_threshold=0.82)


def merge_text_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    merged = True
    result = boxes[:]
    while merged:
        merged = False
        next_boxes: list[tuple[int, int, int, int]] = []
        while result:
            current = result.pop(0)
            cx, cy, cw, ch = current
            changed = False
            remaining = []
            for candidate in result:
                ox = max(cx, candidate[0])
                oy = max(cy, candidate[1])
                ox2 = min(cx + cw, candidate[0] + candidate[2])
                oy2 = min(cy + ch, candidate[1] + candidate[3])
                vertical_overlap = max(0, oy2 - oy)
                same_line = vertical_overlap >= min(ch, candidate[3]) * 0.45
                gap = max(candidate[0] - (cx + cw), cx - (candidate[0] + candidate[2]), 0)
                if same_line and gap <= max(14, min(ch, candidate[3]) * 2):
                    current = union_box([current, candidate])
                    cx, cy, cw, ch = current
                    changed = True
                    merged = True
                else:
                    remaining.append(candidate)
            result = remaining
            next_boxes.append(current)
            if changed:
                break
        result.extend(next_boxes)
    return dedupe_boxes(result, overlap_threshold=0.9)


def detect_text_boxes(image: np.ndarray, valid_mask: np.ndarray | None = None) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    dark = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 11
    )
    light = cv2.adaptiveThreshold(
        255 - blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 11
    )
    mask = cv2.bitwise_or(dark, light)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    if valid_mask is not None:
        mask = cv2.bitwise_and(mask, mask, mask=valid_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, image.shape[1] // 70), 3))
    mask = cv2.dilate(mask, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 96 or w < 24 or h < 8 or h > max(120, image.shape[0] // 4):
            continue
        if w / max(h, 1) < 1.2:
            continue
        boxes.append((x, y, w, h))
    return dedupe_boxes(merge_text_boxes(boxes), overlap_threshold=0.9)


def dedupe_boxes(boxes: list[tuple[int, int, int, int]], overlap_threshold: float) -> list[tuple[int, int, int, int]]:
    deduped: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        if all(bbox_iou(box, existing) < overlap_threshold for existing in deduped):
            deduped.append(box)
    return sorted(deduped, key=lambda item: (item[1], item[0]))


def dominant_color(image: np.ndarray) -> tuple[str, np.ndarray]:
    if image.size == 0:
        return "#000000", np.array([0, 0, 0], dtype=np.float32)
    pixels = image.reshape(-1, 3)
    if len(pixels) > 5000:
        indices = np.linspace(0, len(pixels) - 1, 5000, dtype=int)
        pixels = pixels[indices]
    quantized = (pixels // 16) * 16
    colors, counts = np.unique(quantized, axis=0, return_counts=True)
    color = colors[counts.argmax()].astype(np.float32)
    rgb = tuple(int(channel) for channel in color[::-1])
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}", color


def lab_distance(color_a: np.ndarray, color_b: np.ndarray) -> float:
    sample = np.array([[color_a.astype(np.uint8), color_b.astype(np.uint8)]], dtype=np.uint8)
    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[0, 0] - lab[0, 1]))


def estimate_fill_mask(image: np.ndarray) -> np.ndarray | None:
    if image.size == 0:
        return None
    height, width = image.shape[:2]
    inner = image[height // 4 : max(height // 4 + 1, (height * 3) // 4), width // 4 : max(width // 4 + 1, (width * 3) // 4)]
    center_color = np.median(inner.reshape(-1, 3), axis=0)
    delta = np.linalg.norm(image.astype(np.float32) - center_color, axis=2)
    mask = (delta < 26.0).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < image.shape[0] * image.shape[1] * 0.25:
        return None
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [contour], -1, 255, thickness=cv2.FILLED)
    return clean


def first_foreground_offset(line: np.ndarray) -> float | None:
    indices = np.flatnonzero(line > 0)
    if indices.size == 0:
        return None
    return float(indices[0])


def last_foreground_offset(line: np.ndarray) -> float | None:
    indices = np.flatnonzero(line > 0)
    if indices.size == 0:
        return None
    return float(len(line) - 1 - indices[-1])


def estimate_corner_radius(image: np.ndarray) -> float | None:
    mask = estimate_fill_mask(image)
    if mask is None:
        return None
    offsets: list[float] = []
    rows = max(2, min(8, mask.shape[0] // 6))
    cols = max(2, min(8, mask.shape[1] // 6))
    for row in range(rows):
        for value in (first_foreground_offset(mask[row, :]), last_foreground_offset(mask[row, :])):
            if value is not None:
                offsets.append(value)
    for col in range(cols):
        for value in (first_foreground_offset(mask[:, col]), last_foreground_offset(mask[:, col])):
            if value is not None:
                offsets.append(value)
    if not offsets:
        return None
    return float(np.median(offsets))


def build_text_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    dark = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 7
    )
    light = cv2.adaptiveThreshold(
        255 - blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 7
    )
    mask = cv2.bitwise_or(dark, light)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))


def estimate_text_metrics(image: np.ndarray) -> dict[str, float]:
    mask = build_text_mask(image)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for index in range(1, num_labels):
        x, y, w, h, area = stats[index]
        if area < 3 or w < 1 or h < 2:
            continue
        if area > image.shape[0] * image.shape[1] * 0.15 or h > image.shape[0] * 0.95:
            continue
        components.append((x, y, w, h, area))
    if not components:
        return {"glyph_height": 0.0, "glyph_gap": 0.0, "ink_ratio": 0.0}
    components.sort(key=lambda item: item[0])
    gaps = []
    last_end = None
    for x, _, w, _, _ in components:
        if last_end is not None:
            gap = x - last_end
            if gap >= 0:
                gaps.append(gap)
        last_end = x + w
    heights = [component[3] for component in components]
    areas = [component[4] for component in components]
    return {
        "glyph_height": float(np.median(heights)),
        "glyph_gap": float(np.median(gaps)) if gaps else 0.0,
        "ink_ratio": float(sum(areas) / float(image.shape[0] * image.shape[1])),
    }


def ocr_available(mode: str) -> bool:
    ready = pytesseract is not None and shutil.which("tesseract") is not None
    if mode == "force" and not ready:
        raise RuntimeError("OCR was forced, but pytesseract or the tesseract binary is not available.")
    return ready and mode != "off"


def extract_text_via_ocr(image: np.ndarray, lang: str) -> str:
    if pytesseract is None:
        return ""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    text = pytesseract.image_to_string(rgb, config="--psm 7", lang=lang)
    if not normalize_text(text):
        inverted = cv2.cvtColor(255 - image, cv2.COLOR_BGR2RGB)
        text = pytesseract.image_to_string(inverted, config="--psm 7", lang=lang)
    return normalize_text(text)


def analyze_difference_maps(
    reference: np.ndarray, actual: np.ndarray, color_tolerance: float, valid_mask: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
    actual_lab = cv2.cvtColor(actual, cv2.COLOR_BGR2LAB).astype(np.float32)
    if valid_mask is not None:
        ref_lab[valid_mask == 0] = 0
        actual_lab[valid_mask == 0] = 0
    delta = np.linalg.norm(ref_lab - actual_lab, axis=2)
    color_mask = (delta > color_tolerance).astype(np.uint8) * 255
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    actual_gray = cv2.cvtColor(actual, cv2.COLOR_BGR2GRAY)
    if valid_mask is not None:
        ref_gray = np.where(valid_mask > 0, ref_gray, 0).astype(np.uint8)
        actual_gray = np.where(valid_mask > 0, actual_gray, 0).astype(np.uint8)
    ssim_score, ssim_map = structural_similarity(ref_gray, actual_gray, full=True)
    ssim_mask = ((1.0 - ssim_map) * 255.0).astype(np.uint8)
    _, ssim_mask = cv2.threshold(ssim_mask, 34, 255, cv2.THRESH_BINARY)
    combined = cv2.bitwise_or(color_mask, ssim_mask)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8), iterations=1)
    if valid_mask is not None:
        combined = cv2.bitwise_and(combined, combined, mask=valid_mask)
    return combined, float(ssim_score)


def _bbox_from_mapping(data: dict[str, Any]) -> tuple[int, int, int, int] | None:
    return normalize_bbox_like(data)


def _walk_pxcompare_regions(node: Any) -> list[tuple[int, int, int, int]]:
    regions: list[tuple[int, int, int, int]] = []
    if isinstance(node, dict):
        bbox = _bbox_from_mapping(node)
        if bbox is not None:
            regions.append(bbox)
        for value in node.values():
            regions.extend(_walk_pxcompare_regions(value))
    elif isinstance(node, list):
        for value in node:
            regions.extend(_walk_pxcompare_regions(value))
    return regions


def load_pxcompare_regions(path: Path | None, width: int, height: int) -> tuple[list[tuple[int, int, int, int]], dict[str, Any]]:
    if path is None:
        return [], {"available": False, "source": None, "regions": 0}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], {"available": False, "source": str(path), "regions": 0, "error": str(exc)}
    raw_regions = _walk_pxcompare_regions(payload)
    clamped = [clamp_box(region, width, height) for region in raw_regions if region[2] > 0 and region[3] > 0]
    deduped = dedupe_boxes(clamped, overlap_threshold=0.9)
    return deduped, {"available": True, "source": str(path), "regions": len(deduped)}


def mask_from_regions(shape: tuple[int, int], regions: list[tuple[int, int, int, int]]) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    for region in regions:
        x, y, w, h = clamp_box(region, width, height)
        mask[y : y + h, x : x + w] = 255
    return mask


def extract_diff_regions(mask: np.ndarray, min_region_area: int) -> list[tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= min_region_area:
            regions.append((x, y, w, h))
    return dedupe_boxes(regions, overlap_threshold=0.9)


def tighten_box_to_mask(box: tuple[int, int, int, int], mask: np.ndarray, padding: int = 4) -> tuple[int, int, int, int]:
    x, y, w, h = clamp_box(box, mask.shape[1], mask.shape[0])
    roi = mask[y : y + h, x : x + w]
    coords = np.argwhere(roi > 0)
    if coords.size == 0:
        return x, y, w, h
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    tightened = (x + int(x0) - padding, y + int(y0) - padding, int(x1 - x0) + padding * 2, int(y1 - y0) + padding * 2)
    return clamp_box(tightened, mask.shape[1], mask.shape[0])


def precise_region_from_boxes(
    boxes: list[tuple[int, int, int, int]], diff_mask: np.ndarray, padding: int = 4
) -> tuple[int, int, int, int]:
    return tighten_box_to_mask(union_box(boxes), diff_mask, padding=padding)


def render_overlay_mask(
    reference: np.ndarray,
    actual: np.ndarray,
    diff_mask: np.ndarray,
    valid_mask: np.ndarray | None,
    alpha: float = 0.56,
) -> np.ndarray:
    background = np.concatenate(
        [reference[0, :, :], reference[-1, :, :], reference[:, 0, :], reference[:, -1, :]],
        axis=0,
    )
    background_color = np.median(background.astype(np.float32), axis=0)
    ref_delta = np.linalg.norm(reference.astype(np.float32) - background_color, axis=2)
    actual_delta = np.linalg.norm(actual.astype(np.float32) - background_color, axis=2)
    content_mask = ((ref_delta > 8.0) | (actual_delta > 8.0)).astype(np.uint8) * 255
    if valid_mask is not None:
        content_mask = cv2.bitwise_and(content_mask, content_mask, mask=valid_mask)
    overlay_mask = np.zeros_like(diff_mask)
    for region in extract_diff_regions(diff_mask, 16):
        x, y, w, h = clamp_box(region, diff_mask.shape[1], diff_mask.shape[0])
        region_diff = diff_mask[y : y + h, x : x + w]
        region_content = content_mask[y : y + h, x : x + w]
        if int(np.count_nonzero(region_content)) <= 0:
            continue
        combined = cv2.bitwise_and(region_diff, region_diff, mask=region_content)
        overlay_mask[y : y + h, x : x + w] = np.maximum(overlay_mask[y : y + h, x : x + w], combined)
    overlay = np.zeros((reference.shape[0], reference.shape[1], 4), dtype=np.uint8)
    overlay[:, :, 2] = 255
    overlay[:, :, 3] = np.where(overlay_mask > 0, int(round(255 * float(np.clip(alpha, 0.0, 1.0)))), 0)
    return overlay


def render_diff_image(
    reference: np.ndarray, actual: np.ndarray, diff_mask: np.ndarray, valid_mask: np.ndarray | None
) -> np.ndarray:
    blended = cv2.addWeighted(reference, 0.5, actual, 0.5, 0.0)
    grayscale = cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY)
    output = cv2.cvtColor(grayscale, cv2.COLOR_GRAY2BGR)
    if valid_mask is not None:
        output[valid_mask == 0] = (236, 239, 244)
    highlight = output.copy()
    highlight[diff_mask > 0] = (28, 28, 220)
    return highlight


def image_to_base64(image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Failed to encode image for HTML embedding.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def load_font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES.get(weight, FONT_CANDIDATES["regular"]):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate_image(image: np.ndarray, issues: list[IssueRecord]) -> np.ndarray:
    annotated = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(annotated)
    draw = ImageDraw.Draw(canvas)
    regular_font = load_font(12, "regular")
    bold_font = load_font(12, "bold")
    border_color = (220, 38, 38)
    fill_color = (255, 255, 255)
    text_color = (15, 23, 42)
    gap = 8
    padding = 4
    border_width = 2

    for index, issue in enumerate(issues, start=1):
        x = issue.bbox["x"]
        y = issue.bbox["y"]
        w = issue.bbox["width"]
        h = issue.bbox["height"]
        draw.rectangle((x, y, x + w, y + h), outline=border_color, width=border_width)
        prefix = f"{index}. "
        suffix = f"{issue.severity} {issue.property}"
        prefix_box = draw.textbbox((0, 0), prefix, font=bold_font)
        suffix_box = draw.textbbox((0, 0), suffix, font=regular_font)
        text_width = (prefix_box[2] - prefix_box[0]) + (suffix_box[2] - suffix_box[0])
        text_height = max(prefix_box[3] - prefix_box[1], suffix_box[3] - suffix_box[1])
        label_width = text_width + padding * 2
        label_height = text_height + padding * 2
        label_x = max(0, min(x, canvas.width - label_width - border_width))
        label_y = y - gap - label_height
        if label_y < 0:
            label_y = min(canvas.height - label_height - border_width, y + h + gap)
        draw.rectangle(
            (label_x, label_y, label_x + label_width, label_y + label_height),
            fill=fill_color,
            outline=border_color,
            width=border_width,
        )
        text_y = label_y + padding - 1
        text_x = label_x + padding
        draw.text((text_x, text_y), prefix, fill=text_color, font=bold_font)
        draw.text((text_x + (prefix_box[2] - prefix_box[0]), text_y), suffix, fill=text_color, font=regular_font)
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def scale_nodes(nodes: list[NormalizedNode], scale: float) -> list[NormalizedNode]:
    if scale == 1.0:
        return nodes
    return [replace(node, bbox=scale_bbox(node.bbox, scale)) for node in nodes]


def transform_nodes(nodes: list[NormalizedNode], matrix: np.ndarray, width: int, height: int) -> list[NormalizedNode]:
    transformed = []
    for node in nodes:
        bbox = clamp_box(transform_bbox(node.bbox, matrix), width, height)
        transformed.append(replace(node, bbox=bbox))
    return transformed


def infer_nodes_from_image(
    image: np.ndarray,
    prefix: str,
    valid_mask: np.ndarray | None,
    enable_ocr: bool,
    ocr_lang: str,
) -> list[NormalizedNode]:
    nodes: list[NormalizedNode] = []
    text_boxes = detect_text_boxes(image, valid_mask)
    component_boxes = detect_component_boxes(image, 72, valid_mask)
    for index, box in enumerate(component_boxes, start=1):
        roi = crop_box(image, box)
        background_hex, _ = dominant_color(roi)
        radius = estimate_corner_radius(roi)
        styles = {"background-color": background_hex}
        if radius is not None:
            styles["border-radius"] = normalize_px(radius)
        nodes.append(
            NormalizedNode(
                id=f"{prefix}-component-{index}",
                name=f"{prefix} component {index}",
                kind="FRAME",
                text="",
                data_ui=None,
                selector=None,
                tag="div",
                role=None,
                bbox=box,
                styles=styles,
                parent_id=None,
                depth=0,
                hierarchy=(f"{prefix} component {index}",),
                image_ref=None,
                data_ref=None,
            )
        )
    for index, box in enumerate(text_boxes, start=1):
        roi = crop_box(image, box)
        metrics = estimate_text_metrics(roi)
        color_hex, _ = dominant_color(roi)
        text = extract_text_via_ocr(roi, ocr_lang) if enable_ocr else ""
        styles = {
            "font-size": normalize_px(max(metrics["glyph_height"], box[3] * 0.7)),
            "line-height": normalize_px(box[3]),
            "color": color_hex,
        }
        nodes.append(
            NormalizedNode(
                id=f"{prefix}-text-{index}",
                name=f"{prefix} text {index}",
                kind="TEXT",
                text=text,
                data_ui=None,
                selector=None,
                tag="span",
                role=None,
                bbox=box,
                styles=styles,
                parent_id=None,
                depth=0,
                hierarchy=(f"{prefix} text {index}",),
                image_ref=None,
                data_ref=None,
            )
        )
    return sorted(nodes, key=lambda node: (node.bbox[1], node.bbox[0]))


def extract_design_tokens(snapshot: dict[str, Any] | None, nodes: list[NormalizedNode]) -> dict[str, list[Any]]:
    buckets: dict[str, list[Any]] = {
        "typography": [],
        "colors": [],
        "spacing": [],
        "radius": [],
        "shadows": [],
    }
    seen: dict[str, set[str]] = {key: set() for key in buckets}
    raw_tokens = snapshot.get("tokens") if snapshot else None
    if isinstance(raw_tokens, dict):
        for key, canonical in (
            ("typography", "typography"),
            ("colors", "colors"),
            ("spacing", "spacing"),
            ("radius", "radius"),
            ("shadows", "shadows"),
        ):
            value = raw_tokens.get(key)
            if isinstance(value, list):
                for item in value:
                    signature = json.dumps(to_builtin(item), ensure_ascii=False, sort_keys=True)
                    if signature not in seen[canonical]:
                        seen[canonical].add(signature)
                        buckets[canonical].append(to_builtin(item))

    for node in nodes:
        typography_token = {
            "font_size": node.styles.get("font-size", ""),
            "font_weight": node.styles.get("font-weight", ""),
            "line_height": node.styles.get("line-height", ""),
            "letter_spacing": node.styles.get("letter-spacing", ""),
        }
        if any(typography_token.values()):
            signature = json.dumps(typography_token, sort_keys=True)
            if signature not in seen["typography"]:
                seen["typography"].add(signature)
                buckets["typography"].append(typography_token)
        for key in COLOR_STYLE_KEYS:
            value = node.styles.get(key, "")
            if value and value not in seen["colors"]:
                seen["colors"].add(value)
                buckets["colors"].append(value)
        padding_values = extract_box_values(node.styles, "padding")
        if padding_values:
            formatted = format_box_values(padding_values)
            if formatted not in seen["spacing"]:
                seen["spacing"].add(formatted)
                buckets["spacing"].append(formatted)
        for key in ("gap", "row-gap", "column-gap"):
            value = node.styles.get(key, "")
            if value and value not in seen["spacing"]:
                seen["spacing"].add(value)
                buckets["spacing"].append(value)
        radius = node.styles.get("border-radius", "")
        if radius and radius not in seen["radius"]:
            seen["radius"].add(radius)
            buckets["radius"].append(radius)
        shadow = node.styles.get("box-shadow", "")
        if shadow and shadow not in seen["shadows"]:
            seen["shadows"].add(shadow)
            buckets["shadows"].append(shadow)
    return buckets


def node_hierarchy_signature(node: NormalizedNode) -> str:
    tail = list(node.hierarchy[-3:])
    tail.append(node.kind.lower())
    if node.tag:
        tail.append(node.tag)
    return " > ".join(part for part in tail if part)


def text_similarity(left: str, right: str) -> float:
    normalized_left = normalize_text(left).lower()
    normalized_right = normalize_text(right).lower()
    if not normalized_left and not normalized_right:
        return 0.0
    if normalized_left == normalized_right:
        return 1.0
    return difflib.SequenceMatcher(None, normalized_left, normalized_right).ratio()


def hierarchy_similarity(left: NormalizedNode, right: NormalizedNode) -> float:
    return difflib.SequenceMatcher(None, node_hierarchy_signature(left), node_hierarchy_signature(right)).ratio()


def is_kind_compatible(figma_node: NormalizedNode, page_node: NormalizedNode) -> bool:
    if figma_node.is_text_like and page_node.is_text_like:
        return True
    if not figma_node.is_text_like and not page_node.is_text_like:
        return True
    return False


def choose_candidate(
    figma_node: NormalizedNode,
    candidates: list[NormalizedNode],
    strategy: str,
) -> tuple[NormalizedNode | None, float, str]:
    if not candidates:
        return None, 0.0, "no candidates"
    scored: list[tuple[float, float, NormalizedNode]] = []
    for candidate in candidates:
        bbox_score = bbox_similarity(figma_node.bbox, candidate.bbox)
        hierarchy_score = hierarchy_similarity(figma_node, candidate)
        text_score = text_similarity(figma_node.text, candidate.text)
        kind_bonus = 1.0 if is_kind_compatible(figma_node, candidate) else 0.55
        if strategy == "data-ui":
            score = 0.82 + bbox_score * 0.10 + hierarchy_score * 0.08
        elif strategy == "text-exact":
            score = 0.72 + hierarchy_score * 0.16 + bbox_score * 0.12
        elif strategy == "text-fuzzy":
            score = text_score * 0.60 + hierarchy_score * 0.25 + bbox_score * 0.15
        else:
            score = bbox_score * 0.70 + hierarchy_score * 0.15 + text_score * 0.15
        score *= kind_bonus
        scored.append((score, bbox_score, candidate))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_score, _, best_candidate = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    thresholds = {"data-ui": 0.80, "text-exact": 0.78, "text-fuzzy": 0.74, "bbox": 0.55}
    margins = {"data-ui": 0.06, "text-exact": 0.08, "text-fuzzy": 0.10, "bbox": 0.06}
    if best_score < thresholds[strategy]:
        return None, best_score, "confidence too low"
    if runner_up and (best_score - runner_up) < margins[strategy]:
        return None, best_score, "ambiguous candidates"
    return best_candidate, min(0.99, best_score), "matched"


def map_nodes(figma_nodes: list[NormalizedNode], page_nodes: list[NormalizedNode]) -> list[MappingRecord]:
    mappings: list[MappingRecord] = []
    used_page_ids: set[str] = set()
    figma_nodes_sorted = sorted(
        figma_nodes,
        key=lambda node: (
            node.data_ui is not None,
            bool(node.text),
            len(node.styles),
            node.bbox[2] * node.bbox[3],
        ),
        reverse=True,
    )
    for node in figma_nodes_sorted:
        mapping_id = f"mapping-{slugify(node.id)}"
        unmatched = MappingRecord(
            mapping_id=mapping_id,
            figma_node_id=node.id,
            page_node_id=None,
            status="unmatched",
            strategy="none",
            confidence=0.0,
            reason="no eligible page node",
            figma_label=node.label,
            page_label=None,
        )
        candidate = None
        confidence = 0.0
        reason = ""
        strategy = "none"
        if node.data_ui:
            page_candidates = [page for page in page_nodes if page.id not in used_page_ids and page.data_ui == node.data_ui]
            candidate, confidence, reason = choose_candidate(node, page_candidates, "data-ui")
            strategy = "data-ui"
        if candidate is None and node.text:
            page_candidates = [
                page
                for page in page_nodes
                if page.id not in used_page_ids and normalize_text(page.text).lower() == normalize_text(node.text).lower()
            ]
            candidate, confidence, reason = choose_candidate(node, page_candidates, "text-exact")
            strategy = "text-exact"
        if candidate is None and node.text:
            page_candidates = [
                page
                for page in page_nodes
                if page.id not in used_page_ids and page.text and text_similarity(node.text, page.text) >= 0.72
            ]
            candidate, confidence, reason = choose_candidate(node, page_candidates, "text-fuzzy")
            strategy = "text-fuzzy"
        if candidate is None:
            page_candidates = [page for page in page_nodes if page.id not in used_page_ids]
            candidate, confidence, reason = choose_candidate(node, page_candidates, "bbox")
            strategy = "bbox"
        if candidate is None:
            status = "ambiguous" if reason == "ambiguous candidates" else "unmatched"
            mappings.append(
                replace(
                    unmatched,
                    status=status,
                    strategy=strategy,
                    confidence=round(confidence, 3),
                    reason=reason,
                )
            )
            continue
        used_page_ids.add(candidate.id)
        mappings.append(
            MappingRecord(
                mapping_id=mapping_id,
                figma_node_id=node.id,
                page_node_id=candidate.id,
                status="matched",
                strategy=strategy,
                confidence=round(confidence, 3),
                reason=reason,
                figma_label=node.label,
                page_label=candidate.label,
            )
        )
    return mappings


def css_target_for_node(node: NormalizedNode | None) -> str | None:
    if node is None:
        return None
    if node.selector:
        return node.selector
    if node.data_ui:
        return f'[data-ui="{node.data_ui}"]'
    if node.tag:
        return node.tag
    return None


def css_suggestion(target: str | None, property_name: str, expected: str) -> str | None:
    if not target:
        return None
    css_property = property_name
    if property_name == "text":
        return None
    if property_name == "size":
        return None
    if property_name == "position":
        return None
    if property_name == "pixel-diff":
        return None
    return f"{target} {{\n  {css_property}: {expected};\n}}"


def issue_bbox_dict(box: tuple[int, int, int, int]) -> dict[str, int]:
    return {"x": int(box[0]), "y": int(box[1]), "width": int(box[2]), "height": int(box[3])}


def add_issue(
    issues: list[IssueRecord],
    severity: str,
    category: str,
    property_name: str,
    title: str,
    summary: str,
    bbox: tuple[int, int, int, int],
    expected: str,
    actual: str,
    delta: str,
    mapping_id: str | None,
    confidence: float,
    css_text: str | None,
) -> None:
    issue_id = f"ISSUE-{len(issues) + 1:03d}"
    issues.append(
        IssueRecord(
            id=issue_id,
            severity=severity,
            category=category,
            property=property_name,
            title=title,
            summary=summary,
            bbox=issue_bbox_dict(bbox),
            expected=expected,
            actual=actual,
            delta=delta,
            mapping_id=mapping_id,
            confidence=round(float(confidence), 3),
            css_suggestion=css_text,
        )
    )


def compare_numeric_property(
    issues: list[IssueRecord],
    mapping: MappingRecord,
    figma_node: NormalizedNode,
    page_node: NormalizedNode,
    property_name: str,
    category: str,
    expected: str,
    actual: str,
    title: str,
    summary_prefix: str,
    target_selector: str | None,
    focus_bbox: tuple[int, int, int, int],
) -> None:
    expected_value = parse_px(expected)
    actual_value = parse_px(actual)
    if expected_value is None or actual_value is None:
        return
    delta = actual_value - expected_value
    if abs(delta) < 0.5:
        return
    severity = "P1" if abs(delta) > 4 else "P2"
    add_issue(
        issues,
        severity,
        category,
        property_name,
        title,
        f"{summary_prefix} changed by {abs(delta):.1f}px.",
        focus_bbox,
        expected,
        actual,
        format_delta(delta),
        mapping.mapping_id,
        mapping.confidence,
        css_suggestion(target_selector, property_name, expected),
    )


def compare_color_property(
    issues: list[IssueRecord],
    mapping: MappingRecord,
    property_name: str,
    category: str,
    expected: str,
    actual: str,
    title: str,
    focus_bbox: tuple[int, int, int, int],
    target_selector: str | None,
) -> None:
    normalized_expected = normalize_color(expected)
    normalized_actual = normalize_color(actual)
    if not normalized_expected or not normalized_actual or normalized_expected == normalized_actual:
        return
    delta = "changed"
    expected_bgr = color_to_bgr(normalized_expected)
    actual_bgr = color_to_bgr(normalized_actual)
    if expected_bgr is not None and actual_bgr is not None:
        delta = f"DeltaE {lab_distance(expected_bgr, actual_bgr):.2f}"
    add_issue(
        issues,
        "P1",
        category,
        property_name,
        title,
        f"{property_name} differs from the design token.",
        focus_bbox,
        normalized_expected,
        normalized_actual,
        delta,
        mapping.mapping_id,
        mapping.confidence,
        css_suggestion(target_selector, property_name, normalized_expected),
    )


def compare_shadow_property(
    issues: list[IssueRecord],
    mapping: MappingRecord,
    expected: str,
    actual: str,
    focus_bbox: tuple[int, int, int, int],
    target_selector: str | None,
) -> None:
    if not expected and not actual:
        return
    if expected == actual:
        return
    add_issue(
        issues,
        "P1",
        "visual",
        "box-shadow",
        "Shadow mismatch",
        "Box shadow differs from the Figma effect.",
        focus_bbox,
        expected or "none",
        actual or "none",
        "changed",
        mapping.mapping_id,
        mapping.confidence,
        css_suggestion(target_selector, "box-shadow", expected or "none"),
    )


def compare_padding(
    issues: list[IssueRecord],
    mapping: MappingRecord,
    figma_node: NormalizedNode,
    page_node: NormalizedNode,
    focus_bbox: tuple[int, int, int, int],
    target_selector: str | None,
) -> None:
    expected_values = extract_box_values(figma_node.styles, "padding")
    actual_values = extract_box_values(page_node.styles, "padding")
    if not expected_values or not actual_values:
        return
    deltas = {side: actual_values[side] - expected_values[side] for side in expected_values}
    max_delta = max(abs(value) for value in deltas.values())
    if max_delta < 0.5:
        return
    severity = "P1" if max_delta > 4 else "P2"
    add_issue(
        issues,
        severity,
        "spacing",
        "padding",
        "Padding mismatch",
        "Padding differs from the Figma node.",
        focus_bbox,
        format_box_values(expected_values),
        format_box_values(actual_values),
        f"max {format_delta(max(deltas.values(), key=abs))}",
        mapping.mapping_id,
        mapping.confidence,
        css_suggestion(target_selector, "padding", format_box_values(expected_values)),
    )


def compare_gap(
    issues: list[IssueRecord],
    mapping: MappingRecord,
    figma_node: NormalizedNode,
    page_node: NormalizedNode,
    focus_bbox: tuple[int, int, int, int],
    target_selector: str | None,
) -> None:
    expected = figma_node.styles.get("gap") or figma_node.styles.get("row-gap")
    actual = page_node.styles.get("gap") or page_node.styles.get("row-gap")
    if not expected or not actual:
        return
    compare_numeric_property(
        issues,
        mapping,
        figma_node,
        page_node,
        "gap",
        "spacing",
        expected,
        actual,
        "Gap mismatch",
        "Gap",
        target_selector,
        focus_bbox,
    )


def compare_nodes(
    mappings: list[MappingRecord],
    figma_nodes: list[NormalizedNode],
    page_nodes: list[NormalizedNode],
    diff_mask: np.ndarray,
) -> list[IssueRecord]:
    issues: list[IssueRecord] = []
    figma_by_id = {node.id: node for node in figma_nodes}
    page_by_id = {node.id: node for node in page_nodes}
    for mapping in mappings:
        figma_node = figma_by_id[mapping.figma_node_id]
        page_node = page_by_id.get(mapping.page_node_id) if mapping.page_node_id else None
        if mapping.status == "matched" and page_node is not None:
            focus_bbox = precise_region_from_boxes([figma_node.bbox, page_node.bbox], diff_mask)
            target_selector = css_target_for_node(page_node)
            if figma_node.text or page_node.text:
                figma_text = normalize_text(figma_node.text)
                page_text = normalize_text(page_node.text)
                if figma_text != page_text:
                    add_issue(
                        issues,
                        "P0",
                        "content",
                        "text",
                        "Text content mismatch",
                        "Text content differs between Figma and the implementation.",
                        focus_bbox,
                        figma_text or "(empty)",
                        page_text or "(empty)",
                        "changed",
                        mapping.mapping_id,
                        mapping.confidence,
                        None,
                    )
            if figma_node.image_ref or page_node.image_ref:
                if (figma_node.image_ref or "") != (page_node.image_ref or ""):
                    add_issue(
                        issues,
                        "P0",
                        "content",
                        "image",
                        "Image source mismatch",
                        "Image identity differs between the design node and the page node.",
                        focus_bbox,
                        figma_node.image_ref or "(none)",
                        page_node.image_ref or "(none)",
                        "changed",
                        mapping.mapping_id,
                        mapping.confidence,
                        None,
                    )
            if figma_node.data_ref or page_node.data_ref:
                if (figma_node.data_ref or "") != (page_node.data_ref or ""):
                    add_issue(
                        issues,
                        "P0",
                        "content",
                        "data",
                        "Data binding mismatch",
                        "The bound data identifier does not match the Figma expectation.",
                        focus_bbox,
                        figma_node.data_ref or "(none)",
                        page_node.data_ref or "(none)",
                        "changed",
                        mapping.mapping_id,
                        mapping.confidence,
                        None,
                    )

            dx = page_node.bbox[0] - figma_node.bbox[0]
            dy = page_node.bbox[1] - figma_node.bbox[1]
            if abs(dx) >= 0.5 or abs(dy) >= 0.5:
                severity = "P1" if max(abs(dx), abs(dy)) > 4 else "P2"
                add_issue(
                    issues,
                    severity,
                    "layout",
                    "position",
                    "Position mismatch",
                    "Node position differs from Figma.",
                    focus_bbox,
                    f"x={figma_node.bbox[0]}px, y={figma_node.bbox[1]}px",
                    f"x={page_node.bbox[0]}px, y={page_node.bbox[1]}px",
                    f"x {format_delta(dx)}, y {format_delta(dy)}",
                    mapping.mapping_id,
                    mapping.confidence,
                    None,
                )

            dw = page_node.bbox[2] - figma_node.bbox[2]
            dh = page_node.bbox[3] - figma_node.bbox[3]
            if abs(dw) >= 0.5 or abs(dh) >= 0.5:
                severity = "P1" if max(abs(dw), abs(dh)) > 4 else "P2"
                add_issue(
                    issues,
                    severity,
                    "layout",
                    "size",
                    "Size mismatch",
                    "Node size differs from Figma.",
                    focus_bbox,
                    f"{figma_node.bbox[2]}x{figma_node.bbox[3]}px",
                    f"{page_node.bbox[2]}x{page_node.bbox[3]}px",
                    f"width {format_delta(dw)}, height {format_delta(dh)}",
                    mapping.mapping_id,
                    mapping.confidence,
                    None,
                )

            compare_padding(issues, mapping, figma_node, page_node, focus_bbox, target_selector)
            compare_gap(issues, mapping, figma_node, page_node, focus_bbox, target_selector)

            for property_name, title in (
                ("font-size", "Font size mismatch"),
                ("font-weight", "Font weight mismatch"),
                ("line-height", "Line height mismatch"),
                ("letter-spacing", "Letter spacing mismatch"),
                ("border-radius", "Corner radius mismatch"),
            ):
                expected = figma_node.styles.get(property_name, "")
                actual = page_node.styles.get(property_name, "")
                if not expected or not actual:
                    continue
                if property_name == "font-weight":
                    if normalize_font_weight(expected) == normalize_font_weight(actual):
                        continue
                    add_issue(
                        issues,
                        "P1",
                        "typography",
                        property_name,
                        title,
                        "Typography weight differs from the design system.",
                        focus_bbox,
                        normalize_font_weight(expected),
                        normalize_font_weight(actual),
                        "changed",
                        mapping.mapping_id,
                        mapping.confidence,
                        css_suggestion(target_selector, property_name, normalize_font_weight(expected)),
                    )
                    continue
                category = "visual" if property_name == "border-radius" else "typography"
                compare_numeric_property(
                    issues,
                    mapping,
                    figma_node,
                    page_node,
                    property_name,
                    category,
                    expected,
                    actual,
                    title,
                    property_name.replace("-", " ").title(),
                    target_selector,
                    focus_bbox,
                )

            for property_name, category, title in (
                ("color", "visual", "Text color mismatch"),
                ("background-color", "visual", "Fill color mismatch"),
                ("border-color", "visual", "Border color mismatch"),
            ):
                expected = figma_node.styles.get(property_name, "")
                actual = page_node.styles.get(property_name, "")
                if expected and actual:
                    compare_color_property(
                        issues,
                        mapping,
                        property_name,
                        category,
                        expected,
                        actual,
                        title,
                        focus_bbox,
                        target_selector,
                    )

            compare_shadow_property(
                issues,
                mapping,
                figma_node.styles.get("box-shadow", ""),
                page_node.styles.get("box-shadow", ""),
                focus_bbox,
                target_selector,
            )
            continue

        unmatched_bbox = figma_node.bbox
        severity = "P0" if figma_node.text or figma_node.image_ref or figma_node.data_ref else "P1"
        title = "Unmatched Figma node" if mapping.status != "matched" else "Unexpected mismatch"
        summary = (
            "The Figma node could not be matched to a unique DOM element."
            if mapping.status == "ambiguous"
            else "The Figma node has no stable DOM match."
        )
        add_issue(
            issues,
            severity,
            "content" if severity == "P0" else "layout",
            "missing-element",
            title,
            summary,
            unmatched_bbox,
            figma_node.label,
            mapping.reason,
            mapping.reason,
            mapping.mapping_id,
            max(mapping.confidence, 0.3),
            None,
        )

    matched_page_ids = {mapping.page_node_id for mapping in mappings if mapping.page_node_id}
    for page_node in page_nodes:
        if page_node.id in matched_page_ids:
            continue
        severity = "P0" if page_node.text or page_node.image_ref or page_node.data_ref else "P1"
        add_issue(
            issues,
            severity,
            "content" if severity == "P0" else "layout",
            "unexpected-element",
            "Unexpected extra page node",
            "A DOM node exists without a matching Figma reference.",
            page_node.bbox,
            "No Figma node",
            page_node.label,
            "extra node",
            None,
            0.78,
            None,
        )
    return issues


def dedupe_issues(issues: list[IssueRecord]) -> list[IssueRecord]:
    deduped: list[IssueRecord] = []
    for issue in sorted(
        issues,
        key=lambda item: (
            SEVERITY_RANK[item.severity],
            PROPERTY_ORDER.get(item.property, 99),
            item.confidence,
            item.bbox["width"] * item.bbox["height"],
        ),
        reverse=True,
    ):
        duplicate = False
        candidate_box = (issue.bbox["x"], issue.bbox["y"], issue.bbox["width"], issue.bbox["height"])
        for existing in deduped:
            existing_box = (existing.bbox["x"], existing.bbox["y"], existing.bbox["width"], existing.bbox["height"])
            if issue.property == existing.property and bbox_iou(candidate_box, existing_box) > 0.72:
                duplicate = True
                break
        if not duplicate:
            deduped.append(issue)
    deduped = sorted(
        deduped,
        key=lambda item: (
            -SEVERITY_RANK[item.severity],
            PROPERTY_ORDER.get(item.property, 99),
            item.bbox["y"],
            item.bbox["x"],
        ),
    )
    for index, issue in enumerate(deduped, start=1):
        issue.id = f"ISSUE-{index:03d}"
    return deduped


def add_visual_diff_issues(
    issues: list[IssueRecord],
    diff_regions: list[tuple[int, int, int, int]],
    reference: np.ndarray,
    actual: np.ndarray,
    color_tolerance: float,
) -> None:
    for region in diff_regions:
        if any(
            bbox_iou(region, (issue.bbox["x"], issue.bbox["y"], issue.bbox["width"], issue.bbox["height"])) > 0.35
            for issue in issues
        ):
            continue
        area = region[2] * region[3]
        if area < 160:
            continue
        reference_roi = crop_box(reference, region)
        actual_roi = crop_box(actual, region)
        expected_hex, expected_color = dominant_color(reference_roi)
        actual_hex, actual_color = dominant_color(actual_roi)
        color_delta = lab_distance(expected_color, actual_color)
        if color_delta > color_tolerance:
            delta = f"DeltaE {color_delta:.2f}"
        else:
            delta = f"{int(area)}px^2 residual"
        add_issue(
            issues,
            "P2",
            "visual",
            "pixel-diff",
            "Residual visual diff",
            "A residual visual diff remains after structured mapping checks.",
            region,
            expected_hex,
            actual_hex,
            delta,
            None,
            0.66,
            None,
        )


def serialize_mapping(mapping: MappingRecord) -> dict[str, Any]:
    return {
        "mapping_id": mapping.mapping_id,
        "figma_node_id": mapping.figma_node_id,
        "page_node_id": mapping.page_node_id,
        "status": mapping.status,
        "strategy": mapping.strategy,
        "confidence": mapping.confidence,
        "reason": mapping.reason,
        "figma_label": mapping.figma_label,
        "page_label": mapping.page_label,
    }


def serialize_issue(issue: IssueRecord) -> dict[str, Any]:
    return asdict(issue)


def summarize_key_issues(issues: list[IssueRecord]) -> list[dict[str, Any]]:
    return [
        {
            "id": issue.id,
            "severity": issue.severity,
            "property": issue.property,
            "title": issue.title,
            "delta": issue.delta,
            "mapping_id": issue.mapping_id,
        }
        for issue in issues[:3]
    ]


def build_markdown_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    rows = [
        "| ID | Severity | Property | Expected | Actual | Delta |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for issue in payload["issues"]:
        expected = str(issue["expected"]).replace("|", "\\|")
        actual = str(issue["actual"]).replace("|", "\\|")
        delta = str(issue["delta"]).replace("|", "\\|")
        rows.append(
            f"| {issue['id']} | {issue['severity']} | {issue['property']} | {expected} | {actual} | {delta} |"
        )
    return (
        "# Pixel Perfect UI Acceptance Report\n\n"
        f"- issue_count: {summary['issue_count']}\n"
        f"- severity_distribution: {json.dumps(summary['severity_distribution'], ensure_ascii=False)}\n"
        f"- mapping_summary: {json.dumps(summary['mapping_summary'], ensure_ascii=False)}\n\n"
        "## Diff Table\n"
        + "\n".join(rows)
        + "\n"
    )


def build_html_report(
    payload: dict[str, Any],
    design_b64: str,
    diff_b64: str,
    actual_b64: str,
) -> str:
    issues_json = json.dumps(payload["issues"], ensure_ascii=False)
    summary = payload["summary"]
    severity = summary["severity_distribution"]
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(payload["meta"]["label"])} pixel-perfect acceptance</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f4f6fb;
      --panel: #ffffff;
      --border: #d9deea;
      --text: #14213d;
      --muted: #667085;
      --shadow: 0 18px 36px rgba(15, 23, 42, 0.08);
      --radius: 18px;
      --p0: #d92d20;
      --p1: #f79009;
      --p2: #1570ef;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    main {{
      max-width: 1560px;
      margin: 0 auto;
      padding: 28px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 20px;
      margin-bottom: 20px;
    }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 12px;
      margin-top: 18px;
    }}
    .stat {{
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      background: #fbfcff;
    }}
    .stat strong {{
      display: block;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 6px;
    }}
    .stat span {{
      font-size: 20px;
      font-weight: 700;
    }}
    .three-pane {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 16px;
      align-items: start;
    }}
    .pane {{
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      background: #fff;
    }}
    .pane header {{
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      font-weight: 700;
      font-size: 14px;
    }}
    .pane-body {{
      position: relative;
      background:
        linear-gradient(45deg, #f8fafc 25%, transparent 25%, transparent 75%, #f8fafc 75%, #f8fafc),
        linear-gradient(45deg, #f8fafc 25%, transparent 25%, transparent 75%, #f8fafc 75%, #f8fafc);
      background-position: 0 0, 12px 12px;
      background-size: 24px 24px;
    }}
    .pane-body img {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .marker {{
      position: absolute;
      width: 26px;
      height: 26px;
      border-radius: 999px;
      border: 2px solid #fff;
      background: var(--p1);
      color: #fff;
      font-size: 12px;
      font-weight: 700;
      display: grid;
      place-items: center;
      transform: translate(-50%, -50%);
      cursor: pointer;
      box-shadow: 0 10px 20px rgba(15, 23, 42, 0.18);
    }}
    .marker[data-severity="P0"] {{ background: var(--p0); }}
    .marker[data-severity="P1"] {{ background: var(--p1); }}
    .marker[data-severity="P2"] {{ background: var(--p2); }}
    .tooltip {{
      position: absolute;
      min-width: 260px;
      max-width: 320px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.98);
      color: var(--text);
      box-shadow: 0 16px 28px rgba(15, 23, 42, 0.16);
      padding: 14px;
      pointer-events: none;
      opacity: 0;
      transition: opacity 120ms ease;
      z-index: 10;
    }}
    .tooltip.visible {{
      opacity: 1;
    }}
    .tooltip strong {{
      display: block;
      margin-bottom: 6px;
    }}
    .tooltip code {{
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 12px;
    }}
    .issue-table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 12px;
    }}
    .issue-table th,
    .issue-table td {{
      text-align: left;
      padding: 12px 10px;
      border-top: 1px solid var(--border);
      font-size: 14px;
      vertical-align: top;
    }}
    .severity-pill {{
      display: inline-flex;
      padding: 4px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      background: #eef2ff;
    }}
    .severity-pill[data-severity="P0"] {{ background: #fef3f2; color: var(--p0); }}
    .severity-pill[data-severity="P1"] {{ background: #fffaeb; color: var(--p1); }}
    .severity-pill[data-severity="P2"] {{ background: #eff8ff; color: var(--p2); }}
    .muted {{ color: var(--muted); }}
    @media (max-width: 1180px) {{
      .three-pane,
      .summary {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <section class="panel">
      <h1>{html.escape(payload["meta"]["label"])}</h1>
      <p class="muted">Audit-first pixel-perfect acceptance using structure, styles, and visual diff.</p>
      <div class="summary">
        <div class="stat"><strong>Issues</strong><span>{summary['issue_count']}</span></div>
        <div class="stat"><strong>P0</strong><span>{severity.get('P0', 0)}</span></div>
        <div class="stat"><strong>P1</strong><span>{severity.get('P1', 0)}</span></div>
        <div class="stat"><strong>P2</strong><span>{severity.get('P2', 0)}</span></div>
        <div class="stat"><strong>Matched</strong><span>{summary['mapping_summary']['matched']}</span></div>
      </div>
    </section>

    <section class="panel">
      <div class="three-pane">
        <div class="pane">
          <header>Design Reference</header>
          <div id="pane-design" class="pane-body">
            <img src="data:image/png;base64,{design_b64}" alt="Design reference">
          </div>
        </div>
        <div class="pane">
          <header>Pixel Diff</header>
          <div id="pane-diff" class="pane-body">
            <img src="data:image/png;base64,{diff_b64}" alt="Pixel diff">
          </div>
        </div>
        <div class="pane">
          <header>Implementation</header>
          <div id="pane-actual" class="pane-body">
            <img src="data:image/png;base64,{actual_b64}" alt="Implementation">
          </div>
        </div>
      </div>
      <div id="tooltip" class="tooltip"></div>
    </section>

    <section class="panel">
      <h2>Property-Level Diff</h2>
      <table class="issue-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Severity</th>
            <th>Property</th>
            <th>Expected</th>
            <th>Actual</th>
            <th>Delta</th>
            <th>CSS</th>
          </tr>
        </thead>
        <tbody>
          {"".join(
              f"<tr><td>{html.escape(issue['id'])}</td><td><span class='severity-pill' data-severity='{html.escape(issue['severity'])}'>{html.escape(issue['severity'])}</span></td><td>{html.escape(issue['property'])}</td><td>{html.escape(str(issue['expected']))}</td><td>{html.escape(str(issue['actual']))}</td><td>{html.escape(str(issue['delta']))}</td><td><code>{html.escape(issue.get('css_suggestion') or '')}</code></td></tr>"
              for issue in payload["issues"]
          ) or "<tr><td colspan='7' class='muted'>No issues detected.</td></tr>"}
        </tbody>
      </table>
    </section>
  </main>

  <script>
    const issues = {issues_json};
    const imageWidth = {payload["meta"]["width"]};
    const imageHeight = {payload["meta"]["height"]};
    const tooltip = document.getElementById("tooltip");
    const panes = ["pane-design", "pane-diff", "pane-actual"];

    function tooltipHtml(issue) {{
      const css = issue.css_suggestion ? `<div><strong>CSS</strong><code>${{issue.css_suggestion}}</code></div>` : "";
      return `
        <strong>${{issue.id}} · ${{issue.severity}} · ${{issue.property}}</strong>
        <div>${{issue.summary}}</div>
        <div><strong>Expected</strong> ${{issue.expected}}</div>
        <div><strong>Actual</strong> ${{issue.actual}}</div>
        <div><strong>Delta</strong> ${{issue.delta}}</div>
        ${{css}}
      `;
    }}

    function showTooltip(event, issue) {{
      tooltip.innerHTML = tooltipHtml(issue);
      tooltip.style.left = `${{Math.min(window.innerWidth - 340, event.pageX + 16)}}px`;
      tooltip.style.top = `${{event.pageY + 16}}px`;
      tooltip.classList.add("visible");
    }}

    function hideTooltip() {{
      tooltip.classList.remove("visible");
    }}

    function addMarkers(paneId) {{
      const pane = document.getElementById(paneId);
      issues.forEach((issue, index) => {{
        const marker = document.createElement("button");
        marker.className = "marker";
        marker.dataset.severity = issue.severity;
        marker.type = "button";
        marker.textContent = String(index + 1);
        const centerX = issue.bbox.x + issue.bbox.width / 2;
        const centerY = issue.bbox.y + issue.bbox.height / 2;
        marker.style.left = `${{(centerX / imageWidth) * 100}}%`;
        marker.style.top = `${{(centerY / imageHeight) * 100}}%`;
        marker.addEventListener("mouseenter", (event) => showTooltip(event, issue));
        marker.addEventListener("mouseleave", hideTooltip);
        marker.addEventListener("mousemove", (event) => showTooltip(event, issue));
        pane.appendChild(marker);
      }});
    }}

    panes.forEach(addMarkers);
  </script>
</body>
</html>
"""


def cleanup_output_dir(output_dir: Path) -> None:
    stale_files = [
        "report.md",
        "report.json",
        "report.html",
        "annotated.png",
        "overlay.png",
        "diff.png",
        "aligned-actual.png",
    ]
    for filename in stale_files:
        target = output_dir / filename
        if target.exists():
            target.unlink()


def build_fallback_snapshot(
    image: np.ndarray,
    screenshot_path: Path,
    prefix: str,
    valid_mask: np.ndarray | None,
    enable_ocr: bool,
    ocr_lang: str,
) -> dict[str, Any]:
    nodes = infer_nodes_from_image(image, prefix, valid_mask, enable_ocr, ocr_lang)
    return {
        "screenshot": str(screenshot_path),
        "tokens": {},
        "nodes": [
            {
                "id": node.id,
                "name": node.name,
                "type": node.kind,
                "text": node.text,
                "bbox": issue_bbox_dict(node.bbox),
                "styles": node.styles,
            }
            for node in nodes
        ],
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_output_dir(output_dir)

    figma_snapshot_path = Path(args.figma_snapshot_json).expanduser().resolve() if args.figma_snapshot_json else None
    page_snapshot_path = Path(args.page_snapshot_json).expanduser().resolve() if args.page_snapshot_json else None
    figma_snapshot = load_json(figma_snapshot_path)
    page_snapshot = load_json(page_snapshot_path)
    figma_base = figma_snapshot_path.parent if figma_snapshot_path else None
    page_base = page_snapshot_path.parent if page_snapshot_path else None

    design_path = resolve_path(args.design, None) or resolve_path(
        str(figma_snapshot.get("screenshot")) if figma_snapshot and figma_snapshot.get("screenshot") else None,
        figma_base,
    )
    actual_path = resolve_path(args.actual, None) or resolve_path(
        str(page_snapshot.get("screenshot")) if page_snapshot and page_snapshot.get("screenshot") else None,
        page_base,
    )
    if design_path is None or actual_path is None:
        raise SystemExit("A design screenshot and an implementation screenshot are required. Provide --design/--actual or snapshot JSON files with screenshot paths.")

    pxcompare_path = Path(args.pxcompare_json).expanduser().resolve() if args.pxcompare_json else None
    design_image, _ = read_image(design_path)
    actual_image, _ = read_image(actual_path)

    design_dpr, design_dpr_meta = resolve_dpr(design_path, args.dpr)
    actual_dpr, actual_dpr_meta = resolve_dpr(actual_path, args.dpr)
    resolved_dpr = max(design_dpr, actual_dpr)
    warnings: list[str] = []
    if resolved_dpr < 2:
        warnings.append("Detected 1x screenshots. Prefer 2x or 3x captures for more stable edge comparisons.")
    if design_dpr != actual_dpr:
        warnings.append(
            f"Design and implementation DPR differ (design={design_dpr}x, actual={actual_dpr}x). Ignore regions were computed using {resolved_dpr}x."
        )

    design_image, design_scale = resize_to_limit(design_image, args.max_side)
    actual_image, actual_scale = resize_to_limit(actual_image, args.max_side)
    valid_mask, system_ui_meta = build_pair_valid_mask(design_image, args.ignore_system_ui, args.platform, resolved_dpr)
    aligned_actual, alignment_meta, alignment_matrix = align_to_reference(design_image, actual_image, valid_mask, args.skip_align)
    enable_ocr = ocr_available(args.ocr)

    if figma_snapshot is None:
        figma_snapshot = build_fallback_snapshot(
            design_image,
            design_path,
            "figma",
            valid_mask,
            enable_ocr,
            args.ocr_lang,
        )
        warnings.append("No Figma snapshot JSON supplied. The comparator fell back to inferred nodes from the design screenshot.")
    if page_snapshot is None:
        page_snapshot = build_fallback_snapshot(
            actual_image,
            actual_path,
            "page",
            valid_mask,
            enable_ocr,
            args.ocr_lang,
        )
        warnings.append("No page snapshot JSON supplied. The comparator fell back to inferred nodes from the implementation screenshot.")

    figma_nodes = scale_nodes(normalize_nodes(figma_snapshot.get("nodes"), "figma"), design_scale)
    page_nodes = normalize_nodes(page_snapshot.get("nodes"), "page")
    page_nodes = scale_nodes(page_nodes, actual_scale)
    page_nodes = transform_nodes(page_nodes, alignment_matrix, design_image.shape[1], design_image.shape[0])

    diff_mask, ssim_score = analyze_difference_maps(design_image, aligned_actual, args.color_tolerance, valid_mask)
    pxcompare_regions, pxcompare_meta = load_pxcompare_regions(pxcompare_path, design_image.shape[1], design_image.shape[0])
    pxcompare_mask = mask_from_regions(design_image.shape[:2], pxcompare_regions)
    if valid_mask is not None and np.count_nonzero(pxcompare_mask) > 0:
        pxcompare_mask = cv2.bitwise_and(pxcompare_mask, pxcompare_mask, mask=valid_mask)
    if np.count_nonzero(pxcompare_mask) > 0:
        diff_mask = cv2.bitwise_or(diff_mask, pxcompare_mask)

    mappings = map_nodes(figma_nodes, page_nodes)
    issues = compare_nodes(mappings, figma_nodes, page_nodes, diff_mask)
    diff_regions = extract_diff_regions(diff_mask, args.min_region_area)
    add_visual_diff_issues(issues, diff_regions, design_image, aligned_actual, args.color_tolerance)
    issues = dedupe_issues(issues)

    overlay_image = render_overlay_mask(design_image, aligned_actual, diff_mask, valid_mask)
    diff_image = render_diff_image(design_image, aligned_actual, diff_mask, valid_mask)
    annotated_image = annotate_image(aligned_actual, issues)

    mapping_summary = Counter(mapping.status for mapping in mappings)
    summary = {
        "issue_count": len(issues),
        "severity_distribution": {
            "P0": sum(1 for issue in issues if issue.severity == "P0"),
            "P1": sum(1 for issue in issues if issue.severity == "P1"),
            "P2": sum(1 for issue in issues if issue.severity == "P2"),
        },
        "mapping_summary": {
            "matched": mapping_summary.get("matched", 0),
            "ambiguous": mapping_summary.get("ambiguous", 0),
            "unmatched": mapping_summary.get("unmatched", 0),
        },
        "top_issues": summarize_key_issues(issues),
        "fix_queue": [issue.id for issue in issues],
    }

    design_tokens = extract_design_tokens(figma_snapshot, figma_nodes)
    payload = {
        "summary": summary,
        "design_tokens": design_tokens,
        "mappings": [serialize_mapping(mapping) for mapping in mappings],
        "issues": [serialize_issue(issue) for issue in issues],
        "meta": {
            "label": args.label,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input_mode": "snapshot" if args.figma_snapshot_json or args.page_snapshot_json else "image-fallback",
            "design_path": str(design_path),
            "actual_path": str(actual_path),
            "figma_snapshot_json": str(figma_snapshot_path) if figma_snapshot_path else None,
            "page_snapshot_json": str(page_snapshot_path) if page_snapshot_path else None,
            "width": int(design_image.shape[1]),
            "height": int(design_image.shape[0]),
            "image_size": f"{design_image.shape[1]}x{design_image.shape[0]}",
            "alignment_method": alignment_meta["method"],
            "scaled_design": design_scale,
            "scaled_actual": actual_scale,
            "system_ui_ignored": system_ui_meta,
            "platform": args.platform,
            "dpr": resolved_dpr,
            "dpr_sources": {
                "design": design_dpr_meta,
                "actual": actual_dpr_meta,
                "resolved": resolved_dpr,
            },
            "pxcompare": pxcompare_meta,
            "ocr_mode": args.ocr,
            "ocr_available": enable_ocr,
            "ssim": round(ssim_score, 4),
            "required_artifacts": [
                "overlay.png",
                "diff.png",
                "annotated.png",
                "report.json",
                "report.html",
            ],
        },
        "warnings": warnings,
    }

    save_image(output_dir / "overlay.png", overlay_image)
    save_image(output_dir / "diff.png", diff_image)
    save_image(output_dir / "annotated.png", annotated_image)
    save_image(output_dir / "aligned-actual.png", aligned_actual)
    (output_dir / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text(build_markdown_report(payload), encoding="utf-8")
    (output_dir / "report.html").write_text(
        build_html_report(
            payload,
            image_to_base64(design_image),
            image_to_base64(diff_image),
            image_to_base64(aligned_actual),
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(output_dir / "report.html"),
                "json": str(output_dir / "report.json"),
                "overlay": str(output_dir / "overlay.png"),
                "diff": str(output_dir / "diff.png"),
                "annotated": str(output_dir / "annotated.png"),
                "issues": len(issues),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
