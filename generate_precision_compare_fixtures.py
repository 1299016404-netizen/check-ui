#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw, ImageFont


FONT_CANDIDATES = {
    "regular": [
        "DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ],
    "bold": [
        "DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
    ],
}
STYLE_ALIASES = {
    "fontSize": "font-size",
    "font-size": "font-size",
    "fontWeight": "font-weight",
    "font-weight": "font-weight",
    "lineHeight": "line-height",
    "line-height": "line-height",
    "color": "color",
    "fill": "background-color",
    "backgroundColor": "background-color",
    "background-color": "background-color",
    "borderRadius": "border-radius",
    "border-radius": "border-radius",
    "borderColor": "border-color",
    "border-color": "border-color",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic PNG and snapshot fixtures for check-ui precision compare tests.")
    parser.add_argument(
        "--fixtures-dir",
        default=str(Path(__file__).resolve().parents[1] / "fixtures"),
        help="Directory containing precision-compare fixture JSON files.",
    )
    parser.add_argument("--output", required=True, help="Directory where generated fixture folders will be written.")
    parser.add_argument("--fixture", help="Optional fixture basename to generate, e.g. precision-compare.desktop.json")
    return parser.parse_args()


def load_font(size: int, weight: str) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    family = "bold" if str(weight).strip() in {"600", "700", "800", "900", "bold"} else "regular"
    for candidate in FONT_CANDIDATES.get(family, FONT_CANDIDATES["regular"]):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def normalize_bbox(node: dict[str, Any]) -> tuple[int, int, int, int]:
    if "bbox" in node:
        bbox = node["bbox"]
        if isinstance(bbox, dict):
            return (
                int(bbox["x"]),
                int(bbox["y"]),
                int(bbox["width"]),
                int(bbox["height"]),
            )
        return (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    return (
        int(node["x"]),
        int(node["y"]),
        int(node["width"]),
        int(node["height"]),
    )


def normalize_styles(node: dict[str, Any]) -> dict[str, Any]:
    raw = node.get("styles") or {}
    normalized: dict[str, Any] = {}
    for key, value in raw.items():
        canonical = STYLE_ALIASES.get(key)
        if canonical:
            normalized[canonical] = value
    return normalized


def style_px(styles: dict[str, Any], key: str, fallback: int) -> int:
    value = styles.get(key)
    if value is None:
        return fallback
    text = str(value).strip()
    if text.endswith("px"):
        text = text[:-2]
    try:
        return int(round(float(text)))
    except ValueError:
        return fallback


def style_color(styles: dict[str, Any], key: str, fallback: str) -> str:
    value = styles.get(key)
    if not value:
        return fallback
    text = str(value).strip()
    if text.startswith("rgba"):
        start = text.index("(") + 1
        end = text.index(")")
        parts = [part.strip() for part in text[start:end].split(",")]
        return f"rgba({', '.join(parts)})"
    try:
        rgb = ImageColor.getrgb(text)
        return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"
    except ValueError:
        return fallback


def draw_node(draw: ImageDraw.ImageDraw, node: dict[str, Any]) -> None:
    styles = normalize_styles(node)
    x, y, width, height = normalize_bbox(node)
    x1 = x + width
    y1 = y + height
    kind = str(node.get("type") or "FRAME").upper()
    if kind == "TEXT":
        font = load_font(style_px(styles, "font-size", 16), styles.get("font-weight", "400"))
        fill = style_color(styles, "color", "#101828")
        draw.text((x, y), str(node.get("text") or ""), font=font, fill=fill)
        return
    fill = style_color(styles, "background-color", "#FFFFFF")
    radius = style_px(styles, "border-radius", 0)
    outline = None
    if styles.get("border-color"):
        outline = style_color(styles, "border-color", "#D0D5DD")
    draw.rounded_rectangle((x, y, x1, y1), radius=radius, fill=fill, outline=outline)


def render_scene(scene: dict[str, Any], canvas: dict[str, Any]) -> Image.Image:
    image = Image.new("RGB", (int(canvas["width"]), int(canvas["height"])), canvas["background"])
    draw = ImageDraw.Draw(image)
    for node in scene["nodes"]:
        draw_node(draw, node)
    return image


def write_snapshot(scene: dict[str, Any], screenshot_path: Path) -> dict[str, Any]:
    nodes = []
    for node in scene["nodes"]:
        if node.get("compare", True) is False:
            continue
        nodes.append(node)
    return {
        "screenshot": str(screenshot_path),
        "tokens": scene.get("tokens", {}),
        "nodes": nodes,
    }


def write_fixture(spec_path: Path, output_dir: Path) -> None:
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    fixture_dir = output_dir / payload["name"]
    fixture_dir.mkdir(parents=True, exist_ok=True)

    design_path = fixture_dir / "design.png"
    actual_path = fixture_dir / "actual.png"
    figma_snapshot_path = fixture_dir / "figma_snapshot.json"
    page_snapshot_path = fixture_dir / "page_snapshot.json"

    render_scene(payload["figma"], payload["canvas"]).save(design_path)
    render_scene(payload["page"], payload["canvas"]).save(actual_path)
    figma_snapshot_path.write_text(
        json.dumps(write_snapshot(payload["figma"], design_path), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    page_snapshot_path.write_text(
        json.dumps(write_snapshot(payload["page"], actual_path), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (fixture_dir / "spec.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    fixtures_dir = Path(args.fixtures_dir).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.fixture:
        fixtures = [fixtures_dir / args.fixture]
    else:
        fixtures = sorted(fixtures_dir.glob("precision-compare.*.json"))

    for spec_path in fixtures:
        if not spec_path.exists():
            raise FileNotFoundError(f"Fixture spec not found: {spec_path}")
        write_fixture(spec_path, output_dir)

    print(json.dumps({"ok": True, "generated": [path.name for path in fixtures]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
