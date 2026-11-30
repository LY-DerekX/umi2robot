"""Export reproducible image evidence for a recorded V4 aperture inspection.

This is a visual inspection aid, not TCP calibration. It never changes source
configuration or promotes a guessed geometry to verified calibration. Width is
matched by nearest *recorded Header time*, without interpolation or an exposure
timing claim. Original pixels are kept for selected detail frames; contact-sheet
thumbnails preserve aspect ratio and are not a metric measurement surface.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from umi2robot.io.mcap_stream import field, timestamp_ns
from umi2robot.io.video import decoded_mcap_frames


def read_stream(root, name):
    table = pq.read_table(root / f"stream_{name}.parquet")
    data = {name: table[name].to_numpy() for name in table.column_names}
    valid = data["valid"]
    return {name: values[valid] for name, values in data.items()}


def nearest_indices(source_ns, target_ns):
    """Integer-ns nearest match, resolving exact ties to the earlier sample."""
    right = np.searchsorted(source_ns, target_ns)
    right = np.minimum(right, len(source_ns) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(source_ns[left] - target_ns) <=
                    np.abs(source_ns[right] - target_ns), left, right)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def font(size):
    candidate = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(candidate), size) if candidate.exists() else ImageFont.load_default()


def make_sheets(rows, thumbnails, out, hand, origin_ns):
    columns, per_page = 4, 20
    tile_w, tile_h, label_h, title_h = 400, 325, 66, 60
    paths = []
    for page_start in range(0, len(rows), per_page):
        page = rows[page_start:page_start + per_page]
        canvas = Image.new("RGB", (columns * tile_w, title_h + math.ceil(len(page) / columns) * (tile_h + label_h)), "#171b22")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 7), f"V4 {hand} | recorded aperture inspection | origin Header ns {origin_ns}", fill="white", font=font(18))
        draw.text((10, 31), "t: seconds from origin; w: nearest recorded width; dt: width Header - image Header. No px-to-mm mapping.", fill="#dddddd", font=font(14))
        for offset, row in enumerate(page):
            x, y = (offset % columns) * tile_w, title_h + (offset // columns) * (tile_h + label_h)
            canvas.paste(thumbnails[row["frame_index"]], (x, y))
            label = (f"{hand} #{row['frame_index']}  t={row['relative_time_s']:.3f}s\n"
                     f"w={row['width_m'] * 1000:.3f} mm  dt={row['pairing_delta_ns'] / 1e6:+.3f} ms\n"
                     f"{' | '.join(row['selection_reasons'])}")
            draw.multiline_text((x + 6, y + tile_h + 3), label, fill="white", font=font(14), spacing=2)
        path = out / f"{hand}_contact_sheet_{page_start // per_page + 1:02d}.jpg"
        canvas.save(path, quality=95, subsampling=0)
        paths.append(str(path))
    return paths


def measure_minimum_blue_pad_projection(report, out):
    """Measure a visible silhouette only, never a physical aperture in metres.

    The manually inspected near-minimum frames show dark-blue pads in this ROI.
    Different colour thresholds expose segmentation sensitivity; each scanline
    is measured separately because oblique projection makes its gap vary.
    """
    if report["recording_id"] != "3b25dc72634f9ee1be72":
        payload = {"status": "skipped", "reason": "The manually inspected pixel ROI only applies to recording 3b25dc72634f9ee1be72"}
        (out / "pixel_measurements.json").write_text(json.dumps(payload, indent=2) + "\n")
        return payload
    results = {}
    cases = [(hand, row) for hand, result in report["hands"].items()
             for row in result["frames"] if row["full_resolution_png"] and
             ("width q0" in row["selection_reasons"] or
              (hand == "right" and row["frame_index"] in (696, 702)))]
    for hand, row in cases:
        key = f"{hand}_frame_{row['frame_index']:04d}"
        if hand == "right" and row["frame_index"] == 696:
            crop = Image.open(row["full_resolution_png"]).convert("RGB").crop((600, 720, 1120, 1070))
            warning = Image.new("RGB", (520, 395), "#171b22")
            warning.paste(crop, (0, 45))
            draw = ImageDraw.Draw(warning)
            draw.text((6, 4), "UNRESOLVED: near-closed seam; colour masks bridge.", font=font(15), fill="#ffdc38")
            draw.text((6, 24), "No numeric physical gap assigned.", font=font(15), fill="white")
            crop_path = out / f"{key}_pad_projection.png"
            warning.save(crop_path)
            results[key] = {"hand": hand, "frame_index": row["frame_index"],
                            "relative_time_s": row["relative_time_s"], "width_m": row["width_m"],
                            "status": "unresolved", "measurements": [],
                            "annotated_crop": str(crop_path),
                            "reason": "Manual full-resolution review finds a near-closed dark seam, but blue colour masks bridge the seam. Two opposing physical contact-surface edges are not reliably resolved; no numeric physical gap is assigned."}
            continue
        picture = Image.open(row["full_resolution_png"]).convert("RGB")
        if picture.size != (1600, 1300):
            results[key] = {"status": "skipped", "reason": "Inspection ROI is specific to the observed 1600x1300 frames"}
            continue
        rgb = np.asarray(picture).astype(np.int16)
        blueness = rgb[:, :, 2] - np.maximum(rgb[:, :, 0], rgb[:, :, 1])
        measurements = []
        def edge(y, x0, x1, threshold, inner_right):
            values = (blueness[y, x0:x1] >= threshold) & (rgb[y, x0:x1, 2] >= 40)
            transitions = np.diff(np.r_[False, values, False].astype(np.int8))
            starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
            runs = [(int(a), int(b)) for a, b in zip(starts, stops) if b - a >= 4]
            if not runs:
                return None
            a, b = max(runs, key=lambda run: run[1] - run[0])
            return x0 + (b - 1 if inner_right else a)
        for y in (860, 900, 980):
            for threshold in (8, 12, 16):
                left = edge(y, 730, 806, threshold, True)
                right = edge(y, 806, 880, threshold, False)
                measurements.append({"row_y_px": y, "blue_excess_threshold": threshold,
                                     "left_inner_blue_edge_x_px": left, "right_inner_blue_edge_x_px": right,
                                     "edge_separation_px": None if left is None or right is None else right - left})
        draw = ImageDraw.Draw(picture)
        for m in measurements:
            if m["blue_excess_threshold"] != 12 or m["edge_separation_px"] is None:
                continue
            y, left, right = m["row_y_px"], m["left_inner_blue_edge_x_px"], m["right_inner_blue_edge_x_px"]
            draw.line((left, y, right, y), fill="#ffdc38", width=2)
            draw.text((right + 10, y - 8), f"y={y}: {right-left}px", font=font(16), fill="#ffdc38")
        crop_path = out / f"{key}_pad_projection.png"
        picture.crop((600, 720, 1120, 1070)).save(crop_path)
        results[key] = {"hand": hand, "frame_index": row["frame_index"], "relative_time_s": row["relative_time_s"],
                         "width_m": row["width_m"], "measurements": measurements,
                         "annotated_crop": str(crop_path), "crop_xyxy_original_pixels": [600, 720, 1120, 1070]}
    payload = {"measurement": "Projected separation of visible blue pad silhouette edges in the original decoded image; NOT physical opposing contact-surface separation.",
               "method": "At y=860/900/980, threshold B-max(R,G)>=8/12/16 and B>=40. Select longest contiguous run >=4px within left x=[730,806) and right x=[806,880); report right-run left edge minus left-run right edge. Manual ROI applies only to inspected near-minimum frames. Row 940 is excluded because shading caused the mask to lose a pad edge. Right frame 696 is unresolved because colour masks bridge the near-closed seam.",
               "limitations": ["Colour threshold sensitivity is not total physical or image uncertainty.",
                               "Perspective, pad thickness, dark edges, object occlusion and distortion prevent a direct millimetre interpretation.",
                               "Near-minimum frames occur during object grasp attempts, not demonstrated empty-gripper calibration.",
                               "The first right-hand width minimum is a closing transient; later frames must be inspected before interpreting a static aperture offset."],
               "frames": results}
    (out / "pixel_measurements.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def inspect(normalized, out, uniform_count=24, quantiles=None, extra_times=None):
    normalized, out = Path(normalized).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((normalized / "meta.json").read_text())
    quantiles = quantiles if quantiles is not None else [0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1]
    extra_times = extra_times or {}
    images = {hand: read_stream(normalized, f"image.{hand}") for hand in ("left", "right")}
    origin_ns = min(int(stream["t_ns"][0]) for stream in images.values())
    results = {}
    source_hashes = {}
    for hand in ("left", "right"):
        img, width = images[hand], read_stream(normalized, f"width.{hand}")
        if not np.all(np.diff(img["t_ns"]) > 0) or not np.all(np.diff(width["t_ns"]) > 0):
            raise ValueError("Inspection requires strictly increasing recorded Header times")
        if not np.all(np.isfinite(width["v0"])):
            raise ValueError("Valid opening stream contains a nonfinite value")
        width_indices = nearest_indices(width["t_ns"], img["t_ns"])
        paired_width = width["v0"][width_indices]
        selections = defaultdict(list)
        detail_rows = set()
        for q in quantiles:
            target = np.quantile(width["v0"], q)
            row = int(np.argmin(np.abs(paired_width - target)))
            selections[row].append(f"width q{q:g}")
            if q in (0, .1, .5, .9, 1):
                detail_rows.add(row)
        targets = np.linspace(0, int(img["t_ns"][-1] - img["t_ns"][0]), uniform_count).astype(np.int64) + img["t_ns"][0]
        for i, row in enumerate(nearest_indices(img["t_ns"], targets)):
            selections[int(row)].append(f"uniform {i + 1}/{uniform_count}")
        for seconds in extra_times.get(hand, []):
            row = int(nearest_indices(img["t_ns"], np.asarray([origin_ns + round(seconds * 1e9)], dtype=np.int64))[0])
            selections[row].append(f"requested t={seconds:g}s")
            detail_rows.add(row)
        rows = []
        for index in sorted(selections):
            wi, frame_index = int(width_indices[index]), int(img["frame_index"][index])
            rows.append({
                "hand": hand, "frame_index": frame_index,
                "image_header_ns": int(img["t_ns"][index]),
                "relative_time_s": float((img["t_ns"][index] - origin_ns) / 1e9),
                "width_header_ns": int(width["t_ns"][wi]), "width_m": float(width["v0"][wi]),
                "pairing_delta_ns": int(width["t_ns"][wi] - img["t_ns"][index]),
                "pairing_error_ns": int(abs(width["t_ns"][wi] - img["t_ns"][index])),
                "selection_reasons": selections[index],
                "full_resolution_png": str(out / f"{hand}_frame_{frame_index:04d}.png") if index in detail_rows else None,
            })
        desired = {row["frame_index"]: row for row in rows}
        locator = meta["streams"][f"image.{hand}"]["locator"]
        raw = Path(locator["file"])
        if str(raw) not in source_hashes:
            source_hashes[str(raw)] = sha256(raw)
        thumbnails, checked, count = {}, 0, 0
        for frame_index, decoded in enumerate(decoded_mcap_frames(str(raw), locator["topic"], locator["codec"], locator.get("data_field", "data"))):
            count += 1
            if frame_index not in desired:
                continue
            row = desired[frame_index]
            actual_header = timestamp_ns(field(decoded.source.msg, "header.timestamp"), "ns")
            if actual_header != row["image_header_ns"]:
                raise ValueError(f"{hand} frame {frame_index}: decoded source Header does not match normalized display index")
            rgb = decoded.frame.to_ndarray(format="rgb24")
            picture = Image.fromarray(rgb)
            row["decoded_size"] = [picture.width, picture.height]
            if row["full_resolution_png"]:
                picture.save(row["full_resolution_png"])
            picture.thumbnail((400, 325), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (400, 325), "black")
            tile.paste(picture, ((400 - picture.width) // 2, (325 - picture.height) // 2))
            thumbnails[frame_index] = tile
            checked += 1
        if checked != len(rows) or count != len(img["t_ns"]):
            raise ValueError(f"{hand}: decoded/selected frame count mismatch ({count}, {checked})")
        sheet_paths = make_sheets(rows, thumbnails, out, hand, origin_ns)
        results[hand] = {"source_topic": locator["topic"], "decoded_frame_count": count,
                         "image_time_range_ns": [int(img['t_ns'][0]), int(img['t_ns'][-1])],
                         "width_range_m": [float(width['v0'].min()), float(width['v0'].max())],
                         "selected_frame_count": checked,
                         "max_selected_pairing_error_ms": max(row['pairing_error_ns'] for row in rows) / 1e6,
                         "camera_calibration": meta.get("camera", {}).get(hand, {}),
                         "contact_sheets": sheet_paths, "frames": rows}
    report = {"schema_version": "v4-aperture-image-inspection-1", "recording_id": meta["recording_id"],
              "normalized_directory": str(normalized), "source_sha256": source_hashes,
              "relative_time_origin_header_ns": origin_ns,
              "method": "Full decode with existing PTS-provenance decoder; selected decoded-frame Header is checked against normalized frame index. Nearest valid width Header; exact ties use earlier sample. Quantiles use the width stream, then select the image whose paired width is nearest that quantile. Time samples are uniform in recorded Header time.",
              "limitations": ["Header pairing does not establish simultaneous exposure or a hardware clock calibration.",
                              "No pixel-to-metre conversion is inferred. Recorded camera calibration resolution differs from decoded image resolution.",
                              "Object contact, occlusion, interchangeable gripper tips and oblique views must be assessed visually.",
                              "This report does not verify a TCP transform or authorize strict dataset release."],
              "hands": results}
    (out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    measure_minimum_blue_pad_projection(report, out)
    csv_columns = ["hand", "frame_index", "image_header_ns", "relative_time_s", "width_header_ns", "width_m", "pairing_delta_ns", "pairing_error_ns", "selection_reasons", "full_resolution_png"]
    with (out / "selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        for value in results.values():
            for row in value["frames"]:
                writer.writerow({**row, "selection_reasons": "; ".join(row["selection_reasons"])})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--uniform-count", type=int, default=24)
    parser.add_argument("--extra-time", action="append", default=[], metavar="HAND:SECONDS", help="Additional full-resolution frame at time relative to the first image Header")
    args = parser.parse_args()
    extra = defaultdict(list)
    for item in args.extra_time:
        hand, seconds = item.split(":", 1)
        if hand not in ("left", "right"):
            parser.error("extra-time hand must be left or right")
        extra[hand].append(float(seconds))
    if args.uniform_count < 2:
        parser.error("uniform-count must be at least 2")
    report = inspect(args.normalized, args.out, args.uniform_count, extra_times=extra)
    print(json.dumps({hand: {key: value for key, value in result.items() if key in ('decoded_frame_count', 'selected_frame_count', 'width_range_m', 'max_selected_pairing_error_ms', 'contact_sheets')} for hand, result in report['hands'].items()}, indent=2))
