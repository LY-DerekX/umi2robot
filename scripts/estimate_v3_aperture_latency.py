"""Compare the two visible blue V3 finger pads with the magnetic encoder on moving frames.

Fit the stationary width-to-pixel relation in one temporal half, then score the other half.
Positive image_to_encoder_lag_ms means the encoder reading is stamped later than the image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory


def pad_separation(frame):
    image = frame.reformat(width=400, height=324, format="bgr24").to_ndarray()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (100, 104, 19), (125, 255, 255))
    mask[:155] = 0
    mask[294:] = 0
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    candidates = [[], []]
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if not (110 <= area <= 2100 and 6 <= width <= 72 and 14 <= height <= 81):
            continue
        local_y, local_x = np.nonzero(labels[y:y + height, x:x + width] == index)
        side = int(centres[index][0] >= 199.5)
        if np.std(local_x) < 1 or np.std(local_y) < 1:
            continue
        slant = np.corrcoef(local_x, local_y)[0, 1] * (2 * side - 1)
        if slant >= 0.25:
            candidates[side].append((centres[index], area, y, height))

    pairs = []
    for left, left_area, left_y, left_height in candidates[0]:
        for right, right_area, right_y, right_height in candidates[1]:
            asymmetry = abs(left[0] + right[0] - 399)
            top_difference = abs(left_y - right_y)
            if asymmetry > 38 or abs(left[1] - right[1]) > 19 or top_difference > 20:
                continue
            if max(left_area, right_area) > 2.3 * min(left_area, right_area) or abs(left_height - right_height) > 18:
                continue
            score = min(left_area, right_area) / (1 + top_difference / 15 + asymmetry / 25)
            pairs.append((score, right[0] - left[0]))
    return max(pairs)[1] if pairs else np.nan


def read(path):
    hands = ("robot0", "robot1")
    streams = {hand: {"encoder": [], "image": []} for hand in hands}
    decoders = {hand: av.CodecContext.create("h264", "r") for hand in hands}
    topics = [f"/{hand}/sensor/{tail}" for hand in hands for tail in ("magnetic_encoder", "camera0/compressed")]
    with open(path, "rb") as source:
        reader = make_reader(source, decoder_factories=[DecoderFactory()])
        for _, channel, _, message in reader.iter_decoded_messages(topics=topics):
            hand = channel.topic.split("/")[1]
            stamp = int(message.header.timestamp)
            if channel.topic.endswith("magnetic_encoder"):
                streams[hand]["encoder"].append((stamp, float(message.value)))
            else:
                try:
                    frames = decoders[hand].decode(av.Packet(bytes(message.data)))
                except av.error.InvalidDataError:
                    continue
                for frame in frames:
                    streams[hand]["image"].append((stamp, pad_separation(frame)))
    return streams


def evaluate(stream):
    out = {"decoded_images": len(stream["image"]), "detected": 0}
    if len(stream["encoder"]) < 2 or not stream["image"]:
        return out
    encoder_time, width = np.asarray(stream["encoder"], dtype=float).T
    image_time, separation = np.asarray(stream["image"], dtype=float).T
    origin = image_time[0]
    image_time = (image_time - origin) / 1e9
    encoder_time = (encoder_time - origin) / 1e9
    usable = np.isfinite(separation) & (image_time > encoder_time[0] + 0.2) & (image_time < encoder_time[-1] - 0.2)
    image_time, separation = image_time[usable], separation[usable]
    out["detected"] = int(len(image_time))
    if len(image_time) < 50:
        return out

    width_mm = width * 1000
    lag_ms = np.arange(-145, 146, 2)

    def interpolated(shift_s):
        return np.interp(image_time + shift_s, encoder_time, width_mm)

    current_width = interpolated(0)
    stationary = abs(interpolated(0.05) - interpolated(-0.05)) < 0.5
    moving = abs(interpolated(0.08) - interpolated(-0.08)) / 0.16 > 25
    first_half = image_time < np.median(image_time)
    scores, counts, fit_errors = [], [], []
    for train_half in (first_half, ~first_half):
        train = train_half & stationary
        if train.sum() < 15 or np.ptp(current_width[train]) < 15:
            continue
        model = np.polynomial.Polynomial.fit(current_width[train], separation[train], 2)
        for _ in range(3):
            residual = abs(model(current_width) - separation)
            mask = train & (residual < max(1.25, 3 * np.median(residual[train])))
            if mask.sum() < 10 or np.ptp(current_width[mask]) < 15:
                break
            model = np.polynomial.Polynomial.fit(current_width[mask], separation[mask], 2)
        if mask.sum() < 10 or np.ptp(current_width[mask]) < 15:
            continue
        if np.corrcoef(separation[mask], current_width[mask])[0, 1] < 0.95:
            continue
        test = ~train_half & moving & (current_width > min(current_width[mask])) & (current_width < max(current_width[mask]))
        if test.sum() < 12:
            continue
        error = np.stack([abs(model(interpolated(ms / 1000)[test]) - separation[test]) for ms in lag_ms])
        scores.append(error)
        counts.append([int(mask.sum()), int(test.sum())])
        fit_errors.append(float(np.median(abs(model(current_width[mask]) - separation[mask]))))
    if scores:
        objective = np.median(np.concatenate(scores, axis=1), axis=1)
        out.update(validation_counts=counts, stationary_fit_median_px=fit_errors,
                   image_to_encoder_lag_ms=float(lag_ms[np.argmin(objective)]),
                   moving_median_px_at_best=float(objective.min()),
                   moving_median_px_at_plus_1_ms=float(objective[len(objective) // 2]),
                   moving_median_px_at_edges=[float(objective[0]), float(objective[-1])],
                   fold_lags_ms=[float(lag_ms[np.argmin(np.median(error, axis=1))]) for error in scores])
    return out


def run(path):
    cv2.setNumThreads(1)
    return {"path": str(path), "hands": {hand: evaluate(stream) for hand, stream in read(path).items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    for path in parser.parse_args().recordings:
        print(json.dumps(run(path), allow_nan=False), flush=True)
