import argparse
import csv
import ctypes
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

def put_text(img, text, pos, scale, color, outline=False, outline_color=(0, 0, 0)):
    if outline:
        cv2.putText(img, text, pos, FONT, scale, outline_color, 4, cv2.LINE_AA)
    cv2.putText(img, text, pos, FONT, scale, color, 2, cv2.LINE_AA if outline else cv2.LINE_8)

def image_files(directory):
    return {p.name: p for p in Path(directory).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}

def chessboard_points(image, pattern, refine=True):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, pattern, CB_FLAGS)
    if not found:
        return None
    if not refine:
        return corners
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

def calibrate(args):
    left_images, right_images = image_files(args.left_dir), image_files(args.right_dir)
    names = sorted(left_images.keys() & right_images.keys())
    if not names:
        raise ValueError("No matching image filenames found in the left and right folders.")
    pattern = (args.pattern_cols, args.pattern_rows)
    template = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    template[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    template *= args.square_size_cm
    obj_pts, left_pts, right_pts = [], [], []
    rect_pair, image_size = None, None
    for name in names:
        left, right = cv2.imread(str(left_images[name])), cv2.imread(str(right_images[name]))
        if left is None or right is None:
            print("Skipping unreadable pair:", name)
            continue
        if left.shape[:2] != right.shape[:2]:
            print("Skipping pair with different image sizes:", name)
            continue
        size = (left.shape[1], left.shape[0])
        if image_size is not None and size != image_size:
            print("Skipping pair with inconsistent image size:", name)
            continue
        lc, rc = chessboard_points(left, pattern), chessboard_points(right, pattern)
        if lc is None or rc is None:
            print("Chessboard not found in both images; skipping:", name)
            continue
        image_size = size
        obj_pts.append(template.copy())
        left_pts.append(lc)
        right_pts.append(rc)
        rect_pair = rect_pair or (left, right)
    if len(obj_pts) < 8:
        raise ValueError("At least 8 valid stereo pairs are required; capture more varied chessboard views.")
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    left_rms, lk, ld, _, _ = cv2.calibrateCamera(obj_pts, left_pts, image_size, None, None)
    right_rms, rk, rd, _, _ = cv2.calibrateCamera(obj_pts, right_pts, image_size, None, None)
    stereo_rms, lk, ld, rk, rd, rot, trans, _, _ = cv2.stereoCalibrate(
        obj_pts, left_pts, right_pts, lk, ld, rk, rd, image_size,
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)
    # alpha=1 keeps the full image (no zoom/crop); black borders may appear at the edges.
    rect_l, rect_r, proj_l, proj_r, q, _, _ = cv2.stereoRectify(
        lk, ld, rk, rd, image_size, rot, trans, flags=cv2.CALIB_ZERO_DISPARITY, alpha=1)
    map_lx, map_ly = cv2.initUndistortRectifyMap(lk, ld, rect_l, proj_l, image_size, cv2.CV_32FC1)
    map_rx, map_ry = cv2.initUndistortRectifyMap(rk, rd, rect_r, proj_r, image_size, cv2.CV_32FC1)
    check_l = cv2.remap(rect_pair[0], map_lx, map_ly, cv2.INTER_LINEAR)
    check_r = cv2.remap(rect_pair[1], map_rx, map_ry, cv2.INTER_LINEAR)
    lcp, rcp = chessboard_points(check_l, pattern), chessboard_points(check_r, pattern)
    check_image = np.hstack((check_l, check_r))
    for y in range(0, image_size[1], 40):
        cv2.line(check_image, (0, y), (image_size[0] * 2 - 1, y), (0, 255, 0), 1)
    if lcp is not None and rcp is not None:
        lxy, rxy = lcp.reshape(-1, 2), rcp.reshape(-1, 2)
        errors = np.abs(lxy[:, 1] - rxy[:, 1])
        for lp, rp in zip(lxy, rxy):
            p_l = tuple(np.round(lp).astype(int))
            p_r = (int(round(rp[0])) + image_size[0], int(round(rp[1])))
            cv2.circle(check_image, p_l, 4, (0, 255, 0), -1)
            cv2.circle(check_image, p_r, 4, (0, 255, 0), -1)
            cv2.line(check_image, p_l, p_r, (0, 0, 255), 1)
        print("Rectification corner vertical error: mean {:.3f} px, max {:.3f} px".format(
            float(np.mean(errors)), float(np.max(errors))))
    else:
        print("Warning: could not redetect the chessboard after rectification; "
              "the saved check image has guide lines only.")
    if not cv2.imwrite(args.rectification_output, check_image):
        raise OSError("Could not write rectification check image: {}".format(args.rectification_output))
    print("Saved rectification check image:", args.rectification_output)
    baseline_cm = float(np.linalg.norm(trans))
    if not math.isfinite(baseline_cm) or baseline_cm <= 1e-4:
        raise ValueError("The estimated stereo baseline is zero or invalid; check paired images "
                         "and chessboard coverage.")
    np.savez_compressed(
        args.output, image_size=np.array(image_size), square_size_cm=np.array(args.square_size_cm),
        left_k=lk, left_d=ld, right_k=rk, right_d=rd, rotation=rot, translation=trans,
        rect_left=rect_l, rect_right=rect_r, proj_left=proj_l, proj_right=proj_r, q=q,
        map_lx=map_lx, map_ly=map_ly, map_rx=map_rx, map_ry=map_ry,
        left_rms=np.array(left_rms), right_rms=np.array(right_rms), stereo_rms=np.array(stereo_rms))
    print("Valid stereo pairs:", len(obj_pts))
    print("Left calibration RMS (px): {:.4f}".format(left_rms))
    print("Right calibration RMS (px): {:.4f}".format(right_rms))
    print("Stereo calibration RMS (px): {:.4f}".format(stereo_rms))
    print("Baseline: {:.3f} cm".format(baseline_cm))
    print("Saved calibration:", args.output)

def disparity_map(left, right, matcher):
    gl, gr = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    return matcher.compute(gl, gr).astype(np.float32) / 16.0

def disparity_preview(disparity, min_disparity):
    valid = np.isfinite(disparity) & (disparity > min_disparity + 0.5)
    empty = np.zeros(disparity.shape + (3,), dtype=np.uint8)
    if not np.any(valid):
        return empty
    values = np.where(valid, disparity, 0).astype(np.float32)
    low, high = np.percentile(values[valid], [2, 98])
    if high <= low:
        return empty
    gray = np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    # Fill only small holes (preview only); large empty areas stay black.
    valid_u8 = valid.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fillable = cv2.morphologyEx(valid_u8, cv2.MORPH_CLOSE, kernel)
    holes = cv2.bitwise_and(fillable, cv2.bitwise_not(valid_u8))
    gray = cv2.inpaint(gray, holes, 5, cv2.INPAINT_TELEA)
    gray = cv2.bilateralFilter(gray, 9, 40, 9)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_HOT)
    colored[fillable == 0] = 0
    return colored

def point_3d(points_3d, valid_depth, point, radius=3):
    """Median 3D position (cm) around a clicked pixel; None if depth is invalid."""
    if point is None:
        return None
    x, y = point
    if not (0 <= x < points_3d.shape[1] and 0 <= y < points_3d.shape[0]):
        return None
    # Widen the search window until enough valid depth pixels are found.
    for r in (radius, radius * 2, radius * 4):
        y0, x0 = max(0, y - r), max(0, x - r)
        ys, xs = slice(y0, y + r + 1), slice(x0, x + r + 1)
        patch, mask = points_3d[ys, xs], valid_depth[ys, xs]
        if np.count_nonzero(mask) >= 5:
            return np.median(patch[mask], axis=0)
    return None

def point_distances(points, points_3d, valid_depth):
    """3D position of each point and the delta vector of each consecutive pair."""
    coords = [point_3d(points_3d, valid_depth, p) for p in points]
    segments = [None if a is None or b is None else b - a
                for a, b in zip(coords, coords[1:])]
    return coords, segments

def draw_points(image, points, coords, segments):
    for i in range(1, len(points)):
        a, b, delta = points[i - 1], points[i], segments[i - 1]
        color = (0, 0, 255) if delta is None else (0, 255, 0)
        label = "n/a" if delta is None else "{:.1f} cm".format(float(np.linalg.norm(delta)))
        cv2.line(image, a, b, color, 2, cv2.LINE_AA)
        put_text(image, label, ((a[0] + b[0]) // 2 + 6, (a[1] + b[1]) // 2 - 6),
                 0.72, (35, 35, 35), outline=True, outline_color=(255, 255, 255))
    for i, (p, xyz) in enumerate(zip(points, coords), 1):
        cv2.circle(image, p, 5, (0, 0, 255) if xyz is None else (0, 255, 0), -1, cv2.LINE_AA)
        put_text(image, str(i), (p[0] + 8, p[1] - 8), 0.72, (35, 35, 35),
                 outline=True, outline_color=(255, 255, 255))

def load_calibration(path):
    with np.load(path) as data:
        calibration = {name: data[name] for name in data.files}
    aliases = {
        "image_size": "img_size", "left_k": "K_l", "left_d": "dist_l",
        "right_k": "K_r", "right_d": "dist_r", "rotation": "R",
        "translation": "T", "q": "Q",
    }
    legacy = "image_size" not in calibration and "img_size" in calibration
    for name, old_name in aliases.items():
        if name not in calibration and old_name in calibration:
            calibration[name] = calibration[old_name]
    if not legacy:
        return calibration
    required = ("image_size", "left_k", "left_d", "right_k", "right_d", "rotation", "translation")
    missing = [name for name in required if name not in calibration]
    if missing:
        raise ValueError("Legacy calibration is missing required data: {}".format(", ".join(missing)))
    size = tuple(int(v) for v in calibration["image_size"])
    rect_l, rect_r, proj_l, proj_r, q, _, _ = cv2.stereoRectify(
        calibration["left_k"], calibration["left_d"], calibration["right_k"], calibration["right_d"],
        size, calibration["rotation"], calibration["translation"],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=1)
    calibration.update(
        rect_left=rect_l, rect_right=rect_r, proj_left=proj_l, proj_right=proj_r,
        q=q.copy())
    calibration["q"][:3] *= 0.1  # Legacy file uses millimeters; measurements are reported in centimeters.
    calibration["map_lx"], calibration["map_ly"] = cv2.initUndistortRectifyMap(
        calibration["left_k"], calibration["left_d"], rect_l, proj_l, size, cv2.CV_32FC1)
    calibration["map_rx"], calibration["map_ry"] = cv2.initUndistortRectifyMap(
        calibration["right_k"], calibration["right_d"], rect_r, proj_r, size, cv2.CV_32FC1)
    return calibration

DEPTH_COLORMAP = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)

def depth_colormap(points_3d, valid_depth):
    """Thermal-style color image by real distance (near = red, far = blue)."""
    colored = np.zeros(valid_depth.shape + (3,), dtype=np.uint8)
    if not np.any(valid_depth):
        return colored, (0.0, 0.0)
    z = points_3d[:, :, 2]
    lo, hi = (float(v) for v in np.percentile(z[valid_depth], [2, 98]))
    hi = max(hi, lo + 20.0)
    near = np.clip((hi - z) / (hi - lo), 0.0, 1.0)
    gray = np.where(valid_depth, near * 255.0, 0).astype(np.uint8)
    colored = cv2.applyColorMap(gray, DEPTH_COLORMAP)
    colored[~valid_depth] = 0
    return colored, (lo, hi)

def draw_depth_legend(image, lo, hi, x, y, h=200, w=14):
    gradient = np.linspace(255, 0, h).astype(np.uint8).reshape(h, 1)
    bar = cv2.applyColorMap(np.repeat(gradient, w, axis=1), DEPTH_COLORMAP)
    image[y:y + h, x:x + w] = bar
    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255, 255), 1)
    put_text(image, "{:.0f} cm".format(lo), (x - 52, y + 10), 0.45, (255, 255, 255), outline=True)
    put_text(image, "{:.0f} cm".format(hi), (x - 52, y + h), 0.45, (255, 255, 255), outline=True)

def raw_to_rectified_map(calibration, width, height):
    """For every raw LEFT pixel, its (x, y) position in the rectified left image.

    Lets the user click on the untouched camera image while depth is read
    from the rectified image.
    """
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32),
                         np.arange(height, dtype=np.float32))
    raw = np.stack((xs, ys), axis=-1).reshape(-1, 1, 2)
    rect = cv2.undistortPoints(raw, calibration["left_k"], calibration["left_d"],
                               R=calibration["rect_left"], P=calibration["proj_left"])
    return rect.reshape(height, width, 2).astype(np.float32)

def to_rectified_points(points, mapping):
    result = []
    for x, y in points:
        rx, ry = mapping[y, x]
        result.append((int(round(float(rx))), int(round(float(ry)))))
    return result

def create_stereo_matcher(args):
    b = args.block_size
    return cv2.StereoSGBM_create(
        minDisparity=args.min_disparity, numDisparities=args.num_disparities, blockSize=b,
        P1=8 * b * b, P2=32 * b * b, disp12MaxDiff=5, uniquenessRatio=3,
        speckleWindowSize=0, speckleRange=2, preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

def depth_data(disparity, calibration, min_disparity, roi, z_min, z_max):
    points_3d = cv2.reprojectImageTo3D(disparity, calibration["q"])
    z = points_3d[:, :, 2]
    valid = (np.isfinite(disparity) & (disparity > min_disparity + 0.5)
             & np.isfinite(points_3d).all(axis=2) & roi & (z >= z_min) & (z <= z_max))
    return points_3d, valid

POINT_COLUMNS = ["timestamp_seconds", "segment", "point_a_px", "point_b_px",
                 "distance_cm", "dx_cm", "dy_cm", "dz_cm"]

def append_point_distances(path, timestamp, points, segments):
    output = Path(path)
    needs_header = not output.exists() or output.stat().st_size == 0
    rows = [{
        "timestamp_seconds": "{:.3f}".format(timestamp),
        "segment": "P{}-P{}".format(i, i + 1),
        "point_a_px": "{},{}".format(*points[i - 1]),
        "point_b_px": "{},{}".format(*points[i]),
        "distance_cm": "{:.2f}".format(float(np.linalg.norm(delta))),
        "dx_cm": "{:.2f}".format(float(delta[0])),
        "dy_cm": "{:.2f}".format(float(delta[1])),
        "dz_cm": "{:.2f}".format(float(delta[2])),
    } for i, delta in enumerate(segments, 1) if delta is not None]
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=POINT_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)

def measurement_preview_size(width, height):
    if os.name == "nt":
        screen_width = ctypes.windll.user32.GetSystemMetrics(0)
        screen_height = ctypes.windll.user32.GetSystemMetrics(1)
    else:
        screen_width, screen_height = 1366, 768
    max_width = max(320, screen_width - 40)
    max_height = max(240, screen_height - 120)
    scale = min(max_width / width, max_height / height)
    return round(width * scale), round(height * scale)

def run_measurement(read_frame, args, calibration, fps):
    width, height = (int(v) for v in calibration["image_size"])
    if args.num_disparities >= width:
        raise ValueError("--num-disparities must be smaller than the calibrated image width.")
    preview_width, preview_height = measurement_preview_size(width, height)
    scale_x, scale_y = preview_width / width, preview_height / height
    matcher = create_stereo_matcher(args)
    mapping = raw_to_rectified_map(calibration, width, height)
    ones = np.full((height, width), 255, np.uint8)
    roi = cv2.bitwise_and(
        cv2.remap(ones, calibration["map_lx"], calibration["map_ly"], cv2.INTER_NEAREST),
        cv2.remap(ones, calibration["map_rx"], calibration["map_ry"], cv2.INTER_NEAREST))
    roi = cv2.erode(roi, np.ones((2 * args.block_size + 1, 2 * args.block_size + 1), np.uint8)) > 0
    paused, frame_number, show_depth = False, -1, True
    current = display = current_disparity = points_3d = valid_depth = None
    points = []
    title = "Stereo measurement"
    print("Video must be side-by-side: left camera image first, right camera second.")
    print("Press Space to pause, then click points on the left-camera preview.")
    print("Click the camera image | U/right-click: undo | C: clear | S: save | Q: quit")
    def on_mouse(event, x, y, flags, param):
        if not paused or x >= preview_width or y >= preview_height:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((min(width - 1, int(x / scale_x)), min(height - 1, int(y / scale_y))))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, preview_width, preview_height)
        cv2.setMouseCallback(title, on_mouse)
        while True:
            if not paused or current is None:
                ok, frame = read_frame()
                if not ok:
                    break
                frame_number += 1
                if frame.shape[1] != width * 2 or frame.shape[0] != height:
                    raise ValueError("Video frame is {}x{}; expected side-by-side {}x{} "
                                     "based on calibration.".format(
                                         frame.shape[1], frame.shape[0], width * 2, height))
                left, right = frame[:, :width], frame[:, width:]
                display = left.copy()
                current = (
                    cv2.remap(left, calibration["map_lx"], calibration["map_ly"], cv2.INTER_LINEAR),
                    cv2.remap(right, calibration["map_rx"], calibration["map_ry"], cv2.INTER_LINEAR),
                )
                current_disparity = disparity_map(current[0], current[1], matcher)
                points_3d, valid_depth = depth_data(current_disparity, calibration, args.min_disparity,
                                                    roi, args.min_distance_cm, args.max_distance_cm)
            rect_points = to_rectified_points(points, mapping)
            coords, segments = point_distances(rect_points, points_3d, valid_depth)
            total = sum(float(np.linalg.norm(d)) for d in segments if d is not None)
            depth_rect, (depth_lo, depth_hi) = depth_colormap(points_3d, valid_depth)
            depth_raw = cv2.remap(depth_rect, mapping[:, :, 0], mapping[:, :, 1], cv2.INTER_LINEAR)
            mask_raw = cv2.remap(valid_depth.astype(np.uint8) * 255, mapping[:, :, 0], mapping[:, :, 1],
                                 cv2.INTER_NEAREST) > 0
            preview = display.copy()
            if show_depth:
                left_view = preview[:, :width]
                blended = cv2.addWeighted(left_view, 0.3, depth_raw, 0.7, 0)
                preview[:, :width] = np.where(mask_raw[:, :, None], blended, left_view)
                draw_depth_legend(preview, depth_lo, depth_hi, width - 24, 130)
            put_text(preview, "Frame {} ({:.2f}s)".format(frame_number, frame_number / fps),
                     (10, 25), 0.75, (35, 35, 35), outline=True, outline_color=(255, 255, 255))
            playback_status = "PAUSED: click points on camera" if paused else "PLAYING: press Space to pause"
            put_text(preview, playback_status, (10, 48), 0.75, (35, 35, 35),
                     outline=True, outline_color=(255, 255, 255))
            put_text(preview, "Points: {} | Total: {:.1f} cm".format(len(points), total),
                     (10, 71), 0.75, (35, 35, 35), outline=True, outline_color=(255, 255, 255))
            valid_pct = 100.0 * np.count_nonzero(valid_depth) / valid_depth.size
            median_z = float(np.median(points_3d[valid_depth][:, 2])) if valid_pct > 0 else float("nan")
            put_text(preview, "Valid depth: {:.1f}% | median Z: {:.1f} cm".format(valid_pct, median_z),
                     (10, 94), 0.75, (35, 35, 35), outline=True, outline_color=(255, 255, 255))
            put_text(preview, "View: {} (D to toggle)".format("depth overlay (red=near, blue=far)" if show_depth else "camera only"),
                     (10, 117), 0.75, (35, 35, 35), outline=True, outline_color=(255, 255, 255))
            put_text(preview, "Click: add | U: undo | C: clear | S: save | Space: pause | D: depth view | Q: quit",
                     (10, preview.shape[0] - 20), 0.7, (35, 35, 35),
                     outline=True, outline_color=(255, 255, 255))
            draw_points(preview, points, coords, segments)
            cv2.imshow(title, cv2.resize(preview, (preview_width, preview_height),
                                         interpolation=cv2.INTER_AREA))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                if not paused:
                    points.clear()
            elif key == ord("d"):
                show_depth = not show_depth
            elif key == ord("c"):
                points.clear()
            elif key == ord("u") and points:
                points.pop()
            elif key == ord("s"):
                if not paused:
                    print("Pause the video before saving point distances.")
                elif len(points) < 2:
                    print("Select at least two points before saving.")
                else:
                    saved = append_point_distances(
                        args.points_csv, frame_number / fps, points, segments)
                    print("Saved {} point distance(s) to {}".format(saved, args.points_csv))
    finally:
        cv2.destroyAllWindows()

def measure_video(args):
    calibration = load_calibration(args.calibration)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError("Could not open video: {}".format(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    try:
        run_measurement(cap.read, args, calibration, fps)
    finally:
        cap.release()

def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed

def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed

def open_camera(index):
    return cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)

def open_camera_pair(args, width, height):
    cameras = []
    for label, index in (("left", args.left_index), ("right", args.right_index)):
        cam = open_camera(index)
        if not cam.isOpened():
            cam.release()
            for c in cameras:
                c.release()
            raise ValueError("Could not open {} camera index {}".format(label, index))
        cameras.append(cam)
    for cam in cameras:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    print("Using left camera index {} and right camera index {}; requested resolution {}x{}.".format(
        args.left_index, args.right_index, width, height))
    return tuple(cameras)

def read_camera_pair(left_camera, right_camera, width, height):
    left_ok, left = left_camera.read()
    right_ok, right = right_camera.read()
    if not left_ok or not right_ok:
        raise ValueError("Could not read a frame from both cameras.")
    if left.shape[:2] != right.shape[:2]:
        raise ValueError("Left and right camera resolutions differ ({}x{} and {}x{}).".format(
            left.shape[1], left.shape[0], right.shape[1], right.shape[0]))
    if left.shape[1] != width or left.shape[0] != height:
        raise ValueError("Camera frames are {}x{}; calibration requires {}x{}. "
                         "Configure both cameras to the calibrated resolution.".format(
                             left.shape[1], left.shape[0], width, height))
    return left, right

def record_stereo_video(args):
    calibration = load_calibration(args.calibration)
    width, height = (int(v) for v in calibration["image_size"])
    left_camera, right_camera = open_camera_pair(args, width, height)
    writer = None
    try:
        if Path(args.output).exists():
            raise FileExistsError("Video already exists: {}. Choose a different --output path.".format(args.output))
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width * 2, height))
        if not writer.isOpened():
            raise OSError("Could not create output video: {}".format(args.output))
        print("Recording to:", args.output)
        print("Press Q or Esc to stop recording.")
        while True:
            frame = np.hstack(read_camera_pair(left_camera, right_camera, width, height))
            writer.write(frame)
            preview_width = min(frame.shape[1], 1000)
            preview_height = round(frame.shape[0] * preview_width / frame.shape[1])
            preview = cv2.resize(frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
            put_text(preview, "Recording | Q/Esc: stop", (10, 25), 0.65, (0, 0, 255))
            cv2.imshow("Stereo video recording", preview)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        if writer is not None:
            writer.release()
        left_camera.release()
        right_camera.release()
        cv2.destroyAllWindows()
    print("Saved stereo video:", args.output)

def live_calibrate(args):
    left_camera, right_camera = open_camera_pair(args, args.width, args.height)
    pattern = (args.pattern_cols, args.pattern_rows)
    captured = 0
    print("Press Space to capture paired chessboard images.")
    print("Press Enter after at least 8 valid pairs to calibrate.")
    print("Press Q or Esc to cancel.")
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            left_dir, right_dir = Path(temp_dir) / "left", Path(temp_dir) / "right"
            left_dir.mkdir()
            right_dir.mkdir()
            while True:
                left, right = read_camera_pair(left_camera, right_camera, args.width, args.height)
                lc = chessboard_points(left, pattern, refine=False)
                rc = chessboard_points(right, pattern, refine=False)
                both = lc is not None and rc is not None
                left_preview, right_preview = left.copy(), right.copy()
                if lc is not None:
                    cv2.drawChessboardCorners(left_preview, pattern, lc, True)
                if rc is not None:
                    cv2.drawChessboardCorners(right_preview, pattern, rc, True)
                put_text(left_preview, "{} | Captured: {}/8".format(
                    "Detected" if both else "Chessboard not detected", captured),
                    (10, 30), 0.65, (0, 255, 0) if both else (0, 0, 255))
                preview = np.hstack((left_preview, right_preview))
                put_text(preview, "Space: capture | Enter: calibrate | Q/Esc: quit",
                         (10, preview.shape[0] - 20), 0.65, (0, 255, 255))
                cv2.imshow("Live stereo calibration", preview)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    raise ValueError("Live calibration cancelled.")
                if key == ord(" ") and both:
                    captured += 1
                    name = "{:02d}.png".format(captured)
                    cv2.imwrite(str(left_dir / name), left)
                    cv2.imwrite(str(right_dir / name), right)
                    print("Captured pair:", captured)
                if key in (10, 13):
                    if captured < 8:
                        print("Need at least 8 valid captures; captured {}".format(captured))
                        continue
                    break
            calibrate(SimpleNamespace(
                left_dir=str(left_dir), right_dir=str(right_dir),
                pattern_cols=args.pattern_cols, pattern_rows=args.pattern_rows,
                square_size_cm=args.square_size_cm, output=args.output,
                rectification_output=args.rectification_output))
    finally:
        left_camera.release()
        right_camera.release()
        cv2.destroyAllWindows()

def add_camera_indices(parser):
    parser.add_argument("--left-index", type=int, default=1)
    parser.add_argument("--right-index", type=int, default=2)

def add_calibration_outputs(parser):
    parser.add_argument("--pattern-cols", type=positive_int, required=True,
                        help="number of INNER corners per row (not squares)")
    parser.add_argument("--pattern-rows", type=positive_int, required=True,
                        help="number of INNER corners per column (not squares)")
    parser.add_argument("--square-size-cm", type=float, default=2.5,
                        help="size of one chessboard square in cm (default 2.5 = 25 mm)")
    parser.add_argument("--output", default="stereo_calibration.npz")
    parser.add_argument("--rectification-output", default="rectification_check.png")

def build_parser():
    parser = argparse.ArgumentParser(
        description="Stereo calibration, video recording, and manual point measurement.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("calibrate", help="calibrate from paired chessboard images")
    p.add_argument("--left-dir", required=True)
    p.add_argument("--right-dir", required=True)
    add_calibration_outputs(p)
    p.set_defaults(func=calibrate)
    p = sub.add_parser("live-calibrate",
                       help="capture chessboard pairs from two live cameras and calibrate")
    add_camera_indices(p)
    p.add_argument("--width", type=positive_int, default=640)
    p.add_argument("--height", type=positive_int, default=480)
    add_calibration_outputs(p)
    p.set_defaults(func=live_calibrate)
    p = sub.add_parser("measure", help="measure distances between manually selected points in video")
    p.add_argument("--calibration", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--num-disparities", type=positive_int, default=128)
    p.add_argument("--min-disparity", type=int, default=0)
    p.add_argument("--block-size", type=positive_int, default=7)
    p.add_argument("--points-csv", default="point_distances.csv")
    p.add_argument("--min-distance-cm", type=positive_float, default=20.0)
    p.add_argument("--max-distance-cm", type=positive_float, default=400.0)
    p.set_defaults(func=measure_video)
    p = sub.add_parser("record", help="record side-by-side video from two live cameras")
    p.add_argument("--calibration", required=True)
    p.add_argument("--output", default="stereo_recording.mp4")
    add_camera_indices(p)
    p.add_argument("--fps", type=positive_float, default=30.0)
    p.set_defaults(func=record_stereo_video)
    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command in ("calibrate", "live-calibrate"):
        if not math.isfinite(args.square_size_cm) or args.square_size_cm <= 0:
            parser.error("--square-size-cm must be greater than zero")
    elif args.command == "measure":
        if args.num_disparities % 16:
            parser.error("--num-disparities must be a multiple of 16")
        if args.block_size % 2 == 0:
            parser.error("--block-size must be odd")
    try:
        args.func(args)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, "{}: {}\n".format(parser.prog, error))

if __name__ == "__main__":
    main()