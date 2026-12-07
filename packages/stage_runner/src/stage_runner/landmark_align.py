"""Heading and distance of the live cam_high view against a demo's arrival view.

Pure functions over two uint8 RGB images (H, W, 3); the only dependencies are
``cv2`` and ``numpy``. The base_align stage calls ``measure`` from a worker
thread, so nothing here touches a camera, the robot or a dataset.

PROVENANCE. Every estimate is a port of the field script that aligned stage 1 on
the robot on 2026-10-24 (``heading_align.py``, driven by ``stage1_align.py`` and
``align_loop.py``; in the vault under ``.claude/scripts/heading-align/``). The
bodies are kept as they ran there -- the SIFT parameters, the Lowe ratio, the
minimum match counts, the RANSAC that is re-seeded on every call and refits the
largest inlier set -- with one change: the intrinsics ``K``/``DIST`` and the
robot's vertical axis ``UP`` were module constants there and are arguments here,
because the stage reads the intrinsics off the RealSense profile (or the YAML)
at stage start. The 10/24 values are kept as ``FIELD_*`` for logging the
difference, not for computing with.

SIGN CONVENTION. ``yaw_deg`` is live heading minus demo heading, in degrees.
POSITIVE MEANS THE LIVE VIEW IS TURNED LEFT (counter-clockwise seen from above),
the same sign as odometry theta, so the correction is a turn of ``-yaw_deg``.
The minus in ``yaw_between`` is the one checked against odometry on the robot
(10/24 e1: measured +4.68, turned -4.684, next measurement +2.15). Do not copy
the sign from ``view_align_rot.py``, which pairs ``+dot`` with a runtime flip.

``move_m`` is how far to DRIVE FORWARD: positive means the live view is farther
from the landmark than the demo was (the landmark looks smaller).

HEADING, FINE THEN COARSE. The fine estimate is a pure rotation fitted to SIFT
bearings with the robot's own arms masked out. It is usable with at least
``MIN_INLIERS`` inliers and ``|yaw| <= MAX_ABS_YAW_DEG``. When it is not, and
``AlignParams.coarse_heading`` is on, the coarse estimate is the horizontal
bearing of the dark rack blob in each image (``coarse_yaw_from_rack``), usable up
to ``MAX_ABS_COARSE_YAW_DEG``. That is ``heading_for_step`` from the field,
added to stage1_align after run f1 stopped at 7 inliers / +15.3 deg. A coarse
estimate folds any sideways offset into the angle and ignores the camera pitch:
it only gets the base close enough for the fine estimate, so the caller must
turn on it and measure again, and must never treat it as "inside tolerance".

TRAPS THE FIELD RAN INTO, kept here because each one silently gives a wrong
number rather than an error:

1. The arms move with the camera, so unmasked they read as zero shift and pull
   the yaw toward 0. ``robot_mask`` removes every dark blob touching the top
   edge (and the distance match masks the live frame the same way).
2. The thresholds (gray 70 for the mask, 55 for the rack) are tuned on
   ``COLOR_RGB2GRAY``. A BGR stream changes them; the caller must pass RGB.
3. Read distance only once the heading is aligned: a frame 10 deg off read
   -1.9 cm where the aligned frame read +1.1 cm (the heading error changes the
   landmark's apparent size).
4. Driving changes the heading (a 2.3 cm drive moved it by -2.5 deg), so the
   heading has to be measured again after every drive.
5. Around 20 deg off the inliers drop to about 8; that is what the coarse
   fallback is for.
6. ``yaw ~ 0`` is not "true heading 0": a sideways offset of the base folds into
   the yaw (a cross-episode cycle check disagreed by 3-5 deg). Check the overlay.
7. The overlay is red = reference, cyan = live; for the black rack the caption
   reads inverted (the dark rack is where the OTHER image is bright).
8. Hand-placed objects (the rack itself, a tissue box) pull both estimates if
   they moved from their demo position.

DISTANCE. ``landmark_scale`` matches SIFT inside the padded landmark ROI of the
reference against the whole live frame and fits a similarity by RANSAC; the
scale ``s`` turns into a forward move with the landmark's distance at the demo
arrival: ``d * (1/s - 1)``. When SIFT gives fewer than ``MIN_SCALE_INLIERS``
inliers the field fell back on the rack box width (``live box w / roi w``) --
that branch was live on 10/24 because no ROI was passed, and run f2 aligned on
it. Here it runs only when ``AlignParams.width_fallback`` is on AND the ROI is
the reference's own ``dark_blob_box`` (the field never used it with --roi).
"""

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Fine heading usable: at least this many RANSAC inliers ...
MIN_INLIERS: int = 15
# ... and no further off than this (deg). Past it the field stopped trusting the
# fit (inliers fall to ~8 near 20 deg) and used the coarse estimate instead.
MAX_ABS_YAW_DEG: float = 20.0
# Coarse (rack blob) heading usable up to this (deg); heading_align.py:167.
MAX_ABS_COARSE_YAW_DEG: float = 30.0
# A fine fit with fewer than MIN_INLIERS but at least this many is still turned
# on as a COARSE estimate when no rack blob is in view (beaker table, fridge,
# shelf). Robot PC 2026-10-25: t02 and t04 stopped at 13 matches otherwise.
MIN_WEAK_FINE_INLIERS: int = 8
# Distance usable from SIFT with at least this many similarity inliers.
MIN_SCALE_INLIERS: int = 8
# A distance correction larger than this is refused (m): the shell-era `move`
# refused > 0.10 m, and a bigger number is far more likely a bad match.
MAX_ABS_MOVE_M: float = 0.10

# The rotation RANSAC, as run on 10/24. Offline, thresholds 0.25-1.0 deg agreed
# within 0.3 deg except one pair (1.4 deg); the field ran 1.0.
RANSAC_THRESHOLD_DEG: float = 1.0
RANSAC_ITERATIONS: int = 2000
# Re-seeded on every call, so the same pair always gives the same answer.
RANSAC_SEED: int = 0
LOWE_RATIO: float = 0.8
# Fewer good matches than this and no rotation is fitted at all.
MIN_ROTATION_MATCHES: int = 8
# Fewer good matches than this and no similarity is fitted at all.
MIN_SCALE_MATCHES: int = 6

# robot_mask: near-black (< 70) blobs touching the top edge with more than 2000
# px are the arms; dilated 25 x 25 so their edges go too.
MASK_GRAY_MAX: int = 70
MASK_MIN_AREA: int = 2000
MASK_DILATE: int = 25

# landmark_scale: the reference crop is the ROI padded by this much (px).
ROI_PAD: int = 25
AFFINE_REPROJ_PX: float = 2.0

# dark_blob_box, verbatim from heading_align.py:139-151: gray < 55, closed 7 x 7,
# area 1500-40000, not touching the top, top >= 100, bottom <= 400, w >= 40.
BLOB_GRAY_MAX: int = 55
BLOB_CLOSE: int = 7
BLOB_MIN_AREA: int = 1500
BLOB_MAX_AREA: int = 40000
BLOB_MIN_Y: int = 100
BLOB_MAX_BOTTOM: int = 400
BLOB_MIN_W: int = 40
# coarse_yaw_from_rack: a live blob wider or taller than this times the
# reference rack box is not the rack. Robot PC 1 2026-11-02 (issue 110): the
# floor shadow under the table, larger than the rack, was taken for it and the
# base turned 27 deg the wrong way. Over the 389 saved rack-align frames the
# rack box was 0.86-1.18 x the reference width and 0.84-1.24 x its height; the
# 11 wrong blobs were >= 1.9 x wide. No lower bound: a far or blurred rack
# looks smaller and the coarse estimate should still use it.
BLOB_MAX_SIZE_RATIO: float = 1.5

# The 10/24 constants of heading_align.py. FOR LOGGING ONLY: the stage computes
# with the intrinsics read off the device at stage start (or given in YAML) and
# logs how far they are from these.
FIELD_K: np.ndarray = np.array(
    [[392.6346, 0.0, 322.7227], [0.0, 392.0662, 236.2555], [0.0, 0.0, 1.0]]
)
FIELD_DIST: np.ndarray = np.array(
    [-0.0522401, 0.0587252, 0.0001675, 0.0009436, -0.0198832]
)
# Robot vertical axis in camera coordinates, from essential-matrix poses of the
# replay run's in-place turns (view_align.py); camera pitch asin(-up[2]) ~ 32 deg.
FIELD_UP: np.ndarray = np.array([-0.06288349, -0.84574326, -0.52987169])

# heading_mode values. Closed, because the stage's decision and the events
# reader branch on them.
HEADING_FINE: str = "fine"
HEADING_COARSE: str = "coarse"
HEADING_EDGE: str = "edge"
HEADING_MODES: tuple[str, ...] = (HEADING_FINE, HEADING_COARSE, HEADING_EDGE)

# Edge heading (AlignParams.edge_heading): the longest near-horizontal line in a
# band of the frame -- the shelf's bottom rail in front of the beaker shelf --
# whose image slope turns with the base heading. Measured on the replay run
# replay_base_chain_1025c frames 2050-2315 against its odometry theta (robot
# PC 1, 2026-11-01): slope = 0.455 x heading - 1.38 deg, residual sd 0.15 deg,
# found in 258 of 266 frames. On chain r03's shelf arrival it read -9.3 then
# -0.9 deg where the fine estimate read -9.26 then -0.76 deg.
# Lines steeper than this are not the rail (deg).
EDGE_MAX_ABS_SLOPE_DEG: float = 12.0
# Canny and probabilistic Hough as measured above.
EDGE_BLUR: int = 5
EDGE_CANNY_LOW: int = 30
EDGE_CANNY_HIGH: int = 90
EDGE_HOUGH_THRESHOLD: int = 60
EDGE_HOUGH_MAX_GAP_PX: int = 25
# The frame height the band and the lengths are given in; other heights scale.
EDGE_FRAME_HEIGHT_PX: int = 480

# Edge distance (AlignParams.edge_distance): the height of the rail's DARK
# STRIP, not of the Hough line -- the strip has two edges ~10 px apart and the
# longest Hough segment flips between them, which moved a standing base's line
# by 14 px (sd 5.6) on the replay run. The darkest row near the line, column by
# column, moved 0.7 px (sd 0.11) on the same frames. Against odometry x the
# strip height moved 254 px/m (frames 2175-2245, residual sd 0.75 px).
# Rows searched above and below the Hough line, per column (px at 480 high).
EDGE_STRIP_WINDOW_PX: int = 12
# Columns sampled every this many px across the middle 70 % of the frame.
EDGE_STRIP_STEP_PX: int = 4
# A column with less contrast than this in its window has no strip (grey levels).
EDGE_STRIP_MIN_CONTRAST: float = 15.0
# Fewer usable columns than this and no strip height is given.
EDGE_STRIP_MIN_COLUMNS: int = 20

# scale_source values. Closed for the same reason.
SCALE_SIFT: str = "sift"
SCALE_BOX_WIDTH: str = "box_width"
SCALE_EDGE: str = "edge"
SCALE_SOURCES: tuple[str, ...] = (SCALE_SIFT, SCALE_BOX_WIDTH, SCALE_EDGE)

# Sideways offset (AlignParams.lateral_width_m > 0): the two dark feet at the
# ends of the landmark. Pixels darker than this (grey) are dark ...
LATERAL_GRAY_MAX: int = 70
# ... and a column belongs to a foot when at least this many of its pixels in
# the band are dark (px at 480 high). On the beaker shelf (robot PC 1,
# 2026-12-07) a foot column had 14-15 dark pixels and the shadow strip between
# the feet 4-5; taking the strip's ends instead moved the right end by 20-26 px
# between grey thresholds 60 and 70, the feet's outer edges by 1 px.
LATERAL_MIN_RUN_PX: int = 9
# Columns of one foot are at most this far apart (px at 480 high) ...
LATERAL_MAX_GAP_PX: int = 3
# ... and a foot is at least this many columns wide.
LATERAL_MIN_FOOT_PX: int = 3
# The live feet's span may be this much wider or narrower than the
# reference's; past it they are not the same pair (a 10 cm distance error
# changes the span by about 15 %).
LATERAL_MAX_SPAN_RATIO: float = 1.25


@dataclass(frozen=True)
class AlignParams:
    """Everything ``measure`` needs besides the two images."""

    # 3 x 3 pinhole matrix of the live camera, the one the reference was taken
    # with too (same camera, same resolution).
    camera_matrix: np.ndarray
    # OpenCV distortion coefficients (4, 5, 8, 12 or 14 values).
    dist_coeffs: np.ndarray
    # Unit vector: the robot's vertical axis in camera coordinates.
    up: np.ndarray
    # (x, y, w, h) of the fixed landmark in the REFERENCE image.
    landmark_roi: tuple[int, int, int, int]
    # Camera-to-landmark distance at the demo arrival (m); scales the move.
    landmark_distance_m: float
    # Rack-box-width distance when SIFT scale has too few inliers (field f2).
    width_fallback: bool = False
    # Rack-blob heading when the fine estimate is not usable (field f3 on).
    coarse_heading: bool = True
    # Edge heading when the fine estimate is not usable (off by default): the
    # slope of the longest near-horizontal line in edge_band_px (y from, y to,
    # at EDGE_FRAME_HEIGHT_PX) against the same line in the reference, divided
    # by edge_slope_per_deg (image slope deg per base heading deg). Tried before
    # the coarse estimate and, unlike it, can end the stage aligned.
    edge_heading: bool = False
    edge_band_px: tuple[int, int] = (110, 225)
    edge_slope_per_deg: float = 0.455
    edge_min_length_px: int = 180
    # The live line is refused when its height differs from the reference
    # line's by more than this (px): a different line (the table's far edge)
    # has a different slope-per-degree.
    edge_max_dy_px: int = 80
    # Edge distance when neither SIFT scale nor the width fallback gives one
    # (off by default): the rail strip's height against the reference's,
    # divided by edge_px_per_m (image px per m of forward distance). Its move is
    # not refused past MAX_ABS_MOVE_M -- the stage drives at most that much per
    # step and measures again -- because edge_max_dy_px already rejects a
    # different line.
    edge_distance: bool = False
    edge_px_per_m: float = 254.0
    # Edge heading before the fine one whenever it is usable (off by default):
    # the fine rotation fit reads a sideways offset as heading, the rail slope
    # does not.
    edge_first: bool = False
    # Real distance between the outer edges of the landmark's two feet (m);
    # 0 = the sideways offset is not measured. lateral_band_px are the rows
    # (y from, y to, at EDGE_FRAME_HEIGHT_PX) the feet are looked for in.
    lateral_width_m: float = 0.0
    lateral_band_px: tuple[int, int] = (150, 215)


@dataclass(frozen=True)
class Measurement:
    """One live frame against the reference: heading, distance, side files.

    ``yaw_deg``/``inliers``/``matches`` are the FINE estimate as fitted (None /
    0 when nothing could be fitted) and ``heading_valid`` says whether it is
    usable. ``heading_mode`` and ``heading_yaw_deg`` are what a decision acts on:
    the fine estimate when it is usable, else the coarse one when that is on and
    usable, else None. ``coarse_yaw_deg`` is filled only when the coarse
    estimate was computed (fine not usable, coarse on). With edge heading on,
    the edge estimate comes between the two (``edge_*`` fields, filled whenever
    it was computed: fine not usable, edge on).

    ``sift_scale`` is the raw similarity scale whatever its inlier count;
    ``scale`` is the scale the move was computed from (None when distance is not
    usable), and ``scale_source`` says where it came from.
    """

    yaw_deg: float | None
    inliers: int
    matches: int
    heading_valid: bool
    coarse_yaw_deg: float | None
    heading_mode: str | None
    heading_yaw_deg: float | None
    sift_scale: float | None
    scale: float | None
    scale_inliers: int
    scale_matches: int
    scale_source: str | None
    move_m: float | None
    distance_valid: bool
    measure_s: float
    live_png: str | None
    overlay_png: str | None
    # Edge heading (AlignParams.edge_heading), None when not computed or no
    # usable line: the yaw it gives, the live and reference line slopes (deg)
    # and the live line's height at the frame centre (px).
    edge_yaw_deg: float | None = None
    edge_slope_deg: float | None = None
    edge_ref_slope_deg: float | None = None
    edge_y_px: float | None = None
    # Edge distance (AlignParams.edge_distance), None when not computed: the
    # rail strip's height in the live frame minus the reference's (px; positive
    # = lower in the frame = closer).
    edge_dy_px: float | None = None
    # Sideways offset (AlignParams.lateral_width_m > 0), None when not computed
    # or the feet were not found: the base's offset from the reference pose (m,
    # POSITIVE = LEFT of it, the sign of odometry y), and the outer edges of
    # the two feet in the live and the reference frame (px).
    lateral_m: float | None = None
    lateral_live_px: tuple[float, float] | None = None
    lateral_ref_px: tuple[float, float] | None = None

    @property
    def heading_usable(self) -> bool:
        """True when there is SOME heading to act on (fine, edge or coarse)."""
        return self.heading_mode is not None

    def as_event(self) -> dict[str, Any]:
        """Plain Python values only, for an events.jsonl line."""
        return asdict(self)


# The arms are masked by two fixed top-corner boxes (user-approved 2026-10-25)
# instead of "every dark blob touching the top edge", which also swallowed the
# black fridge (merged with the arms) and left 15-19 matches in front of it. Boxes as fractions of the 640x480 frame: left
# x < 230, right x >= 420, both y < 140 (covers the gripper tips, which reach
# x ~215, and the mock scene's arms). On t05's fridge frames this gave 30-35
# matches and estimates that follow the turn; rack and beaker frames unchanged
# or better.
ARM_BOX_LEFT_X: float = 230 / 640
ARM_BOX_RIGHT_X: float = 420 / 640
ARM_BOX_BOTTOM_Y: float = 140 / 480


def robot_mask(image: np.ndarray) -> np.ndarray:
    """255 everywhere except the robot's arms -- two fixed top-corner boxes."""
    height, width = image.shape[:2]
    mask = np.full((height, width), 255, np.uint8)
    bottom = int(round(ARM_BOX_BOTTOM_Y * height))
    mask[:bottom, : int(round(ARM_BOX_LEFT_X * width))] = 0
    mask[:bottom, int(round(ARM_BOX_RIGHT_X * width)) :] = 0
    return mask


def robot_mask_dark_blobs(image: np.ndarray) -> np.ndarray:
    """255 everywhere except the robot's arms (dark blobs touching the top edge).

    heading_align.py:87-96, verbatim. Kept for comparison; unused while the
    fixed-box patch above is in.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    dark = (gray < MASK_GRAY_MAX).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    robot = np.zeros_like(dark)
    for i in range(1, count):
        if (
            stats[i, cv2.CC_STAT_TOP] == 0
            and stats[i, cv2.CC_STAT_AREA] > MASK_MIN_AREA
        ):
            robot[labels == i] = 1
    robot = cv2.dilate(robot, np.ones((MASK_DILATE, MASK_DILATE), np.uint8))
    return ((1 - robot) * 255).astype(np.uint8)


def bearings(
    points: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray
) -> np.ndarray:
    """Unit bearing vectors of pixel points (heading_align.py:99-102)."""
    normalized = cv2.undistortPoints(
        points.reshape(-1, 1, 2), camera_matrix, dist_coeffs
    ).reshape(-1, 2)
    rays = np.c_[normalized, np.ones(len(normalized))]
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R with b ~ R a (heading_align.py:105-108)."""
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T


def yaw_between(
    reference: np.ndarray,
    live: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    up: np.ndarray,
    threshold_deg: float = RANSAC_THRESHOLD_DEG,
    iterations: int = RANSAC_ITERATIONS,
) -> tuple[float, int, int] | None:
    """(yaw_deg, inliers, good matches), or None when nothing could be fitted.

    heading_align.py:111-136 with K, DIST and UP as arguments. The RANSAC stays
    pure Python for parity with the field (a vectorised one would not draw the
    same samples); its cost on the robot is logged by the stage as measure_s.
    """
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.01, edgeThreshold=20)
    gray_ref, gray_live = (
        cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (reference, live)
    )
    kp_ref, des_ref = sift.detectAndCompute(gray_ref, robot_mask(reference))
    kp_live, des_live = sift.detectAndCompute(gray_live, robot_mask(live))
    if des_ref is None or des_live is None:
        return None
    pairs = cv2.BFMatcher().knnMatch(des_ref, des_live, k=2)
    good = [
        p[0]
        for p in pairs
        if len(p) == 2 and p[0].distance < LOWE_RATIO * p[1].distance
    ]
    if len(good) < MIN_ROTATION_MATCHES:
        return None
    a = bearings(
        np.float32([kp_ref[g.queryIdx].pt for g in good]), camera_matrix, dist_coeffs
    )
    b = bearings(
        np.float32([kp_live[g.trainIdx].pt for g in good]), camera_matrix, dist_coeffs
    )
    cos_threshold = np.cos(np.radians(threshold_deg))
    rng = np.random.default_rng(RANSAC_SEED)
    best = None
    for _ in range(iterations):
        pick = rng.choice(len(a), 2, replace=False)
        rotation = kabsch(a[pick], b[pick])
        inliers = np.einsum("ij,ij->i", (rotation @ a.T).T, b) > cos_threshold
        if best is None or inliers.sum() > best.sum():
            best = inliers
    rotation = kabsch(a[best], b[best])
    # sign fixed against odometry on the 10/24 replay run (in-place turns)
    yaw = -float(np.degrees(np.dot(cv2.Rodrigues(rotation)[0].ravel(), up)))
    return yaw, int(best.sum()), len(good)


def heading_valid(result: tuple[float, int, int] | None) -> bool:
    """The fine estimate is usable: fitted, enough inliers, not too far off."""
    if result is None:
        return False
    yaw, inliers, _ = result
    return inliers >= MIN_INLIERS and abs(yaw) <= MAX_ABS_YAW_DEG


def dark_blob_box(
    image: np.ndarray, like: tuple[int, int, int, int] | None = None
) -> tuple[int, int, int, int] | None:
    """Largest near-black blob not touching the top edge (the arms do) - the stage-2 tube rack.

    heading_align.py:139-151, verbatim. (x, y, w, h) or None. With ``like`` (the
    reference rack box) a blob wider or taller than BLOB_MAX_SIZE_RATIO times
    it does not count, so a larger dark patch elsewhere is not taken for the
    rack.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    dark = cv2.morphologyEx(
        (gray < BLOB_GRAY_MAX).astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((BLOB_CLOSE, BLOB_CLOSE), np.uint8),
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    best = None
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if (
            y == 0
            or area < BLOB_MIN_AREA
            or area > BLOB_MAX_AREA
            or y < BLOB_MIN_Y
            or y + h > BLOB_MAX_BOTTOM
            or w < BLOB_MIN_W
        ):
            continue
        if like is not None and (
            w > like[2] * BLOB_MAX_SIZE_RATIO or h > like[3] * BLOB_MAX_SIZE_RATIO
        ):
            continue
        if best is None or area > best[4]:
            best = (int(x), int(y), int(w), int(h), int(area))
    return best[:4] if best else None


def coarse_yaw_from_rack(
    reference: np.ndarray, live: np.ndarray, camera_matrix: np.ndarray
) -> float | None:
    """Rough heading difference from where the rack blob sits horizontally.

    Degrees, same sign as ``yaw_deg``; heading_align.py:154-164 with K as an
    argument. For when SIFT finds too few matches far from the reference. A
    sideways offset of the base is folded in, and the camera pitch is ignored,
    so it only gets the base close enough for the fine estimate (10/24: it
    agreed with SIFT within 2 deg on 10 frames that were 7-27 deg off). The
    live blob may not be much larger than the reference rack (``like``).
    """
    box_ref = dark_blob_box(reference)
    box_live = None if box_ref is None else dark_blob_box(live, like=box_ref)
    if box_ref is None or box_live is None:
        return None

    def angle(box: tuple[int, int, int, int]) -> float:
        centre = box[0] + box[2] / 2.0
        return float(
            np.degrees(np.arctan((centre - camera_matrix[0, 2]) / camera_matrix[0, 0]))
        )

    return angle(box_live) - angle(box_ref)


@dataclass(frozen=True)
class EdgeLine:
    """The longest near-horizontal line in a band: slope (deg), height at centre (px)."""

    slope_deg: float
    y_px: float
    length_px: float


def edge_line(
    image: np.ndarray,
    band_px: tuple[int, int],
    min_length_px: int,
) -> EdgeLine | None:
    """The longest line within EDGE_MAX_ABS_SLOPE_DEG of horizontal in ``band_px``.

    ``image`` is RGB. ``band_px`` and ``min_length_px`` are at
    EDGE_FRAME_HEIGHT_PX and scale with the frame height. The slope is
    ``atan2(dy, dx)`` in image coordinates (y down), ``y_px`` the line's height
    at the frame's horizontal centre. None when no line qualifies.
    """
    height, width = image.shape[:2]
    k = height / EDGE_FRAME_HEIGHT_PX
    y0 = max(0, int(round(band_px[0] * k)))
    y1 = min(height, int(round(band_px[1] * k)))
    if y1 - y0 < 3:
        return None
    gray = cv2.cvtColor(image[y0:y1], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (EDGE_BLUR, EDGE_BLUR), 0),
        EDGE_CANNY_LOW,
        EDGE_CANNY_HIGH,
    )
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 720,
        threshold=EDGE_HOUGH_THRESHOLD,
        minLineLength=max(1, int(round(min_length_px * k))),
        maxLineGap=max(1, int(round(EDGE_HOUGH_MAX_GAP_PX * k))),
    )
    if lines is None:
        return None
    best: EdgeLine | None = None
    for xa, ya, xb, yb in lines[:, 0]:
        if xb == xa:
            continue
        slope = float(np.degrees(np.arctan2(yb - ya, xb - xa)))
        if abs(slope) > EDGE_MAX_ABS_SLOPE_DEG:
            continue
        length = float(np.hypot(xb - xa, yb - ya))
        if best is None or length > best.length_px:
            y_mid = (ya + (yb - ya) * (width / 2.0 - xa) / (xb - xa)) + y0
            best = EdgeLine(slope_deg=slope, y_px=float(y_mid), length_px=length)
    return best


def edge_yaw(
    reference: np.ndarray, live: np.ndarray, params: AlignParams
) -> tuple[float, EdgeLine, EdgeLine] | None:
    """(yaw deg, live line, reference line) from the edge slopes, or None.

    yaw = (live slope - reference slope) / ``params.edge_slope_per_deg``, the
    same sign as the fine estimate (and odometry theta), so the correction is a
    turn of ``-yaw``. None when either image has no line, the live line sits
    more than ``params.edge_max_dy_px`` from the reference line's height (a
    different line), or the yaw is beyond MAX_ABS_YAW_DEG.
    """
    if params.edge_slope_per_deg <= 0:
        return None
    ref = edge_line(reference, params.edge_band_px, params.edge_min_length_px)
    if ref is None:
        return None
    cur = edge_line(live, params.edge_band_px, params.edge_min_length_px)
    if cur is None:
        return None
    k = live.shape[0] / EDGE_FRAME_HEIGHT_PX
    if abs(cur.y_px - ref.y_px) > params.edge_max_dy_px * k:
        return None
    yaw = (cur.slope_deg - ref.slope_deg) / params.edge_slope_per_deg
    if abs(yaw) > MAX_ABS_YAW_DEG:
        return None
    return yaw, cur, ref


def edge_strip_y(image: np.ndarray, line: EdgeLine) -> float | None:
    """The rail's dark strip height at the frame centre (px), or None.

    In each sampled column the darkest row within EDGE_STRIP_WINDOW_PX of
    ``line``; a least-squares line through those rows, refitted without
    outliers, evaluated at the frame's horizontal centre.
    """
    height, width = image.shape[:2]
    k = height / EDGE_FRAME_HEIGHT_PX
    window = max(2, int(round(EDGE_STRIP_WINDOW_PX * k)))
    gray = cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (EDGE_BLUR, EDGE_BLUR), 0
    ).astype(float)
    tilt = np.tan(np.radians(line.slope_deg))
    xs: list[float] = []
    ys: list[float] = []
    step = max(1, int(round(EDGE_STRIP_STEP_PX * k)))
    for x in range(int(width * 0.15), int(width * 0.85), step):
        centre = line.y_px + tilt * (x - width / 2.0)
        top = int(max(0, centre - window))
        bottom = int(min(height, centre + window + 1))
        if bottom - top < 5:
            continue
        column = gray[top:bottom, x]
        if column.max() - column.min() < EDGE_STRIP_MIN_CONTRAST:
            continue
        xs.append(x - width / 2.0)
        ys.append(top + float(np.argmin(column)))
    if len(xs) < EDGE_STRIP_MIN_COLUMNS:
        return None
    x_arr, y_arr = np.asarray(xs), np.asarray(ys)
    a, b = np.polyfit(x_arr, y_arr, 1)
    residual = np.abs(y_arr - (a * x_arr + b))
    keep = residual <= max(2.0, float(np.median(residual)) * 3.0)
    if keep.sum() < EDGE_STRIP_MIN_COLUMNS:
        return None
    a, b = np.polyfit(x_arr[keep], y_arr[keep], 1)
    return float(b)


def edge_distance_move(
    reference: np.ndarray, live: np.ndarray, params: AlignParams
) -> tuple[float, float] | None:
    """(forward move m, strip dy px) from the rail strip heights, or None.

    Positive move = drive forward (the strip sits higher in the live frame: the
    base is farther than in the reference), the sign of distance_move. None when
    either frame has no line or strip, or the live line is more than
    ``params.edge_max_dy_px`` from the reference line (a different line).
    """
    if params.edge_px_per_m <= 0:
        return None
    ref = edge_line(reference, params.edge_band_px, params.edge_min_length_px)
    cur = edge_line(live, params.edge_band_px, params.edge_min_length_px)
    if ref is None or cur is None:
        return None
    k = live.shape[0] / EDGE_FRAME_HEIGHT_PX
    if abs(cur.y_px - ref.y_px) > params.edge_max_dy_px * k:
        return None
    y_ref = edge_strip_y(reference, ref)
    y_cur = edge_strip_y(live, cur)
    if y_ref is None or y_cur is None:
        return None
    dy = (y_cur - y_ref) / k
    return -dy / params.edge_px_per_m, dy


def feet_span(
    image: np.ndarray, band_px: tuple[int, int]
) -> tuple[float, float, float] | None:
    """(left x, right x, y) of the outer edges of the two dark feet in a band, or None.

    ``image`` is RGB; ``band_px`` is at EDGE_FRAME_HEIGHT_PX and scales with the
    frame height. A column is part of a foot when at least LATERAL_MIN_RUN_PX
    of its pixels in the band are darker than LATERAL_GRAY_MAX; columns at most
    LATERAL_MAX_GAP_PX apart are one foot. The leftmost and the rightmost foot
    give the left edge of the one and the right edge of the other (pixel
    boundaries), ``y`` the mean row of their dark pixels. None when fewer than
    two feet are found.
    """
    height = image.shape[0]
    k = height / EDGE_FRAME_HEIGHT_PX
    y0 = max(0, int(round(band_px[0] * k)))
    y1 = min(height, int(round(band_px[1] * k)))
    if y1 - y0 < 3:
        return None
    gray = cv2.cvtColor(image[y0:y1], cv2.COLOR_RGB2GRAY)
    dark = gray < LATERAL_GRAY_MAX
    tall = np.flatnonzero(
        dark.sum(axis=0) >= max(1, int(round(LATERAL_MIN_RUN_PX * k)))
    )
    if len(tall) == 0:
        return None
    gap = max(1, int(round(LATERAL_MAX_GAP_PX * k)))
    feet = [
        columns
        for columns in np.split(tall, np.flatnonzero(np.diff(tall) > gap) + 1)
        if len(columns) >= LATERAL_MIN_FOOT_PX
    ]
    if len(feet) < 2:
        return None
    left, right = feet[0], feet[-1]
    rows = np.flatnonzero(dark[:, np.r_[left, right]].any(axis=1))
    return float(left[0]), float(right[-1] + 1), float(y0 + rows.mean())


def _span_centre_m(
    span: tuple[float, float, float], params: AlignParams, yaw_deg: float
) -> float | None:
    """Sideways position of the feet's midpoint in camera x (m), the heading undone.

    The two outer edges become bearings, rotated about the robot's vertical
    axis by ``yaw_deg`` -- back to the reference heading, the inverse of the
    rotation yaw_between fits -- and the known width between them gives the
    depth, so ``x / z`` turns into metres: x = (x_l + x_r) / 2 * W / (x_r - x_l).
    """
    left, right, y = span
    rays = bearings(
        np.float32([[left, y], [right, y]]), params.camera_matrix, params.dist_coeffs
    )
    if yaw_deg:
        rotation = cv2.Rodrigues(
            np.asarray(params.up, dtype=float) * np.radians(yaw_deg)
        )[0]
        rays = (rotation @ rays.T).T
    if np.any(rays[:, 2] <= 0):
        return None
    x = rays[:, 0] / rays[:, 2]
    if x[1] <= x[0]:
        return None
    return float((x[0] + x[1]) / 2.0 * params.lateral_width_m / (x[1] - x[0]))


def lateral_offset(
    reference: np.ndarray, live: np.ndarray, params: AlignParams, yaw_deg: float
) -> tuple[float, tuple[float, float], tuple[float, float]] | None:
    """(offset m, live feet px, reference feet px), or None when not measurable.

    The base's sideways offset from the reference pose, POSITIVE = LEFT of it:
    a base standing left of the demo spot sees the landmark further right, so
    the feet's midpoint sits further right (larger camera x). ``yaw_deg`` is the
    live heading against the reference (the estimate the decision acts on);
    the live bearings are rotated back by it, so a heading error inside
    tolerance does not read as an offset. A base turned by psi with the camera
    off its turning axis also moves the camera sideways by that offset times
    psi, which is not undone (about 1 cm at 2 deg for 0.3 m).

    None when ``params.lateral_width_m`` is not positive, either frame has no
    pair of feet, or the live span is more than LATERAL_MAX_SPAN_RATIO wider or
    narrower than the reference's (a different pair of dark blobs).
    """
    if params.lateral_width_m <= 0:
        return None
    ref = feet_span(reference, params.lateral_band_px)
    cur = feet_span(live, params.lateral_band_px)
    if ref is None or cur is None:
        return None
    ratio = (cur[1] - cur[0]) / (ref[1] - ref[0])
    if not 1.0 / LATERAL_MAX_SPAN_RATIO <= ratio <= LATERAL_MAX_SPAN_RATIO:
        return None
    x_ref = _span_centre_m(ref, params, 0.0)
    x_cur = _span_centre_m(cur, params, yaw_deg)
    if x_ref is None or x_cur is None:
        return None
    return x_cur - x_ref, (cur[0], cur[1]), (ref[0], ref[1])


def heading_for_step(
    reference: np.ndarray, live: np.ndarray, params: AlignParams
) -> tuple[tuple[float, int, int] | None, float | None, str | None, float | None]:
    """(fine result, coarse yaw, mode, yaw to act on) -- heading_align.py:170-185.

    mode "fine" = the SIFT rotation is usable; "edge" = it is not but the edge
    line is (only with ``params.edge_heading`` on); "coarse" = neither, but the
    rack blob is (computed only then, and only with ``params.coarse_heading``
    on); None = none. A fine fit that is usable on inliers but beyond
    MAX_ABS_YAW_DEG also falls through, as in the field. With
    ``params.edge_first`` the edge estimate is tried before the fine one (the
    fine one is still fitted, for the record).
    """
    fine = yaw_between(
        reference, live, params.camera_matrix, params.dist_coeffs, params.up
    )
    if params.edge_heading and params.edge_first:
        edge = edge_yaw(reference, live, params)
        if edge is not None:
            return fine, None, HEADING_EDGE, edge[0]
    if heading_valid(fine):
        assert fine is not None
        return fine, None, HEADING_FINE, fine[0]
    if params.edge_heading:
        edge = edge_yaw(reference, live, params)
        if edge is not None:
            return fine, None, HEADING_EDGE, edge[0]
    if not params.coarse_heading:
        return fine, None, None, None
    coarse = coarse_yaw_from_rack(reference, live, params.camera_matrix)
    if coarse is not None and abs(coarse) <= MAX_ABS_COARSE_YAW_DEG:
        return fine, coarse, HEADING_COARSE, coarse
    # No rack in view (beaker table, fridge, shelf): a fine fit short of
    # MIN_INLIERS but with MIN_WEAK_FINE_INLIERS is turned on as a coarse
    # estimate and measured again -- the same turn-then-remeasure as the rack
    # blob, bounded by MAX_COARSE_TURNS and never counted as aligned
    # (user-approved 2026-10-25).
    if (
        fine is not None
        and fine[1] >= MIN_WEAK_FINE_INLIERS
        and abs(fine[0]) <= MAX_ABS_YAW_DEG
    ):
        return fine, fine[0], HEADING_COARSE, fine[0]
    return fine, coarse, None, None


def landmark_scale(
    reference: np.ndarray,
    live: np.ndarray,
    roi: tuple[int, int, int, int],
    pad: int = ROI_PAD,
) -> tuple[float, int, int] | None:
    """Apparent size of a fixed object, live / reference: (scale, inliers, good).

    heading_align.py:188-212, verbatim. SIFT inside the padded roi of the
    reference (NOT masked), matched against the whole live frame (robot masked),
    similarity transform by RANSAC. < 1 means the camera is farther than in the
    demo.
    """
    x, y, w, h = roi
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = cv2.cvtColor(
        reference[y0 : y + h + pad, x0 : x + w + pad], cv2.COLOR_RGB2GRAY
    )
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.01)
    kp_ref, des_ref = sift.detectAndCompute(crop, None)
    gray_live = cv2.cvtColor(live, cv2.COLOR_RGB2GRAY)
    kp_live, des_live = sift.detectAndCompute(gray_live, robot_mask(live))
    if des_ref is None or des_live is None:
        return None
    pairs = cv2.BFMatcher().knnMatch(des_ref, des_live, k=2)
    good = [
        p[0]
        for p in pairs
        if len(p) == 2 and p[0].distance < LOWE_RATIO * p[1].distance
    ]
    if len(good) < MIN_SCALE_MATCHES:
        return None
    pa = np.float32([kp_ref[g.queryIdx].pt for g in good]) + np.float32([x0, y0])
    pb = np.float32([kp_live[g.trainIdx].pt for g in good])
    matrix, inliers = cv2.estimateAffinePartial2D(
        pa, pb, method=cv2.RANSAC, ransacReprojThreshold=AFFINE_REPROJ_PX
    )
    if matrix is None:
        return None
    return float(np.hypot(matrix[0, 0], matrix[1, 0])), int(inliers.sum()), len(good)


def distance_move(scale: float, landmark_distance_m: float) -> float:
    """Forward move (m) that brings the landmark to its demo size: d * (1/s - 1)."""
    return landmark_distance_m * (1.0 / scale - 1.0)


def overlay(reference: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Red = reference, cyan = live (heading_align.py:215-220)."""
    out = np.zeros_like(reference)
    out[..., 0] = reference.mean(axis=2)
    out[..., 1] = live.mean(axis=2)
    out[..., 2] = live.mean(axis=2)
    return out


def write_png(path: Path, image: np.ndarray) -> bool:
    """Write an RGB image as PNG (cv2 wants BGR). True = written.

    NEVER RAISES: the PNGs are evidence for a person reading the run afterwards,
    not an input to any decision, so a full disk must not end a trial in the
    middle of a base move. A failure is logged and the event gets no path.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        written = bool(cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)))
    except Exception:
        logger.exception(f"could not write {path}")
        return False
    if not written:
        logger.warning(f"could not write {path} (cv2.imwrite returned False)")
    return written


def measure(
    reference: np.ndarray,
    live: np.ndarray,
    params: AlignParams,
    save_dir: Path | None,
    step: int,
) -> Measurement:
    """Heading and distance of ``live`` against ``reference``, plus side files.

    Both estimates are computed on every call, as the field did; the caller acts
    on the distance only once the heading is inside tolerance (trap 3). With
    ``save_dir`` set, ``s<step>_live.png`` and ``s<step>_overlay.png`` are
    written there.
    """
    started = time.perf_counter()
    live_png = overlay_png = None
    if save_dir is not None:
        live_path = save_dir / f"s{step}_live.png"
        overlay_path = save_dir / f"s{step}_overlay.png"
        if write_png(live_path, live):
            live_png = str(live_path)
        if write_png(overlay_path, overlay(reference, live)):
            overlay_png = str(overlay_path)

    fine, coarse, mode, heading_yaw = heading_for_step(reference, live, params)
    # The edge estimate's numbers for the event, whenever it was in play
    # (recomputed: heading_for_step returns only the yaw it acted on).
    edge = (
        edge_yaw(reference, live, params)
        if params.edge_heading and (params.edge_first or not heading_valid(fine))
        else None
    )
    # The sideways offset, against the heading the decision acts on; a coarse
    # heading folds the offset into itself, so it is not undone with one.
    lateral = (
        lateral_offset(reference, live, params, heading_yaw)
        if params.lateral_width_m > 0
        and heading_yaw is not None
        and mode != HEADING_COARSE
        else None
    )

    sift = landmark_scale(reference, live, params.landmark_roi)
    sift_scale = None if sift is None else sift[0]
    scale_inliers = 0 if sift is None else sift[1]
    scale_matches = 0 if sift is None else sift[2]
    scale: float | None = None
    scale_source: str | None = None
    if sift is not None and sift[1] >= MIN_SCALE_INLIERS:
        scale, scale_source = sift[0], SCALE_SIFT
    elif params.width_fallback and dark_blob_box(reference) == tuple(
        params.landmark_roi
    ):
        # distance_estimate's fallback (heading_align.py:231-235): the live rack
        # box width against the reference ROI width. ONLY when the ROI is the
        # reference's own dark_blob_box, as in the field, which skipped the
        # fallback whenever --roi was given: the live box measured here is
        # always the dark rack blob, so against any other landmark's width the
        # ratio is not a scale at all, and it would still drive the base.
        live_box = dark_blob_box(live)
        if live_box is not None:
            scale, scale_source = live_box[2] / params.landmark_roi[2], SCALE_BOX_WIDTH
    move_m = None if scale is None else distance_move(scale, params.landmark_distance_m)
    distance_valid = move_m is not None and abs(move_m) <= MAX_ABS_MOVE_M
    edge_dy_px: float | None = None
    if not distance_valid and params.edge_distance:
        # The rail strip, only when the landmark scale gave nothing usable. Not
        # capped at MAX_ABS_MOVE_M: the stage drives at most that per step.
        edge_move = edge_distance_move(reference, live, params)
        if edge_move is not None:
            move_m, edge_dy_px = edge_move
            scale, scale_source = None, SCALE_EDGE
            distance_valid = True

    return Measurement(
        yaw_deg=None if fine is None else fine[0],
        inliers=0 if fine is None else fine[1],
        matches=0 if fine is None else fine[2],
        heading_valid=heading_valid(fine),
        coarse_yaw_deg=coarse,
        heading_mode=mode,
        heading_yaw_deg=heading_yaw,
        sift_scale=sift_scale,
        scale=scale,
        scale_inliers=scale_inliers,
        scale_matches=scale_matches,
        scale_source=scale_source,
        move_m=move_m,
        distance_valid=distance_valid,
        measure_s=time.perf_counter() - started,
        live_png=live_png,
        overlay_png=overlay_png,
        edge_yaw_deg=None if edge is None else float(edge[0]),
        edge_slope_deg=None if edge is None else edge[1].slope_deg,
        edge_ref_slope_deg=None if edge is None else edge[2].slope_deg,
        edge_y_px=None if edge is None else edge[1].y_px,
        edge_dy_px=edge_dy_px,
        lateral_m=None if lateral is None else float(lateral[0]),
        lateral_live_px=None if lateral is None else lateral[1],
        lateral_ref_px=None if lateral is None else lateral[2],
    )
