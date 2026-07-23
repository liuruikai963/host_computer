from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from algorithm_interface import AlgorithmParams, LineFitResult
from image_io import GrayImage


SINGLE_EDGE_DISTANCE_GAIN = 0.0
SINGLE_EDGE_APEX_GAIN = 0.38
SINGLE_EDGE_MAX_ANTICIPATION = 20.0
SINGLE_EDGE_MAX_ANTICIPATION_RATIO = 0.10
SINGLE_EDGE_CURVE_RATIO = 0.62
SINGLE_EDGE_MIDDLE_BLEND = 0.72
SINGLE_EDGE_NEAR_BLEND = 0.05
CROSSROAD_CONFIRM_FRAMES = 2
CROSSROAD_MIN_LOCK_FRAMES = 6
CROSSROAD_CLEAR_FRAMES = 3
CROSSROAD_MAX_BLIND_FRAMES = 24

# 转弯提前检测参数
TURN_ADVANCE_DETECT_SPAN = 8
TURN_ADVANCE_MIN_CURVATURE = 0.08
TURN_ADVANCE_WINDOW_EXPAND = 6
# 单边激活提前量（降低阈值使转弯检测更早触发）
SINGLE_EDGE_MIN_MISSING_ROWS = 5
SINGLE_EDGE_PARALLEL_MIN_RATIO = 0.30
# 转弯过渡区扩展
TURN_TRANSITION_EXTRA_SPAN = 8
# 中线连续性参数
CENTER_MEDIAN_PRE_WINDOW = 5
CENTER_GAP_INTERP_MAX = 3
CENTER_CONTINUITY_MAX_STEP = 4


@dataclass
class SceneState:
    name: str = "normal"
    anchor: int = 0
    target: int | None = None
    exit_row: int = -1


class CarLineFitAlgorithm:
    name = "PVC confidence scene fit"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._previous_center: list[int] | None = None
        self._lane_half_width: list[float] | None = None
        self._whiteout_reference: list[int] | None = None
        self._whiteout_active = False
        self._whiteout_recovery_frames = 0
        self._crossroad_confirm_frames = 0
        self._crossroad_target: int | None = None
        self._crossroad_exit_row = -1
        self._crossroad_anchor: int | None = None
        self._crossroad_lock_active = False
        self._crossroad_lock_frames = 0
        self._crossroad_clear_frames = 0
        self._far_turn_hint = 0
        self._parallel_single_edge_active = False
        self._parallel_single_edge_start = 0
        self._impending_turn_level = 0.0
        self._turn_transition_blend = 0.0

    def process(self, gray: GrayImage, params: AlgorithmParams) -> LineFitResult:
        h = len(gray)
        w = len(gray[0]) if h else 0
        if w == 0 or h == 0:
            return LineFitResult(0, 0, [], [], [], 0, False)

        thresholds, block_rows = _thresholds(gray, params)
        row_candidates = [
            _find_row_candidates(gray[row], thresholds[min(len(thresholds) - 1, row // block_rows)], params)
            for row in range(h)
        ]
        # Keep the broad per-row envelope for crossroad detection, but never use
        # it directly as the fitted lane. Multiple white pieces are ambiguous.
        raw_edges = [_candidate_envelope(candidates) for candidates in row_candidates]
        road_counts = [
            _road_pixel_count(gray[row], thresholds[min(len(thresholds) - 1, row // block_rows)], params)
            for row in range(h)
        ]

        left_edge, right_edge, edge_valid = _stabilize_edges(row_candidates, w, h, params)
        confidence = _row_confidence(raw_edges, left_edge, right_edge, edge_valid, road_counts, w, h, params)
        scene = self._stabilize_scene(
            _classify_scene(raw_edges, row_candidates, road_counts, confidence, w, h, params),
            w,
        )

        _smooth_series(left_edge, params.center_smooth_win, params.outlier_thresh * 2)
        _smooth_series(right_edge, params.center_smooth_win, params.outlier_thresh * 2)
        center_line = [(left_edge[row] + right_edge[row]) // 2 for row in range(h)]

        # Detect curvature in visible edges to prepare for upcoming turns
        impending_turn = self._detect_impending_turn(
            left_edge, right_edge, edge_valid, road_counts, w, h, params
        )

        far_preview_allowed = (
            scene.name != "crossroad"
            and sum(len(row_candidates[row]) >= 2 for row in range((h * 2) // 3)) < 3
            and sum(road_counts[row] >= (w * 90) // 100 for row in range((h * 2) // 3)) < 5
        )
        single_edge_targets = self._reconstruct_single_edge_center(
            center_line, left_edge, right_edge, edge_valid, road_counts, confidence, w, params,
            far_preview_allowed,
        )
        far_turn_targets = {
            row: target
            for row, target in enumerate(single_edge_targets[: h // 3])
            if target is not None
        }
        _smooth_series(center_line, params.center_smooth_win + 2, params.outlier_thresh)
        _relax_center_line(center_line, left_edge, right_edge, params.center_smooth_win + 4)

        if scene.name == "crossroad" or (
            scene.name == "branch" and not far_turn_targets
        ):
            _correct_crossroad_far(center_line, left_edge, right_edge, confidence, scene, w, h)
            _lower_branch_confidence(confidence, center_line, scene, w, h)

        fit_visible_start = _center_road_visible_start(row_candidates, center_line, w, h, False)
        for row in range(fit_visible_start):
            confidence[row] = 0.0

        whiteout_rows, whiteout_detected = _mark_near_whiteout(
            left_edge, right_edge, road_counts, confidence, w, h
        )
        _regularize_center_path(center_line, left_edge, right_edge, confidence)
        _interpolate_center_gaps(center_line, confidence, left_edge, right_edge)
        predicted_far_rows = _constrain_far_prediction(center_line, left_edge, right_edge, confidence, w)
        predicted_far_rows = self._limit_predicted_far_temporal(
            center_line, confidence, predicted_far_rows, w
        )
        self._apply_whiteout_history(center_line, confidence, whiteout_rows, whiteout_detected, w)
        _limit_center_step(center_line, left_edge, right_edge, 6, predicted_far_rows, w)
        single_edge_active = self._enforce_single_edge_center(
            center_line, confidence, single_edge_targets, w
        )
        if single_edge_active:
            single_edge_model = _regularize_single_edge_control_path(
                center_line, left_edge, right_edge, confidence, w
            )
            refined_far_rows = _constrain_far_prediction(
                center_line, left_edge, right_edge, confidence, w, single_edge_model
            )
            predicted_far_rows = max(predicted_far_rows, refined_far_rows)
            predicted_far_rows = self._limit_predicted_far_temporal(
                center_line, confidence, predicted_far_rows, w
            )
        _limit_center_step(center_line, left_edge, right_edge, 6, predicted_far_rows, w)
        _enforce_far_turn_entry(center_line, confidence, far_turn_targets, w)
        if self._parallel_single_edge_active:
            _enforce_parallel_single_edge_path(
                center_line,
                confidence,
                single_edge_targets,
                self._parallel_single_edge_start,
                w,
            )
        if self._crossroad_lock_active and scene.name == "crossroad":
            _enforce_locked_crossroad_straight(center_line, confidence, scene, w, h)
        _ensure_center_continuity(center_line, confidence, left_edge, right_edge)
        self._limit_center_temporal(center_line, confidence, w)

        center_visible_start = _center_road_visible_start(row_candidates, center_line, w, h, True)
        if scene.name == "crossroad" and scene.target is not None and scene.exit_row >= 0:
            center_visible_start = min(center_visible_start, scene.exit_row)
        else:
            center_visible_start = max(
                center_visible_start,
                _center_screen_contact_start(center_line, w),
            )
        left_edge_visible, right_edge_visible = _edge_visibility_masks(
            row_candidates, left_edge, right_edge, center_visible_start, w, params
        )

        valid_rows = sum(
            1 for row in range(h)
            if not whiteout_rows[row]
            and right_edge[row] - left_edge[row] >= params.line_valid_min_width
        )
        line_valid = valid_rows >= h // 4 or (self._whiteout_active and self._whiteout_reference is not None)
        deviation = _compute_deviation(
            center_line, confidence, line_valid, w, h, params, self._far_turn_hint
        )
        self._previous_center = center_line[:]

        return LineFitResult(
            width=w,
            height=h,
            left_edge=left_edge,
            right_edge=right_edge,
            center_line=center_line,
            deviation=deviation,
            line_valid=line_valid,
            thresholds=thresholds,
            valid_rows=valid_rows,
            center_visible_start=center_visible_start,
            left_edge_visible=left_edge_visible,
            right_edge_visible=right_edge_visible,
            scene_name=scene.name,
            target_column=scene.target if scene.target is not None else -1,
            target_row=scene.exit_row,
        )

    def _stabilize_scene(self, detected: SceneState, w: int) -> SceneState:
        """Lock the straight exit until the car has fully crossed the junction."""
        if detected.name == "crossroad" and detected.target is not None:
            if (
                self._crossroad_target is not None
                and abs(detected.target - self._crossroad_target) <= max(16, w // 4)
            ):
                self._crossroad_confirm_frames = min(4, self._crossroad_confirm_frames + 1)
                self._crossroad_target = round(
                    self._crossroad_target * 0.65 + detected.target * 0.35
                )
                self._crossroad_exit_row = round(
                    self._crossroad_exit_row * 0.65 + detected.exit_row * 0.35
                )
                previous_anchor = self._crossroad_anchor or detected.anchor
                self._crossroad_anchor = round(previous_anchor * 0.70 + detected.anchor * 0.30)
            else:
                self._crossroad_confirm_frames = 1
                self._crossroad_target = detected.target
                self._crossroad_exit_row = detected.exit_row
                self._crossroad_anchor = detected.anchor
            self._crossroad_clear_frames = 0
            if self._crossroad_confirm_frames >= CROSSROAD_CONFIRM_FRAMES:
                self._crossroad_lock_active = True
                self._crossroad_lock_frames = 0
            if self._crossroad_lock_active:
                return self._locked_crossroad_scene(w)
            return SceneState("branch", detected.anchor)

        if self._crossroad_lock_active:
            self._crossroad_lock_frames += 1
            if detected.name == "normal":
                self._crossroad_clear_frames += 1
            else:
                self._crossroad_clear_frames = 0
            minimum_hold_done = self._crossroad_lock_frames >= CROSSROAD_MIN_LOCK_FRAMES
            clear_exit = self._crossroad_clear_frames >= CROSSROAD_CLEAR_FRAMES
            blind_timeout = self._crossroad_lock_frames >= CROSSROAD_MAX_BLIND_FRAMES
            if not (minimum_hold_done and clear_exit) and not blind_timeout:
                return self._locked_crossroad_scene(w)
            self._crossroad_lock_active = False

        self._crossroad_confirm_frames = max(0, self._crossroad_confirm_frames - 1)
        self._crossroad_clear_frames = 0
        self._crossroad_lock_frames = 0
        self._crossroad_target = None
        self._crossroad_exit_row = -1
        self._crossroad_anchor = None
        return detected

    def _locked_crossroad_scene(self, w: int) -> SceneState:
        return SceneState(
            "crossroad",
            _clamp(self._crossroad_anchor if self._crossroad_anchor is not None else w // 2, 0, w - 1),
            _clamp(self._crossroad_target if self._crossroad_target is not None else w // 2, 0, w - 1),
            max(0, self._crossroad_exit_row),
        )

    def _detect_impending_turn(
        self,
        left_edge: list[int],
        right_edge: list[int],
        edge_valid: list[bool],
        road_counts: list[int],
        w: int,
        h: int,
        params: AlgorithmParams,
    ) -> float:
        """Detect curvature in the near/mid visible edges to predict an approaching turn.

        Returns a turn level in [0.0, 1.0] where higher values indicate a stronger
        impending turn. This allows gradual transition blending before edges go missing.
        """
        near_start = (h * 3) // 4
        mid_start = h // 2
        span = TURN_ADVANCE_DETECT_SPAN

        if h - near_start < span * 2:
            return 0.0

        # Estimate curvature from visible dual-edge rows in near and mid zones.
        curvatures: list[float] = []
        for row in range(mid_start + span, h - span):
            if not edge_valid[row] or not edge_valid[row - span]:
                continue
            if left_edge[row] <= 1 or right_edge[row] >= w - 2:
                continue
            if left_edge[row - span] <= 1 or right_edge[row - span] >= w - 2:
                continue
            current_center = (left_edge[row] + right_edge[row]) * 0.5
            past_center = (left_edge[row - span] + right_edge[row - span]) * 0.5
            center_shift = current_center - past_center
            # Normalize by span to get per-row curvature estimate
            curvatures.append(abs(center_shift) / span)

        if len(curvatures) < 5:
            return 0.0

        curvatures.sort()
        median_curvature = curvatures[len(curvatures) // 2]

        if median_curvature < TURN_ADVANCE_MIN_CURVATURE:
            level = 0.0
        elif median_curvature < TURN_ADVANCE_MIN_CURVATURE * 2.5:
            level = (median_curvature - TURN_ADVANCE_MIN_CURVATURE) / (TURN_ADVANCE_MIN_CURVATURE * 1.5)
        else:
            level = 1.0

        # Smooth temporal transition
        prev = self._impending_turn_level
        if level > prev:
            self._impending_turn_level = prev * 0.55 + level * 0.45
        else:
            self._impending_turn_level = prev * 0.75 + level * 0.25

        return self._impending_turn_level

    def _reconstruct_single_edge_center(
        self,
        center_line: list[int],
        left_edge: list[int],
        right_edge: list[int],
        edge_valid: list[bool],
        road_counts: list[int],
        confidence: list[float],
        w: int,
        params: AlgorithmParams,
        enable_far_preview: bool = True,
    ) -> list[int | None]:
        h = len(center_line)
        targets: list[int | None] = [None] * h
        self._far_turn_hint = 0
        self._parallel_single_edge_active = False
        self._parallel_single_edge_start = 0
        near_start = (h * 2) // 5
        full_white_rows = sum(
            1 for row in range(near_start, h)
            if road_counts[row] >= (w * 90) // 100
            and left_edge[row] <= 2 and right_edge[row] >= w - 3
        )
        if full_white_rows >= max(7, h // 16):
            return targets
        if self._lane_half_width is None or len(self._lane_half_width) != h:
            self._lane_half_width = [
                w * (0.065 + 0.37 * row / max(1, h - 1)) for row in range(h)
            ]

        half_width = self._lane_half_width
        paired_run = 0
        max_paired_run = 0
        for row in range(h):
            if not edge_valid[row] or left_edge[row] <= 2 or right_edge[row] >= w - 3:
                if row >= h // 3:
                    paired_run = 0
                continue
            if row >= h // 3:
                paired_run += 1
                max_paired_run = max(max_paired_run, paired_run)
            observed = (right_edge[row] - left_edge[row]) * 0.5
            expected = half_width[row]
            if expected * 0.60 <= observed <= expected * 1.40:
                half_width[row] = expected * 0.88 + observed * 0.12

        start = h // 3
        left_missing = [False] * h
        right_missing = [False] * h
        for row in range(start, h):
            if not edge_valid[row] or road_counts[row] < params.line_valid_min_width:
                continue
            left_missing[row] = left_edge[row] <= 2 and right_edge[row] < w - 3
            right_missing[row] = right_edge[row] >= w - 3 and left_edge[row] > 2

        min_rows = SINGLE_EDGE_MIN_MISSING_ROWS
        use_left = sum(left_missing) >= min_rows
        use_right = sum(right_missing) >= min_rows
        if use_left or use_right:
            left_turn_slope = _visible_edge_turn_slope(right_edge, left_missing, positive=True)
            right_turn_slope = _visible_edge_turn_slope(left_edge, right_missing, positive=False)
            bend_knee = (h * 5) // 8
            parallel_start = (h * 42) // 100
            parallel_span = max(12, h // 8) + TURN_TRANSITION_EXTRA_SPAN
            parallel_half_width = w * 0.410
            dominant_missing_rows = max(sum(left_missing), sum(right_missing))
            dominant_turn_slope = left_turn_slope if use_left else right_turn_slope
            parallel_mode = (
                dominant_missing_rows >= int(h * SINGLE_EDGE_PARALLEL_MIN_RATIO)
                and dominant_turn_slope >= 0.25
            )
            self._parallel_single_edge_active = parallel_mode
            self._parallel_single_edge_start = parallel_start
            if max_paired_run >= max(16, h // 8):
                left_turn_slope = 0.0
                right_turn_slope = 0.0

            for row in range(start, h):
                parallel_blend = min(
                    1.0, max(0.0, (row - parallel_start) / parallel_span)
                ) if parallel_mode else 0.0
                # Incorporate early turn detection for additional pre-blending
                turn_advance_blend = self._impending_turn_level * min(
                    1.0, max(0.0, (row - start) / max(1, h - start))
                )
                effective_blend = max(parallel_blend, turn_advance_blend * 0.45)
                effective_half_width = (
                    half_width[row] * (1.0 - parallel_blend)
                    + parallel_half_width * parallel_blend
                )
                if use_left and left_missing[row]:
                    anticipation = _single_edge_turn_offset(row, h, bend_knee, left_turn_slope, w)
                    anticipation *= 1.0 - effective_blend
                    parallel_center = right_edge[row] - effective_half_width
                    targets[row] = _clamp(round(parallel_center - anticipation), 0, w - 1)
                    center_line[row] = targets[row]
                    confidence[row] = 0.62
                elif use_right and right_missing[row]:
                    anticipation = _single_edge_turn_offset(row, h, bend_knee, right_turn_slope, w)
                    anticipation *= 1.0 - effective_blend
                    parallel_center = left_edge[row] + effective_half_width
                    targets[row] = _clamp(round(parallel_center + anticipation), 0, w - 1)
                    center_line[row] = targets[row]
                    confidence[row] = 0.62

        far_targets: dict[int, int] = {}
        if enable_far_preview:
            far_targets, self._far_turn_hint = _far_turn_entry_targets(
                left_edge, right_edge, edge_valid, road_counts, half_width, w, h, params
            )
        for row, target in far_targets.items():
            targets[row] = target
            center_line[row] = target
            confidence[row] = 0.62
        return targets

    @staticmethod
    def _enforce_single_edge_center(
        center_line: list[int], confidence: list[float], targets: list[int | None], w: int
    ) -> bool:
        active = False
        for row, target in enumerate(targets):
            if target is None:
                continue
            center_line[row] = _clamp(round(center_line[row] * 0.20 + target * 0.80), 0, w - 1)
            confidence[row] = 0.62
            active = True
        return active

    def _limit_predicted_far_temporal(
        self, center_line: list[int], confidence: list[float], predicted_far_rows: int, w: int
    ) -> int:
        previous = self._previous_center
        if previous is None or len(previous) != len(center_line):
            return predicted_far_rows
        temporal_rows = max(predicted_far_rows, (len(center_line) * 2) // 5)
        for row in range(temporal_rows):
            center_line[row] = _clamp(center_line[row], previous[row] - 8, previous[row] + 8)
            center_line[row] = _clamp(center_line[row], 0, w - 1)
            confidence[row] = min(confidence[row], 0.55)
        return temporal_rows

    def _limit_center_temporal(
        self, center_line: list[int], confidence: list[float], w: int
    ) -> None:
        previous = self._previous_center
        if previous is None or len(previous) != len(center_line):
            return
        for row, value in enumerate(center_line):
            limited = _clamp(value, previous[row] - 10, previous[row] + 10)
            if limited != value:
                confidence[row] = min(confidence[row], 0.45)
            center_line[row] = _clamp(limited, 0, w - 1)

    def _apply_whiteout_history(
        self,
        center_line: list[int],
        confidence: list[float],
        whiteout_rows: list[bool],
        detected: bool,
        w: int,
    ) -> None:
        h = len(center_line)
        if detected:
            if not self._whiteout_active:
                reference = self._usable_previous_path(center_line, confidence, whiteout_rows, w)
                self._whiteout_reference = (reference or center_line)[:]
            self._whiteout_active = True
            self._whiteout_recovery_frames = 0
        elif self._whiteout_active:
            self._whiteout_recovery_frames += 1
            if self._whiteout_recovery_frames >= 3:
                self._whiteout_active = False
                self._whiteout_reference = None

        if not self._whiteout_active or self._whiteout_reference is None:
            return
        if len(self._whiteout_reference) != h:
            self._whiteout_reference = center_line[:]

        reference = self._whiteout_reference
        near_start = (h * 2) // 5
        current_model = center_line[:]
        for row in range(h):
            if row < near_start or not whiteout_rows[row]:
                continue
            progress = (row - near_start) / max(1, h - 1 - near_start)
            smooth_progress = progress * progress * (3.0 - 2.0 * progress)
            reference_weight = 0.90 * smooth_progress
            predicted = reference[row] * reference_weight + current_model[row] * (1.0 - reference_weight)
            center_line[row] = _clamp(round(predicted), 0, w - 1)
            confidence[row] = 0.25

    def _usable_previous_path(
        self,
        center_line: list[int],
        confidence: list[float],
        whiteout_rows: list[bool],
        w: int,
    ) -> list[int] | None:
        previous = self._previous_center
        if previous is None or len(previous) != len(center_line):
            return None
        residuals = [
            abs(center_line[row] - previous[row])
            for row in range(len(center_line))
            if not whiteout_rows[row] and confidence[row] >= 0.55
        ]
        if residuals and median(residuals) > max(18, w // 8):
            return None
        return previous


def _thresholds(gray: GrayImage, params: AlgorithmParams) -> tuple[list[int], int]:
    h = len(gray)
    w = len(gray[0]) if h else 0
    block_count = max(1, params.otsu_block_count)
    block_rows = max(1, h // block_count)
    hist = [[0 for _ in range(256)] for _ in range(block_count)]
    total = [0 for _ in range(block_count)]

    for row in range(h):
        b = min(block_count - 1, row // block_rows)
        for col in range(w):
            if row == 0 or row == h - 1 or col == 0 or col == w - 1:
                filtered = gray[row][col]
            else:
                s = (
                    gray[row - 1][col - 1] + gray[row - 1][col] + gray[row - 1][col + 1]
                    + gray[row][col - 1] + gray[row][col] + gray[row][col + 1]
                    + gray[row + 1][col - 1] + gray[row + 1][col] + gray[row + 1][col + 1]
                )
                filtered = s // 9
            hist[b][filtered] += 1
            total[b] += 1
    return [_otsu_threshold(hist[b], total[b]) for b in range(block_count)], block_rows


def _otsu_threshold(hist: list[int], total: int) -> int:
    if total <= 0:
        return 128
    sum_all = sum(i * count for i, count in enumerate(hist))
    w0 = 0
    sum0 = 0
    best_t = 128
    best_var = 0.0

    for t, count in enumerate(hist):
        w0 += count
        if w0 == 0:
            continue
        sum0 += t * count
        w1 = total - w0
        if w1 == 0:
            break
        mean0 = sum0 / w0
        mean1 = (sum_all - sum0) / w1
        var = w0 * w1 * (mean0 - mean1) * (mean0 - mean1)
        if var > best_var:
            best_var = var
            best_t = t
    return best_t


def _is_road(value: int, threshold: int, white_is_road: bool) -> bool:
    return value > threshold if white_is_road else value <= threshold


def _center_road_visible_start(
    row_candidates: list[list[tuple[int, int]]],
    center_line: list[int],
    w: int,
    h: int,
    require_observed_boundary: bool,
) -> int:
    """Return the first row whose predicted center is connected to visible road.

    The top prediction is accepted only while it intersects a real road span.
    Several consecutive unsupported rows are required, so isolated dark pixels,
    threshold holes, and white noise do not make the displayed path flicker.
    """
    if h < 12 or len(center_line) != h:
        return 0
    far_end = min(h, max(12, (h * 2) // 5))
    blackout_rows = max(4, h // 30)
    unsupported = 0
    for row in range(far_end - 1, -1, -1):
        center = center_line[row]
        supported = any(
            left - 1 <= center <= right + 1
            and (not require_observed_boundary or left > 1 or right < w - 2)
            for left, right in row_candidates[row]
        )
        if supported:
            unsupported = 0
            continue
        unsupported += 1
        if unsupported >= blackout_rows:
            return row + unsupported
    return 0


def _center_screen_contact_start(center_line: list[int], w: int) -> int:
    """Stop a normal curved path once its center leaves through a side border."""
    if w <= 1 or len(center_line) < 5:
        return 0
    right_border = w - 2
    for row in range(len(center_line) - 2, 2, -1):
        below = center_line[row + 1]
        left_contact = (
            center_line[row] <= 1
            and below > 1
            and all(center_line[index] <= 1 for index in range(row - 3, row + 1))
        )
        right_contact = (
            center_line[row] >= right_border
            and below < right_border
            and all(center_line[index] >= right_border for index in range(row - 3, row + 1))
        )
        if left_contact or right_contact:
            return row
    return 0


def _edge_visibility_masks(
    row_candidates: list[list[tuple[int, int]]],
    left_edge: list[int],
    right_edge: list[int],
    center_visible_start: int,
    w: int,
    params: AlgorithmParams,
) -> tuple[list[bool], list[bool]]:
    """Keep only observed transitions belonging to the connected lane corridor."""
    h = len(left_edge)
    tolerance = max(2, params.edge_search_win // 3)
    left_visible = [False for _ in range(h)]
    right_visible = [False for _ in range(h)]
    for row in range(center_visible_start, h):
        candidates = row_candidates[row]
        left_visible[row] = left_edge[row] > 1 and any(
            abs(candidate_left - left_edge[row]) <= tolerance
            for candidate_left, _ in candidates
        )
        right_visible[row] = right_edge[row] < w - 2 and any(
            abs(candidate_right - right_edge[row]) <= tolerance
            for _, candidate_right in candidates
        )
    return left_visible, right_visible


def _find_row_candidates(row: list[int], threshold: int, params: AlgorithmParams) -> list[tuple[int, int]]:
    w = len(row)
    min_run = max(2, params.line_valid_min_width // 2)
    max_gap = max(1, params.edge_search_win // 3)
    spans: list[tuple[int, int]] = []
    start: int | None = None

    for col, value in enumerate(row):
        if _is_road(value, threshold, params.white_is_road):
            if start is None:
                start = col
        elif start is not None:
            if col - start >= min_run:
                spans.append((start, col - 1))
            start = None
    if start is not None and w - start >= min_run:
        spans.append((start, w - 1))

    if not spans:
        return []

    merged: list[tuple[int, int]] = []
    for left, right in spans:
        if merged and left - merged[-1][1] - 1 <= max_gap:
            merged[-1] = (merged[-1][0], right)
        else:
            merged.append((left, right))

    # Preserve every plausible segment. Which pair belongs to the lane is decided
    # later from its continuity with neighbouring rows, not from x-order alone.
    dominant_width = max(span[1] - span[0] + 1 for span in merged)
    related_min_width = max(
        params.line_valid_min_width,
        (dominant_width * 2 + 4) // 5,
    )
    significant = [
        span for span in merged
        if span[1] - span[0] + 1 >= related_min_width
    ]
    if not significant:
        significant = [max(merged, key=lambda span: span[1] - span[0])]
    return significant


def _candidate_envelope(candidates: list[tuple[int, int]]) -> tuple[int, int] | None:
    if not candidates:
        return None
    return min(left for left, _ in candidates), max(right for _, right in candidates)


def _find_row_edges(row: list[int], threshold: int, params: AlgorithmParams) -> tuple[int, int] | None:
    """Compatibility helper for diagnostics that need the old broad envelope."""
    return _candidate_envelope(_find_row_candidates(row, threshold, params))


def _road_pixel_count(row: list[int], threshold: int, params: AlgorithmParams) -> int:
    return sum(1 for value in row if _is_road(value, threshold, params.white_is_road))


def _stabilize_edges(
    row_candidates: list[list[tuple[int, int]]],
    w: int,
    h: int,
    params: AlgorithmParams,
) -> tuple[list[int], list[int], list[bool]]:
    tracked = _stabilize_candidate_paths(row_candidates, w, h, params)
    envelopes = [
        [envelope] if (envelope := _candidate_envelope(candidates)) is not None else []
        for candidates in row_candidates
    ]
    fallback = _stabilize_candidate_paths(envelopes, w, h, params)
    return tracked if _prefer_candidate_path(tracked, fallback, h) else fallback


def _stabilize_candidate_paths(
    row_candidates: list[list[tuple[int, int]]],
    w: int,
    h: int,
    params: AlgorithmParams,
) -> tuple[list[int], list[int], list[bool]]:
    left_edge = [w // 2 for _ in range(h)]
    right_edge = [w // 2 for _ in range(h)]
    valid = [False for _ in range(h)]
    seed = _choose_seed_candidate(row_candidates, w, h, params)

    if seed is None:
        return [0 for _ in range(h)], [w - 1 for _ in range(h)], valid

    seed_row, seed_edge = seed
    left_edge[seed_row], right_edge[seed_row] = seed_edge
    valid[seed_row] = True
    _track_direction(row_candidates, left_edge, right_edge, valid, seed_row - 1, -1, -1, w, params)
    _track_direction(row_candidates, left_edge, right_edge, valid, seed_row + 1, h, 1, w, params)
    return left_edge, right_edge, valid


def _prefer_candidate_path(
    candidate: tuple[list[int], list[int], list[bool]],
    fallback: tuple[list[int], list[int], list[bool]],
    h: int,
) -> bool:
    """Only replace the old broad-envelope path when continuity is clearly better."""
    candidate_valid = sum(candidate[2])
    fallback_valid = sum(fallback[2])
    if candidate_valid + max(4, h // 12) < fallback_valid:
        return False

    def motion_cost(path: tuple[list[int], list[int], list[bool]]) -> int:
        left, right, valid = path
        total = 0
        for row in range(1, len(left)):
            if valid[row] and valid[row - 1]:
                total += abs(left[row] - left[row - 1])
                total += abs(right[row] - right[row - 1])
                total += abs((right[row] - left[row]) - (right[row - 1] - left[row - 1]))
        return total

    candidate_cost = motion_cost(candidate)
    fallback_cost = motion_cost(fallback)
    return candidate_cost * 100 <= fallback_cost * 82


def _choose_seed_candidate(
    row_candidates: list[list[tuple[int, int]]], w: int, h: int, params: AlgorithmParams
) -> tuple[int, tuple[int, int]] | None:
    best: tuple[int, tuple[int, int]] | None = None
    best_score = -1
    center = w // 2
    for row in range(max(0, h // 3), h):
        for edge in row_candidates[row]:
            left, right = edge
            width = right - left
            row_center = (left + right) // 2
            score = width * 4 - abs(row_center - center)
            if width >= params.line_valid_min_width and score > best_score:
                best_score = score
                best = row, edge
    return best


def _track_direction(
    row_candidates: list[list[tuple[int, int]]],
    left_edge: list[int],
    right_edge: list[int],
    valid: list[bool],
    start: int,
    stop: int,
    step: int,
    w: int,
    params: AlgorithmParams,
) -> None:
    last_row = start - step
    last_left = left_edge[last_row]
    last_right = right_edge[last_row]
    slope_left = 0
    slope_right = 0
    max_jump = max(params.edge_search_win * 2, w // 5)

    for row in range(start, stop, step):
        predicted_left = _clamp(last_left + slope_left, 0, w - 1)
        predicted_right = _clamp(last_right + slope_right, 0, w - 1)
        edge = _choose_continuous_candidate(
            row_candidates[row], predicted_left, predicted_right, w, params
        )
        accepted = False

        if edge is not None:
            left, right = edge
            center_delta = abs(((left + right) // 2) - ((predicted_left + predicted_right) // 2))
            width_delta = abs((right - left) - (predicted_right - predicted_left))
            if center_delta <= max_jump and width_delta <= max(w // 2, params.edge_search_win * 3):
                left_edge[row] = left
                right_edge[row] = right
                valid[row] = True
                accepted = True

        if not accepted:
            left_edge[row] = predicted_left
            right_edge[row] = max(predicted_left + params.line_valid_min_width, predicted_right)
            if right_edge[row] >= w:
                right_edge[row] = w - 1
                left_edge[row] = max(0, right_edge[row] - params.line_valid_min_width)

        slope_left = _clamp(left_edge[row] - last_left, -params.edge_search_win, params.edge_search_win)
        slope_right = _clamp(right_edge[row] - last_right, -params.edge_search_win, params.edge_search_win)
        last_left = left_edge[row]
        last_right = right_edge[row]


def _choose_continuous_candidate(
    candidates: list[tuple[int, int]],
    predicted_left: int,
    predicted_right: int,
    w: int,
    params: AlgorithmParams,
) -> tuple[int, int] | None:
    """Select the span belonging to the existing lane path, not its x-order."""
    if not candidates:
        return None

    predicted_center = (predicted_left + predicted_right) // 2
    predicted_width = predicted_right - predicted_left
    best: tuple[int, int] | None = None
    best_score: float | None = None
    for left, right in candidates:
        center = (left + right) // 2
        width = right - left
        center_delta = abs(center - predicted_center)
        width_delta = abs(width - predicted_width)
        edge_delta = abs(left - predicted_left) + abs(right - predicted_right)
        # Border contact is allowed, but a new border-hugging branch must win on
        # continuity rather than replacing an already visible interior boundary.
        border_penalty = 0
        if left <= 1 and predicted_left > params.edge_search_win:
            border_penalty += params.edge_search_win
        if right >= w - 2 and predicted_right < w - 1 - params.edge_search_win:
            border_penalty += params.edge_search_win
        score = center_delta * 4 + width_delta * 2 + edge_delta * 0.5 + border_penalty
        if best_score is None or score < best_score:
            best_score = score
            best = left, right
    return best


def _row_confidence(
    raw_edges: list[tuple[int, int] | None],
    left_edge: list[int],
    right_edge: list[int],
    edge_valid: list[bool],
    road_counts: list[int],
    w: int,
    h: int,
    params: AlgorithmParams,
) -> list[float]:
    confidence = [0.0 for _ in range(h)]
    for row in range(h):
        width = right_edge[row] - left_edge[row]
        if width < params.line_valid_min_width:
            continue
        if raw_edges[row] is None:
            confidence[row] = 0.18
            continue
        confidence[row] = 1.0 if edge_valid[row] else 0.42
        if road_counts[row] >= (w * 70) // 100:
            confidence[row] *= 0.55
        elif road_counts[row] >= (w * 55) // 100:
            confidence[row] *= 0.75
        if left_edge[row] <= 1 or right_edge[row] >= w - 2:
            confidence[row] *= 0.82
    return confidence


def _classify_scene(
    raw_edges: list[tuple[int, int] | None],
    row_candidates: list[list[tuple[int, int]]],
    road_counts: list[int],
    confidence: list[float],
    w: int,
    h: int,
    params: AlgorithmParams,
) -> SceneState:
    lower_start = (h * 2) // 3
    lower_centers = [
        (edge[0] + edge[1]) // 2
        for row, edge in enumerate(raw_edges[lower_start:], start=lower_start)
        if edge is not None and confidence[row] >= 0.35 and edge[1] - edge[0] >= params.line_valid_min_width
    ]
    if len(lower_centers) < max(6, h // 10):
        return SceneState("normal", w // 2)

    lower_centers.sort()
    anchor = lower_centers[len(lower_centers) // 2]
    if lower_centers[-1] - lower_centers[0] > max(16, w // 5):
        return SceneState("normal", anchor)

    exit_target = _find_crossroad_exit_target(
        row_candidates, road_counts, anchor, w, h, params
    )

    branch_rows = 0
    pulled_rows = 0
    for row in range(0, (h * 2) // 3):
        edge = raw_edges[row]
        wide_white = road_counts[row] >= (w * 55) // 100
        if wide_white:
            branch_rows += 1
        if edge is None:
            continue
        center = (edge[0] + edge[1]) // 2
        width = edge[1] - edge[0]
        if width >= (w * 65) // 100:
            branch_rows += 1
        if abs(center - anchor) >= max(14, w // 10):
            pulled_rows += 1

    if exit_target is not None:
        target, exit_row = exit_target
        return SceneState("crossroad", anchor, target, exit_row)
    if branch_rows >= max(8, h // 10) and pulled_rows >= max(5, h // 20):
        return SceneState("branch", anchor)
    return SceneState("normal", anchor)


def _find_crossroad_exit_target(
    row_candidates: list[list[tuple[int, int]]],
    road_counts: list[int],
    anchor: int,
    w: int,
    h: int,
    params: AlgorithmParams,
) -> tuple[int, int] | None:
    """Find the straight-ahead exit that reappears above a broad white junction."""
    top_limit = (h * 2) // 3
    wide_limit = (w * 90) // 100
    minimum_band = max(6, h // 20)
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for row in range(top_limit):
        if road_counts[row] >= wide_limit:
            if start is None:
                start = row
        elif start is not None:
            if row - start >= minimum_band:
                bands.append((start, row - 1))
            start = None
    if start is not None and top_limit - start >= minimum_band:
        bands.append((start, top_limit - 1))
    if not bands:
        return None

    band_start, _ = max(bands, key=lambda band: band[1] - band[0])
    search_depth = max(12, h // 4)
    centers: list[int] = []
    rows: list[int] = []
    misses = 0
    for row in range(band_start - 1, max(-1, band_start - search_depth), -1):
        plausible = []
        for left, right in row_candidates[row]:
            width = right - left + 1
            center = (left + right) // 2
            if (
                left > 1
                and right < w - 2
                and width >= params.line_valid_min_width
                and width <= (w * 45) // 100
                and abs(center - anchor) <= max(18, w // 4)
            ):
                plausible.append((abs(center - anchor), -width, center))
        if plausible:
            plausible.sort()
            centers.append(plausible[0][2])
            rows.append(row)
            misses = 0
            if len(centers) >= max(5, h // 24):
                break
        elif centers:
            misses += 1
            if misses >= 3:
                break
    if len(centers) < 3:
        return None
    centers.sort()
    return centers[len(centers) // 2], max(rows)


def _correct_crossroad_far(
    center_line: list[int],
    left_edge: list[int],
    right_edge: list[int],
    confidence: list[float],
    scene: SceneState,
    w: int,
    h: int,
) -> None:
    if scene.target is not None and scene.exit_row >= 0:
        exit_row = min(h - 1, scene.exit_row)
        approach_row = max(exit_row + 1, (h * 2) // 3)
        span = max(1, approach_row - exit_row)
        for row in range(exit_row, min(h, approach_row + 1)):
            ratio = (row - exit_row) / span
            desired = round(scene.target * (1.0 - ratio) + scene.anchor * ratio)
            blend = 0.88 if confidence[row] < 0.85 else 0.55
            center_line[row] = _clamp(
                round(center_line[row] * (1.0 - blend) + desired * blend),
                0,
                w - 1,
            )
            confidence[row] = max(0.62, min(0.72, confidence[row]))
        return

    top_limit = (h * 2) // 3
    pull_thresh = max(8, w // 16)
    max_correction = max(10, w // 12)
    for row in range(top_limit):
        delta = abs(center_line[row] - scene.anchor)
        # At a turn, a large offset from the straight-ahead anchor is a real
        # path change. Only trim small, low-confidence branch perturbations.
        if (
            confidence[row] < 0.85
            and pull_thresh <= delta <= max_correction
        ):
            center_line[row] = _clamp(scene.anchor, left_edge[row], right_edge[row])


def _enforce_locked_crossroad_straight(
    center_line: list[int],
    confidence: list[float],
    scene: SceneState,
    w: int,
    h: int,
) -> None:
    """Replace branch-induced S bends with one robust straight crossing path."""
    if scene.target is None or scene.exit_row < 0 or h < 2:
        return

    # Eight short band medians suppress isolated branch pulls while remaining
    # cheap enough to reproduce on the microcontroller.
    band_size = max(5, h // 8)
    samples: list[tuple[float, float]] = []
    for start in range(0, h, band_size):
        values = sorted(center_line[start : min(h, start + band_size)])
        if not values:
            continue
        samples.append((start + (len(values) - 1) * 0.5, float(values[len(values) // 2])))
    if len(samples) < 2:
        return

    mean_row = sum(row for row, _ in samples) / len(samples)
    mean_x = sum(x for _, x in samples) / len(samples)
    denominator = sum((row - mean_row) ** 2 for row, _ in samples)
    robust_slope = (
        sum((row - mean_row) * (x - mean_x) for row, x in samples) / denominator
        if denominator > 0.0
        else 0.0
    )
    robust_intercept = mean_x - robust_slope * mean_row

    exit_row = _clamp(scene.exit_row, 0, h - 2)
    scene_slope = (scene.anchor - scene.target) / max(1, h - 1 - exit_row)
    phase_start = max(1, h // 6)
    phase_end = max(phase_start + 1, (h * 3) // 10)
    scene_weight = max(
        0.0,
        min(1.0, (phase_end - exit_row) / (phase_end - phase_start)),
    )
    robust_at_exit = robust_intercept + robust_slope * exit_row
    desired_at_exit = scene.target * scene_weight + robust_at_exit * (1.0 - scene_weight)
    slope_weight = scene_weight * scene_weight
    desired_slope = scene_slope * slope_weight + robust_slope * (1.0 - slope_weight)
    desired_intercept = desired_at_exit - desired_slope * exit_row

    for row in range(h):
        center_line[row] = _clamp(round(desired_intercept + desired_slope * row), 0, w - 1)
        confidence[row] = max(0.68, min(0.76, confidence[row]))


def _lower_branch_confidence(confidence: list[float], center_line: list[int], scene: SceneState, w: int, h: int) -> None:
    top_limit = (h * 2) // 3
    pull_thresh = max(8, w // 16)
    for row in range(top_limit):
        if abs(center_line[row] - scene.anchor) >= pull_thresh:
            confidence[row] *= 0.35
        else:
            confidence[row] = min(0.72, confidence[row])


def _mark_near_whiteout(
    left_edge: list[int],
    right_edge: list[int],
    road_counts: list[int],
    confidence: list[float],
    w: int,
    h: int,
) -> tuple[list[bool], bool]:
    """Mark near rows whose lane boundaries are hidden by a broad white opening."""
    near_start = (h * 2) // 5
    white_limit = (w * 90) // 100
    rows = [False for _ in range(h)]
    count = 0
    for row in range(near_start, h):
        touches_view = left_edge[row] <= 2 and right_edge[row] >= w - 3
        if road_counts[row] >= white_limit and touches_view:
            rows[row] = True
            confidence[row] = min(confidence[row], 0.05)
            count += 1
    return rows, count >= max(7, h // 16)


def _far_turn_entry_targets(
    left_edge: list[int],
    right_edge: list[int],
    edge_valid: list[bool],
    road_counts: list[int],
    half_width: list[float],
    w: int,
    h: int,
    params: AlgorithmParams,
) -> tuple[dict[int, int], int]:
    """Recover an early bend that first appears as one clipped far boundary."""
    far_end = min(h, max(12, h // 3))
    minimum_run = max(4, h // 30)
    runs: list[tuple[int, int, int]] = []
    run_start = -1
    run_side = 0

    for row in range(far_end + 1):
        side = 0
        if row < far_end and edge_valid[row] and road_counts[row] >= params.line_valid_min_width:
            left_missing = left_edge[row] <= 2 and right_edge[row] < w - 3
            right_missing = right_edge[row] >= w - 3 and left_edge[row] > 2
            if left_missing != right_missing:
                side = -1 if left_missing else 1
        if side == run_side and side != 0:
            continue
        if run_side != 0 and run_start >= 0:
            runs.append((run_start, row - 1, run_side))
        run_start = row if side != 0 else -1
        run_side = side

    best: tuple[int, int, int, int, list[int]] | None = None
    for start, end, side in runs:
        if end - start + 1 < minimum_run:
            continue
        paired_rows = [
            row
            for row in range(end + 1, min(h, end + max(10, h // 10) + 1))
            if edge_valid[row] and left_edge[row] > 2 and right_edge[row] < w - 3
        ]
        if len(paired_rows) < max(5, h // 24):
            continue
        approach_rows = paired_rows[: min(8, len(paired_rows))]
        approach_center = round(median(
            (left_edge[row] + right_edge[row]) * 0.5 for row in approach_rows
        ))
        reconstructed = [
            _clamp(
                round(
                    right_edge[row] - half_width[row]
                    if side < 0
                    else left_edge[row] + half_width[row]
                ),
                0,
                w - 1,
            )
            for row in range(start, end + 1)
        ]
        sample_count = max(2, len(reconstructed) // 3)
        far_center = round(median(reconstructed[:sample_count]))
        displacement = far_center - approach_center
        if abs(displacement) < max(6, w // 30) or abs(displacement) > w // 3:
            continue

        expected_sign = 1 if displacement > 0 else -1
        reversals = 0
        for first, second in zip(reconstructed, reconstructed[1:]):
            step = second - first
            if step != 0 and (1 if step > 0 else -1) != -expected_sign:
                reversals += 1
        # Pixel stair-steps can alternate by one column; reject only when the
        # run is dominated by movement opposite to the net bend direction.
        if reversals > max(2, len(reconstructed) // 2):
            continue
        score = abs(displacement) * 4 + len(reconstructed)
        candidate = (score, start, end, approach_center, reconstructed)
        if best is None or score > best[0]:
            best = candidate

    if best is None:
        return {}, 0

    _, start, end, approach_center, reconstructed = best
    targets = {row: reconstructed[row - start] for row in range(start, end + 1)}
    far_count = max(2, len(reconstructed) // 3)
    far_center = round(median(reconstructed[:far_count]))
    hint = _clamp(round((far_center - approach_center) * 0.30), -5, 5)
    return targets, hint


def _enforce_far_turn_entry(
    center_line: list[int],
    confidence: list[float],
    targets: dict[int, int],
    w: int,
) -> None:
    if not targets:
        return
    rows = sorted(targets)
    values = [targets[row] for row in rows]
    smoothed: list[int] = []
    for index in range(len(values)):
        start = max(0, index - 1)
        end = min(len(values), index + 2)
        smoothed.append(round(sum(values[start:end]) / (end - start)))

    for row, target in zip(rows, smoothed):
        center_line[row] = _clamp(round(center_line[row] * 0.20 + target * 0.80), 0, w - 1)
        confidence[row] = min(confidence[row], 0.58)

    next_value = center_line[min(len(center_line) - 1, rows[-1] + 1)]
    for row in reversed(rows):
        center_line[row] = _clamp(center_line[row], next_value - 4, next_value + 4)
        next_value = center_line[row]


def _enforce_parallel_single_edge_path(
    center_line: list[int],
    confidence: list[float],
    targets: list[int | None],
    start: int,
    w: int,
) -> None:
    """Keep a sustained one-edge turn on its boundary-offset safety path."""
    for row in range(max(0, start), min(len(center_line), len(targets))):
        target = targets[row]
        if target is None:
            continue
        center_line[row] = _clamp(target, 0, w - 1)
        confidence[row] = 0.62


def _visible_edge_turn_slope(edge: list[int], missing_rows: list[bool], positive: bool) -> float:
    span = 5
    slopes = [
        (edge[row] - edge[row - span]) / span
        for row in range(span, len(edge))
        if all(missing_rows[index] for index in range(row - span, row + 1))
    ]
    directed = [slope if positive else -slope for slope in slopes]
    directed = [slope for slope in directed if slope > 0.0]
    if len(directed) < 5:
        return 0.0
    slope = float(median(directed))
    return min(1.5, slope) if slope >= 0.25 else 0.0


def _single_edge_turn_offset(row: int, h: int, bend_knee: int, slope: float, w: int) -> float:
    """Return a small preview correction on top of the perspective-width edge offset."""
    if slope <= 0.0:
        return 0.0
    distance = max(0, h - 1 - row)
    apex_distance = max(0, bend_knee - row)
    offset = slope * (
        SINGLE_EDGE_DISTANCE_GAIN * distance
        + SINGLE_EDGE_APEX_GAIN * apex_distance * apex_distance
    )
    return min(SINGLE_EDGE_MAX_ANTICIPATION, w * SINGLE_EDGE_MAX_ANTICIPATION_RATIO, offset)


def _regularize_single_edge_control_path(
    center_line: list[int],
    left_edge: list[int],
    right_edge: list[int],
    confidence: list[float],
    w: int,
) -> list[int] | None:
    """Remove the artificial S bend where single-edge and paired-edge models meet."""
    h = len(center_line)
    start = h // 3
    count = h - start
    if count < 12:
        return None
    ts = [0.0 for _ in range(h)]
    weights = [0.0 for _ in range(h)]
    for row in range(start, h):
        ts[row] = (2.0 * (row - start) / max(1, count - 1)) - 1.0
        weights[row] = max(0.12, confidence[row] * confidence[row])

    linear = _weighted_linear(center_line, ts, weights)
    quadratic = _weighted_quadratic(center_line, ts, weights)
    if linear is None or quadratic is None:
        return None
    total_weight = sum(weights)
    linear_error = sum(
        weights[row] * (center_line[row] - (linear[0] + linear[1] * ts[row])) ** 2
        for row in range(start, h)
    ) / total_weight
    quadratic_error = sum(
        weights[row] * (
            center_line[row]
            - (quadratic[0] + quadratic[1] * ts[row] + quadratic[2] * ts[row] * ts[row])
        ) ** 2
        for row in range(start, h)
    ) / total_weight
    derivative_top = quadratic[1] - 2.0 * quadratic[2]
    derivative_bottom = quadratic[1] + 2.0 * quadratic[2]
    use_quadratic = (
        quadratic_error < linear_error * SINGLE_EDGE_CURVE_RATIO
        and derivative_top * derivative_bottom >= 0.0
    )

    model_center = center_line[:]
    for row in range(start, h):
        t = ts[row]
        if use_quadratic:
            fitted = quadratic[0] + quadratic[1] * t + quadratic[2] * t * t
        else:
            fitted = linear[0] + linear[1] * t
        fitted_value = _clamp(round(fitted), left_edge[row], right_edge[row])
        model_center[row] = fitted_value
        if row < (h * 2) // 3:
            blend = SINGLE_EDGE_MIDDLE_BLEND if confidence[row] <= 0.65 else 0.18
        else:
            blend = SINGLE_EDGE_NEAR_BLEND if confidence[row] <= 0.65 else 0.02
        value = round(center_line[row] * (1.0 - blend) + fitted_value * blend)
        center_line[row] = _clamp(value, left_edge[row], right_edge[row])
    return model_center


def _regularize_center_path(
    center_line: list[int],
    left_edge: list[int],
    right_edge: list[int],
    confidence: list[float],
) -> None:
    """Fit one robust straight/curved path and suppress short branch excursions."""
    h = len(center_line)
    if h < 6:
        return

    ts = [(2.0 * row / (h - 1)) - 1.0 for row in range(h)]
    weights = [conf * conf if conf >= 0.20 else 0.0 for conf in confidence]
    coefficients: list[float] | None = None

    for iteration in range(4):
        coefficients = _weighted_quadratic(center_line, ts, weights)
        if coefficients is None:
            return
        predicted = [coefficients[0] + coefficients[1] * t + coefficients[2] * t * t for t in ts]
        residuals = [
            abs(center_line[row] - predicted[row])
            for row in range(h)
            if weights[row] > 0.0
        ]
        if not residuals:
            return
        scale = max(4.0, median(residuals) * 2.5)
        if iteration < 3:
            for row in range(h):
                if weights[row] <= 0.0:
                    continue
                residual = abs(center_line[row] - predicted[row])
                base = confidence[row] * confidence[row]
                weights[row] = base if residual <= scale else base * scale / residual

    assert coefficients is not None
    if (coefficients[1] - 2.0 * coefficients[2]) * (coefficients[1] + 2.0 * coefficients[2]) < 0.0 and abs(coefficients[2]) > 6.0:
        linear = _weighted_linear(center_line, ts, weights)
        if linear is not None:
            coefficients = [linear[0], linear[1], 0.0]

    for row, t in enumerate(ts):
        fitted = coefficients[0] + coefficients[1] * t + coefficients[2] * t * t
        if confidence[row] >= 0.85:
            blend = 0.35
        elif confidence[row] >= 0.60:
            blend = 0.60
        else:
            blend = 0.85
        regularized = round(center_line[row] * (1.0 - blend) + fitted * blend)
        center_line[row] = _clamp(regularized, left_edge[row], right_edge[row])



def _constrain_far_prediction(
    center_line: list[int],
    left_edge: list[int],
    right_edge: list[int],
    confidence: list[float],
    w: int,
    fit_values: list[int] | None = None,
) -> int:
    """Extend the trusted near/mid road into the distant, ambiguous image area.

    The distant section is only a soft model prediction. It takes effect when
    the observed center conflicts strongly with a well-supported path model,
    which prevents a disconnected top blob from steering the car prematurely.
    """
    h = len(center_line)
    if h < 20:
        return 0
    far_end = max(12, (h * 2) // 5)
    ts = [(2.0 * row / (h - 1)) - 1.0 for row in range(h)]
    weights = [
        confidence[row] * confidence[row]
        if row >= far_end and confidence[row] >= 0.55
        else 0.0
        for row in range(h)
    ]
    if sum(weight > 0.0 for weight in weights) < max(12, h // 8):
        return 0

    source = fit_values if fit_values is not None and len(fit_values) == h else center_line
    linear = _weighted_linear(source, ts, weights)
    quadratic = _weighted_quadratic(source, ts, weights)
    if linear is None or quadratic is None:
        return 0

    def prediction(coefficients: list[float]) -> list[float]:
        return [coefficients[0] + coefficients[1] * t + coefficients[2] * t * t for t in ts]

    linear_curve = [linear[0], linear[1], 0.0]
    linear_prediction = prediction(linear_curve)
    quadratic_prediction = prediction(quadratic)
    total_weight = sum(weights)
    linear_error = sum(
        weight * (source[row] - linear_prediction[row]) ** 2
        for row, weight in enumerate(weights)
    ) / total_weight
    quadratic_error = sum(
        weight * (source[row] - quadratic_prediction[row]) ** 2
        for row, weight in enumerate(weights)
    ) / total_weight

    # Curvature is accepted only with clear evidence and a single turn direction.
    derivative_top = quadratic[1] - 2.0 * quadratic[2]
    derivative_bottom = quadratic[1] + 2.0 * quadratic[2]
    use_quadratic = (
        quadratic_error < linear_error * 0.72
        and derivative_top * derivative_bottom >= 0.0
    )
    model = quadratic_prediction if use_quadratic else linear_prediction
    if min(linear_error, quadratic_error) > 100.0:
        return 0

    for row in range(far_end):
        predicted = model[row]
        residual = abs(center_line[row] - predicted)
        edge_clipped = left_edge[row] <= 1 or right_edge[row] >= w - 2
        if not edge_clipped and confidence[row] >= 0.85 and residual <= 10.0:
            continue
        blend = 0.85 if row < far_end // 2 else 0.60
        if residual < 8.0:
            blend *= 0.35
        center_line[row] = _clamp(round(center_line[row] * (1.0 - blend) + predicted * blend), 0, w - 1)
        # Predicted pixels must not dominate the visual-control weighting.
        confidence[row] = min(confidence[row], 0.55)
    return far_end


def _limit_center_step(
    center_line: list[int], left_edge: list[int], right_edge: list[int], max_step: int,
    predicted_far_rows: int = 0, image_width: int | None = None,
) -> None:
    image_width = image_width or max(right_edge, default=0) + 1
    forward = center_line[:]
    backward = center_line[:]
    for row in range(1, len(center_line)):
        minimum = 0 if row < predicted_far_rows else left_edge[row]
        maximum = image_width - 1 if row < predicted_far_rows else right_edge[row]
        forward[row] = _clamp(forward[row], max(minimum, forward[row - 1] - max_step), min(maximum, forward[row - 1] + max_step))
    for row in range(len(center_line) - 2, -1, -1):
        minimum = 0 if row < predicted_far_rows else left_edge[row]
        maximum = image_width - 1 if row < predicted_far_rows else right_edge[row]
        backward[row] = _clamp(backward[row], max(minimum, backward[row + 1] - max_step), min(maximum, backward[row + 1] + max_step))
    for row in range(len(center_line)):
        blended = (forward[row] + backward[row]) // 2
        minimum = 0 if row < predicted_far_rows else left_edge[row]
        maximum = image_width - 1 if row < predicted_far_rows else right_edge[row]
        center_line[row] = _clamp(blended, minimum, maximum)


def _weighted_quadratic(values: list[int], ts: list[float], weights: list[float]) -> list[float] | None:
    matrix = [[0.0 for _ in range(3)] for _ in range(3)]
    vector = [0.0 for _ in range(3)]
    for value, t, weight in zip(values, ts, weights):
        basis = (1.0, t, t * t)
        for i in range(3):
            vector[i] += weight * basis[i] * value
            for j in range(3):
                matrix[i][j] += weight * basis[i] * basis[j]
    return _solve_3x3(matrix, vector)


def _weighted_linear(values: list[int], ts: list[float], weights: list[float]) -> tuple[float, float] | None:
    sw = sum(weights)
    st = sum(weight * t for weight, t in zip(weights, ts))
    stt = sum(weight * t * t for weight, t in zip(weights, ts))
    sx = sum(weight * value for weight, value in zip(weights, values))
    stx = sum(weight * t * value for weight, t, value in zip(weights, ts, values))
    determinant = sw * stt - st * st
    if abs(determinant) < 1e-9:
        return None
    return ((sx * stt - stx * st) / determinant, (sw * stx - st * sx) / determinant)


def _solve_3x3(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    augmented = [matrix[row][:] + [vector[row]] for row in range(3)]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda row: abs(augmented[row][col]))
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        if abs(augmented[col][col]) < 1e-9:
            return None
        divisor = augmented[col][col]
        for item in range(col, 4):
            augmented[col][item] /= divisor
        for row in range(3):
            if row == col:
                continue
            factor = augmented[row][col]
            for item in range(col, 4):
                augmented[row][item] -= factor * augmented[col][item]
    return [augmented[row][3] for row in range(3)]


def _compute_deviation(
    center_line: list[int],
    confidence: list[float],
    line_valid: bool,
    w: int,
    h: int,
    params: AlgorithmParams,
    far_turn_hint: int = 0,
) -> int:
    near_rows = max(1, min(h, params.near_rows))
    near_start = h - near_rows
    far_start = max(0, near_start - near_rows)
    # Image rows grow toward the car: use the bottom band for lateral error,
    # the preceding band for heading preview, and keep the noisy top band out
    # of direct motor control.
    near_avg = _weighted_average(center_line, confidence, range(near_start, h), w)
    far_avg = (
        _weighted_average(center_line, confidence, range(far_start, near_start), w)
        if line_valid else near_avg
    )
    if near_avg is None and far_avg is None:
        near_avg = far_avg = w / 2
    elif near_avg is None:
        near_avg = far_avg
    elif far_avg is None:
        far_avg = near_avg
    base_weight = max(0.0, min(1.0, params.forward_weight_near))
    curvature_hint = abs(far_avg - near_avg)
    # Shorten lookahead in a bend and lengthen it on a straight. This keeps
    # the controller from cutting outward while retaining early turn-in.
    weight = min(0.85, base_weight + min(0.25, curvature_hint * 2.0 / max(1, w)))
    weighted = near_avg * weight + far_avg * (1.0 - weight)
    # A topology-checked far bend contributes only a bounded preview bias;
    # near/middle rows remain responsible for the actual steering position.
    weighted += _clamp(far_turn_hint, -5, 5)
    return int((w / 2) - weighted)


def _weighted_average(center_line: list[int], confidence: list[float], rows: range, w: int) -> float | None:
    total = 0.0
    weight_sum = 0.0
    for row in rows:
        conf = confidence[row]
        if conf < 0.20:
            continue
        total += center_line[row] * conf
        weight_sum += conf
    if weight_sum <= 0.0:
        return None
    return total / weight_sum


def _relax_center_line(center_line: list[int], left_edge: list[int], right_edge: list[int], win: int) -> None:
    """Edge-preserving bilateral-like relaxation that smooths while respecting boundaries."""
    h = len(center_line)
    if h < 3:
        return
    radius = max(1, win // 2)
    original = center_line[:]
    relaxed = center_line[:]
    for row in range(h):
        start = max(0, row - radius)
        end = min(h, row + radius + 1)
        # Collect neighbors whose values are close to the current value,
        # suppressing the influence of distant outliers (bilateral-like).
        current = original[row]
        close_neighbors = [
            original[r] for r in range(start, end)
            if abs(original[r] - current) <= win * 3
        ]
        if len(close_neighbors) >= 2:
            avg = sum(close_neighbors) // len(close_neighbors)
        else:
            avg = sum(original[start:end]) // (end - start)
        blended = (original[row] * 2 + avg) // 3
        relaxed[row] = _clamp(blended, left_edge[row], right_edge[row])
    center_line[:] = relaxed


def _smooth_series(values: list[int], win: int, outlier_thresh: int) -> None:
    """Median-based outlier replacement that preserves local trends better than mean."""
    h = len(values)
    if h < 3 or win <= 1:
        return
    radius = max(1, win // 2)
    original = values[:]
    for row in range(1, h - 1):
        start = max(0, row - radius)
        end = min(h, row + radius + 1)
        neighbors = sorted(original[start:end])
        median_val = neighbors[len(neighbors) // 2]
        if values[row] > median_val + outlier_thresh or values[row] < median_val - outlier_thresh:
            # Use median of neighbors rather than mean — more robust to clustered noise
            values[row] = median_val


def _interpolate_center_gaps(
    center_line: list[int],
    confidence: list[float],
    left_edge: list[int],
    right_edge: list[int],
) -> None:
    """Fill short gaps in the center line by linear interpolation from valid neighbors."""
    h = len(center_line)
    max_gap = CENTER_GAP_INTERP_MAX
    for row in range(1, h - 1):
        if confidence[row] >= 0.40:
            continue
        # Find the nearest valid row above
        above = row - 1
        while above >= 0 and confidence[above] < 0.40:
            above -= 1
        # Find the nearest valid row below
        below = row + 1
        while below < h and confidence[below] < 0.40:
            below += 1
        if above < 0 or below >= h:
            continue
        gap = below - above
        if gap > max_gap:
            continue
        # Linear interpolation
        ratio = (row - above) / gap
        interpolated = round(center_line[above] * (1.0 - ratio) + center_line[below] * ratio)
        center_line[row] = _clamp(interpolated, left_edge[row], right_edge[row])
        confidence[row] = max(confidence[row], 0.25)


def _ensure_center_continuity(
    center_line: list[int],
    confidence: list[float],
    left_edge: list[int],
    right_edge: list[int],
) -> None:
    """Enforce a maximum per-row step to eliminate scattered/discontinuous segments."""
    h = len(center_line)
    max_step = CENTER_CONTINUITY_MAX_STEP
    if h < 2:
        return

    # Forward pass: constrain from bottom (near) to top (far)
    for row in range(1, h):
        prev = center_line[row - 1]
        current = center_line[row]
        if abs(current - prev) > max_step:
            # Blend toward previous row to maintain continuity
            if current > prev:
                center_line[row] = _clamp(prev + max_step, left_edge[row], right_edge[row])
            else:
                center_line[row] = _clamp(prev - max_step, left_edge[row], right_edge[row])
            confidence[row] = min(confidence[row], 0.42)

    # Backward pass: constrain from top to bottom
    for row in range(h - 2, -1, -1):
        prev = center_line[row + 1]
        current = center_line[row]
        if abs(current - prev) > max_step:
            if current > prev:
                center_line[row] = _clamp(prev + max_step, left_edge[row], right_edge[row])
            else:
                center_line[row] = _clamp(prev - max_step, left_edge[row], right_edge[row])
            confidence[row] = min(confidence[row], 0.42)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


