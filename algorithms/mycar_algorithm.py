"""
mycar_algorithm.py

最长白列搜线法 —— 与 MCU 当前逻辑一致。
  - 全局 Otsu 二值化（不做空间滤波，与 MCU 一致）
  - 最长白列确定赛道底部范围
  - 逐行用「白→黑跳变」找左右边界
  - 四拐点检测 + 十字左右边界拟合补线
  - 十字直行中线拟合
  - 非十字帧边界截止归线
  - 底部 near_rows 行平均偏差
"""

from __future__ import annotations

from algorithm_interface import AlgorithmParams, LineFitResult
from image_io import GrayImage


class MyCarLineFitAlgorithm:
    """纯软件实现版，与 MCU 当前摄像头及十字算法对齐。"""

    name = "MyCar算法"
    simulation_height = 70
    return_line_jump = 20
    return_line_min_valid = 3
    upper_cross_fit_points = 8
    upper_cross_stop_valid_rows = 10
    upper_cross_pair_row_diff = 30
    # 斜入十字判型（移植 MCU 逐行投票逻辑）
    diag_cross_scan_end = 60        # 扫描行数上限：i ∈ [1, 60)
    diag_cross_split = 30           # 近/远半场分界：i<30 近场投票，i>=30 远场一击
    diag_cross_vote_threshold = 8   # 与MCU一致：cnt > 8 触发（等价9行阈值）
    diag_cross_bias = 34            # 越线比较偏置：左斜入右线 +bias、右斜入左线 -bias
    # 斜入十字二次扫线找拐点（移植 MCU 找突变点逻辑）
    diag_cross_corner_start_row = 5  # 从第5行开始扫，跳过近端丢线段
    diag_cross_corner_scan_end = 65  # 扫描到第64行
    diag_cross_corner_jump = 15      # 突变阈值：边线列号跳变超过15列
    diag_cross_corner_col_diff_max = 45  # 斜入有效性：新上拐点与下拐点列差上限
    diag_cross_valid_rows_win = 20   # 斜入有效性：按斜入侧统计的底部行窗口
    diag_cross_valid_rows_min = 15   # 斜入有效性：窗口内有效行数需 > 此值（即≥16）
    diag_cross_sharp_rows = 2        # 斜入有效性：尖点上下各需单调的行数

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        pass

    # ─── 全局 Otsu ────────────────────────────────────────────
    @staticmethod
    def _otsu_threshold(gray: list[list[int]], h: int, w: int) -> int:
        total = h * w
        hist = [0] * 256
        for row in gray:
            for v in row:
                hist[v] += 1

        sum_all = sum(t * hist[t] for t in range(256))
        w0 = 0
        sum0 = 0
        best_var = 0.0
        threshold = 128

        for t in range(256):
            w0 += hist[t]
            if w0 == 0:
                continue
            sum0 += t * hist[t]
            w1 = total - w0
            if w1 == 0:
                break
            m0 = sum0 / w0
            m1 = (sum_all - sum0) / w1
            var = w0 * w1 * (m0 - m1) * (m0 - m1)
            if var > best_var:
                best_var = var
                threshold = t

        return threshold

    # ─── 最长白列搜线法 ─────────────────────────────────────────
    @staticmethod
    def _scan_edges(binary: list[list[int]], h: int, w: int, thresh: int):
        """最长白列搜线法（与 MCU 当前逻辑一致）

        第一步：每列从MCU row0向远处数连续白点
        第二步：找左右最长白列（确定近车端赛道范围）
        第三步：逐行用「白→黑跳变」找左右边界

        左右约定（小车视角，与 MCU 一致，调用方无需再交换）：
          left  = 小车左边界 = 数组大列号侧，兜底 w-1
          right = 小车右边界 = 数组小列号侧，兜底 0
        """
        mid = w // 2

        # 第一步：MCU row0在近车端，必须从row0向row69连续计数。
        col_white_count = [0] * w
        for col in range(w):
            cnt = 0
            for row in range(h):
                if binary[row][col] > thresh:
                    cnt += 1
                else:
                    break
            col_white_count[col] = cnt

        # 第二步：左最长白列（小车左=数组大列号侧）：右→左扫描，取右侧最长白列。
        # 排除最左31列(0~30)与最右31列(157~187)，最长白列只能落在 [31, 156]。
        left_max_count = 0
        left_max_col = mid
        for col in range(w - 32, 30, -1):
            if col_white_count[col] > left_max_count:
                left_max_count = col_white_count[col]
                left_max_col = col

        # 右最长白列（小车右=数组小列号侧）：左→右扫描，取左侧最长白列。
        # 排除最左31列(0~30)与最右31列(157~187)，最长白列只能落在 [31, 156]。
        right_max_count = 0
        right_max_col = mid
        for col in range(31, w - 31):
            if col_white_count[col] > right_max_count:
                right_max_count = col_white_count[col]
                right_max_col = col

        # 长度L表示从row0开始的连续白点数，有效搜线范围就是row < L。
        # 遇黑后停止，不能扫描更远处再次出现的孤立白块。
        left_valid_end = left_max_count
        right_valid_end = right_max_count

        # 第三步：逐行找左右边界
        left_edge = [0] * h
        right_edge = [0] * h
        center_line = [0] * h
        left_ok = [0] * h
        right_ok = [0] * h
        valid_count = 0

        for row in range(h):
            left = w - 1
            right = 0
            found_left = False
            found_right = False
            boundary_left = 0
            boundary_right = 0

            # 小车左边界：从左最长白列(数组大列号侧)向右搜索白→黑跳变。
            if row < left_valid_end:
                for col in range(left_max_col, w - 1):
                    if binary[row][col] > thresh and binary[row][col + 1] <= thresh:
                        left = col
                        found_left = True
                        boundary_left = 1
                        break
            if not found_left:
                # 没有真实跳变时以屏幕最右(w-1)兜底，但边界标志仍保持丢线。
                left = w - 1
                found_left = True

            # 小车右边界：从右最长白列(数组小列号侧)向左搜索白→黑跳变。
            if row < right_valid_end:
                for col in range(right_max_col, 0, -1):
                    if binary[row][col] > thresh and binary[row][col - 1] <= thresh:
                        right = col
                        found_right = True
                        boundary_right = 1
                        break
            if not found_right:
                # 没有真实跳变时以屏幕最左(0)兜底，但边界标志仍保持丢线。
                right = 0
                found_right = True

            # 小车视角下 left(数组大列号) > right(数组小列号)。
            if found_left and found_right and left > right:
                left_edge[row] = left
                right_edge[row] = right
                center_line[row] = (left + right) // 2
            elif row > 0:
                left_edge[row] = left_edge[row - 1]
                right_edge[row] = right_edge[row - 1]
                center_line[row] = center_line[row - 1]
            else:
                left_edge[row] = mid
                right_edge[row] = mid
                center_line[row] = mid

            left_ok[row] = boundary_left
            right_ok[row] = boundary_right
            if boundary_left and boundary_right:
                valid_count += 1

        return (left_edge, right_edge, center_line, left_ok, right_ok,
                valid_count, left_max_col, right_max_col,
                left_max_count, right_max_count)

    # ─── 普通弯道归线 ──────────────────────────────────────────
    @classmethod
    def _return_edge_after_cutoff(
        cls,
        edge: list[int],
        valid: list[int],
        default_value: int,
        h: int,
    ) -> list[bool]:
        """检测真实边界跳到默认值的截止点，并用截止值延伸后续默认段。"""
        returned = [False] * h
        continuous_valid = 0

        for row in range(h):
            if valid[row]:
                continuous_valid += 1
                continue

            is_cutoff = (
                row > 0
                and continuous_valid >= cls.return_line_min_valid
                and edge[row] == default_value
                and abs(edge[row] - edge[row - 1]) >= cls.return_line_jump
            )
            if is_cutoff:
                # 只处理截止行之后持续为默认值的区域，避免填补中间噪声缺口。
                remains_default = all(
                    not valid[next_row] and edge[next_row] == default_value
                    for next_row in range(row, h)
                )
                if remains_default:
                    cutoff_value = edge[row - 1]
                    for next_row in range(row, h):
                        edge[next_row] = cutoff_value
                        returned[next_row] = True
                    break

            continuous_valid = 0

        return returned

    # ─── 十字路口：四拐点检测与补线 ──────────────────────────────
    @staticmethod
    def _find_left_up(
        edge: list[int], valid: list[int], h: int, w: int, down_y: int
    ) -> int:
        for i in range(1, h - 2):
            if (edge[i] - edge[i - 1] < -3
                    and abs(edge[i + 1] - edge[i]) < 4
                    and abs(edge[i + 2] - edge[i + 1]) < 4
                    and valid[i]
                    and edge[i] < w - 7
                    and (down_y < 0 or i > down_y)):
                return i
        return -1

    @staticmethod
    def _find_right_up(
        edge: list[int], valid: list[int], h: int, down_y: int
    ) -> int:
        for i in range(1, h - 2):
            if (edge[i] - edge[i - 1] > 3
                    and abs(edge[i + 1] - edge[i]) < 4
                    and abs(edge[i + 2] - edge[i + 1]) < 4
                    and valid[i]
                    and edge[i] > 2
                    and (down_y < 0 or i > down_y)):
                return i
        return -1

    # ─── 反向搜索下拐点（从上拐点向近处）────────────────────
    @staticmethod
    def _find_left_down_from_up(
        edge: list[int], valid: list[int], h: int, w: int, up: int
    ) -> int:
        """从上拐点向上拐点近处反向找左下拐点（范围 [0, up)）。"""
        if up <= 0:
            return -1
        for i in range(up - 1, 0, -1):
            if (abs(edge[i] - edge[i - 1]) < 3
                    and abs(edge[i + 1] - edge[i]) < 3
                    and edge[i + 2] - edge[i + 1] > 3
                    and valid[i + 1]
                    and edge[i + 1] < w - 8):
                return i + 1
        return -1

    @staticmethod
    def _find_right_down_from_up(
        edge: list[int], valid: list[int], h: int, up: int
    ) -> int:
        """从上拐点向上拐点近处反向找右下拐点（范围 [0, up)）。"""
        if up <= 0:
            return -1
        for i in range(up - 1, 0, -1):
            if (abs(edge[i] - edge[i - 1]) < 3
                    and abs(edge[i + 1] - edge[i]) < 3
                    and edge[i + 2] - edge[i + 1] < -3
                    and valid[i + 1]
                    and edge[i + 1] > 2):
                return i + 1
        return -1

    @classmethod
    def _find_cross_turn_points(
        cls,
        left: list[int],
        right: list[int],
        left_valid: list[int],
        right_valid: list[int],
        h: int,
        w: int,
    ) -> list[tuple[int, int, int, int, str, str, str, str]]:
        """返回四个差分拐点；未被差分找到的点保持 -1。

        顺序：先找上拐点（无依赖），再从每个上拐点向近处反向找下拐点。
        """
        left_ups = [
            i for i in range(1, h - 2)
            if (left[i] - left[i - 1] < -3
                and abs(left[i + 1] - left[i]) < 4
                and abs(left[i + 2] - left[i + 1]) < 4
                and left_valid[i] and left[i] < w - 7)
        ]
        right_ups = [
            i for i in range(1, h - 2)
            if (right[i] - right[i - 1] > 3
                and abs(right[i + 1] - right[i]) < 4
                and abs(right[i + 2] - right[i + 1]) < 4
                and right_valid[i] and right[i] > 2)
        ]

        groups = []
        left_index = 0
        right_index = 0
        paired_left_indices: set[int] = set()
        paired_right_indices: set[int] = set()

        # 第一步：双拐点配对（保持原有逻辑）
        while left_index < len(left_ups) and right_index < len(right_ups):
            left_up = left_ups[left_index]
            right_up = right_ups[right_index]
            if abs(left_up - right_up) > cls.upper_cross_pair_row_diff:
                if left_up < right_up:
                    left_index += 1
                else:
                    right_index += 1
                continue

            left_down = cls._find_left_down_from_up(
                left, left_valid, h, w, left_up)
            right_down = cls._find_right_down_from_up(
                right, right_valid, h, right_up)
            groups.append((
                left_down, left_up, right_down, right_up,
                "diff" if left_down >= 0 else "none", "diff",
                "diff" if right_down >= 0 else "none", "diff",
            ))
            paired_left_indices.add(left_index)
            paired_right_indices.add(right_index)
            left_index += 1
            right_index += 1

        # 第二步：单侧上拐点也生成拐点组，允许单拐点补线
        for li, lu in enumerate(left_ups):
            if li in paired_left_indices:
                continue
            ld = cls._find_left_down_from_up(left, left_valid, h, w, lu)
            groups.append((
                ld, lu, -1, -1,
                "diff" if ld >= 0 else "none", "diff",
                "none", "none",
            ))
        for ri, ru in enumerate(right_ups):
            if ri in paired_right_indices:
                continue
            rd = cls._find_right_down_from_up(right, right_valid, h, ru)
            groups.append((
                -1, -1, rd, ru,
                "none", "none",
                "diff" if rd >= 0 else "none", "diff",
            ))
        return groups

    @staticmethod
    def _fit_four_points(
        edge: list[int], y1: int, y2: int, y3: int, y4: int
    ) -> tuple[float, float]:
        """四点最小二乘拟合 x=B*y+A，与 MCU advanced_regression() 一致。"""
        ys = (y1, y2, y3, y4)
        xs = (edge[y1], edge[y2], edge[y3], edge[y4])
        sy = float(sum(ys))
        sx = float(sum(xs))
        syy = float(sum(y * y for y in ys))
        syx = float(sum(y * x for y, x in zip(ys, xs)))
        denominator = 4.0 * syy - sy * sy
        if denominator <= 0.01:
            return 0.0, 0.0
        b = (4.0 * syx - sy * sx) / denominator
        a = (sx - b * sy) / 4.0
        return b, a

    @staticmethod
    def _fit_edge_points(
        edge: list[int], rows: list[int]
    ) -> tuple[float, float] | None:
        """用指定真实边界点最小二乘拟合 x=B*y+A。"""
        if len(rows) < 2:
            return None
        count = float(len(rows))
        sy = float(sum(rows))
        sx = float(sum(edge[row] for row in rows))
        syy = float(sum(row * row for row in rows))
        syx = float(sum(row * edge[row] for row in rows))
        denominator = count * syy - sy * sy
        if denominator <= 0.01:
            return None
        b = (count * syx - sy * sx) / denominator
        a = (sx - b * sy) / count
        return b, a

    @staticmethod
    def _fit_center_slope(center: list[int], point_count: int) -> float | None:
        """Match MCU LeastSquaresFit(): center = slope * row + intercept."""
        if point_count < 2 or point_count > len(center):
            return None
        rows = range(point_count)
        count = float(point_count)
        sum_row = float(sum(rows))
        sum_center = float(sum(center[row] for row in rows))
        sum_row_sq = float(sum(row * row for row in rows))
        sum_row_center = float(sum(row * center[row] for row in rows))
        denominator = count * sum_row_sq - sum_row * sum_row
        if denominator <= 0.01:
            return None
        return (count * sum_row_center - sum_row * sum_center) / denominator

    @staticmethod
    def _find_upper_repair_start(
        valid: list[int], upper_row: int, continuous_rows: int
    ) -> int:
        """从上拐点向近处找连续真实边界，返回补线起始行。"""
        streak = 0
        for row in range(upper_row - 1, -1, -1):
            if valid[row]:
                streak += 1
                if streak >= continuous_rows:
                    # 连续真实边界全部保留，只补它与上拐点之间的缺口。
                    return row + streak
            else:
                streak = 0
        return 0

    @classmethod
    def _repair_cross_hybrid(
        cls,
        left: list[int],
        right: list[int],
        center: list[int],
        left_valid: list[int],
        right_valid: list[int],
        corners: tuple[int, int, int, int],
        corner_sources: tuple[str, str, str, str],
        h: int,
        w: int,
    ) -> tuple[bool, list[bool], list[bool], list[bool]]:
        """左右独立选择“上下拐点4采样点”或“上拐点远端8点”拟合。"""
        repaired_left = [False] * h
        repaired_right = [False] * h
        repaired_center = [False] * h
        left_down, left_up, right_down, right_up = corners
        point_count = cls.upper_cross_fit_points

        left_has_pair = (
            corner_sources[0] in ("diff", "diag")
            and left_down >= 2
            and left_up <= h - 3
            and left_down < left_up
        )
        right_has_pair = (
            corner_sources[2] in ("diff", "diag")
            and right_down >= 2
            and right_up <= h - 3
            and right_down < right_up
        )

        left_usable = (corner_sources[1] in ("diff", "diag") and left_up >= 0)
        right_usable = (corner_sources[3] in ("diff", "diag") and right_up >= 0)

        left_fit: tuple[float, float] | None = None
        right_fit: tuple[float, float] | None = None
        left_start = 0
        right_start = 0

        if left_usable:
            if left_has_pair:
                left_fit = cls._fit_four_points(
                    left, left_down - 2, left_down, left_up, left_up + 2)
                left_start = left_down
            else:
                left_rows = list(range(left_up, left_up + point_count))
                if left_rows[-1] >= h or not all(left_valid[row] for row in left_rows):
                    # 左侧远端8点不满足，放弃左单侧补线
                    left_usable = False
                else:
                    left_fit = cls._fit_edge_points(left, left_rows)
                    left_start = cls._find_upper_repair_start(
                        left_valid, left_up, cls.upper_cross_stop_valid_rows)
            if left_fit is None:
                left_usable = False

        if right_usable:
            if right_has_pair:
                right_fit = cls._fit_four_points(
                    right, right_down - 2, right_down, right_up, right_up + 2)
                right_start = right_down
            else:
                right_rows = list(range(right_up, right_up + point_count))
                if right_rows[-1] >= h or not all(right_valid[row] for row in right_rows):
                    # 右侧远端8点不满足，放弃右单侧补线
                    right_usable = False
                else:
                    right_fit = cls._fit_edge_points(right, right_rows)
                    right_start = cls._find_upper_repair_start(
                        right_valid, right_up, cls.upper_cross_stop_valid_rows)
            if right_fit is None:
                right_usable = False

        if not left_usable and not right_usable:
            return False, repaired_left, repaired_right, repaired_center

        if left_usable and left_fit is not None:
            repaired_left = cls._repair_edge(
                left, left_start, left_up, left_fit[0], left_fit[1], w, True)
        if right_usable and right_fit is not None:
            repaired_right = cls._repair_edge(
                right, right_start, right_up, right_fit[0], right_fit[1], w, False)

        repair_start = h
        repair_end = 0
        if left_usable:
            repair_start = min(repair_start, left_start)
            repair_end = max(repair_end, left_up)
        if right_usable:
            repair_start = min(repair_start, right_start)
            repair_end = max(repair_end, right_up)
        repair_start = max(0, repair_start)
        repair_end = min(h, repair_end)
        for row in range(repair_start, repair_end):
            if repaired_left[row] or repaired_right[row]:
                center[row] = (left[row] + right[row]) // 2
                repaired_center[row] = True

        active = any(repaired_left) or any(repaired_right)
        return active, repaired_left, repaired_right, repaired_center

    @staticmethod
    def _repair_edge(
        edge: list[int], start: int, end: int, b: float, a: float,
        w: int, is_left: bool,
    ) -> list[bool]:
        repaired = [False] * len(edge)
        for row in range(start, end):
            value = int(b * row + a)
            if value < 0 or value >= w:
                value = w - 1 if is_left else 0
            edge[row] = value
            repaired[row] = True
        return repaired

    @staticmethod
    def _repair_center_by_fit(
        center: list[int],
        left: list[int],
        right: list[int],
        left_valid: list[int],
        right_valid: list[int],
        start: int,
        end: int,
        h: int,
        w: int,
    ) -> bool:
        """用十字近端真实左右边界中点拟合，并向四拐点之间延伸。"""
        samples: list[tuple[float, float]] = []
        # MCU row0=近车；只取十字入口start之前的真实中点，保证近端连续。
        # 小车视角下 left(大列号) > right(小列号)，宽度取绝对值。
        for row in range(0, start):
            if (left_valid[row] and right_valid[row]
                    and abs(right[row] - left[row]) < w * 3 // 4):
                samples.append((float(row), (left[row] + right[row]) * 0.5))
        if len(samples) < 6:
            return False

        sy = sum(y for y, _ in samples)
        sx = sum(x for _, x in samples)
        syy = sum(y * y for y, _ in samples)
        syx = sum(y * x for y, x in samples)
        denominator = len(samples) * syy - sy * sy
        if denominator < 0.01:
            return False

        b = (len(samples) * syx - sy * sx) / denominator
        a = (sx - b * sy) / len(samples)
        for row in range(start, end):
            center[row] = max(0, min(w - 1, int(b * row + a)))
        return True

    @classmethod
    def _repair_cross(
        cls,
        left: list[int],
        right: list[int],
        center: list[int],
        left_valid: list[int],
        right_valid: list[int],
        corners: tuple[int, int, int, int],
        corner_sources: tuple[str, str, str, str],
        h: int,
        w: int,
    ) -> tuple[bool, list[bool], list[bool], list[bool]]:
        left_down, left_up, right_down, right_up = corners
        repaired_left = [False] * h
        repaired_right = [False] * h
        repaired_center = [False] * h

        left_longest_lost = 0
        right_longest_lost = 0
        left_current_lost = 0
        right_current_lost = 0
        for row in range(h):
            if not left_valid[row]:
                left_current_lost += 1
                left_longest_lost = max(left_longest_lost, left_current_lost)
            else:
                left_current_lost = 0

            if not right_valid[row]:
                right_current_lost += 1
                right_longest_lost = max(right_longest_lost, right_current_lost)
            else:
                right_current_lost = 0

        longest_lost = max(left_longest_lost, right_longest_lost)

        four_corner_trigger = (
            longest_lost >= 4
            and all(source == "diff" for source in corner_sources)
            and min(corners) >= 0
            and left_down < left_up
            and right_down < right_up
            and abs(left_up - right_up) <= 30
            and abs(left_down - right_down) <= 30
        )
        if not four_corner_trigger:
            # 四拐点条件不成立时，只要左右上拐点可靠，就使用新增补线。
            upper_corner_trigger = (
                corner_sources[1] == "diff"
                and corner_sources[3] == "diff"
                and left_up >= 0
                and right_up >= 0
                and abs(left_up - right_up) <= cls.upper_cross_pair_row_diff
            )
            if upper_corner_trigger:
                return cls._repair_cross_hybrid(
                    left, right, center, left_valid, right_valid,
                    corners, corner_sources, h, w)

            # 只有同一侧的一对上下拐点（如 右上+右下 / 左上+左下）也补线。
            single_side_trigger = (
                (corner_sources[0] == "diff" and corner_sources[1] == "diff"
                 and left_down >= 2 and left_up <= h - 3
                 and left_down < left_up)
                or (corner_sources[2] == "diff" and corner_sources[3] == "diff"
                    and right_down >= 2 and right_up <= h - 3
                    and right_down < right_up)
            )
            if single_side_trigger:
                return cls._repair_cross_hybrid(
                    left, right, center, left_valid, right_valid,
                    corners, corner_sources, h, w)

            # 单上拐点（没有配对下拐点）仍不补线。
            return False, repaired_left, repaired_right, repaired_center

        left_done = left_down >= 2 and left_up <= h - 3 and left_down < left_up
        right_done = right_down >= 2 and right_up <= h - 3 and right_down < right_up

        if left_done:
            b, a = cls._fit_four_points(
                left, left_down - 2, left_down, left_up, left_up + 2)
            repaired_left = cls._repair_edge(
                left, left_down, left_up, b, a, w, True)
        if right_done:
            b, a = cls._fit_four_points(
                right, right_down - 2, right_down, right_up, right_up + 2)
            repaired_right = cls._repair_edge(
                right, right_down, right_up, b, a, w, False)

        if left_done and right_done:
            start = min(left_down, right_down)
            end = max(left_up, right_up)
            if not cls._repair_center_by_fit(
                    center, left, right, left_valid, right_valid,
                    start, end, h, w):
                for row in range(start, end):
                    center[row] = (left[row] + right[row]) // 2
            for row in range(start, end):
                repaired_center[row] = True
        elif left_done:
            for row in range(left_down, left_up):
                center[row] = (left[row] + right[row]) // 2
                repaired_center[row] = True
        elif right_done:
            for row in range(right_down, right_up):
                center[row] = (left[row] + right[row]) // 2
                repaired_center[row] = True

        active = left_done or right_done
        return active, repaired_left, repaired_right, repaired_center

    @classmethod
    def _detect_diagonal_cross(
        cls,
        left: list[int],
        right: list[int],
        center: list[int],
        left_ok: list[int],
        right_ok: list[int],
        h: int,
        w: int,
    ) -> tuple[str, str]:
        """斜入十字判型：移植 MCU 逐行投票逻辑。

        小车视角（row0=近车）：
          right = 小车右边界（小列号侧，丢线 right=0 / right_ok=0）
          left  = 小车左边界（大列号侧，丢线 left=w-1 / left_ok=0）
        核心特征：上方某侧边界越过近端中线——
          底部右线丢、左线在，且上方"右线"列号大于近端中线 => 左斜入十字
          底部左线丢、右线在，且上方"左线"列号小于近端中线 => 右斜入十字
        近半场（i < split）逐行投票：普通命中 +1；强特征（底部对侧线真实存在）
        直接置 9 再 +1；远半场（i >= split）命中一次即 break 定型。
        越线比较偏置（默认34）：左斜入右线 +bias、右斜入左线 -bias。
        返回 (方向, 触发半场)：方向 "left"/"right"/""；半场 "near"/"far"/""。
        """
        scan_end = min(cls.diag_cross_scan_end, h)
        split = min(cls.diag_cross_split, scan_end)
        threshold = cls.diag_cross_vote_threshold
        bias = cls.diag_cross_bias

        def left_found(row: int) -> bool:
            # 等价 MCU L_black[row] < 184（本仓库宽188，184 ↔ w-2=186）
            return bool(left_ok[row]) and left[row] < w - 2

        def left_lost(row: int) -> bool:
            # 等价 MCU L_black[row] == 185
            return not left_ok[row]

        def right_found(row: int) -> bool:
            # 等价 MCU R_black[row] > 1
            return bool(right_ok[row]) and right[row] > 1

        def right_lost(row: int) -> bool:
            # 等价 MCU R_black[row] == 0
            return not right_ok[row]

        cnt_left = 0
        cnt_right = 0
        zone = ""

        for i in range(1, scan_end):
            if i < split:
                # ── 近半场：逐行投票 ──
                # 左斜入：本行右线丢、左线有效，上方右线越过近端中线(>LCenter[0/1])；
                #         或底部右线丢且本行/上一行右线越过近端中线(>LCenter[15/17])。
                left_hit = (
                    (right_lost(i) and left_found(i)
                     and right_lost(4) and right_lost(5) and right_lost(6)
                     and i + 2 < h
                     and right[i + 1] + bias > center[0]
                     and right[i + 2] + bias > center[1])
                    or (right_lost(4) and right_lost(5) and right_lost(6)
                        and right[i] + bias > center[15]
                        and right[i] + bias > center[17]
                        and right[i - 1] + bias > center[17])
                )
                if left_hit:
                    # 强特征：底部左线真实存在 → 直接置 9（等价 MCU cntl=9）
                    if (right_lost(4) and right_lost(5) and right_lost(6)
                            and right[i] + bias > center[15]
                            and right[i] + bias > center[17]
                            and right[i - 1] + bias > center[17]
                            and left_found(4) and left_found(5) and left_found(6)):
                        cnt_left = 9
                    cnt_left += 1
                else:
                    # 右斜入（MCU 原版右分支第二条件疑为笔误，按镜像修正）：
                    # 本行左线丢、右线有效，上方左线越过近端中线(<LCenter[0/1])；
                    # 或底部左线丢且本行/上一行左线越过近端中线(<LCenter[15/17])。
                    right_hit = (
                        (left_lost(i) and right_found(i)
                         and left_lost(4) and left_lost(5) and left_lost(6)
                         and i + 2 < h
                         and left[i + 1] - bias < center[0]
                         and left[i + 2] - bias < center[1])
                        or (left_lost(4) and left_lost(5) and left_lost(6)
                            and left[i] - bias < center[15]
                            and left[i] - bias < center[17]
                            and left[i - 1] - bias < center[17])
                    )
                    if right_hit:
                        if (left_lost(4) and left_lost(5) and left_lost(6)
                                and left[i] - bias < center[15]
                                and left[i] - bias < center[17]
                                and left[i - 1] - bias < center[17]
                                and right_found(4) and right_found(5) and right_found(6)):
                            cnt_right = 9
                        cnt_right += 1
            else:
                # ── 远半场：命中一次即定型 ──
                if (right_lost(4) and right_lost(5) and right_lost(6)
                        and right[i] + bias > center[15]
                        and right[i] + bias > center[17]
                        and right[i - 1] + bias > center[17]
                        and left_found(4) and left_found(5) and left_found(6)):
                    cnt_left = 9
                    zone = "far"
                    break
                if (left_lost(4) and left_lost(5) and left_lost(6)
                        and left[i] - bias < center[15]
                        and left[i] - bias < center[17]
                        and left[i - 1] - bias < center[17]
                        and right_found(4) and right_found(5) and right_found(6)):
                    cnt_right = 9
                    zone = "far"
                    break

        if cnt_left > threshold and cnt_right < threshold:
            return "left", zone
        if cnt_right > threshold and cnt_left < threshold:
            return "right", zone
        return "", zone

    @classmethod
    def _find_diagonal_corner(
        cls,
        left: list[int],
        right: list[int],
        center: list[int],
        left_ok: list[int],
        right_ok: list[int],
        h: int,
        diag_cross: str,
    ) -> int:
        """二次扫线找斜入十字的新上拐点（移植 MCU 找突变点逻辑）。

        左斜入：扫描右边界突变点（右线列号突然增大 > jump）——
                错位的"右线"其实是左线，值还给左边界，右边界恢复为突变前值，
                guai = 新左上拐点行。
        右斜入：扫描左边界突变点（左线列号突然减小 < -jump）——
                错位的"左线"其实是右线，值还给右边界，左边界恢复为突变前值，
                guai = 新右上拐点行。
        就地修改 left/right/center 与 ok 标志，返回 guai（未找到返回 0）。
        """
        start_row = min(cls.diag_cross_corner_start_row, h)
        scan_end = min(cls.diag_cross_corner_scan_end, h)
        jump = cls.diag_cross_corner_jump
        guai = 0
        t = 0

        if diag_cross == "left":
            for i in range(start_row, scan_end):
                if (right[i] - right[i - 1] > jump
                        and right[i] - right[i - 2] > jump):
                    # 错位的"右线"其实是左线。
                    left[i] = right[i]
                    right[i] = right[i - 1]
                    left_ok[i] = 1
                    right_ok[i] = 1
                    if t == 0:
                        guai = i
                    t += 1
                    center[i] = (left[i] + right[i]) // 2
        elif diag_cross == "right":
            for i in range(start_row, scan_end):
                if (left[i] - left[i - 1] < -jump
                        and left[i] - left[i - 2] < -jump):
                    # 错位的"左线"其实是右线。
                    right[i] = left[i]
                    left[i] = left[i - 1]
                    left_ok[i] = 1
                    right_ok[i] = 1
                    if t == 0:
                        guai = i
                    t += 1
                    center[i] = (left[i] + right[i]) // 2

        return guai

    @staticmethod
    def _find_sharp_corner(
        edge: list[int],
        valid: list[int],
        end_row: int,
        mode: str,
    ) -> int:
        """在 [1, end_row) 内找边界尖点（局部极值，方向突变点）。

        mode="max"：列号先升后降 → 右边界尖点（右斜入的右下拐点）。
        mode="min"：列号先降后升 → 左边界尖点（左斜入的左下拐点）。
        允许平顶/平底（相等），但至少一侧要求严格变化（排除纯平段）；
        三个点都要求有效（避免丢线兜底值误判）；取行号最大（最靠近新上拐点）的一个。
        找不到返回 -1。
        """
        best = -1
        for i in range(1, end_row - 1):
            if not (valid[i - 1] and valid[i] and valid[i + 1]):
                continue
            if mode == "max":
                # 局部极大：允许平顶（相等），但至少一侧严格上升/下降。
                if (edge[i - 1] <= edge[i] and edge[i] >= edge[i + 1]
                        and (edge[i - 1] < edge[i] or edge[i] > edge[i + 1])):
                    best = i
            elif mode == "min":
                # 局部极小：允许平底（相等），但至少一侧严格下降/上升。
                if (edge[i - 1] >= edge[i] and edge[i] <= edge[i + 1]
                        and (edge[i - 1] > edge[i] or edge[i] < edge[i + 1])):
                    best = i
        return best

    # ─── 主处理入口 ───────────────────────────────────────────
    def process(self, gray: GrayImage, params: AlgorithmParams) -> LineFitResult:
        display_h = len(gray)
        w = len(gray[0]) if display_h else 0
        h = min(self.simulation_height, display_h)
        display_top = display_h - h

        # MyCar加载入口已经将图片旋转180°；输入、算法和UI都是MCU数组方向。
        mcu_gray = gray[display_top:]

        # 1. 全局 Otsu 阈值（与 MCU 一致：不做空间滤波，直接用原图）
        threshold = self._otsu_threshold(mcu_gray, h, w)

        # 3. 左右寻线。搜线函数内部已按小车视角镜像处理（与 MCU 一致）：
        #    left  = 小车左边界 = 数组大列号侧，兜底 w-1
        #    right = 小车右边界 = 数组小列号侧，兜底 0
        #    结果直接就是小车视角，无需再交换。
        (mcu_left, mcu_right, mcu_center, mcu_left_ok, mcu_right_ok,
         valid_count, left_max_col, right_max_col,
         left_max_count, right_max_count) = \
            self._scan_edges(mcu_gray, h, w, threshold)

        # 保存搜线后的原始边界与中线（斜入交换/十字补线前），供UI"原始视图"显示对比。
        raw_left = list(mcu_left)
        raw_right = list(mcu_right)
        raw_center = list(mcu_center)
        raw_left_ok = list(mcu_left_ok)
        raw_right_ok = list(mcu_right_ok)

        # 3.5 斜入十字判型。
        diag_cross, diag_cross_zone = self._detect_diagonal_cross(
            mcu_left, mcu_right, mcu_center,
            mcu_left_ok, mcu_right_ok, h, w)

        # 4. 十字检测和补线。
        # 此处所有数组均为小车视角：row0=近车，left=小车左(数组大列号侧)、right=小车右(数组小列号侧)。
        # 斜入十字：先二次扫线找新上拐点 guai，再和原始十字拐点共用——
        # 受影响一侧的上拐点换成 guai，下拐点用边界尖点（方向突变点），
        # 其余拐点原样保留，一起显示、一起参与补线。
        # 先走通用差分配对（在斜入交换之前），保留原始十字拐点（含对侧左上/左下）。
        corner_groups = self._find_cross_turn_points(
            mcu_left, mcu_right, mcu_left_ok, mcu_right_ok, h, w)

        diag_corner_row = -1
        diag_cross_invalid = ""
        if diag_cross in ("left", "right"):
            diag_corner_row = self._find_diagonal_corner(
                mcu_left, mcu_right, mcu_center,
                mcu_left_ok, mcu_right_ok, h, diag_cross)

        # 斜十字有效性：斜入侧底部有效行数达标、同时找到新上拐点 guai 和下拐点（边界尖点）、
        # 尖点两侧变化量达标、两者列差 ≤ 上限；否则无效，回退普通十字。
        if diag_cross in ("left", "right"):
            # 有效行：右斜入只看右边界、左斜入只看左边界，统计底部 win 行真实有效行数。
            side_ok = raw_right_ok if diag_cross == "right" else raw_left_ok
            win = min(self.diag_cross_valid_rows_win, h)
            side_valid_rows = sum(1 for row in range(win) if side_ok[row])
            if side_valid_rows <= self.diag_cross_valid_rows_min:
                diag_cross_invalid = (
                    f"有效行不足({side_valid_rows}/{win}≤{self.diag_cross_valid_rows_min})")
            elif diag_corner_row <= 0:
                diag_cross_invalid = "未找到新上拐点"
            else:
                guai = diag_corner_row
                if diag_cross == "right":
                    down = self._find_sharp_corner(
                        mcu_right, mcu_right_ok, guai, "max")
                else:
                    down = self._find_sharp_corner(
                        mcu_left, mcu_left_ok, guai, "min")
                if down < 0:
                    diag_cross_invalid = "未找到下拐点"
                else:
                    # 尖度：右斜入看右边界、左斜入看左边界。
                    # 尖点上方 rows 行单调、下方 rows 行也单调（允许相等）：
                    # 右斜入为递减尖峰，左斜入为递增谷底。
                    edge = mcu_right if diag_cross == "right" else mcu_left
                    rows = self.diag_cross_sharp_rows
                    seq_above = [edge[down + 1 + k] for k in range(rows)]
                    seq_below = [edge[down - 1 - k] for k in range(rows)]

                    def monotonic(seq: list[int], decreasing: bool) -> bool:
                        return all(
                            (seq[k] >= seq[k + 1]) if decreasing
                            else (seq[k] <= seq[k + 1])
                            for k in range(len(seq) - 1)
                        )

                    decreasing = diag_cross == "right"
                    above_ok = down + rows < h and monotonic(seq_above, decreasing)
                    below_ok = down - rows >= 0 and monotonic(seq_below, decreasing)
                    if not (above_ok and below_ok):
                        diag_cross_invalid = (
                            f"尖度不足(上下各需{rows}行单调)")
                    else:
                        col_up = (
                            mcu_right[guai] if diag_cross == "right"
                            else mcu_left[guai])
                        col_down = (
                            mcu_right[down] if diag_cross == "right"
                            else mcu_left[down])
                        diff = abs(col_up - col_down)
                        if diff > self.diag_cross_corner_col_diff_max:
                            diag_cross_invalid = (
                                f"列差{diff}>{self.diag_cross_corner_col_diff_max}")

        if diag_cross_invalid:
            # 回退普通十字：恢复交换前的边界/中线/ok，不再使用斜入拐点。
            mcu_left = list(raw_left)
            mcu_right = list(raw_right)
            mcu_center = list(raw_center)
            mcu_left_ok = list(raw_left_ok)
            mcu_right_ok = list(raw_right_ok)
            diag_corner_row = -1

        if diag_corner_row > 0:
            guai = diag_corner_row
            merged = []
            if diag_cross == "right":
                # 右下拐点：在 [0, guai) 内找右边界尖点（列号先升后降的局部极大）。
                right_down = self._find_sharp_corner(
                    mcu_right, mcu_right_ok, guai, "max")
                right_done = False
                for g in corner_groups:
                    if g[2] >= 0 or g[3] >= 0:
                        # 该组含右侧拐点：右上换成 guai、右下用尖点；
                        # 对侧（左）拐点仅保留显示，不参与补线。
                        merged.append((
                            g[0], g[1], right_down, guai,
                            "none", "none",
                            "diag" if right_down >= 0 else "none", "diag",
                        ))
                        right_done = True
                    else:
                        merged.append(g)
                if not right_done:
                    merged.append((
                        -1, -1, right_down, guai,
                        "none", "none",
                        "diag" if right_down >= 0 else "none", "diag",
                    ))
            else:
                # 左斜入：镜像，左下用左边界尖点（列号先降后升的局部极小）。
                left_down = self._find_sharp_corner(
                    mcu_left, mcu_left_ok, guai, "min")
                left_done = False
                for g in corner_groups:
                    if g[0] >= 0 or g[1] >= 0:
                        # 对侧（右）拐点仅保留显示，不参与补线。
                        merged.append((
                            left_down, guai, g[2], g[3],
                            "diag" if left_down >= 0 else "none", "diag",
                            "none", "none",
                        ))
                        left_done = True
                    else:
                        merged.append(g)
                if not left_done:
                    merged.append((
                        left_down, guai, -1, -1,
                        "diag" if left_down >= 0 else "none", "diag",
                        "none", "none",
                    ))
            corner_groups = merged

        # 拐点的横坐标取补线前的真实边界，避免拟合后圆圈位置被覆盖。
        turn_points: list[tuple[int, int, str, str]] = []
        # UI直接显示MCU数组，拐点坐标和名称都不需要转换。
        for group_index, group in enumerate(corner_groups, start=1):
            ld, lu, rd, ru, ld_src, lu_src, rd_src, ru_src = group
            suffix = "" if len(corner_groups) == 1 else str(group_index)
            corner_specs = (
                (ld, mcu_left, ("新左下" if ld_src == "diag" else "左下") + suffix, ld_src),
                (lu, mcu_left, ("新左上" if lu_src == "diag" else "左上") + suffix, lu_src),
                (rd, mcu_right, ("新右下" if rd_src == "diag" else "右下") + suffix, rd_src),
                (ru, mcu_right, ("新右上" if ru_src == "diag" else "右上") + suffix, ru_src),
            )
            for mcu_row, edge, label, src in corner_specs:
                if 0 <= mcu_row < h:
                    turn_points.append((
                        edge[mcu_row],
                        display_top + mcu_row,
                        label,
                        src,
                    ))

        cross_active = False
        repaired_left_mcu = [False] * h
        repaired_right_mcu = [False] * h
        repaired_center_mcu = [False] * h
        for group in corner_groups:
            if "diag" in group[4:]:
                # 含斜入新拐点的组走混合补线：新上拐点+原始下拐点一起拟合。
                group_active, group_left, group_right, group_center = self._repair_cross_hybrid(
                    mcu_left, mcu_right, mcu_center,
                    mcu_left_ok, mcu_right_ok, group[:4], group[4:], h, w)
            else:
                group_active, group_left, group_right, group_center = self._repair_cross(
                    mcu_left, mcu_right, mcu_center,
                    mcu_left_ok, mcu_right_ok, group[:4], group[4:], h, w)
            cross_active = cross_active or group_active
            for row in range(h):
                repaired_left_mcu[row] |= group_left[row]
                repaired_right_mcu[row] |= group_right[row]
                repaired_center_mcu[row] |= group_center[row]

        # 5. 普通弯道归线：十字帧保持十字补线结果，不执行普通归线。
        # Match MCU road classification: include cross repair, exclude
        # ordinary return-line repair, and fit only the common valid range.
        slope_fit_rows = min(h, left_max_count, right_max_count)
        road_slope = self._fit_center_slope(mcu_center, slope_fit_rows)

        returned_left_mcu = [False] * h
        returned_right_mcu = [False] * h
        if not cross_active:
            returned_left_mcu = self._return_edge_after_cutoff(
                mcu_left, mcu_left_ok, w - 1, h)
            returned_right_mcu = self._return_edge_after_cutoff(
                mcu_right, mcu_right_ok, 0, h)

            # 左右边界独立归线；任意一侧改变后重新计算该行中线。
            for row in range(h):
                if returned_left_mcu[row] or returned_right_mcu[row]:
                    mcu_center[row] = (mcu_left[row] + mcu_right[row]) // 2

        # 归线行的中线由左右边界共同计算，因此UI同时显示这两条边界。
        # 这里只调整可见性，不改变左右边界独立判断、独立归线的计算逻辑。
        returned_row_mcu = [
            returned_left_mcu[row] or returned_right_mcu[row]
            for row in range(h)
        ]

        # 结果直接按MCU数组顺序交给UI，不做翻转或左右交换。
        local_left = mcu_left
        local_right = mcu_right
        local_center = mcu_center
        local_repaired_left = repaired_left_mcu
        local_repaired_right = repaired_right_mcu
        local_repaired_center = repaired_center_mcu

        # 6. 丢线判断
        line_valid = valid_count >= h // 4

        # 7. 偏差计算（单行，与 MCU g_aim_row 一致）
        aim_row = params.aim_row if hasattr(params, 'aim_row') else 35
        dev_row = max(0, min(h - 1, aim_row - 1))   # 1-based → 下标
        if line_valid:
            deviation = w // 2 - mcu_center[dev_row]
        else:
            deviation = 0

        # g_center_line每一行都有值，直接显示完整MCU中线数组。
        local_center_visible_start = 0

        # 结果保持MCU坐标；正常情况下MyCar画布就是70行。
        left_edge = [0] * display_top + local_left
        right_edge = [max(0, w - 1)] * display_top + local_right
        center_line = [w // 2] * display_top + local_center
        repaired_left = [False] * display_top + local_repaired_left
        repaired_right = [False] * display_top + local_repaired_right
        repaired_center = [False] * display_top + local_repaired_center
        center_visible_start = display_top + local_center_visible_start

        return LineFitResult(
            width=w,
            height=display_h,
            left_edge=left_edge,
            right_edge=right_edge,
            center_line=center_line,
            deviation=deviation,
            line_valid=line_valid,
            thresholds=[threshold],
            valid_rows=valid_count,
            center_visible_start=center_visible_start,
            left_edge_visible=(
                [False] * display_top
                + [
                    row < left_max_count or returned_row_mcu[row]
                    for row in range(h)
                ]
            ),
            right_edge_visible=(
                [False] * display_top
                + [
                    row < right_max_count or returned_row_mcu[row]
                    for row in range(h)
                ]
            ),
            scene_name="crossroad" if cross_active else "normal",
            cross_repaired_left=repaired_left,
            cross_repaired_right=repaired_right,
            cross_repaired_center=repaired_center,
            cross_active=cross_active,
            left_edge_raw=[0] * display_top + raw_left,
            right_edge_raw=[max(0, w - 1)] * display_top + raw_right,
            center_line_raw=[w // 2] * display_top + raw_center,
            road_slope=road_slope,
            slope_fit_rows=slope_fit_rows,
            longest_white_left_col=left_max_col,
            longest_white_right_col=right_max_col,
            cross_turn_points=turn_points,
            diag_cross=diag_cross,
            diag_corner_row=diag_corner_row,
            diag_cross_zone=diag_cross_zone,
            diag_cross_invalid=diag_cross_invalid,
        )
