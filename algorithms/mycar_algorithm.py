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

    # ===== 环岛可调参数（reset 中初始化，支持 UI 运行时修改） =====
    # 这些参数在 reset() 中设为实例属性，UI 可直接修改
    # ===== 环岛状态变量开始 =====

    def reset(self) -> None:
        # 环岛可调参数（实例属性，允许 UI 运行时覆盖）
        self.roundabout_enabled = True
        self.roundabout_lost_threshold = 18
        self.roundabout_bottom_lost_threshold = 15
        self.roundabout_jump_threshold = 3
        self.roundabout_stable_threshold = 4
        self.roundabout_mid_col_dist = 40
        self.roundabout_mid_outward_rows = 3
        self.roundabout_exit_slope_coeff = 2.0  # 出环拐点补线斜率系数（>1更弯/提前打角，<1更直，绕拐点旋转）
        # 环岛跨帧状态
        self.roundabout_state = 0       # 0~8
        self.roundabout_side = ""       # "left"/"right"
        self._left_lost_rows = 0        # 左丢线行数（UI显示用，每帧更新）
        self._right_lost_rows = 0       # 右丢线行数（UI显示用，每帧更新）
        self.corner_down_y = 0          # 下拐点行
        self.corner_down_x = 0          # 下拐点列
        self.corner_mid_y = 0           # 中拐点行
        self.corner_mid_x = 0           # 中拐点列
        self.corner_up_y = 0            # 上拐点行
        self.corner_up_x = 0            # 上拐点列
        self.exit_corner_y = 0          # 出环拐点行（原 righty[0]）
        self.exit_corner_x = 0          # 出环拐点列（原 rightx[0]）
        self.last_corner_y = 0          # 上次拐点行（原 last_guaiy）
        self.last_corner_x = 0          # 上次拐点列（原 last_guaix）
        self.state_stuck_count = 0      # 当前状态停留帧数（超时退出用）
        self.state3_cond_bits = "00"    # 状态3进入条件AB满足位（供UI显示）
        # 状态4环岛最长白列记录（供UI显示）
        self.roundabout_longest_left_col = -1
        self.roundabout_longest_right_col = -1
        self.roundabout_longest_thresh_row = -1
        self.roundabout_longest_left_row = -1   # 环岛最长白列白区顶行(连续白高度)，竖线显示到该行
        self.roundabout_longest_right_row = -1
        self.roundabout_return_stage = 0  # 环岛归线当前阶段：1=阶段一(有上拐点)/2=阶段二(无上拐点)/0=无
        # 方向由 roundabout_side 直接判断，不再使用 sg 归一化
    # ===== 环岛状态变量结束 =====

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

        方向不清楚时参考 docs/易混淆点.md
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

        # 第二步：最长白列 —— 从近车端(row0)向上数，该列连续白色像素的行数。
        # 最长白列的含义：近车端白色赛道区域在该列延续了多少行。
        # 作用：作为该侧的有效搜线范围，只有 row < 最长白列 的行才参与边界搜索。
        # 超出最长白列的行是黑色背景区域，不搜索（更不会有"丢线"的概念）。
        # 左最长白列（小车左=数组大列号侧）：右→左扫描，取右侧最长白列。
        # 排除最左20列(0~19)与最右20列(167~187)，最长白列只能落在 [20, 167]。
        left_max_count = 0
        left_max_col = mid
        for col in range(w - 21, 19, -1):
            if col_white_count[col] > left_max_count:
                left_max_count = col_white_count[col]
                left_max_col = col

        # 右最长白列（小车右=数组小列号侧）：左→右扫描，取左侧最长白列。
        # 作用同上，作为小车右边界搜索的有效范围上限。
        # 排除最左20列(0~19)与最右20列(167~187)，最长白列只能落在 [20, 167]。
        right_max_count = 0
        right_max_col = mid
        for col in range(20, w - 20):
            if col_white_count[col] > right_max_count:
                right_max_count = col_white_count[col]
                right_max_col = col

        # 有效搜线范围 = 最长白列行数。超出此范围的行不搜索，直接视为背景。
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

    # ===== 环岛算法开始 =====

    @staticmethod
    def _calc_fangcha(edge: list[int], start: int, end: int) -> int:
        """边线方差：连续行差值平方和，衡量边线抖动程度（对应 MCU fangcha）。"""
        total = 0
        for i in range(start + 1, min(end, len(edge))):
            diff = edge[i] - edge[i - 1]
            total += diff * diff
        return total

    def _detect_roundabout_side(
        self, raw_left, raw_right,
        h, left_max_count, right_max_count,
        left_lost_rows: int, right_lost_rows: int,
    ) -> str:
        """检测环岛在左侧还是右侧（车视角）。返回 "left"/"right"/""。

        触发条件：丢线行数 ≥ roundabout_lost_threshold 且 方差 > 1000，三个条件同时满足。
        右环岛额外要求左侧方差 < 300（正常赛道侧方差小），左环岛反之。
        左右各自独立判断，不比较分数。哪一侧满足就是哪个环岛。
        两侧同时满足则不进环岛。
        left_lost_rows/right_lost_rows 由 _process_roundabout 每帧计算后传入。
        """
        # 数组大列号侧 = 小车左边 = car_left/raw_left（丢线值 w-1）→ 显示旋转180°后 = 屏幕左边 = UI左。
        # 数组小列号侧 = 小车右边 = car_right/raw_right（丢线值 0）→ 显示旋转180°后 = 屏幕右边 = UI右。
        left_fangcha = self._calc_fangcha(raw_left, 0, min(left_max_count, h))    # UI左边方差（raw_left）
        right_fangcha = self._calc_fangcha(raw_right, 0, min(right_max_count, h))  # UI右边方差（raw_right）
        # 左右各自独立判断，不比较分数
        left_trigger = (left_lost_rows >= self.roundabout_lost_threshold
                        and left_fangcha > 1000 and right_fangcha < 300)
        right_trigger = (right_lost_rows >= self.roundabout_lost_threshold
                         and right_fangcha > 1000 and left_fangcha < 300)
        if left_trigger and not right_trigger:
            return "left"    # UI左侧（raw_left = 小车左边）触发 → 左环岛
        if right_trigger and not left_trigger:
            return "right"   # UI右侧（raw_right = 小车右边）触发 → 右环岛
        return ""

    def _find_roundabout_down_corner(self, e_side, v_side, h, w):
        """从底部往上扫，找第一个下拐点（向外跳变 > jump_threshold + 后2行稳定）。
        下拐点行数不超过40（仅扫描底部40行）。返回 (y, x) 或 (0, 0)。"""
        for i in range(1, min(h, 40, 69)):
            if not v_side[i - 1] or e_side[i - 1] == 0 or e_side[i - 1] == w - 1:
                continue
            if self.roundabout_side == "right":
                delta = e_side[i - 1] - e_side[i]
                if (delta > self.roundabout_jump_threshold
                        and abs(e_side[min(i + 1, h - 1)] - e_side[i]) < self.roundabout_stable_threshold
                        and abs(e_side[min(i + 2, h - 1)] - e_side[min(i + 1, h - 1)]) < self.roundabout_stable_threshold):
                    return i - 1, e_side[i - 1]
            else:  # left
                delta = e_side[i] - e_side[i - 1]
                if (delta > self.roundabout_jump_threshold
                        and abs(e_side[min(i + 1, h - 1)] - e_side[i]) < self.roundabout_stable_threshold
                        and abs(e_side[min(i + 2, h - 1)] - e_side[min(i + 1, h - 1)]) < self.roundabout_stable_threshold):
                    return i - 1, e_side[i - 1]
        return 0, 0

    def _find_roundabout_up_corner(self, e_side, v_side, h, w):
        """从顶部往下扫，找第一个上拐点（向内跳变 > jump_threshold + 后2行稳定）。
        返回 (y, x) 或 (0, 0)。"""
        for i in range(h - 3, 0, -1):
            if not v_side[i] or e_side[i] == 0 or e_side[i] == w - 1:
                continue
            if self.roundabout_side == "right":
                delta = e_side[i] - e_side[i - 1]
                if (delta > self.roundabout_jump_threshold
                        and abs(e_side[min(i + 1, h - 1)] - e_side[i]) < self.roundabout_stable_threshold
                        and abs(e_side[min(i + 2, h - 1)] - e_side[min(i + 1, h - 1)]) < self.roundabout_stable_threshold):
                    return i, e_side[i]
            else:  # left
                delta = e_side[i - 1] - e_side[i]
                if (delta > self.roundabout_jump_threshold
                        and abs(e_side[min(i + 1, h - 1)] - e_side[i]) < self.roundabout_stable_threshold
                        and abs(e_side[min(i + 2, h - 1)] - e_side[min(i + 1, h - 1)]) < self.roundabout_stable_threshold):
                    return i, e_side[i]
        return 0, 0

    def _find_roundabout_mid_corner(self, e_side, up_y, h):
        """从上拐点往下扫，找中拐点。

        以候选点 i 为中心，向上、向下列数都"向外"（趋势统一、随行号同向变化）：
          右环岛：向上 `e_side[j+1]-e_side[j] < 0`，向下 `e_side[j-1]-e_side[j] < 0`
                  → 拐点两侧列数都比中心小（列数峰值/脊）
          左环岛：向上 `e_side[j+1]-e_side[j] > 0`，向下 `e_side[j-1]-e_side[j] > 0`
                  → 拐点两侧列数都比中心大
        delta=0（列号相等的行）跳过、不算、不打断；最多跨越 max_span 行；
        上下任一方向出现反向行，或跨越超限仍凑不齐 n 行，就否决该点。
        返回 (y, x) 或 (0, 0)。"""
        is_right = self.roundabout_side == "right"
        n = self.roundabout_mid_outward_rows
        max_span = 11   # 每个方向最多跨越的行数（找 n 个有效向外行的上限）

        for i in range(up_y - 1, n + 1, -1):
            # 向上（远车端）：跳过 delta=0，凑 n 个列数向外（右环岛减小/左环岛增大）的行
            up_ok = 0
            up_valid = True
            for j in range(i, min(i + max_span, h - 1)):
                delta = e_side[j + 1] - e_side[j]
                if delta == 0:
                    continue                      # 相等：跳过，不打断
                if is_right:
                    if delta > 0:                 # 右环岛：列数应减小，增大则否决
                        up_valid = False
                        break
                else:
                    if delta < 0:                 # 左环岛：列数应增大，减小则否决
                        up_valid = False
                        break
                up_ok += 1
                if up_ok >= n:
                    break
            if not up_valid or up_ok < n:
                continue

            # 向下（近车端）：跳过 delta=0，凑 n 个列数向外（右环岛减小/左环岛增大）的行
            down_ok = 0
            down_valid = True
            for j in range(i, max(i - max_span, 1) - 1, -1):
                delta = e_side[j - 1] - e_side[j]   # 以候选点 i 为中心，统一向外比较
                if delta == 0:
                    continue
                if is_right:
                    if delta > 0:                 # 右环岛：列数应减小，增大则否决
                        down_valid = False
                        break
                else:
                    if delta < 0:                 # 左环岛：列数应增大，减小则否决
                        down_valid = False
                        break
                down_ok += 1
                if down_ok >= n:
                    break
            if not down_valid or down_ok < n:
                continue

            # 列距离检查
            if abs(e_side[i] - e_side[up_y]) <= self.roundabout_mid_col_dist:
                return i, e_side[i]
        return 0, 0

    def _find_roundabout_exit_corner(self, opp_raw, opp_ok, h, w, lost_side):
        """从底部第0行往上扫，找"出环拐点"（状态4、无上拐点后）。

        沿对侧边界（补线目标那一侧）扫：
          右环岛 → 左边界 raw_left，拐点两侧列数都比中心大（谷）
          左环岛 → 右边界 raw_right，拐点两侧列数都比中心小（谷）
        参照中拐点（方向相反）：候选点向上、向下各需累计 n 个同方向"向外"行的
        delta=0 跳过不打断，至少跨 max_span 行；出现反向行即否决。
        返回 (y, x) 或 (0, 0)。"""
        is_right = self.roundabout_side == "right"
        n = self.roundabout_mid_outward_rows
        max_span = 11
        for i in range(1, h):
            if not opp_ok[i] or opp_raw[i] == lost_side:
                continue
            up_ok = 0
            up_valid = True
            for j in range(i, min(i + max_span, h - 1)):
                delta = opp_raw[j + 1] - opp_raw[j]
                if delta == 0:
                    continue
                if is_right:
                    if delta < 0:             # 右环岛：向外=列数增大，减小则否决
                        up_valid = False
                        break
                else:
                    if delta > 0:             # 左环岛：向外=列数减小，增大则否决
                        up_valid = False
                        break
                up_ok += 1
                if up_ok >= n:
                    break
            if not up_valid or up_ok < n:
                continue
            down_ok = 0
            down_valid = True
            for j in range(i, max(i - max_span, 1) - 1, -1):
                delta = opp_raw[j - 1] - opp_raw[j]   # 以候选点 i 为中心，统一向外比较
                if delta == 0:
                    continue
                if is_right:
                    if delta < 0:             # 右环岛：向外=列数增大，减小则否决
                        down_valid = False
                        break
                else:
                    if delta > 0:             # 左环岛：向外=列数减小，增大则否决
                        down_valid = False
                        break
                down_ok += 1
                if down_ok >= n:
                    break
            if down_valid and down_ok >= n:
                return i, opp_raw[i]
        return 0, 0

    def _scan_roundabout_entry_corners(self, e_side, v_side, h, w, lost_side=0):
        """扫描环岛入口的拐点。返回 (found_down, found_mid, found_up)。
        不使用锁存：每帧先用真实扫描结果覆盖拐点，未找到的拐点清零。
        底部25行丢线超阈值时不找下拐点。"""
        # 每帧清零，只用当帧真实拐点，杜绝跨帧锁存
        self.corner_down_y = 0
        self.corner_down_x = 0
        self.corner_mid_y = 0
        self.corner_mid_x = 0
        self.corner_up_y = 0
        self.corner_up_x = 0
        # 统计底部25行丢线数
        bottom_lost = 0
        for i in range(min(25, h)):
            if e_side[i] == lost_side:
                bottom_lost += 1
        # 1. 找上拐点（从上往下）
        up_y, up_x = self._find_roundabout_up_corner(e_side, v_side, h, w)
        if up_y > 0:
            self.corner_up_y = up_y
            self.corner_up_x = up_x
        # 2. 找下拐点（底部丢线≤阈值才找）
        down_y, down_x = 0, 0
        if bottom_lost <= self.roundabout_bottom_lost_threshold:
            down_y, down_x = self._find_roundabout_down_corner(e_side, v_side, h, w)
            if down_y > 0:
                self.corner_down_y = down_y
                self.corner_down_x = down_x
        # 3. 有上拐点则找中拐点（从上往下）
        mid_y, mid_x = 0, 0
        if up_y > 0:
            mid_y, mid_x = self._find_roundabout_mid_corner(e_side, up_y, h)
            if mid_y > 0:
                self.corner_mid_y = mid_y
                self.corner_mid_x = mid_x
        return (down_y > 0, mid_y > 0, up_y > 0)

    def _process_roundabout(
        self, car_left: list[int], car_right: list[int], car_center: list[int],
        car_left_ok: list[int], car_right_ok: list[int],
        binary: list[list[int]], h: int, w: int, thresh: int,
        left_max_count: int, right_max_count: int,
        left_max_col: int, right_max_col: int,
        raw_left: list[int], raw_right: list[int],
        raw_left_ok: list[int], raw_right_ok: list[int],
    ) -> tuple[list[tuple[int, int, str]], list[bool], bool]:
        """环岛状态机。就地修改 car_left/car_right/car_center。
        返回 (turn_points, repaired_mask, active)。
        raw_left/raw_right 为扫线原始边界（不含十字补线），用于环岛侧检测和找拐点。
        方向不清楚时参考 docs/易混淆点.md；环岛全流程见 docs/环岛算法详解.md
        """
        if not self.roundabout_enabled:
            return [], [False] * h, False

        b = min(left_max_count, right_max_count)
        repaired = [False] * h
        turn_points: list[tuple[int, int, str]] = []

        # 每帧计算左右丢线行数（供 UI 显示 + 环岛触发判断），
        # 基于扫线原始边界 raw_left/raw_right（不含十字补线/环岛补线）。
        # 注意：必须每帧更新，不能只在状态0算一次，否则环岛期间显示会冻结。
        # 坐标对应关系（开启"旋转180°显示"时）：
        #   UI左边 = 数组大列号侧 = raw_left/car_left（丢线值 w-1）= 小车左边
        #   UI右边 = 数组小列号侧 = raw_right/car_right（丢线值 0）= 小车右边
        # （BMP 原始方向：BMP右边 = 大列号侧 = raw_left；BMP左边 = 小列号侧 = raw_right）
        # 丢线统计：遍历最长白列范围内的所有行，统计值为兜底值（w-1/0）的行数。
        # 超出最长白列的行未被搜索过，不参与统计。
        left_lost_rows = 0
        for i in range(min(left_max_count, h)):
            if raw_left[i] == w - 1:
                left_lost_rows += 1
        right_lost_rows = 0
        for i in range(min(right_max_count, h)):
            if raw_right[i] == 0:
                right_lost_rows += 1
        self._left_lost_rows = left_lost_rows
        self._right_lost_rows = right_lost_rows

        # 前置条件检测：状态0且未检测到环岛侧时，检查是否满足前置条件
        if self.roundabout_state == 0 and self.roundabout_side == "":
            side = self._detect_roundabout_side(
                raw_left, raw_right,
                h, left_max_count, right_max_count,
                left_lost_rows, right_lost_rows)
            if side:
                self.roundabout_side = side
            else:
                return [], [False] * h, False

        # 确定环岛侧（车视角）：
        #   raw_left  = 小车左边 = 数组大列号侧（兜底 w-1）→ 左环岛
        #   raw_right = 小车右边 = 数组小列号侧（兜底 0）   → 右环岛
        # 找拐点用原始边界（raw_* 副本），不受十字补线影响；
        # 补线写在副本上，函数末尾回写 car_*，raw_* 保持原样（方差统计不受污染）
        side = self.roundabout_side
        if side == "right":
            e_side = list(raw_right); v_side = raw_right_ok
            lost_side = 0
            raw_source = raw_right; car_target = car_right
            repair_target = car_left; repair_is_left = True  # 右环岛：补左边界，右边界保持原始
        elif side == "left":
            e_side = list(raw_left); v_side = raw_left_ok
            lost_side = w - 1
            raw_source = raw_left; car_target = car_left
            repair_target = car_right; repair_is_left = False  # 左环岛：补右边界，左边界保持原始
        else:
            e_side = list(raw_right); v_side = raw_right_ok
            lost_side = 0
            raw_source = raw_right; car_target = car_right
            repair_target = car_left; repair_is_left = True

        # 记录状态机运行前的状态（用于检测状态变化）
        prev_state = self.roundabout_state

        # ── 入口扫描：首次进入环岛时，扫拐点决定状态1或2 ──
        if self.roundabout_state == 0 and self.roundabout_side != "":
            found_down, found_mid, found_up = self._scan_roundabout_entry_corners(
                e_side, v_side, h, w, lost_side)
            # 统计底部25行丢线数
            bottom_lost = 0
            for i in range(min(25, h)):
                if e_side[i] == lost_side:
                    bottom_lost += 1
            # 决定状态
            if found_down and found_mid and found_up and bottom_lost <= self.roundabout_bottom_lost_threshold:
                self.roundabout_state = 1  # 状态1：下+中+上
            elif found_mid and found_up and bottom_lost > self.roundabout_bottom_lost_threshold:
                self.roundabout_state = 2  # 状态2：中+上，无下
            else:
                # 拐点不足或条件不匹配 → 不是环岛，退出
                self.roundabout_side = ""
                return [], [False] * h, False

        # ── 状态1：有下+中+上三拐点 ──
        if self.roundabout_state == 1:
            # 每帧用当帧真实拐点补线（已无需锁存：扫描方法每帧从零开始）
            found_down, found_mid, found_up = self._scan_roundabout_entry_corners(
                e_side, v_side, h, w, lost_side)
            # 用当帧拐点补线（下~中，中~上分段）
            if found_down and found_mid and found_up:
                fit1 = self._fit_four_points(
                    e_side, self.corner_down_y - 1, self.corner_down_y,
                    self.corner_mid_y - 1, self.corner_mid_y)
                rep = self._repair_edge(
                    e_side, self.corner_down_y - 1, self.corner_mid_y,
                    fit1[0], fit1[1], w, lost_side == w - 1)
                fit2 = self._fit_four_points(
                    e_side, self.corner_mid_y - 1, self.corner_mid_y,
                    self.corner_up_y, self.corner_up_y + 1)
                rep2 = self._repair_edge(
                    e_side, self.corner_mid_y, self.corner_up_y,
                    fit2[0], fit2[1], w, lost_side == w - 1)
                for r in range(self.corner_down_y - 1, self.corner_up_y):
                    repaired[r] = repaired[r] or rep[r] or rep2[r]
            else:
                # 下拐点缺失（或底部丢线超阈值）→ 降级为状态2
                # 由下方状态2分支统一用中上拐点补线到底部
                self.roundabout_state = 2

        # ── 状态2：只有中+上两拐点 ──
        if self.roundabout_state == 2:
            # 每帧用当帧真实拐点补线（已无需锁存，且不回到状态1）
            found_down, found_mid, found_up = self._scan_roundabout_entry_corners(
                e_side, v_side, h, w, lost_side)
            # 用当帧拐点补线（中~上向底部拉线）
            if self.corner_mid_y > 0 and self.corner_up_y > 0:
                self._state2_handle_mid_up(e_side, lost_side, repaired, h, w)

        # ── 环岛拐点显示：只要找到就显示（与是否补线无关），便于调试 ──
        if self.roundabout_state in (1, 2):
            shown = set()
            for pt in turn_points:
                if pt[2] in ("下拐点", "中拐点", "上拐点"):
                    shown.add(pt[2])
            for name, y, x in (
                ("下拐点", self.corner_down_y, self.corner_down_x),
                ("中拐点", self.corner_mid_y, self.corner_mid_x),
                ("上拐点", self.corner_up_y, self.corner_up_x),
            ):
                if y > 0 and name not in shown:
                    turn_points.append((x, y, name))

        # ── 状态3：拉线入环 ──
        state3_enter = self._check_state3_entry()
        if state3_enter or self.roundabout_state in (3, 4):
            # 状态3/4：环岛侧边界用普通无补线的扫线原始值（不再用拐点布线），
            # 仅对侧边界由 _hd_state3 补线。复位 e_side/car_target 为 raw，
            # 避免末尾回写把状态1/2遗留的补线再写回环岛侧。
            e_side[:] = raw_source[:]
            car_target[:] = raw_source[:]
            # 每帧重置"环岛最长白列"显示字段，未触发重扫的帧自动消失
            self.roundabout_longest_left_col = -1
            self.roundabout_longest_right_col = -1
            self.roundabout_longest_thresh_row = -1
            self.roundabout_longest_left_row = -1
            self.roundabout_longest_right_row = -1
            # 状态3/4不锁存：每帧单独找上拐点(入弯拐点)作为补线锚点，
            # 只关注上拐点，不重复扫下/中拐点。
            self.corner_up_y = 0
            self.corner_up_x = 0
            up_y, up_x = self._find_roundabout_up_corner(e_side, v_side, h, w)
            self.corner_up_y, self.corner_up_x = up_y, up_x
            self._hd_state3(
                car_center, b, h, w, repaired, turn_points,
                repair_target, repair_is_left, car_left, car_right)
            # 状态3/4：只要有上拐点，就对上拐点行以上用"环岛最长白列"重扫左右边界，
            # 并执行环岛归线（阶段一：环岛最长白列优先，无效回退普通最长白列）。
            # 状态3有上拐点也会归线，与状态4行为一致。
            # （进入状态4那帧状态仍为3，故不限定 roundabout_state == 4）
            if up_y > 0:
                self._rescan_above_up_corner(
                    binary, h, w, thresh, self.corner_up_y, self.corner_up_x,
                    side, car_left, car_right, car_center, e_side)
                self._roundabout_return_line(
                    binary, h, w, thresh, side,
                    car_left, car_right, car_center, e_side,
                    left_max_col, left_max_count,
                    right_max_col, right_max_count, repaired)
            elif self.roundabout_state == 4:
                # 状态4无上拐点：环岛归线阶段二（普通最长白列）
                self._roundabout_return_line(
                    binary, h, w, thresh, side,
                    car_left, car_right, car_center, e_side,
                    left_max_col, left_max_count,
                    right_max_col, right_max_count, repaired)
            # 状态4保持自身状态号（由下方状态4分支锁定），其余进到状态3
            if self.roundabout_state != 4:
                self.roundabout_state = 3

        # ── 状态4：环岛内转弯 ──
        # 新进入条件（仅两条件 AND）：
        #   ① 环岛侧(e_side)底部 25 行(row 0~24)中丢线行数 > 20
        #   ② 上拐点(入弯拐点) 0 < corner_up_y <= 30
        lost_bottom25 = 0
        for i in range(min(25, h)):
            if e_side[i] == lost_side:
                lost_bottom25 += 1
        state4_enter = (self.roundabout_state == 3
                        and 0 < self.corner_up_y <= 30
                        and lost_bottom25 > 20)
        if state4_enter or self.roundabout_state == 4:
            self.roundabout_state = 4

        # ── 状态5：拉线出环 ──
        # 出环拐点沿"找拐点那一侧"的原始边界（raw_left/raw_right，不受补线污染）扫，
        # 仅当本帧无上拐点(corner_up_y==0，已越过入环侧)后才开始找。
        # opp_car = 找拐点那一侧的真实工作边界，状态5拉线写在这里：
        #   右环岛 → 左边界 car_left；左环岛 → 右边界 car_right（单侧）。
        if self.roundabout_side == "right":
            opp_raw, opp_ok, opp_lost = raw_left, raw_left_ok, w - 1
            opp_car = car_left
            opp_max = left_max_count   # 补线侧(左)自己的最长白列行数
        else:
            opp_raw, opp_ok, opp_lost = raw_right, raw_right_ok, 0
            opp_car = car_right
            opp_max = right_max_count  # 补线侧(右)自己的最长白列行数
        exit_corner_found = 0
        # 每帧先清零出环拐点，只在"状态4/5 且无上拐点、且本帧真实找到"时才写入并显示。
        # 否则会残留上一帧的拐点：底下空白帧还会一直显示旧的出环拐点（应显示当帧完整的，不留残影）。
        if self.roundabout_state in (4, 5) and self.corner_up_y == 0:
            exit_corner_found, exit_corner_found_x = self._find_roundabout_exit_corner(
                opp_raw, opp_ok, h, w, opp_lost)
            if exit_corner_found > 0:
                self.exit_corner_y = exit_corner_found
                self.exit_corner_x = exit_corner_found_x
                # 找到即在界面显示（_hd_state5 会随后再添加一次，同点显示不冲突）
                turn_points.append((self.exit_corner_x, self.exit_corner_y, "出环拐点"))
            else:
                self.exit_corner_y = 0
                self.exit_corner_x = 0
        else:
            self.exit_corner_y = 0
            self.exit_corner_x = 0
        state5_enter = (self.roundabout_state == 4 and exit_corner_found)
        if state5_enter or self.roundabout_state == 5:
            self._hd_state5(e_side, car_center,
                            opp_raw, opp_ok, opp_lost, opp_car,
                            h, w, turn_points)
            self.roundabout_state = 5
            # 状态5→6（直道摆正）：仅当"出环拐点消失"(exit_corner_y==0)时进入状态6。
            # 其余进入条件均已删除。
            if self.exit_corner_y == 0:
                self.roundabout_state = 6
            self.last_corner_y = self.exit_corner_y

        # ── 状态6/7：直道拉线摆正 + 拉线直行 ──
        state67_enter = (self.roundabout_state == 6 or self.roundabout_state == 7)
        if state67_enter:
            self._hd_state67(e_side, v_side, car_center, lost_side,
                             opp_raw, opp_ok, opp_lost, opp_car, opp_max,
                             h, w, repaired, turn_points)

        # ── 状态8：退出 ──
        if self.roundabout_state == 8:
            self.roundabout_side = ""
            self.roundabout_state = 0

        # 状态间清理：仅在状态2/3/5保留上次拐点，其余状态清零（防陈旧拐点参与补线）
        if self.roundabout_state not in (2, 3, 5):
            self.last_corner_x = 0
            self.last_corner_y = 0

        # 超时退出：同一状态停留过久或环岛特征消失 → 强制回到状态0
        if 1 <= self.roundabout_state <= 7:
            if self.roundabout_state != prev_state:
                self.state_stuck_count = 1
            else:
                self.state_stuck_count += 1
            # 状态1/2停留超过30帧且方差低 → 退出（拐点已锁存，用方差判断特征消失）
            if (self.roundabout_state in (1, 2) and self.state_stuck_count > 30
                    and self._calc_fangcha(e_side, 0, min(50, h)) < 200):
                self.roundabout_state = 8
            # 任何状态停留超过200帧 → 强制退出
            elif self.state_stuck_count > 200:
                self.roundabout_state = 8
        else:
            self.state_stuck_count = 0

        # 环岛补线回写工作边界：补线标记行或副本被修改的行 → car_*
        # 边线更新后同步重算中线（左右工作边界取中点），保证最终控制的中线
        # 与环岛补后的边线一致（原中线是环岛补线前算的，会歪斜）。
        for row in range(h):
            if repaired[row] or e_side[row] != raw_source[row]:
                # 仅回写"环岛侧确实改过"的行(e_side != raw_source)；补线侧(opp_car)绘制的
                # 新边界不能被 repaired 标记误覆盖（否则左环岛刚拉的直道线会被 e_side 冲掉）。
                if e_side[row] != raw_source[row]:
                    car_target[row] = e_side[row]
                # 中线始终按左右工作边界重算，确保与新拉的边线一致
                car_center[row] = (car_left[row] + car_right[row]) // 2

        active = 1 <= self.roundabout_state <= 7
        return turn_points, repaired, active

    def _state2_handle_mid_up(self, e_side, lost_side, repaired, h, w):
        """中+上拐点的状态2补线（参考普通十字单侧）：
        用中拐点附近2点和上拐点附近2点（共4点）拟合直线，
        补线从上拐点起，经过中拐点，一路延伸到底部最后一行(row0)。"""
        # 四采样点拟合：中拐点附近2点 + 上拐点附近2点
        fit = self._fit_four_points(
            e_side, self.corner_mid_y - 1, self.corner_mid_y,
            self.corner_up_y, self.corner_up_y + 1)
        slope_b, intercept_a = fit[0], fit[1]
        # 从上拐点往底部(row0)补线，整段覆盖不提前停止
        end = min(self.corner_up_y, h)
        for row in range(end - 1, -1, -1):
            value = int(slope_b * row + intercept_a)
            if value < 0 or value >= w:
                value = w - 1 if lost_side == w - 1 else 0
            e_side[row] = value
            repaired[row] = True

    def _rescan_above_up_corner(self, binary, h, w, thresh, up_y, up_x, side,
                                car_left, car_right, car_center, e_side):
        """状态4专用：上拐点行以上，用"环岛最长白列"重扫左右边界。
        环岛最长白列 = 原最长白列方法，仅搜索范围改变，且**排除上拐点列(up_x)**：
          右环岛：第(up_x-1)列 → 第0列（环岛侧屏幕边）
          左环岛：第(up_x+1)列 → 第187列（环岛侧屏幕边）
        区间内对每列从 row0 数连续白，取左右各一个最长白列；
        然后上拐点以上(row>=up_y)从各自最长白列向两侧搜白→黑跳变，
        就地覆盖 car_left/car_right/car_center 并置标记。
        环岛归线(_roundabout_return_line)在更高行（白列连续顶行以上）
        用固定边界值保持到顶，两者互补。"""
        if up_y <= 0:
            return
        if side == "right":
            col_lo, col_hi = 0, up_x - 1   # 排除上拐点列(up_x)
        else:
            col_lo, col_hi = up_x + 1, w - 1   # 排除上拐点列(up_x)
        if col_lo > col_hi:
            return
        # 记录到实例，供 UI 显示环岛最长白列
        self.roundabout_longest_thresh_row = up_y

        # 区间内每列从近车端(row0)向上连续数白
        white_count = [0] * w
        for col in range(col_lo, col_hi + 1):
            cnt = 0
            for row in range(h):
                if binary[row][col] > thresh:
                    cnt += 1
                else:
                    break
            white_count[col] = cnt

        # 左右各取一个最长白列：
        #  left_max 偏向大列号侧，right_max 偏向小列号侧（同原 _scan_edges）
        left_max_col, left_max_count = -1, -1
        right_max_col, right_max_count = -1, -1
        for col in range(col_hi, col_lo - 1, -1):   # 大列号优先
            if white_count[col] > left_max_count:
                left_max_count, left_max_col = white_count[col], col
        for col in range(col_lo, col_hi + 1):       # 小列号优先
            if white_count[col] > right_max_count:
                right_max_count, right_max_col = white_count[col], col
        if left_max_col < 0 or right_max_col < 0:
            return

        # 上拐点以上重搜左右边界
        for row in range(up_y, h):
            lv, rv = w - 1, 0
            for col in range(left_max_col, w - 1):
                if binary[row][col] > thresh and binary[row][col + 1] <= thresh:
                    lv = col
                    break
            for col in range(right_max_col, 0, -1):
                if binary[row][col] > thresh and binary[row][col - 1] <= thresh:
                    rv = col
                    break
            car_left[row] = lv
            car_right[row] = rv
            car_center[row] = (car_left[row] + car_right[row]) // 2
            # 同步环岛侧边界到 e_side，避免末尾回写用 raw 旧值覆盖重扫结果
            if side == "right":
                e_side[row] = rv
            else:
                e_side[row] = lv
        # 记录找到的左右最长白列列号及其白区顶行（连续白高度，供UI显示竖线范围）
        self.roundabout_longest_left_col = left_max_col
        self.roundabout_longest_right_col = right_max_col
        self.roundabout_longest_left_row = white_count[left_max_col]
        self.roundabout_longest_right_row = white_count[right_max_col]

    def _roundabout_return_line(self, binary, h, w, thresh, side,
                                car_left, car_right, car_center, e_side,
                                left_max_col, left_max_count,
                                right_max_col, right_max_count,
                                repaired):
        """环岛归线（状态4专用），分两阶段、帧级可来回切换（按是否有上拐点）。
        完整兜底策略：确保顶部(白区顶行以上)永远归线成一条固定边界，不残留普通扫线边界点。
        阶段一（有上拐点）：白列来源优先 = 环岛最长白列(roundabout_longest_*，原第二个最长白列)；
          若其无效(排除上拐点列后为空→-1)，回退普通最长白列(left_max_col/right_max_col)。
        阶段二（无上拐点）：白列来源 = 最原始的普通最长白列。
        两阶段共用同一套归线：在各自白列的白区顶行处取固定边界，从"白列连续顶行"以上保持到顶。
        固定边界取值：优先白区顶行处的"白黑跳变真实边界值"；若该行搜不到(整段白到屏幕边/无黑分隔)，
          用该侧白列列号本身兜底——保证始终有一条固定边界保持到顶。
        环岛侧列被改写时同步 e_side，避免末尾回写用 raw 旧值覆盖归线结果。
        """
        def white_height(col: int) -> int:
            cnt = 0
            for row in range(h):
                if binary[row][col] > thresh:
                    cnt += 1
                else:
                    break
            return cnt

        # 选定左右白列列号（阶段一优先环岛最长白列，无效回退普通最长白列）
        stage = 1 if self.corner_up_y > 0 else 2
        if stage == 1:
            L, R = self.roundabout_longest_left_col, self.roundabout_longest_right_col
            if L < 0 or R < 0:
                L, R = left_max_col, right_max_col   # 完整兜底：回退普通最长白列
        else:
            L, R = left_max_col, right_max_col
        if L < 0 or R < 0:
            self.roundabout_return_stage = 0
            return
        lh, rh = white_height(L), white_height(R)   # 各侧白列连续白高度 = 归线起始行

        def side_fixed(col: int, top: int, toward_big: bool) -> tuple[int, int]:
            """返回 (固定边界值, 起始行)。优先白区顶行白黑跳变真实边界，搜不到用白列列号兜底。"""
            if top >= 1:
                ref_row = top - 1
                if toward_big:  # 左边界：向大列号侧搜白→黑
                    for c in range(col, w - 1):
                        if binary[ref_row][c] > thresh and binary[ref_row][c + 1] <= thresh:
                            return c, top
                else:           # 右边界：向小列号侧搜白→黑
                    for c in range(col, 0, -1):
                        if binary[ref_row][c] > thresh and binary[ref_row][c - 1] <= thresh:
                            return c, top
            return col, top   # 兜底：用白列列号本身作为固定边界

        lv, lh_start = side_fixed(L, lh, toward_big=True)
        rv, rh_start = side_fixed(R, rh, toward_big=False)

        self.roundabout_return_stage = stage if (lv >= 0 or rv >= 0) else 0

        for row in range(h):
            left_written = right_written = False
            if lv >= 0 and row >= lh_start:
                car_left[row] = lv
                left_written = True
            if rv >= 0 and row >= rh_start:
                car_right[row] = rv
                right_written = True
            if left_written or right_written:
                if left_written:
                    repaired[row] = True
                if right_written:
                    repaired[row] = True
                # 环岛侧列被改写时同步 e_side，防止末尾回写用 raw 旧值覆盖归线结果
                if side == "right" and right_written:
                    e_side[row] = rv
                elif side == "left" and left_written:
                    e_side[row] = lv
                car_center[row] = (car_left[row] + car_right[row]) // 2

    def _check_state3_entry(self):
        """检测是否进入状态3（拉线入环）。
        A：已在状态3（延续锁存）。B：状态2 且 上拐点 < 58 行。"""
        cond_a = self.roundabout_state == 3
        cond_b = (self.roundabout_state == 2
                  and 0 < self.corner_up_y < 58)
        self.state3_cond_bits = "".join(
            c and "1" or "0" for c in (cond_a, cond_b))
        return cond_a or cond_b

    def _hd_state3(self, center, b, h, w, repaired, turn_points,
                   repair_target, repair_is_left, car_left, car_right):
        """状态3：拉线入环。
        补线目标 = 环岛对侧边界（右环岛补左边界、左环岛补右边界），右/左边界保持原始。
        方式：对侧边界第0行真实点(repair_target[0]) 与 上拐点(入弯拐点) 两点连直线。
        拐点在环岛侧边界 e_side 上找到；补线直接写入 repair_target（car_left/car_right）。"""
        # 有上拐点 → 对侧边界拉线（两点连线：对侧第0行真实点 + 上拐点）
        if self.corner_up_y > 0:
            self.last_corner_x = self.corner_up_x
            self.last_corner_y = self.corner_up_y
            base_x = repair_target[0]
            slope = ((self.corner_up_x - base_x) / self.corner_up_y
                     if self.corner_up_y else 0)
            intercept = base_x
            rep = self._repair_edge(
                repair_target, 0, self.corner_up_y, slope, intercept, w, repair_is_left)
            for r in range(self.corner_up_y):
                repaired[r] = repaired[r] or rep[r]
                center[r] = (car_left[r] + car_right[r]) // 2
            turn_points.append((self.corner_up_x, self.corner_up_y, "上拐点"))
            # 远端填充
            if self.corner_up_y > 25:
                fill_val = center[self.corner_up_y - 1]
                for i in range(self.corner_up_y, min(69, h)):
                    center[i] = fill_val
            else:
                for i in range(b, min(70, h)):
                    center[i] = w - 4
        # 没找到上拐点但有上次拐点 → 用上次拐点对侧拉线（状态3→4由主流程统一判断）
        elif self.corner_up_y == 0 and self.last_corner_y != 0:
            if self.roundabout_state == 3:
                base_x = repair_target[0]
                slope = ((self.last_corner_x - base_x) / self.last_corner_y
                         if self.last_corner_y else 0)
                intercept = base_x
                rep = self._repair_edge(
                    repair_target, 0, self.last_corner_y, slope, intercept, w, repair_is_left)
                for i in range(self.last_corner_y, min(69, h)):
                    center[i] = center[self.last_corner_y - 1]
                for r in range(min(self.last_corner_y, b, h)):
                    repaired[r] = repaired[r] or rep[r]
                    center[r] = (car_left[r] + car_right[r]) // 2

    def _hd_state5(self, e_side, center, opp_raw, opp_ok, opp_lost, opp_car,
                   h, w, turn_points):
        """状态5：拉线出环。

        出环拐点在状态4沿"找拐点那一侧"的原始边界（raw_left/raw_right）找到并
        写入 self.exit_corner_y/x。拉线：出环拐点 + 拐点**往下(近车端, row减小)**
        跳过 delta=0/丢线累积 3 个有效点，共 4 点拟合一条直线，把直线**往上(远车端)**
        延伸到顶部作为"新边界"，仅写入找拐点那一侧的真实工作边界
        opp_car（右环岛→car_left，左环岛→car_right）；拐点行及其以下保持原边界。
        raw_* 仅读不写，保持"原始边界"语义与方差统计干净。单侧补线。"""
        if self.exit_corner_y <= 0:
            # 本帧未找到出环拐点：不绘制、不拉线（避免残留旧点 / 左上角原点杂点）
            return
        ex = self.exit_corner_y
        turn_points.append((self.exit_corner_x, ex, "出环拐点"))

        # 出环拐点(本身) + 拐点**往下**累积 3 个有效点：跳过丢线行与 delta=0
        # (列号与前一有效点相同)的行。有效点取"找拐点那一侧"的原始边界 opp_raw。
        rows = [ex]
        prev_col = opp_raw[ex]
        down_r = ex - 1
        while down_r >= 0 and len(rows) < 4:
            if opp_ok[down_r] and opp_raw[down_r] != opp_lost:
                if opp_raw[down_r] != prev_col:  # 跳过 delta=0
                    rows.append(down_r)
                    prev_col = opp_raw[down_r]
            down_r -= 1
        if len(rows) < 4:
            # 有效点不足：不足一条有意义的直线，本帧不拉线（拐点已在上方显示）
            return

        fit = self._fit_edge_points(opp_raw, rows)
        if fit is None:
            return
        slope, intercept = fit  # x = slope*y + intercept

        # 斜率系数：像老代码(1.2提前量)一样乘到斜率上，并重算截距使直线仍过出环拐点
        # （绕拐点旋转方向）。|k|>1 → 补出的线更"斜/更弯"→ 打角更大/更早；
        # 0<k<1 → 更平直。k 恒为正，避免方向反转。默认 1.0 = 不改变。
        k = self.roundabout_exit_slope_coeff
        slope = slope * k
        intercept = self.exit_corner_x - slope * self.exit_corner_y

        # 把拟合直线往上(高于出环拐点的行)延伸到顶部作为新边界：
        # 出环拐点行及以下保持原边界，仅改找拐点那一侧，并同步重算该行中线。
        for r in range(ex + 1, h):
            val = int(round(slope * r + intercept))
            if val < 0:
                val = 0
            elif val >= w:
                val = w - 1
            opp_car[r] = val
            center[r] = (opp_car[r] + e_side[r]) // 2

    def _hd_state67(self, e_side, v_side, center, lost_side,
                    opp_raw, opp_ok, opp_lost, opp_car, opp_max,
                    h, w, repaired, turn_points):
        """状态6/7：直道拉线摆正 + 拉线直行。"""
        if self.roundabout_state == 7:
            self._hd_state7(e_side, v_side, lost_side, h, w, repaired, turn_points)
        else:
            self._hd_state6(e_side, center, lost_side,
                            opp_raw, opp_ok, opp_lost, opp_car, opp_max,
                            h, w, repaired)

    def _hd_state6(self, e_side, center, lost_side,
                   opp_raw, opp_ok, opp_lost, opp_car, opp_max,
                   h, w, repaired):
        """状态6：直道摆正。把"补线侧"边界重构为一条直道线（单侧）。
        以右环岛为例（补线侧=左边界）：用原始左边界的两端 —— 第0行左边界点 与
        行数最高(最大y)的有效左边界点 —— 连成一条直线，写入左边界 0~最高有效行。
        左环岛对称用右边界。环岛侧(对侧)保持原始。有效范围以补线侧自己的最长白列
        opp_max 为上限（不使用公共 min(left,right)）。"""
        # 状态6→7 判定所需量（基于环岛侧 e_side，不重构，保持原始）
        cnt = 0
        for i in range(min(opp_max, h)):
            if e_side[i] != lost_side:
                cnt += 1
        fangcha = self._calc_fangcha(e_side, 0, max(0, opp_max - 10)) if opp_max > 10 else 0
        # 找"行数最高的有效边界点"：倒序扫取最大 y，且限制在补线侧最长白列内、非丢线
        row_top = -1
        for i in range(min(opp_max, h) - 1, -1, -1):
            if opp_ok[i] == 1 and opp_raw[i] != opp_lost:
                row_top = i
                break
        # 两端点连线并写入补线侧（第0行点 + 行数最高有效点），0 ~ 最高有效行
        if row_top > 0:
            x0, y0 = opp_raw[0], 0
            x1, y1 = opp_raw[row_top], row_top
            slope = (x1 - x0) / (y1 - y0) if y1 != y0 else 0.0
            intercept = x0 - slope * y0
            for r in range(row_top + 1):
                opp_car[r] = int(round(slope * r + intercept))
                repaired[r] = True
                center[r] = (opp_car[r] + e_side[r]) // 2
        # 判断状态6→7（有效行够多且环岛侧边线方差小→已摆直即升7；否则留在6继续摆正）
        if opp_max > 10:
            if fangcha < 350 and cnt >= 15:
                self.roundabout_state = 7
            else:
                self.roundabout_state = 6

    def _hd_state7(self, e_side, v_side, lost_side, h, w, repaired, turn_points):
        """状态7：拉线直行。沿环岛侧原始边界(右环岛=raw_right)从顶部往下找"拉线拐点"
        （与状态1/2找上拐点同一逻辑 _find_roundabout_up_corner），取拐点往上(远车端)3个
        有效点拟合成直线，这条直线从 row0(近车端) 一直写到拐点，作为环岛侧新边界。"""
        # 沿环岛侧原始边界，从顶部往下找拉线拐点（与状态1/2找上拐点一致）
        corner_y, corner_x = self._find_roundabout_up_corner(e_side, v_side, h, w)
        # 退出到状态8：环岛侧有效行足够 且 行22边线有效 且 本帧拉线拐点已不存在
        near_valid = 0
        for i in range(min(50, h)):
            if e_side[i] != lost_side:
                near_valid += 1
        if near_valid > 40 and e_side[22] != lost_side and corner_y == 0:
            self.roundabout_state = 8
            return
        if corner_y > 0:
            # 取拐点往上(远车端, y更大) 3 个有效点，连同拐点共4点拟合直线 x=slope*y+intercept
            rows = [corner_y]
            up_r = corner_y + 1
            while up_r < h and len(rows) < 4:
                if v_side[up_r] and e_side[up_r] != lost_side:
                    if len(rows) == 1 or e_side[up_r] != e_side[rows[-1]]:  # 跳过 delta=0
                        rows.append(up_r)
                up_r += 1
            if len(rows) >= 2:
                fit = self._fit_edge_points(e_side, rows)
                if fit is not None:
                    slope, intercept = fit
                else:
                    slope, intercept = 0.0, float(e_side[corner_y])
                # 直线从 row0 写到拐点行(含)，一直延伸到近车端
                rep = self._repair_edge(e_side, 0, min(corner_y + 1, h),
                                        slope, intercept, w, lost_side == w - 1)
                for r in range(min(corner_y + 1, h)):
                    repaired[r] = repaired[r] or rep[r]
                turn_points.append((corner_x, corner_y, "拉线拐点"))
            self.last_corner_y = corner_y
        self.roundabout_state = 7

    # ===== 环岛算法结束 =====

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
        (car_left, car_right, car_center, car_left_ok, car_right_ok,
         valid_count, left_max_col, right_max_col,
         left_max_count, right_max_count) = \
            self._scan_edges(mcu_gray, h, w, threshold)

        # 保存搜线后的原始边界与中线（斜入交换/十字补线前），供UI"原始视图"显示对比。
        raw_left = list(car_left)
        raw_right = list(car_right)
        raw_center = list(car_center)
        raw_left_ok = list(car_left_ok)
        raw_right_ok = list(car_right_ok)

        # 3.5 斜入十字判型。
        # ===== 环岛处理提前（先于十字）：环岛激活时禁止找十字，底层不再跑十字检测/补线 =====
        roundabout_turn_points, roundabout_repaired_mcu, roundabout_active = \
            self._process_roundabout(
                car_left, car_right, car_center, car_left_ok, car_right_ok,
                mcu_gray, h, w, threshold, left_max_count, right_max_count,
                left_max_col, right_max_col,
                raw_left, raw_right, raw_left_ok, raw_right_ok)
        turn_points: list[tuple[int, int, str, str]] = []
        cross_active = False
        repaired_left_mcu = [False] * h
        repaired_right_mcu = [False] * h
        repaired_center_mcu = [False] * h
        diag_cross, diag_cross_zone = "", ""
        diag_corner_row = -1
        diag_cross_invalid = ""
        if roundabout_active:
            for row in range(h):
                if roundabout_repaired_mcu[row]:
                    repaired_left_mcu[row] = True
                    repaired_right_mcu[row] = True
                    repaired_center_mcu[row] = True
            for pt in roundabout_turn_points:
                turn_points.append((pt[0], display_top + pt[1], pt[2], "roundabout"))

        if not roundabout_active:
            diag_cross, diag_cross_zone = self._detect_diagonal_cross(
                car_left, car_right, car_center,
                car_left_ok, car_right_ok, h, w)

            # 4. 十字检测和补线。
            # 此处所有数组均为小车视角：row0=近车，left=小车左(数组大列号侧)、right=小车右(数组小列号侧)。
            # 斜入十字：先二次扫线找新上拐点 guai，再和原始十字拐点共用——
            # 受影响一侧的上拐点换成 guai，下拐点用边界尖点（方向突变点），
            # 其余拐点原样保留，一起显示、一起参与补线。
            # 先走通用差分配对（在斜入交换之前），保留原始十字拐点（含对侧左上/左下）。
            corner_groups = self._find_cross_turn_points(
                car_left, car_right, car_left_ok, car_right_ok, h, w)

            diag_corner_row = -1
            diag_cross_invalid = ""
            if diag_cross in ("left", "right"):
                diag_corner_row = self._find_diagonal_corner(
                    car_left, car_right, car_center,
                    car_left_ok, car_right_ok, h, diag_cross)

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
                            car_right, car_right_ok, guai, "max")
                    else:
                        down = self._find_sharp_corner(
                            car_left, car_left_ok, guai, "min")
                    if down < 0:
                        diag_cross_invalid = "未找到下拐点"
                    else:
                        # 尖度：右斜入看右边界、左斜入看左边界。
                        # 尖点上方 rows 行单调、下方 rows 行也单调（允许相等）：
                        # 右斜入为递减尖峰，左斜入为递增谷底。
                        edge = car_right if diag_cross == "right" else car_left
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
                                car_right[guai] if diag_cross == "right"
                                else car_left[guai])
                            col_down = (
                                car_right[down] if diag_cross == "right"
                                else car_left[down])
                            diff = abs(col_up - col_down)
                            if diff > self.diag_cross_corner_col_diff_max:
                                diag_cross_invalid = (
                                    f"列差{diff}>{self.diag_cross_corner_col_diff_max}")

            if diag_cross_invalid:
                # 回退普通十字：恢复交换前的边界/中线/ok，不再使用斜入拐点。
                car_left = list(raw_left)
                car_right = list(raw_right)
                car_center = list(raw_center)
                car_left_ok = list(raw_left_ok)
                car_right_ok = list(raw_right_ok)
                diag_corner_row = -1

            if diag_corner_row > 0:
                guai = diag_corner_row
                merged = []
                if diag_cross == "right":
                    # 右下拐点：在 [0, guai) 内找右边界尖点（列号先升后降的局部极大）。
                    right_down = self._find_sharp_corner(
                        car_right, car_right_ok, guai, "max")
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
                        car_left, car_left_ok, guai, "min")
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
            # UI直接显示MCU数组，拐点坐标和名称都不需要转换。
            for group_index, group in enumerate(corner_groups, start=1):
                ld, lu, rd, ru, ld_src, lu_src, rd_src, ru_src = group
                suffix = "" if len(corner_groups) == 1 else str(group_index)
                corner_specs = (
                    (ld, car_left, ("新左下" if ld_src == "diag" else "左下") + suffix, ld_src),
                    (lu, car_left, ("新左上" if lu_src == "diag" else "左上") + suffix, lu_src),
                    (rd, car_right, ("新右下" if rd_src == "diag" else "右下") + suffix, rd_src),
                    (ru, car_right, ("新右上" if ru_src == "diag" else "右上") + suffix, ru_src),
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
                        car_left, car_right, car_center,
                        car_left_ok, car_right_ok, group[:4], group[4:], h, w)
                else:
                    group_active, group_left, group_right, group_center = self._repair_cross(
                        car_left, car_right, car_center,
                        car_left_ok, car_right_ok, group[:4], group[4:], h, w)
                cross_active = cross_active or group_active
                for row in range(h):
                    repaired_left_mcu[row] |= group_left[row]
                    repaired_right_mcu[row] |= group_right[row]
                    repaired_center_mcu[row] |= group_center[row]

        # 计算左右各自的方差（供 UI 显示），范围到各自最长白列行数。
        # 用 raw_*（扫线后的原始边界，不含十字补线/环岛补线），反映真实断裂程度。
        # 数组大列号侧 = 小车左边 = raw_left → 屏幕左边 = UI左；数组小列号侧 = raw_right → 屏幕右边 = UI右。
        left_fangcha_disp = self._calc_fangcha(raw_left, 0, min(left_max_count, h))
        right_fangcha_disp = self._calc_fangcha(raw_right, 0, min(right_max_count, h))

        # 5. 普通弯道归线：十字帧保持十字补线结果，不执行普通归线。
        # Match MCU road classification: include cross repair, exclude
        # ordinary return-line repair, and fit only the common valid range.
        returned_left_mcu = [False] * h
        returned_right_mcu = [False] * h
        if not cross_active and not roundabout_active:
            returned_left_mcu = self._return_edge_after_cutoff(
                car_left, car_left_ok, w - 1, h)
            returned_right_mcu = self._return_edge_after_cutoff(
                car_right, car_right_ok, 0, h)

            # 左右边界独立归线；任意一侧改变后重新计算该行中线。
            for row in range(h):
                if returned_left_mcu[row] or returned_right_mcu[row]:
                    car_center[row] = (car_left[row] + car_right[row]) // 2

        # 归线行的中线由左右边界共同计算，因此UI同时显示这两条边界。
        # 这里只调整可见性，不改变左右边界独立判断、独立归线的计算逻辑。
        returned_row_mcu = [
            returned_left_mcu[row] or returned_right_mcu[row]
            for row in range(h)
        ]

        # 结果直接按MCU数组顺序交给UI，不做翻转或左右交换。
        local_left = car_left
        local_right = car_right
        local_center = car_center
        local_repaired_left = repaired_left_mcu
        local_repaired_right = repaired_right_mcu
        local_repaired_center = repaired_center_mcu

        # 6. 丢线判断
        line_valid = valid_count >= h // 4

        # 7. 偏差计算（单行，与 MCU g_aim_row 一致）
        aim_row = params.aim_row if hasattr(params, 'aim_row') else 35
        dev_row = max(0, min(h - 1, aim_row - 1))   # 1-based → 下标
        if line_valid:
            deviation = w // 2 - car_center[dev_row]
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
            longest_white_left_col=left_max_col,
            longest_white_right_col=right_max_col,
            roundabout_longest_left_col=self.roundabout_longest_left_col,
            roundabout_longest_right_col=self.roundabout_longest_right_col,
            roundabout_longest_thresh_row=self.roundabout_longest_thresh_row,
            roundabout_longest_left_row=self.roundabout_longest_left_row,
            roundabout_longest_right_row=self.roundabout_longest_right_row,
            cross_turn_points=turn_points,
            diag_cross=diag_cross,
            diag_corner_row=diag_corner_row,
            diag_cross_zone=diag_cross_zone,
            diag_cross_invalid=diag_cross_invalid,
            # ===== 环岛返回字段 =====
            roundabout_state=self.roundabout_state,
            roundabout_side=self.roundabout_side,
            roundabout_active=roundabout_active,
            roundabout_turn_points=roundabout_turn_points,
            roundabout_repaired=[False] * display_top + roundabout_repaired_mcu,
            state3_cond_bits=getattr(self, "state3_cond_bits", "00000"),
            # ===== 环岛返回字段结束 =====
            left_fangcha=left_fangcha_disp,
            right_fangcha=right_fangcha_disp,
            left_lost_rows=getattr(self, "_left_lost_rows", 0),
            right_lost_rows=getattr(self, "_right_lost_rows", 0),
            roundabout_return_stage=getattr(self, "roundabout_return_stage", 0),
        )
