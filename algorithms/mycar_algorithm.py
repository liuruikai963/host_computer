"""
mycar_algorithm.py

最长白列搜线法 + 十字路口拐点检测补线 —— 与 MCU 逻辑一致。
  - 全局 Otsu 二值化 + 3x3 均值滤波
  - 最长白列确定赛道底部范围
  - 逐行用「白→黑跳变」找左右边界
  - SceneOptimizer：差分法检测四个拐点 → 最小二乘拟合 → 补线
  - 中线 = (左 + 右) / 2
  - 底部 near_rows 行平均偏差
"""

from __future__ import annotations

from algorithm_interface import AlgorithmParams, LineFitResult
from image_io import GrayImage


class SceneOptimizer:
    """场景优化器 —— 与 MCU Scene_optimization_algorithm.c 逻辑一致

    三段式架构：拐点检测 → 十字条件判定 → 最小二乘拟合补线
    """

    def __init__(self) -> None:
        self.sc_guai: int = 0       # 弯道标志：1=弯道，禁止十字补线
        self.sc_abu: int = 0        # 二次扫线辅助触发标志（预留）

    # ─── 最小二乘拟合直线 x = B*y + A ──────────────────
    @staticmethod
    def _regression_4pts(pts: list[tuple[float, float]]):
        """4点最小二乘拟合 x = B*y + A，返回 (B, A)"""
        n = 4
        sy = sum(p[1] for p in pts)
        sx = sum(p[0] for p in pts)
        syy = sum(p[1] * p[1] for p in pts)
        syx = sum(p[1] * p[0] for p in pts)
        d = n * syy - sy * sy
        if abs(d) < 0.01:
            return 0.0, 0.0
        k = (n * syx - sy * sx) / d       # 斜率 B
        b = (sx - k * sy) / n             # 截距 A
        return k, b

    @staticmethod
    def _find_missing_pair(valid: list[int]) -> tuple[int, int] | None:
        """Return (upper, lower) around the longest real-edge gap."""
        row = 1
        best: tuple[int, int] | None = None
        while row < len(valid) - 1:
            if valid[row]:
                row += 1
                continue
            start = row
            while row < len(valid) and not valid[row]:
                row += 1
            if start > 0 and row < len(valid) and row - start >= 4:
                pair = (start - 1, row)
                if best is None or pair[1] - pair[0] > best[1] - best[0]:
                    best = pair
        return best

    # ─── 拐点检测：差分法找四个拐点 ──────────────────
    @staticmethod
    def _find_cross_turn_points(
        left_edge, right_edge,
        left_ok, right_ok,
        h: int, w: int,
    ) -> tuple[int, int, int, int, int, int, int, int]:
        """返回 (lefty0, lefty1, righty0, righty1, l_down_flg, l_up_flg, r_down_flg, r_up_flg)

        拐点定义：
          lefty[0]  = 左下拐点y（近处，左边界向右突变）
          lefty[1]  = 左上拐点y（远处，左边界向左突变）
          righty[0] = 右下拐点y（近处，右边界向左突变）
          righty[1] = 右上拐点y（远处，右边界向右突变）
        """
        lefty = [0, 0]
        righty = [0, 0]
        l_down_f = r_down_f = l_up_f = r_up_f = 0

        left_pair = SceneOptimizer._find_missing_pair(left_ok)
        right_pair = SceneOptimizer._find_missing_pair(right_ok)
        if left_pair is not None:
            lefty[1], lefty[0] = left_pair
            l_down_f = l_up_f = 1
        if right_pair is not None:
            righty[1], righty[0] = right_pair
            r_down_f = r_up_f = 1

        # ── 左下拐点 ──
        if not l_down_f and left_ok[h - 1] and left_ok[h - 2] and left_ok[h - 4]:
            for i in range(1, h - 2):
                if (abs(left_edge[i] - left_edge[i - 1]) < 5
                 and abs(left_edge[i + 1] - left_edge[i]) < 5
                 and (left_edge[i + 2] - left_edge[i + 1]) > 3
                 and left_edge[i + 1] < w - 8
                 and i + 1 >= h // 3):
                    lefty[0] = i + 1
                    l_down_f = 1
                    break

        # ── 右下拐点 ──
        if not r_down_f and right_ok[h - 1] and right_ok[h - 2] and right_ok[h - 4]:
            for i in range(1, h - 2):
                if (abs(right_edge[i] - right_edge[i - 1]) < 5
                 and abs(right_edge[i + 1] - right_edge[i]) < 5
                 and (right_edge[i + 2] - right_edge[i + 1]) < -3
                 and right_edge[i + 1] > 2
                 and i + 1 >= h // 3):
                    righty[0] = i + 1
                    r_down_f = 1
                    break

        # ── 左上拐点 ──
        for i in range(1, h - 2):
            if l_up_f:
                break
            if (left_edge[i] - left_edge[i - 1] < -3
             and abs(left_edge[i + 1] - left_edge[i]) < 4
             and abs(left_edge[i + 2] - left_edge[i + 1]) < 4
             and left_edge[i] < w - 7
             and (not l_down_f or i < lefty[0])):
                lefty[1] = i
                l_up_f = 1
                break

        # ── 右上拐点 ──
        for i in range(1, h - 2):
            if r_up_f:
                break
            if (right_edge[i] - right_edge[i - 1] > 3
             and abs(right_edge[i + 1] - right_edge[i]) < 4
             and abs(right_edge[i + 2] - right_edge[i + 1]) < 4
             and right_edge[i] > 2
             and (not r_down_f or i < righty[0])):
                righty[1] = i
                r_up_f = 1
                break

        return lefty[0], lefty[1], righty[0], righty[1], l_down_f, l_up_f, r_down_f, r_up_f

    # ─── 补线执行 ──────────────────────────────────
    @staticmethod
    def _run_fill(
        type_val: int, startline: int, endline: int,
        param_b: float, param_a: float,
        left_edge, right_edge, center_line,
        h: int, w: int,
    ) -> tuple[list[bool], list[bool], list[bool]]:
        """执行补线，返回被修改的行标记列表"""
        max_col = w - 1
        repaired_l = [False] * h
        repaired_r = [False] * h
        repaired_c = [False] * h

        for i in range(startline, min(endline, h)):
            if type_val == 1:
                # 左边界补线
                val = int(param_b * i + param_a + 0.5)
                left_edge[i] = max_col if val < 0 or val > max_col else val
                repaired_l[i] = True
            elif type_val == 2:
                # 右边界补线
                val = int(param_b * i + param_a + 0.5)
                right_edge[i] = 0 if val < 0 or val > max_col else val
                repaired_r[i] = True
            else:
                # 中线补线 = (左 + 右) / 2
                val = (left_edge[i] + right_edge[i]) // 2
                if val < 0:
                    val = 0
                elif val > max_col:
                    val = max_col
                center_line[i] = val
                repaired_c[i] = True

        return repaired_l, repaired_r, repaired_c

    # ─── 十字补线主入口 ──────────────────────────────
    def repair(
        self,
        left_edge: list[int],
        right_edge: list[int],
        center_line: list[int],
        left_ok: list[int],
        right_ok: list[int],
        h: int, w: int,
    ) -> tuple[list[bool], list[bool], list[bool], bool]:
        """执行十字补线，返回 (repaired_left, repaired_right, repaired_center, cross_active)

        与 MCU Scene_CrossLineRepair 逻辑一致：
          1. 调用 _find_cross_turn_points 检测四个拐点
          2. 计算最大连续丢线行数 sc_a
          3. 判定触发条件 (sc_a>=4 且成对拐点) 或 sc_abu>=3
          4. 拟合 + 补线
        """
        h_sz = h
        repaired_l = [False] * h_sz
        repaired_r = [False] * h_sz
        repaired_c = [False] * h_sz

        # 第一步：拐点检测
        ly0, ly1, ry0, ry1, ldf, luf, rdf, ruf = self._find_cross_turn_points(
            left_edge, right_edge, left_ok, right_ok, h, w
        )

        # 第二步：计算最大连续丢线行数 sc_a
        sc_a = 0
        current_lost = 0
        for i in range(h):
            if not left_ok[i] and not right_ok[i]:
                current_lost += 1
                sc_a = max(sc_a, current_lost)
            else:
                current_lost = 0

        # 第三步：触发条件判定
        trigger = (
            (sc_a >= 4 and ldf and luf and rdf and ruf
             and ly1 < ly0 and ry1 < ry0
             and abs(ly1 - ry1) <= 16 and abs(ly0 - ry0) <= 16)
            or self.sc_abu >= 3
        )
        if not trigger:
            return repaired_l, repaired_r, repaired_c, False

        cross_active = False

        # 第四步：左边界拟合与补线
        if ly1 >= 2 and ly0 <= h - 3 and ly1 < ly0 and not self.sc_guai:
            pts = [
                (left_edge[ly1 - 2], ly1 - 2),
                (left_edge[ly1], ly1),
                (left_edge[ly0], ly0),
                (left_edge[ly0 + 2], ly0 + 2),
            ]
            k, a = self._regression_4pts(pts)
            rl, _, _ = self._run_fill(
                1, ly1, ly0, k, a, left_edge, right_edge, center_line, h, w
            )
            for i in range(h_sz):
                repaired_l[i] = repaired_l[i] or rl[i]
            cross_active = True

        # 第五步：右边界拟合与补线
        if ry1 >= 2 and ry0 <= h - 3 and ry1 < ry0 and not self.sc_guai:
            pts = [
                (right_edge[ry1 - 2], ry1 - 2),
                (right_edge[ry1], ry1),
                (right_edge[ry0], ry0),
                (right_edge[ry0 + 2], ry0 + 2),
            ]
            k, a = self._regression_4pts(pts)
            _, rr, _ = self._run_fill(
                2, ry1, ry0, k, a, left_edge, right_edge, center_line, h, w
            )
            for i in range(h_sz):
                repaired_r[i] = repaired_r[i] or rr[i]
            cross_active = True

        # 第六步：使用十字下方的真实车道中点独立拟合直行中线
        if cross_active and not self.sc_guai:
            start = min(ly1, ry1)
            end = max(ly0, ry0)
            rows = [
                row for row in range(end, h)
                if left_ok[row] and right_ok[row]
                and right_edge[row] - left_edge[row] < w * 3 // 4
            ]
            if len(rows) >= 6:
                ys = [float(row) for row in rows]
                xs = [(left_edge[row] + right_edge[row]) * 0.5 for row in rows]
                n = len(rows)
                sy = sum(ys); sx = sum(xs)
                syy = sum(y * y for y in ys)
                syx = sum(y * x for y, x in zip(ys, xs))
                d = n * syy - sy * sy
                if abs(d) >= 0.01:
                    k = (n * syx - sy * sx) / d
                    a = (sx - k * sy) / n
                    for row in range(start, end):
                        center_line[row] = max(0, min(w - 1, int(k * row + a)))
                        repaired_c[row] = True
            if not any(repaired_c):
                _, _, repaired_c = self._run_fill(
                    0, start, end, 0, 0, left_edge, right_edge, center_line, h, w
                )

        return repaired_l, repaired_r, repaired_c, True


class MyCarLineFitAlgorithm:
    """纯软件实现版，与 MCU 简化算法逻辑对齐。"""

    name = "MyCar算法"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._scene_opt = SceneOptimizer()

    # ─── 3x3 均值滤波 ────────────────────────────────────────
    @staticmethod
    def _mean_filter(src: GrayImage, h: int, w: int) -> list[list[int]]:
        out: list[list[int]] = [[0] * w for _ in range(h)]
        for row in range(h):
            for col in range(w):
                if row == 0 or row == h - 1 or col == 0 or col == w - 1:
                    out[row][col] = src[row][col]
                else:
                    s = (src[row - 1][col - 1] + src[row - 1][col] + src[row - 1][col + 1] +
                         src[row][col - 1]     + src[row][col]     + src[row][col + 1] +
                         src[row + 1][col - 1] + src[row + 1][col] + src[row + 1][col + 1])
                    out[row][col] = s // 9
        return out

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
        """最长白列搜线法（与 MCU 逻辑一致）

        第一步：每列从底部向上数连续白点
        第二步：找左右最长白列（确定赛道在底部的左右范围）
        第三步：逐行用「白→黑跳变」在最长白列范围内找边界
        """
        mid = w // 2

        # 第一步：每列从底部向上数连续白点
        col_white_count = [0] * w
        for col in range(w):
            cnt = 0
            for row in range(h - 1, -1, -1):
                if binary[row][col] > thresh:
                    cnt += 1
                else:
                    break
            col_white_count[col] = cnt

        # 第二步：左最长白列（左→右）、右最长白列（右→左）
        left_max_count = 0
        left_max_col = mid
        for col in range(w):
            if col_white_count[col] > left_max_count:
                left_max_count = col_white_count[col]
                left_max_col = col

        right_max_count = 0
        right_max_col = mid
        for col in range(w - 1, -1, -1):
            if col_white_count[col] > right_max_count:
                right_max_count = col_white_count[col]
                right_max_col = col

        # 第三步：逐行找左右边界
        left_edge = [0] * h
        right_edge = [0] * h
        center_line = [0] * h
        left_ok = [0] * h
        right_ok = [0] * h
        valid_count = 0

        for row in range(h):
            left = 0
            right = w - 1
            found_left = False
            found_right = False
            boundary_left = 0
            boundary_right = 0

            # 左边界：从 left_max_col 向左找「白→黑」跳变
            for col in range(left_max_col, 0, -1):
                if binary[row][col] > thresh and binary[row][col - 1] <= thresh:
                    left = col
                    found_left = True
                    boundary_left = 1
                    break
            if not found_left:
                # 没有真实跳变时以屏幕左侧兜底，但边界标志仍保持丢线。
                left = 0
                found_left = True

            # 右边界：从 right_max_col 向右找「白→黑」跳变
            for col in range(right_max_col, w - 1):
                if binary[row][col] > thresh and binary[row][col + 1] <= thresh:
                    right = col
                    found_right = True
                    boundary_right = 1
                    break
            if not found_right:
                # 没有真实跳变时以屏幕右侧兜底，但边界标志仍保持丢线。
                right = w - 1
                found_right = True

            if found_left and found_right and right > left:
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
                valid_count, left_max_col, right_max_col)

    # ─── 主处理入口 ───────────────────────────────────────────
    def process(self, gray: GrayImage, params: AlgorithmParams) -> LineFitResult:
        h = len(gray)
        w = len(gray[0]) if h else 0

        # 1. 均值滤波
        filtered = self._mean_filter(gray, h, w)

        # 2. Otsu 阈值
        threshold = self._otsu_threshold(filtered, h, w)

        # 3. 左右寻线
        (left_edge, right_edge, center_line, left_ok, right_ok,
         valid_count, left_max_col, right_max_col) = \
            self._scan_edges(filtered, h, w, threshold)

        # 4. 十字路口检测与补线
        cross_l_bool, cross_r_bool, cross_c_bool, cross_active = \
            self._scene_opt.repair(
                left_edge, right_edge, center_line,
                left_ok, right_ok, h, w,
            )

        # 5. 丢线判断
        line_valid = valid_count >= h // 4

        # 6. 偏差计算（底部 near_rows 行）
        near_rows = params.near_rows if hasattr(params, 'near_rows') else 40
        near_start = h - near_rows
        if near_start < 0:
            near_start = 0
        if line_valid and near_start < h:
            avg_center = sum(center_line[near_start:]) // (h - near_start)
            deviation = w // 2 - avg_center
        else:
            deviation = 0

        return LineFitResult(
            width=w,
            height=h,
            left_edge=left_edge,
            right_edge=right_edge,
            center_line=center_line,
            deviation=deviation,
            line_valid=line_valid,
            thresholds=[threshold],
            valid_rows=valid_count,
            center_visible_start=0,
            left_edge_visible=[True] * h,
            right_edge_visible=[True] * h,
            scene_name="crossroad" if cross_active else "normal",
            target_column=-1,
            target_row=-1,
            cross_repaired_left=cross_l_bool,
            cross_repaired_right=cross_r_bool,
            cross_repaired_center=cross_c_bool,
            cross_active=cross_active,
            longest_white_left_col=left_max_col,
            longest_white_right_col=right_max_col,
        )
