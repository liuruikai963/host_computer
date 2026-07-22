"""
mycar_algorithm.py

精简版寻线算法 —— 与 MCU Motion Control.c 简化版逻辑一致。
  - 全局 Otsu 二值化
  - 3×3 均值滤波
  - 从中心向两侧寻线（找白→黑跳变）
  - 中线 = (左 + 右) / 2
  - 底部 40 行平均偏差
"""

from __future__ import annotations

from algorithm_interface import AlgorithmParams, LineFitResult
from image_io import GrayImage


class MyCarLineFitAlgorithm:
    """纯软件实现版，与 MCU 简化算法逻辑对齐。"""

    name = "mycar"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        pass

    # ─── 3×3 均值滤波 ────────────────────────────────────────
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

    # ─── 左右寻线 ─────────────────────────────────────────────
    @staticmethod
    def _scan_edges(binary: list[list[int]], h: int, w: int, thresh: int):
        mid = w // 2
        left_edge = [0] * h
        right_edge = [0] * h
        center_line = [0] * h
        valid_count = 0

        for row in range(h):
            left = 0
            right = w - 1
            found_left = False
            found_right = False

            # 向左找白→黑跳变
            for col in range(mid, 0, -1):
                if binary[row][col] > thresh and binary[row][col - 1] <= thresh:
                    left = col
                    found_left = True
                    break

            # 向右找黑→白跳变
            for col in range(mid, w - 1):
                if binary[row][col] > thresh and binary[row][col + 1] <= thresh:
                    right = col
                    found_right = True
                    break

            if found_left and found_right and right > left:
                left_edge[row] = left
                right_edge[row] = right
                center_line[row] = (left + right) // 2
                valid_count += 1
            elif row > 0:
                left_edge[row] = left_edge[row - 1]
                right_edge[row] = right_edge[row - 1]
                center_line[row] = center_line[row - 1]
            else:
                left_edge[row] = mid
                right_edge[row] = mid
                center_line[row] = mid

        return left_edge, right_edge, center_line, valid_count

    # ─── 主处理入口 ───────────────────────────────────────────
    def process(self, gray: GrayImage, params: AlgorithmParams) -> LineFitResult:
        h = len(gray)
        w = len(gray[0]) if h else 0

        # 1. 均值滤波
        filtered = self._mean_filter(gray, h, w)

        # 2. Otsu 阈值
        threshold = self._otsu_threshold(filtered, h, w)

        # 3. 左右寻线
        left_edge, right_edge, center_line, valid_count = self._scan_edges(filtered, h, w, threshold)

        # 4. 丢线判断
        line_valid = valid_count >= h // 4

        # 5. 偏差计算（底部 near_rows 行）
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
            center_visible_start=0,       # 全部行都绘制中线（与 MCU 行为一致）
            left_edge_visible=[True] * h,
            right_edge_visible=[True] * h,
            scene_name="normal",
            target_column=-1,
            target_row=-1,
        )
