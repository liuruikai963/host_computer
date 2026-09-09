from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from image_io import GrayImage


@dataclass
class AlgorithmParams:
    image_width: int = 188
    image_height: int = 120
    otsu_block_count: int = 3
    edge_search_win: int = 15
    center_smooth_win: int = 3
    outlier_thresh: int = 5
    forward_weight_near: float = 0.6
    near_rows: int = 40
    aim_row: int = 35      # 偏差计算行（1-based，与 MCU g_mc_aim_row 一致）
    line_valid_min_width: int = 10
    white_is_road: bool = True


@dataclass
class LineFitResult:
    width: int
    height: int
    left_edge: list[int]
    right_edge: list[int]
    center_line: list[int]
    deviation: int
    line_valid: bool
    thresholds: list[int] = field(default_factory=list)
    valid_rows: int = 0
    center_visible_start: int = 0
    left_edge_visible: list[bool] = field(default_factory=list)
    right_edge_visible: list[bool] = field(default_factory=list)
    scene_name: str = "normal"
    target_column: int = -1
    target_row: int = -1
    cross_repaired_left: list[bool] = field(default_factory=list)
    cross_repaired_right: list[bool] = field(default_factory=list)
    cross_repaired_center: list[bool] = field(default_factory=list)
    cross_active: bool = False
    left_edge_raw: list[int] = field(default_factory=list)    # 十字补线/归线前的原始左边界（供"原始视图"）
    right_edge_raw: list[int] = field(default_factory=list)  # 原始右边界
    center_line_raw: list[int] = field(default_factory=list) # 原始中线
    longest_white_left_col: int = -1
    longest_white_right_col: int = -1
    cross_turn_points: list[tuple[int, int, str]] = field(default_factory=list)
    diag_cross: str = ""  # 斜入十字判型："left"=左斜入 / "right"=右斜入 / ""=无
    diag_corner_row: int = -1  # 斜入二次扫线找到的新上拐点行号；-1=未判定/未找到
    diag_cross_zone: str = ""  # 斜入判型触发半场："near"=近半场 / "far"=远半场 / ""=无
    diag_cross_invalid: str = ""  # 斜入无效原因（如"列差58>40"）；""=有效
    # ===== 环岛字段开始 =====
    roundabout_state: int = 0          # 环岛状态机 0~8
    roundabout_side: str = ""          # "left"/"right"/""
    roundabout_active: bool = False    # 环岛是否激活（状态1~7）
    roundabout_turn_points: list[tuple[int, int, str]] = field(default_factory=list)
    roundabout_repaired: list[bool] = field(default_factory=list)  # 环岛补线区域标记
    state3_cond_bits: str = ""         # 状态3进入条件AB满足位："1"=满足（如"11"）
    # ===== 环岛字段结束 =====
    left_fangcha: int = 0              # car_left 方差（前50行）
    right_fangcha: int = 0             # car_right 方差（前50行）
    left_lost_rows: int = 0            # car_left 底部连续丢线行数
    right_lost_rows: int = 0           # car_right 底部连续丢线行数
    roundabout_longest_left_col: int = -1  # 状态4环岛最长白列(左/大列号侧)；-1=未出现
    roundabout_longest_right_col: int = -1 # 状态4环岛最长白列(右/小列号侧)；-1=未出现
    roundabout_longest_thresh_row: int = -1  # 环岛最长白列生效的上拐点行；-1=未出现
    roundabout_longest_left_row: int = -1    # 环岛最长白列白区顶行(连续白高度)，竖线显示到该行
    roundabout_longest_right_row: int = -1
    roundabout_return_stage: int = 0  # 环岛归线当前阶段：1=阶段一(有上拐点)/2=阶段二(无上拐点)/0=无


class LineAlgorithm(Protocol):
    name: str

    def process(self, gray: GrayImage, params: AlgorithmParams) -> LineFitResult:
        """Return lane edges, center line and deviation for one grayscale frame."""
