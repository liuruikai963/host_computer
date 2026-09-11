r"""Parser for the MCU SD profile snapshot text protocol (v2.1).

v2 相对 v1 的变更（见 `D:\MRS\project\summer\三轮\上位机通讯协议与SD接收.md`）：
- 删除内轮反转限幅 `inner_min_speed`；
- 删除各 PD 组废弃的 `*_alpha`（straight/short/curve/brake/s_curve/long）；
- 新增左右速度 PI 参数：left/right_speed_{kp,ki,max_iout,max_out}；
- 新增起步速度 PI 参数：launch_speed_{kp,ki,max_iout,max_out}；
- 新增强制弯道专属巡航速度：force_curve_cruise；
- 槽位标签保持 MCU 发送值 `reverse data`（Stable/Fast/Reverse/Other），与 MCU `my_menu_demo.c` 一致。
当前字段数量 59。
"""
from __future__ import annotations

from dataclasses import dataclass, field


PROFILE_FIELDS: tuple[tuple[str, str, type], ...] = (
    ("straight_cruise", "直道巡航速度", int),
    ("curve_cruise", "弯道巡航速度", int),
    ("short_cruise", "小减速巡航速度", int),
    ("brake_cruise", "大减速巡航速度", int),
    ("aim_row", "偏差计算行", int),
    ("steer_deadzone", "转向死区", int),
    ("auto_run_timeout", "自动巡线超时(s)", int),
    ("gyro_kd", "Z轴角速度阻尼", int),
    ("track_threshold", "出线检测灰度阈值", int),
    ("otsu_min", "大津法下限", int),
    ("otsu_max", "大津法上限", int),
    ("dev_lpf_alpha", "偏差低通滤波系数", float),
    ("curve_row_threshold", "弯道判定行阈值", int),
    ("short_row_threshold", "减速区判定行阈值", int),
    ("straight_kp", "直道 Kp", float),
    ("straight_kd", "直道 Kd", float),
    ("straight_max_out", "直道最大输出", float),
    ("short_kp", "小减速 Kp", float),
    ("short_kd", "小减速 Kd", float),
    ("short_max_out", "小减速最大输出", float),
    ("curve_kp", "弯道 Kp", float),
    ("curve_kd", "弯道 Kd", float),
    ("curve_max_out", "弯道最大输出", float),
    ("brake_kp", "大减速 Kp", float),
    ("brake_kd", "大减速 Kd", float),
    ("brake_max_out", "大减速最大输出", float),
    ("s_curve_cruise", "S弯巡航速度", int),
    ("s_curve_kp", "S弯 Kp", float),
    ("s_curve_kd", "S弯 Kd", float),
    ("s_curve_max_out", "S弯最大输出", float),
    ("long_straight_cruise", "长直道巡航速度", int),
    ("long_kp", "长直道 Kp", float),
    ("long_kd", "长直道 Kd", float),
    ("long_max_out", "长直道最大输出", float),
    ("launch_speed", "起步加速速度", int),
    ("launch_seconds", "起步加速时长(s)", float),
    ("left_speed_kp", "左轮速度 Kp", float),
    ("left_speed_ki", "左轮速度 Ki", float),
    ("left_speed_max_iout", "左轮最大积分", float),
    ("left_speed_max_out", "左轮最大输出", float),
    ("right_speed_kp", "右轮速度 Kp", float),
    ("right_speed_ki", "右轮速度 Ki", float),
    ("right_speed_max_iout", "右轮最大积分", float),
    ("right_speed_max_out", "右轮最大输出", float),
    ("launch_speed_kp", "起步速度 Kp", float),
    ("launch_speed_ki", "起步速度 Ki", float),
    ("launch_speed_max_iout", "起步速度最大积分", float),
    ("launch_speed_max_out", "起步速度最大输出", float),
    ("no_s_start", "S弯窗口开始(s)", float),
    ("no_s_end", "S弯窗口结束(s)", float),
    ("force_curve_start", "强制弯道开始(s)", float),
    ("force_curve_end", "强制弯道结束(s)", float),
    ("force_curve_cruise", "强制弯道巡航速度", int),
    ("roundabout_cruise", "环岛巡航速度", int),
    ("roundabout_kp", "环岛转向 Kp", float),
    ("roundabout_kd", "环岛转向 Kd", float),
    ("roundabout_max_out", "环岛转向最大输出", float),
    ("roundabout_speed_kp", "环岛速度 Kp", float),
    ("roundabout_speed_ki", "环岛速度 Ki", float),
    ("roundabout_speed_max_iout", "环岛速度最大积分", float),
    ("roundabout_speed_max_out", "环岛速度最大输出", float),
)
FIELD_TYPES = {key: value_type for key, _title, value_type in PROFILE_FIELDS}
SLOT_LABELS = ("stable data", "fast data", "reverse data", "other data")


@dataclass(frozen=True)
class ProfilePacket:
    label: str
    values: dict[str, int | float] = field(default_factory=dict)
    no_data: bool = False
    errors: tuple[str, ...] = ()


class ProfileStreamParser:
    """Line-buffered parser; emits only complete END-delimited packets."""

    def __init__(self) -> None:
        self._text_buffer = ""
        self._label: str | None = None
        self._raw_values: dict[str, str] = {}

    def feed(self, data: bytes) -> list[ProfilePacket]:
        self._text_buffer += data.decode("ascii", errors="replace")
        packets: list[ProfilePacket] = []
        while "\n" in self._text_buffer:
            line, self._text_buffer = self._text_buffer.split("\n", 1)
            packet = self._consume_line(line.rstrip("\r"))
            if packet is not None:
                packets.append(packet)
        return packets

    def _consume_line(self, line: str) -> ProfilePacket | None:
        if line.startswith("===PROFILE:"):
            self._label = None
            self._raw_values = {}
            if line.endswith(":NO DATA==="):
                label = line[len("===PROFILE:"):-len(":NO DATA===")]
                return ProfilePacket(label=label, no_data=True)
            if line.endswith("==="):
                self._label = line[len("===PROFILE:"):-len("===")]
            return None

        if line == "===END===":
            if self._label is None:
                return None
            packet = self._build_packet(self._label, self._raw_values)
            self._label = None
            self._raw_values = {}
            return packet

        if self._label is not None and "=" in line:
            key, value = line.split("=", 1)
            self._raw_values[key.strip()] = value.strip()
        return None

    @staticmethod
    def _build_packet(label: str, raw_values: dict[str, str]) -> ProfilePacket:
        values: dict[str, int | float] = {}
        errors: list[str] = []
        for key, raw in raw_values.items():
            value_type = FIELD_TYPES.get(key)
            if value_type is None:
                errors.append(f"未知字段: {key}")
                continue
            try:
                values[key] = value_type(raw)
            except ValueError:
                errors.append(f"字段格式错误: {key}={raw}")
        missing = [key for key in FIELD_TYPES if key not in values]
        if missing:
            errors.append(f"缺少 {len(missing)} 个字段")
        return ProfilePacket(label=label, values=values, errors=tuple(errors))