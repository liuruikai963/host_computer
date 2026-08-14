"""Parser for the MCU SD profile snapshot text protocol (v1)."""
from __future__ import annotations

from dataclasses import dataclass, field


PROFILE_FIELDS: tuple[tuple[str, str, type], ...] = (
    ("straight_cruise", "直道巡航速度", int),
    ("short_cruise", "短直道巡航速度", int),
    ("curve_cruise", "弯道巡航速度", int),
    ("aim_row", "目标行", int),
    ("steer_deadzone", "转向死区", int),
    ("auto_run_timeout", "自动运行超时(s)", int),
    ("gyro_kd", "陀螺仪 Kd", int),
    ("inner_min_speed", "内侧轮最低速度", int),
    ("track_threshold", "出线灰度阈值", int),
    ("dev_lpf_alpha", "偏差 Alpha", float),
    ("curve_row_threshold", "弯道交点行", int),
    ("short_row_threshold", "短直道交点行", int),
    ("straight_kp", "直道 Kp", float),
    ("straight_kd", "直道 Kd", float),
    ("straight_alpha", "直道 Alpha", float),
    ("straight_max_out", "直道最大输出", float),
    ("short_kp", "短直道 Kp", float),
    ("short_kd", "短直道 Kd", float),
    ("short_alpha", "短直道 Alpha", float),
    ("short_max_out", "短直道最大输出", float),
    ("curve_kp", "弯道 Kp", float),
    ("curve_kd", "弯道 Kd", float),
    ("curve_alpha", "弯道 Alpha", float),
    ("curve_max_out", "弯道最大输出", float),
    ("brake_cruise", "大减速巡航速度", int),
    ("brake_kp", "大减速 Kp", float),
    ("brake_kd", "大减速 Kd", float),
    ("brake_alpha", "大减速 Alpha", float),
    ("brake_max_out", "大减速最大输出", float),
)
FIELD_TYPES = {key: value_type for key, _title, value_type in PROFILE_FIELDS}
SLOT_LABELS = ("stable data", "fast data", "max data", "other data")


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
