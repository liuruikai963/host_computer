"""MCU SD Record v2 binary protocol parser and archive writer."""
from __future__ import annotations

import csv
import json
import os
import struct
import zlib
from dataclasses import asdict, dataclass
from typing import BinaryIO

HEADER_SIZE = 512
FRAME_SIZE = 2560
HEADER_MAGIC = b"SRUN"
FRAME_MAGIC = b"FRME"


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class RecordHeader:
    version: int; sector_size: int; width: int; height: int; frame_sectors: int
    fps: int; max_frames: int; frame_count: int; final_state: int
    frame_header_size: int; runtime_size: int; image_bytes: int; line_bytes: int
    data_start_sector: int; reserved_sectors: int


@dataclass(frozen=True)
class RuntimeData:
    deviation: int; motor_left: int; motor_right: int; road_type: int
    otsu_threshold: int; line_valid: int; cross_active: int; near_avg: int; aim_row: int
    pd_output: float; gyro_output: float; lock_row: float; gyro_z: float
    frame_copy: int; diag_state: int


@dataclass(frozen=True)
class RecordFrame:
    index: int; timestamp_ms: int; image: list[list[int]]
    left: list[int]; right: list[int]; center: list[int]; runtime: RuntimeData


def _crc_ok(data: bytes) -> bool:
    return len(data) >= 4 and (zlib.crc32(data[:-4]) & 0xffffffff) == struct.unpack_from("<I", data, len(data) - 4)[0]


def parse_header(data: bytes) -> RecordHeader:
    if len(data) != HEADER_SIZE: raise ProtocolError(f"记录头长度错误：{len(data)}，应为 {HEADER_SIZE}")
    if data[:4] != HEADER_MAGIC: raise ProtocolError(f"记录头 Magic 错误：{data[:4]!r}")
    if not _crc_ok(data): raise ProtocolError("记录头 CRC32 错误")
    values = struct.unpack_from("<HHHHHHIIIHHIIII", data, 4)
    header = RecordHeader(*values)
    if header.version != 2: raise ProtocolError(f"不支持的协议版本：{header.version}")
    if header.sector_size != 512 or header.frame_sectors * header.sector_size != FRAME_SIZE: raise ProtocolError("帧扇区配置不匹配")
    if not (1 <= header.width <= 512 and 1 <= header.height <= 256): raise ProtocolError("图像尺寸非法")
    if header.image_bytes != (header.width * header.height + 7) // 8: raise ProtocolError("图像字节数不匹配")
    if header.line_bytes != header.height * 3: raise ProtocolError("边线字节数不匹配")
    if header.frame_count > header.max_frames: raise ProtocolError("有效帧数超过最大帧数")
    return header


def parse_frame(data: bytes, header: RecordHeader, expected_index: int) -> RecordFrame:
    if len(data) != FRAME_SIZE: raise ProtocolError(f"第 {expected_index} 帧长度错误")
    if data[:4] != FRAME_MAGIC: raise ProtocolError(f"第 {expected_index} 帧 Magic 错误")
    if not _crc_ok(data): raise ProtocolError(f"第 {expected_index} 帧 CRC32 错误")
    version, head_size, index, timestamp, width, height, image_bytes, line_bytes, runtime_size, _, payload, image_offset, runtime_offset = struct.unpack_from("<HHIIHHHHHHIII", data, 4)
    if version != header.version or head_size != header.frame_header_size: raise ProtocolError(f"第 {expected_index} 帧版本或帧头错误")
    if index != expected_index or width != header.width or height != header.height: raise ProtocolError(f"第 {expected_index} 帧序号或尺寸错误")
    if image_bytes != header.image_bytes or line_bytes != header.line_bytes or runtime_size != header.runtime_size: raise ProtocolError(f"第 {expected_index} 帧载荷布局错误")
    if image_offset + image_bytes + line_bytes > runtime_offset or runtime_offset + runtime_size > FRAME_SIZE - 4: raise ProtocolError(f"第 {expected_index} 帧偏移越界")
    image = [[255 if data[image_offset + (y * width + x) // 8] & (1 << ((y * width + x) & 7)) else 0 for x in range(width)] for y in range(height)]
    line_offset = image_offset + image_bytes
    left = list(data[line_offset:line_offset + height]); right = list(data[line_offset + height:line_offset + height * 2]); center = list(data[line_offset + height * 2:line_offset + height * 3])
    values = struct.unpack_from("<hhhBBBBBBffffIB", data, runtime_offset)
    # values[8] 是 MCU 记录的目标行（早期固件中该字节为保留值）。
    runtime = RuntimeData(
        values[0], values[1], values[2], values[3], values[4], values[5],
        values[6], values[7], values[8], values[9], values[10], values[11],
        values[12], values[13], values[14],
    )
    if runtime.frame_copy != index: raise ProtocolError(f"第 {expected_index} 帧序号副本错误")
    return RecordFrame(index, timestamp, image, left, right, center, runtime)


def validate_frame(data: bytes, header: RecordHeader, expected_index: int) -> None:
    """Fast receive-path validation without constructing the 188×70 image list."""
    if len(data) != FRAME_SIZE:
        raise ProtocolError(f"第 {expected_index} 帧长度错误")
    if data[:4] != FRAME_MAGIC:
        raise ProtocolError(f"第 {expected_index} 帧 Magic 错误")
    if not _crc_ok(data):
        raise ProtocolError(f"第 {expected_index} 帧 CRC32 错误")
    version, head_size, index, _timestamp, width, height, image_bytes, line_bytes, runtime_size, _, _payload, image_offset, runtime_offset = struct.unpack_from("<HHIIHHHHHHIII", data, 4)
    if version != header.version or head_size != header.frame_header_size:
        raise ProtocolError(f"第 {expected_index} 帧版本或帧头错误")
    if index != expected_index or width != header.width or height != header.height:
        raise ProtocolError(f"第 {expected_index} 帧序号或尺寸错误")
    if image_bytes != header.image_bytes or line_bytes != header.line_bytes or runtime_size != header.runtime_size:
        raise ProtocolError(f"第 {expected_index} 帧载荷布局错误")
    if image_offset + image_bytes + line_bytes > runtime_offset or runtime_offset + runtime_size > FRAME_SIZE - 4:
        raise ProtocolError(f"第 {expected_index} 帧偏移越界")
    frame_copy = struct.unpack_from("<I", data, runtime_offset + 28)[0]
    if frame_copy != index:
        raise ProtocolError(f"第 {expected_index} 帧序号副本错误")


def write_bmp(path: str, image: list[list[int]]) -> None:
    height, width = len(image), len(image[0]) if image else 0
    stride = ((width + 3) // 4) * 4; size = 14 + 40 + 1024 + stride * height
    with open(path, "wb") as f:
        f.write(b"BM" + struct.pack("<IHHI", size, 0, 0, 1078) + struct.pack("<IiiHHIIiiII", 40, width, height, 1, 8, 0, 0, 0, 0, 256, 0))
        for i in range(256): f.write(bytes((i, i, i, 0)))
        for row in reversed(image): f.write(bytes(row) + b"\0" * (stride - width))


class RecordArchive:
    def __init__(self, root: str, name: str, header: RecordHeader) -> None:
        import time
        tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip()) or "run"
        self.path = os.path.join(root, time.strftime("%Y%m%d_%H%M%S") + "_" + tag)
        self.frames_path = os.path.join(self.path, "frames"); os.makedirs(self.frames_path, exist_ok=True)
        self.binary: BinaryIO = open(os.path.join(self.path, "record.bin"), "wb")
        self.binary.write(_header_bytes(header))
        self.csv = open(os.path.join(self.path, "runtime.csv"), "w", newline="", encoding="utf-8-sig")
        self.writer = csv.writer(self.csv); self.writer.writerow(["frame","timestamp_ms","deviation","motor_left","motor_right","road_type","otsu_threshold","line_valid","cross_active","near_avg","aim_row","pd_output","gyro_output","lock_row","gyro_z","diag_state"])
        self.header = header

    def append_raw(self, raw: bytes) -> None:
        """Fast path used while UART data is arriving continuously."""
        self.binary.write(raw)

    def append_derivative(self, frame: RecordFrame) -> None:
        """Slow BMP/CSV export, intentionally kept off the UART receive path."""
        write_bmp(os.path.join(self.frames_path, f"{frame.index:06d}.bmp"), frame.image)
        r = frame.runtime; self.writer.writerow([frame.index, frame.timestamp_ms, r.deviation, r.motor_left, r.motor_right, r.road_type, r.otsu_threshold, r.line_valid, r.cross_active, r.near_avg, r.aim_row, r.pd_output, r.gyro_output, r.lock_row, r.gyro_z, r.diag_state])

    def close(self, status: str, received: int, crc_errors: int = 0, missing_frames: list[int] | None = None) -> None:
        self.binary.close(); self.csv.close()
        with open(os.path.join(self.path, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({
                "header": asdict(self.header), "receive_status": status,
                "received_frames": received, "crc_errors": crc_errors,
                "missing_frames": missing_frames or [],
            }, f, ensure_ascii=False, indent=2)


def _header_bytes(header: RecordHeader) -> bytes:
    data = bytearray(HEADER_SIZE); data[:4] = HEADER_MAGIC
    struct.pack_into("<HHHHHHIIIHHIIII", data, 4, *asdict(header).values())
    struct.pack_into("<I", data, 508, zlib.crc32(data[:508]) & 0xffffffff)
    return bytes(data)
