"""Read-only UI for MCU SD profile snapshots."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk

from profile_protocol import PROFILE_FIELDS, ProfilePacket, ProfileStreamParser, SLOT_LABELS


class ProfileWindow(tk.Toplevel):
    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.title("参数槽位读取")
        self.geometry("1040x700")
        self.minsize(820, 540)
        self.configure(bg="#edf0f1")
        self.stop_event = threading.Event()
        self.listening = False
        self.port_var = tk.StringVar()
        self.status_var = tk.StringVar(value="选择串口后点击开始监听，再在 MCU 的 SD Card 槽位菜单按 Send。")
        self.slot_status: dict[str, tk.StringVar] = {}
        self.slot_tables: dict[str, ttk.Treeview] = {}
        self.slot_values: dict[str, dict[str, int | float]] = {}
        self.slot_copy_buttons: dict[str, ttk.Button] = {}
        self.selected_parameter: str | None = None
        self.syncing_selection = False
        self.syncing_scroll = False
        self.scrollbar_update_pending = False
        self._build()
        self._refresh_ports()
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _build(self) -> None:
        top = ttk.Frame(self, padding=14)
        top.pack(fill="x")
        ttk.Label(top, text="SD 参数槽位读取", font=("Microsoft YaHei UI", 16, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            top, text="UART3 · 460800 · 只读快照。请勿与“SD 记录回放”同时打开同一个 COM 口。"
        ).grid(row=1, column=0, sticky="w", pady=(3, 10))
        form = ttk.Frame(top)
        form.grid(row=2, column=0, sticky="ew")
        ttk.Label(form, text="串口").grid(row=0, column=0, sticky="w")
        self.port_combo = ttk.Combobox(form, textvariable=self.port_var, width=13, state="readonly")
        self.port_combo.grid(row=0, column=1, padx=5)
        ttk.Button(form, text="刷新", command=self._refresh_ports).grid(row=0, column=2, padx=(0, 12))
        ttk.Label(form, text="波特率 460800（固定）").grid(row=0, column=3, sticky="w")
        self.start_button = ttk.Button(form, text="开始监听", command=self._start)
        self.start_button.grid(row=0, column=4, padx=(14, 5))
        self.stop_button = ttk.Button(form, text="停止", command=self._stop, state="disabled")
        self.stop_button.grid(row=0, column=5)
        ttk.Label(top, textvariable=self.status_var, foreground="#40535c", wraplength=960).grid(
            row=3, column=0, sticky="w", pady=(10, 0)
        )

        cards = ttk.Frame(self, padding=(14, 0, 14, 14))
        cards.pack(fill="both", expand=True)
        cards.columnconfigure(2, weight=0)
        self.shared_scrollbar = ttk.Scrollbar(cards, orient="vertical", command=self._scroll_all_tables)
        self.shared_scrollbar.grid(row=0, column=2, rowspan=2, sticky="ns", padx=(8, 0))
        for index, label in enumerate(SLOT_LABELS):
            cards.columnconfigure(index % 2, weight=1)
            cards.rowconfigure(index // 2, weight=1)
            card = ttk.LabelFrame(cards, text=label, padding=8)
            card.grid(row=index // 2, column=index % 2, sticky="nsew", padx=(0, 8) if index % 2 == 0 else (8, 0), pady=(0, 8))
            state = tk.StringVar(value="尚未接收")
            self.slot_status[label] = state
            card_header = ttk.Frame(card)
            card_header.pack(fill="x", pady=(0, 5))
            ttk.Label(card_header, textvariable=state).pack(side="left", anchor="w")
            copy_button = ttk.Button(
                card_header,
                text="复制此槽位参数",
                command=lambda label=label: self._copy_slot_parameters(label),
                state="disabled",
            )
            copy_button.pack(side="right")
            self.slot_copy_buttons[label] = copy_button
            table = ttk.Treeview(card, columns=("value",), show="tree headings", height=10)
            table.heading("#0", text="参数")
            table.heading("value", text="数值")
            table.column("#0", width=190, stretch=True)
            table.column("value", width=120, stretch=True, anchor="e")
            table.pack(fill="both", expand=True)
            table.bind("<<TreeviewSelect>>", self._sync_parameter_selection)
            table.bind("<MouseWheel>", self._scroll_all_tables_by_wheel)
            table.bind("<Button-4>", self._scroll_all_tables_by_wheel)
            table.bind("<Button-5>", self._scroll_all_tables_by_wheel)
            self.slot_tables[label] = table

    def _scroll_all_tables(self, *args: str) -> None:
        """Keep all four slot tables at the same vertical position."""
        self.syncing_scroll = True
        try:
            for table in self.slot_tables.values():
                table.yview(*args)
        finally:
            self.syncing_scroll = False
        self._schedule_shared_scrollbar_update()

    def _scroll_all_tables_by_wheel(self, event: tk.Event) -> str:
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            amount = -1
        else:
            amount = 1
        self._scroll_all_tables("scroll", str(amount), "units")
        return "break"

    def _update_shared_scrollbar(self) -> None:
        populated = next((table for table in self.slot_tables.values() if table.get_children()), None)
        if populated is None:
            self.shared_scrollbar.set(0.0, 1.0)
            return
        self.shared_scrollbar.set(*populated.yview())

    def _schedule_shared_scrollbar_update(self) -> None:
        """Coalesce rapid mouse-wheel events into one scrollbar redraw."""
        if self.scrollbar_update_pending:
            return
        self.scrollbar_update_pending = True
        self.after_idle(self._flush_shared_scrollbar_update)

    def _flush_shared_scrollbar_update(self) -> None:
        self.scrollbar_update_pending = False
        self._update_shared_scrollbar()

    def _sync_parameter_selection(self, event: tk.Event) -> None:
        if self.syncing_selection:
            return
        selected = event.widget.selection()
        if not selected:
            return
        selected_parameter = selected[0]
        # selection_set() on another table also raises this event.  Once that
        # table is already synchronized, do nothing instead of starting a loop.
        if selected_parameter == self.selected_parameter:
            return
        self.selected_parameter = selected_parameter
        self.syncing_selection = True
        try:
            for table in self.slot_tables.values():
                if table.exists(self.selected_parameter):
                    if table.selection() != (self.selected_parameter,):
                        table.selection_set(self.selected_parameter)
                        table.focus(self.selected_parameter)
        finally:
            self.syncing_selection = False

    def _copy_slot_parameters(self, label: str) -> None:
        values = self.slot_values.get(label)
        if not values:
            self.status_var.set(f"{label} 没有可复制的数据")
            return
        lines: list[str] = []
        for key, _title, value_type in PROFILE_FIELDS:
            if key not in values:
                continue
            value = values[key]
            text = f"{value:.2f}" if value_type is float and isinstance(value, float) else str(value)
            lines.append(f"{key}={text}")
        self.clipboard_clear()
        self.clipboard_append("\n".join(lines))
        self.update()
        self.status_var.set(f"已复制 {label}：{len(lines)} 项参数")

    def _refresh_ports(self) -> None:
        try:
            from serial.tools import list_ports
        except ImportError:
            self.status_var.set("缺少 pyserial：请执行 pip install pyserial")
            return
        ports = [port.device for port in list_ports.comports()]
        self.port_combo["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set("COM3" if "COM3" in ports else ports[0])

    def _start(self) -> None:
        if not self.port_var.get():
            messagebox.showwarning("缺少串口", "请选择 MCU 对应的 COM 口", parent=self)
            return
        self.stop_event.clear()
        self.listening = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        threading.Thread(target=self._receive_worker, args=(self.port_var.get(),), daemon=True).start()

    def _stop(self) -> None:
        self.stop_event.set()
        self.status_var.set("已停止监听")

    def _receive_worker(self, port: str) -> None:
        serial_port = None
        received = 0
        try:
            import serial
            try:
                serial_port = serial.Serial(port, 460800, timeout=0.3)
            except serial.SerialException as exc:
                self._ui(lambda msg=str(exc): self.status_var.set(
                    f"串口打开失败：{msg}\n请确认：① 该 COM 未被“SD 记录回放/串口助手”占用；"
                    f"② MCU 已上电且接线正常"))
                return
            serial_port.reset_input_buffer()
            parser = ProfileStreamParser()
            self._ui(lambda: self.status_var.set(
                f"{port} 已打开 @ 460800，等待 MCU 槽位 Send..."
                f"（顺序：先点“开始监听”，再在 MCU 菜单按 Send）"))
            while not self.stop_event.is_set():
                data = serial_port.read(256)
                if not data:
                    continue
                received += len(data)
                packets = parser.feed(data)
                if packets:
                    for packet in packets:
                        self._ui(lambda packet=packet: self._apply_packet(packet))
                else:
                    self._ui(lambda received=received: self.status_var.set(
                        f"{port} @460800：已收到 {received} 字节，但未识别到 PROFILE 包——"
                        f"检查波特率是否为 460800、TX/RX 是否交叉、"
                        f"以及是否先点“开始监听”再按 MCU 的 Send"))
        except Exception as exc:
            message = str(exc)
            self._ui(lambda: self.status_var.set(f"监听失败：{message}"))
        finally:
            if serial_port is not None:
                serial_port.close()
            self._ui(self._stopped)

    def _apply_packet(self, packet: ProfilePacket) -> None:
        if packet.label not in self.slot_tables:
            self.status_var.set(f"收到未知槽位标签：{packet.label}")
            return
        table = self.slot_tables[packet.label]
        table.delete(*table.get_children())
        if packet.no_data:
            self.slot_values.pop(packet.label, None)
            self.slot_copy_buttons[packet.label].configure(state="disabled")
            self.slot_status[packet.label].set("无数据：该槽位未保存、版本不匹配或 CRC 校验失败")
            self.status_var.set(f"{packet.label}：MCU 返回 NO DATA")
            return
        self.slot_values[packet.label] = dict(packet.values)
        self.slot_copy_buttons[packet.label].configure(state="normal" if packet.values else "disabled")
        for key, title, value_type in PROFILE_FIELDS:
            value = packet.values.get(key, "--")
            text = f"{value:.2f}" if value_type is float and isinstance(value, float) else str(value)
            table.insert("", "end", iid=key, text=title, values=(text,))
        if self.selected_parameter is not None and table.exists(self.selected_parameter):
            table.selection_set(self.selected_parameter)
            table.focus(self.selected_parameter)
        if packet.errors:
            self.slot_status[packet.label].set("数据不完整：" + "；".join(packet.errors))
            self.status_var.set(f"{packet.label} 接收完成，但字段不完整")
        else:
            self.slot_status[packet.label].set(f"已接收完整参数：{len(packet.values)} 项")
            self.status_var.set(f"{packet.label} 接收完成：{len(packet.values)} 项参数")
        self._schedule_shared_scrollbar_update()

    def _stopped(self) -> None:
        self.listening = False
        if self.winfo_exists():
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.status_var.set("已停止监听")

    def _ui(self, callback) -> None:
        if self.winfo_exists():
            self.after(0, callback)

    def _close(self) -> None:
        self.stop_event.set()
        self.destroy()
