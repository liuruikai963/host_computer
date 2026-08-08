"""
十字补线通用分析工具（对齐上位机 mycar_algorithm.process() 逻辑）

用法:
  python analyze_cross.py bmp <BMP文件路径>
  python analyze_cross.py bmp d:/MRS/host_computer/PVC/原图291/167.bmp

  python analyze_cross.py sd <记录目录> <帧号>
  python analyze_cross.py sd d:/MRS/host_computer/sd_records/20260731_171505_run 70

说明:
  - BMP 模式复现上位机完整链路: mean_filter -> otsu -> scan_edges -> 十字检测
  - SD 模式: MCU 存储的是已二值化位图(processed_image > otsu_threshold)，
    直接用 MCU 阈值复现 scan_edges，与 MCU 实际执行等价
  - 拐点检测统一走 _find_cross_turn_points 入口（与上位机一致）
  - 拐点未找到时逐项检查该拐点的每个判定子条件，指出具体失败原因
  - 补线决策链完全复现 _repair_cross：
    四拐点触发 -> 四拐点补线；否则 混合补线(_repair_cross_hybrid)
"""
import sys
import os

HOST_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOST_DIR)

from algorithms.mycar_algorithm import MyCarLineFitAlgorithm, AlgorithmParams


def _scan_corner(h: int, cond_fn):
    """遍历 i=1..h-3 逐行计算拐点子条件命中情况。

    cond_fn(i) -> list[bool]：该 i 下各子条件是否成立
    返回 (hits, best)：
      hits = [各子条件在全部 i 中命中次数]
      best = 命中子条件最多的 (score, i, conds) 或 None
    """
    n = None
    hits = []
    best = None
    for i in range(1, h - 2):
        conds = cond_fn(i)
        if n is None:
            n = len(conds)
            hits = [0] * n
        score = sum(1 for c in conds if c)
        for j, c in enumerate(conds):
            if c:
                hits[j] += 1
        if best is None or score > best[0]:
            best = (score, i, list(conds))
    return hits, best


def _print_corner_diagnosis(
    name: str, edge: list, valid: list, h: int, w: int, down_y: int = -1
) -> None:
    """针对未找到的拐点，逐项输出该拐点所有判定子条件的命中情况。"""
    # 每种拐点的子条件定义（与 mycar_algorithm.py 中 _find_* 完全一致）
    if name == "左下(ld)":
        cond_names = [
            "A: |edge[i]-edge[i-1]|<5 (入口平缓)",
            "B: |edge[i+1]-edge[i]|<5 (拐点处平缓)",
            "C: edge[i+2]-edge[i+1]>3 (向右突变)",
            "D: valid[i+1] (拐点行有效)",
            "E: edge[i+1]<w-8 (不贴右边缘)",
            "F: i+1<57 (搜索范围row0~56)",
        ]
        def cond_fn(i):
            return [
                abs(edge[i] - edge[i - 1]) < 5,
                abs(edge[i + 1] - edge[i]) < 5,
                edge[i + 2] - edge[i + 1] > 3,
                bool(valid[i + 1]),
                edge[i + 1] < w - 8,
                i + 1 < 57,
            ]
    elif name == "左上(lu)":
        cond_names = [
            "A: edge[i]-edge[i-1]<-3 (向左突变)",
            "B: |edge[i+1]-edge[i]|<4 (拐点后稳定)",
            "C: |edge[i+2]-edge[i+1]|<4 (更远处稳定)",
            "D: valid[i] (拐点行有效)",
            "E: edge[i]<w-7 (不贴右边缘)",
            "F: i>down_y (在下拐点之后)",
        ]
        def cond_fn(i):
            return [
                edge[i] - edge[i - 1] < -3,
                abs(edge[i + 1] - edge[i]) < 4,
                abs(edge[i + 2] - edge[i + 1]) < 4,
                bool(valid[i]),
                edge[i] < w - 7,
                down_y < 0 or i > down_y,
            ]
    elif name == "右下(rd)":
        cond_names = [
            "A: |edge[i]-edge[i-1]|<5 (入口平缓)",
            "B: |edge[i+1]-edge[i]|<5 (拐点处平缓)",
            "C: edge[i+2]-edge[i+1]<-3 (向左突变)",
            "D: valid[i+1] (拐点行有效)",
            "E: edge[i+1]>2 (不贴左边缘)",
            "F: i+1<57 (搜索范围row0~56)",
        ]
        def cond_fn(i):
            return [
                abs(edge[i] - edge[i - 1]) < 5,
                abs(edge[i + 1] - edge[i]) < 5,
                edge[i + 2] - edge[i + 1] < -3,
                bool(valid[i + 1]),
                edge[i + 1] > 2,
                i + 1 < 57,
            ]
    else:  # 右上(ru)
        cond_names = [
            "A: edge[i]-edge[i-1]>3 (向右突变)",
            "B: |edge[i+1]-edge[i]|<4 (拐点后稳定)",
            "C: |edge[i+2]-edge[i+1]|<4 (更远处稳定)",
            "D: valid[i] (拐点行有效)",
            "E: edge[i]>2 (不贴左边缘)",
            "F: i>down_y (在下拐点之后)",
        ]
        def cond_fn(i):
            return [
                edge[i] - edge[i - 1] > 3,
                abs(edge[i + 1] - edge[i]) < 4,
                abs(edge[i + 2] - edge[i + 1]) < 4,
                bool(valid[i]),
                edge[i] > 2,
                down_y < 0 or i > down_y,
            ]

    hits, best = _scan_corner(h, cond_fn)
    total_i = max(0, h - 3)

    print(f"    逐项检查（共遍历 {total_i} 个候选位置 i）:")
    for cn, cnt in zip(cond_names, hits):
        mark = "✓" if cnt > 0 else "✗"
        # 条件 C/D 是核心突变/有效条件，若从未命中重点标注
        print(f"      {mark} {cn}: 命中 {cnt} 次")

    if best is not None:
        score, bi, bconds = best
        detail = []
        for cn, c in zip(cond_names, bconds):
            detail.append(f"{'✓' if c else '✗'}{cn.split(' ')[0]}")
        print(f"    最接近成功的位置 i={bi} (命中 {score}/{len(cond_names)}):")
        print(f"      {' '.join(detail)}")
        print(f"      该处 edge[i-1..i+2] = {edge[bi-1:bi+3]}, valid[{bi}]={bool(valid[bi])}")
    if all(cnt == 0 for cnt in hits):
        print(f"    → 该拐点形态完全不存在（所有子条件从未同时出现）")


def analyze_cross_from_arrays(
    mcu_left: list,
    mcu_right: list,
    mcu_left_ok: list,
    mcu_right_ok: list,
    center: list,
    h: int,
    w: int,
    algo: MyCarLineFitAlgorithm,
) -> None:
    """对 MCU 边界数组执行与上位机 process() 一致的十字诊断。"""
    print("=" * 60)
    print("十字补线条件逐项诊断（对齐上位机算法）")
    print("=" * 60)

    # ── 1. 拐点检测：统一走 _find_cross_turn_points 入口 ──
    print("\n【1. 拐点检测】")
    ld, lu, rd, ru, ld_src, lu_src, rd_src, ru_src = \
        algo._find_cross_turn_points(
            mcu_left, mcu_right, mcu_left_ok, mcu_right_ok, h, w)
    corners = (ld, lu, rd, ru)
    sources = (ld_src, lu_src, rd_src, ru_src)

    corner_rows = [
        ("左下(ld)", ld, mcu_left, mcu_left_ok, -1),
        ("左上(lu)", lu, mcu_left, mcu_left_ok, ld),
        ("右下(rd)", rd, mcu_right, mcu_right_ok, -1),
        ("右上(ru)", ru, mcu_right, mcu_right_ok, rd),
    ]
    for name, row, edge, ok, down_y in corner_rows:
        status = f"✓ row={row}" if row >= 0 else "✗ 未找到"
        print(f"  {name}: {status}")
        if row < 0:
            _print_corner_diagnosis(name, edge, ok, h, w, down_y)

    print(f"\n  拐点来源: ld={ld_src}, lu={lu_src}, rd={rd_src}, ru={ru_src}")

    # ── 2. 丢线统计 ──
    print("\n【2. 丢线统计】")
    ll_lost = rr_lost = 0
    ll_cur = rr_cur = 0
    for row in range(h):
        if not mcu_left_ok[row]:
            ll_cur += 1
            ll_lost = max(ll_lost, ll_cur)
        else:
            ll_cur = 0
        if not mcu_right_ok[row]:
            rr_cur += 1
            rr_lost = max(rr_lost, rr_cur)
        else:
            rr_cur = 0
    longest_lost = max(ll_lost, rr_lost)
    print(f"  左(MCU g_left)最长丢线: {ll_lost}行")
    print(f"  右(MCU g_right)最长丢线: {rr_lost}行")
    print(f"  双侧最长丢线 max: {longest_lost}行")

    # ── 3. 四拐点触发条件（复现 _repair_cross 判定）──
    print("\n【3. 四拐点触发条件】")
    fc_checks = [
        ("双侧丢线 ≥ 4", longest_lost >= 4, f"{longest_lost}"),
        ("四拐点全 diff", all(s == "diff" for s in sources),
         f"ld={ld_src}, lu={lu_src}, rd={rd_src}, ru={ru_src}"),
        ("所有拐点 ≥ 0", all(c >= 0 for c in corners), f"min={min(corners)}"),
        ("ld < lu", ld < lu, f"{ld} < {lu}"),
        ("rd < ru", rd < ru, f"{rd} < {ru}"),
        ("|lu - ru| ≤ 30", abs(lu - ru) <= 30, f"|{lu} - {ru}| = {abs(lu - ru)}"),
        ("|ld - rd| ≤ 30", abs(ld - rd) <= 30, f"|{ld} - {rd}| = {abs(ld - rd)}"),
    ]
    four_corner_trigger = True
    for name, passed, detail in fc_checks:
        mark = "✓" if passed else "✗"
        print(f"  {mark} {name}: {detail}")
        if not passed:
            four_corner_trigger = False
    print(f"\n  → 四拐点触发: {'✓' if four_corner_trigger else '✗'}")

    # ── 4. 混合补线条件（四拐点不成立时进入）──
    print("\n【4. 混合补线条件】")
    upper_trigger = (
        lu_src == "diff" and ru_src == "diff"
        and lu >= 0 and ru >= 0
        and abs(lu - ru) <= algo.upper_cross_pair_row_diff
    )
    hy_checks = [
        ("lu_src == 'diff'", lu_src == "diff", lu_src),
        ("ru_src == 'diff'", ru_src == "diff", ru_src),
        ("lu ≥ 0", lu >= 0, str(lu)),
        ("ru ≥ 0", ru >= 0, str(ru)),
        (f"|lu - ru| ≤ {algo.upper_cross_pair_row_diff}",
         abs(lu - ru) <= algo.upper_cross_pair_row_diff, f"{abs(lu - ru)}"),
    ]
    for name, passed, detail in hy_checks:
        mark = "✓" if passed else "✗"
        print(f"  {mark} {name}: {detail}")
    print(f"  → 混合补线触发: {'✓' if upper_trigger else '✗'}")

    # ── 5. 补线执行分支（复现 _repair_cross 决策链）──
    print("\n【5. 补线执行分支】")
    if four_corner_trigger:
        print("  四拐点触发 ✓ → 进入四拐点补线")
        _analyze_four_corner_repair(
            mcu_left, mcu_right, center, mcu_left_ok, mcu_right_ok,
            corners, sources, h, w, algo)
    elif upper_trigger:
        print("  四拐点不触发，混合补线触发 ✓ → 进入 _repair_cross_hybrid")
        _analyze_hybrid_repair(
            mcu_left, mcu_right, center, mcu_left_ok, mcu_right_ok,
            corners, sources, h, w, algo)
    else:
        print("  四拐点不触发，混合补线也不触发 → 十字补线整体不执行")
        print("  （返回 cross_active=False，无补线）")

    # ── 6. 最终结果：直接调用 _repair_cross 验证 ──
    print("\n【6. 最终结果】")
    cross, rl, rr, rc = algo._repair_cross(
        mcu_left, mcu_right, center,
        mcu_left_ok, mcu_right_ok, corners, sources, h, w)
    print(f"  cross_active = {cross}")
    print(f"  左边界补线: {sum(rl)}行")
    print(f"  右边界补线: {sum(rr)}行")
    print(f"  中线补线: {sum(rc)}行")


def _analyze_four_corner_repair(
    left, right, center, left_valid, right_valid,
    corners, sources, h, w, algo,
) -> None:
    """复现 _repair_cross 的四拐点补线分支（单侧 left_done/right_done + 拟合）。"""
    ld, lu, rd, ru = corners
    left_done = ld >= 2 and lu <= h - 3 and ld < lu
    right_done = rd >= 2 and ru <= h - 3 and rd < ru

    for side, done, down, up, edge in (
        ("左", left_done, ld, lu, left),
        ("右", right_done, rd, ru, right),
    ):
        print(f"\n  [{side}侧] down={down}({sources[0 if side=='左' else 2]}), "
              f"up={up}({sources[1 if side=='左' else 3]})")
        conds = [
            (f"down ≥ 2", down >= 2, f"{down}"),
            (f"up ≤ h-3", up <= h - 3, f"{up} ≤ {h - 3}"),
            (f"down < up", down < up, f"{down} < {up}"),
        ]
        for name, passed, detail in conds:
            mark = "✓" if passed else "✗"
            print(f"    {mark} {name}: {detail}")
        if not done:
            print(f"    → 该侧四拐点补线不可用")
            continue

        # 复现 _fit_four_points + _repair_edge
        b, a = algo._fit_four_points(edge, down - 2, down, up, up + 2)
        print(f"    拟合成功: b={b:.4f}, a={a:.4f}")
        is_left = (side == "左")
        repaired = algo._repair_edge(edge[:], down, up, b, a, w, is_left)
        bad = []
        for row in range(down, up):
            val = int(b * row + a)
            if val < 0 or val >= w:
                bad.append((row, val))
        if bad:
            print(f"    ✗ 预测值超出图像范围: {bad[:5]}...")
        else:
            print(f"    预测值全在 [0,{w-1}] 内 ✓")
        print(f"    补线行数: {sum(repaired)}")


def _analyze_hybrid_repair(
    left, right, center, left_valid, right_valid,
    corners, sources, h, w, algo,
) -> None:
    """复现 _repair_cross_hybrid：注意左右侧联动（左侧失败整体返回 False）。"""
    ld, lu, rd, ru = corners
    ld_src, lu_src, rd_src, ru_src = sources

    for side, down, up, down_src, up_src, edge, valid in (
        ("左", ld, lu, ld_src, lu_src, left, left_valid),
        ("右", rd, ru, rd_src, ru_src, right, right_valid),
    ):
        print(f"\n  [{side}侧] down={down}({down_src}), up={up}({up_src})")
        has_pair = (
            down_src == "diff" and down >= 2 and up <= h - 3 and down < up
        )
        print(f"    有上下拐点对 (4采样点拟合): {'✓' if has_pair else '✗'}")
        if has_pair:
            b, a = algo._fit_four_points(edge, down - 2, down, up, up + 2)
            print(f"    → 使用 down/up 四点拟合: b={b:.4f}, a={a:.4f}")
            continue

        # 无拐点对 → 用上拐点远端 8 点拟合
        point_count = algo.upper_cross_fit_points
        rows = list(range(up, min(up + point_count, h)))
        last_row = rows[-1] if rows else -1
        all_valid = all(valid[r] for r in rows)
        print(f"    无拐点对 → 用上拐点远端 {point_count} 点拟合")
        print(f"      采样行 {rows}: "
              + " ".join(f"row{r}({'V' if valid[r] else 'X'})" for r in rows))
        print(f"      最后一行 {last_row} < h={h}: {'✓' if last_row < h else '✗'}")
        print(f"      全部有效: {'✓' if all_valid else '✗'}")
        if last_row >= h or not all_valid:
            print(f"      → ⚠️ 该侧远端条件失败")
            if side == "左":
                print(f"      → _repair_cross_hybrid 中左侧失败会直接 return False，"
                      f"右侧即使满足也整体不补线！（联动）")
        else:
            start = algo._find_upper_repair_start(
                valid, up, algo.upper_cross_stop_valid_rows)
            print(f"      → 远端拟合有效，补线起始行 = {start}")


def analyze_bmp(filepath: str, algo: MyCarLineFitAlgorithm, params: AlgorithmParams) -> None:
    """BMP 模式：复现上位机 process() 完整链路。

    注意：PVC/数据集 BMP 是小车正常视角（row0=远处），
    必须先复现 main.py _adapt_loaded_image 的
    stretch 拉伸到 188x70 + 旋转180°，得到 MCU 方向图，
    再走 mean_filter -> otsu -> scan_edges。
    """
    print(f"\n分析 BMP 文件: {filepath}")

    from image_io import adapt_image, load_bmp_gray
    loaded = load_bmp_gray(filepath)
    print(f"原图尺寸: {loaded.original_width}x{loaded.original_height}")

    # 与 main.py _adapt_loaded_image 完全一致：
    # width=188, height=120, adapt_mode=stretch, simulation_height=70
    mcu_rows = min(params.image_height, algo.simulation_height)  # min(120,70)=70
    normal_image = adapt_image(
        loaded.gray, "stretch", params.image_width, mcu_rows)
    mcu_gray = [row[::-1] for row in normal_image[::-1]]  # 旋转180° → MCU方向

    h = len(mcu_gray)
    w = len(mcu_gray[0])
    print(f"旋转180°+拉伸后: {w}x{h} (MCU方向, row0=近车端)")

    # 与上位机 process() 完全一致：
    # otsu -> scan_edges（不做空间滤波）
    threshold = algo._otsu_threshold(mcu_gray, h, w)
    print(f"Otsu 阈值: {threshold}")

    (array_left, array_right, center, array_left_ok, array_right_ok,
     valid_count, *_rest) = algo._scan_edges(mcu_gray, h, w, threshold)
    print(f"有效行(双侧真实边界): {valid_count}/{h}")

    # 与 process() 相同的 MCU 坐标映射（直接使用 _scan_edges 返回值）
    mcu_left = array_left
    mcu_right = array_right
    mcu_left_ok = array_left_ok
    mcu_right_ok = array_right_ok

    analyze_cross_from_arrays(
        mcu_left, mcu_right, mcu_left_ok, mcu_right_ok, center, h, w, algo)


def analyze_sd_record(record_dir: str, frame_idx: int, algo: MyCarLineFitAlgorithm) -> None:
    """SD 模式：MCU 存的是已二值化位图，用 MCU 阈值复现搜线与十字检测。"""
    from sd_record_protocol import FRAME_SIZE, HEADER_SIZE, parse_frame, parse_header

    record_path = os.path.join(record_dir, "record.bin")
    if not os.path.exists(record_path):
        print(f"找不到 record.bin: {record_path}")
        sys.exit(1)

    with open(record_path, "rb") as f:
        raw = f.read()
    header = parse_header(raw[:HEADER_SIZE])

    actual_frames = (len(raw) - HEADER_SIZE) // FRAME_SIZE
    if frame_idx >= actual_frames:
        print(f"帧号 {frame_idx} 超出范围 (实际 {actual_frames} 帧)")
        sys.exit(1)

    offset = HEADER_SIZE + frame_idx * FRAME_SIZE
    frame = parse_frame(raw[offset:offset + FRAME_SIZE], header, frame_idx)
    W, H = header.width, header.height
    img = frame.image

    print(f"\n分析 SD 记录: {record_dir}")
    print(f"帧 {frame_idx} (1-indexed: {frame_idx + 1})")
    print(f"MCU 记录: cross_active={frame.runtime.cross_active}, "
          f"road={frame.runtime.road_type}, line_valid={frame.runtime.line_valid}")
    print(f"  deviation={frame.runtime.deviation}, "
          f"pd={frame.runtime.pd_output}, gyro={frame.runtime.gyro_output}")
    print(f"  MCU Otsu 阈值: {frame.runtime.otsu_threshold}")

    # MCU 记录的图像已是二值位图（processed_image > otsu_threshold），
    # 解析出的像素为 0/255。用 MCU 阈值判断等效于 MCU 实际执行。
    mcu_thresh = frame.runtime.otsu_threshold
    binary = [[255 if img[r][c] > mcu_thresh else 0 for c in range(W)]
              for r in range(H)]

    (array_left, array_right, center, array_left_ok, array_right_ok,
     valid_count, *_rest) = algo._scan_edges(binary, H, W, mcu_thresh)
    print(f"有效行(双侧真实边界): {valid_count}/{H}")

    # 与 process() 相同的 MCU 坐标映射（直接使用 _scan_edges 返回值）
    mcu_left = array_left
    mcu_right = array_right
    mcu_left_ok = array_left_ok
    mcu_right_ok = array_right_ok

    analyze_cross_from_arrays(
        mcu_left, mcu_right, mcu_left_ok, mcu_right_ok, center, H, W, algo)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(0)

    algo = MyCarLineFitAlgorithm()

    mode = sys.argv[1]
    if mode == "bmp":
        params = AlgorithmParams()
        analyze_bmp(sys.argv[2], algo, params)
    elif mode == "sd":
        record_dir = sys.argv[2]
        frame_idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        analyze_sd_record(record_dir, frame_idx, algo)
    else:
        print(f"未知模式: {mode}")
        print(__doc__)
        sys.exit(1)
