"""分析 PVC 数据集第167帧右上拐点补线条件"""
import sys, os
HOST_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOST_DIR)
from image_io import load_bmp_gray
from algorithms.mycar_algorithm import MyCarLineFitAlgorithm, AlgorithmParams

algo = MyCarLineFitAlgorithm()
params = AlgorithmParams()

base = os.path.join(HOST_DIR, "PVC")
groups = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and d.startswith("原图")]
groups.sort()

# 遍历所有组的第167帧，找十字触发的
found = []
for g in groups:
    path = os.path.join(base, g, "167.bmp")
    if not os.path.exists(path):
        continue
    loaded = load_bmp_gray(path)
    result = algo.process(loaded.gray, params)
    if result.scene_name == "crossroad":
        found.append((g, path, loaded, result))

if not found:
    print("所有组的第167帧都没有触发十字！")
    sys.exit(0)

print(f"找到 {len(found)} 组在第167帧触发十字")
g, path, loaded, result = found[0]
print(f"分析组: {g}")
print(f"文件: {path}")
print(f"  scene={result.scene_name}, deviation={result.deviation}")
print(f"  原图尺寸: {loaded.original_width}x{loaded.original_height}")

# 重新跑以获取详细中间变量
display_h, w = len(loaded.gray), len(loaded.gray[0])
h = min(algo.simulation_height, display_h)
display_top = display_h - h
mcu_gray = loaded.gray[display_top:]

threshold = algo._otsu_threshold(mcu_gray, h, w)
print(f"  Otsu阈值: {threshold}")

# 搜线函数内部已按小车视角镜像处理，返回即小车视角（left=小车左=数组大列号侧）。
(car_left, car_right, car_center, car_left_ok, car_right_ok,
 valid_count, *_rest) = algo._scan_edges(mcu_gray, h, w, threshold)

corners = algo._find_cross_turn_points(car_left, car_right, car_left_ok, car_right_ok, h, w)
ld, lu, rd, ru, ld_src, lu_src, rd_src, ru_src = corners
print(f"\n拐点检测:")
print(f"  左下(ld) = {ld} ({ld_src})")
print(f"  左上(lu) = {lu} ({lu_src})")
print(f"  右下(rd) = {rd} ({rd_src})")
print(f"  右上(ru) = {ru} ({ru_src})")

# 丢线统计
l_ll = r_ll = 0
l_lc = r_lc = 0
for row in range(h):
    if not car_left_ok[row]: l_lc += 1; l_ll = max(l_ll, l_lc)
    else: l_lc = 0
    if not car_right_ok[row]: r_lc += 1; r_ll = max(r_ll, r_lc)
    else: r_lc = 0
longest_lost = max(l_ll, r_ll)
print(f"\n丢线统计:")
print(f"  左(MCU g_left)最长丢线: {l_ll}行")
print(f"  右(MCU g_right)最长丢线: {r_ll}行")
print(f"  max: {longest_lost}行")

# 分析右上拐点补线条件
print(f"\n── 右上拐点(ru)补线条件分析 ──")
print(f"  right_up (ru) = {ru}")
print(f"  right_down (rd) = {rd}")
print(f"  right_up source = {ru_src}")
print(f"  right_down source = {rd_src}")

# 条件1: 四拐点触发
fc_trigger = (
    longest_lost >= 4
    and all(src == "diff" for src in (ld_src, lu_src, rd_src, ru_src))
    and min(ld, lu, rd, ru) >= 0
    and ld < lu and rd < ru
    and abs(lu - ru) <= 30
    and abs(ld - rd) <= 30
)
print(f"\n  四拐点触发: {'✓' if fc_trigger else '✗'}")
if not fc_trigger:
    # 逐项检查
    print(f"    丢线≥4: {longest_lost >= 4} ({longest_lost})")
    print(f"    四拐点全diff: {all(src == 'diff' for src in (ld_src, lu_src, rd_src, ru_src))}")
    for n, s, r in [("ld",ld_src,ld),("lu",lu_src,lu),("rd",rd_src,rd),("ru",ru_src,ru)]:
        print(f"      {n}={r} ({s}) {'✓' if s=='diff' else '✗'}")
    print(f"    min(≥0): {min(ld,lu,rd,ru) >= 0} (min={min(ld,lu,rd,ru)})")
    print(f"    ld<lu: {ld < lu} ({ld}<{lu})")
    print(f"    rd<ru: {rd < ru} ({rd}<{ru})")
    print(f"    |lu-ru|≤30: {abs(lu-ru) <= 30} (|{lu}-{ru}|={abs(lu-ru)})")
    print(f"    |ld-rd|≤30: {abs(ld-rd) <= 30} (|{ld}-{rd}|={abs(ld-rd)})")

if fc_trigger:
    # 检查 right_done 条件
    right_done = rd >= 2 and ru <= h - 3 and rd < ru
    print(f"\n  right_done 条件: {'✓' if right_done else '✗'}")
    print(f"    rd>=2: {rd >= 2} ({rd})")
    print(f"    ru<=h-3: {ru <= h - 3} ({ru}<={h-3})")
    print(f"    rd<ru: {rd < ru} ({rd}<{ru})")
    
    if not right_done:
        print(f"  ⚠️  right_done=False，右上拐点不会补线！")
        # 具体是哪个条件不满足
        if rd < 2:
            print(f"      rd={rd} < 2，起始点太靠近车")
        if ru > h - 3:
            print(f"      ru={ru} > {h-3}，终点太靠近画面顶端")
        if rd >= ru:
            print(f"      rd={rd} >= ru={ru}，拐点顺序错误")
    else:
        # 检查拟合是否成功
        print(f"\n  检查 _fit_four_points(right, {rd-2}, {rd}, {ru}, {ru+2})")
        print(f"    采样点:")
        for y in [rd-2, rd, ru, ru+2]:
            v = car_right[y] if 0 <= y < h else "OOB"
            ok = car_right_ok[y] if 0 <= y < h else "OOB"
            print(f"      y={y}: edge={v}, valid={ok}")
        
        try:
            b, a = algo._fit_four_points(car_right, rd-2, rd, ru, ru+2)
            print(f"    拟合成功: b={b:.4f}, a={a:.4f}")
            
            repaired_right = algo._repair_edge(car_right, rd, ru, b, a, w, False)
            print(f"    补线行数: {sum(repaired_right)}")
            
            # 验证补线合理性
            for y in [rd, (rd+ru)//2, ru]:
                val = int(b * y + a)
                print(f"      y={y}: 预测值={val}, 范围[0,{w-1}]内: {0 <= val < w}")
        except Exception as e:
            print(f"    拟合失败: {e}")

# 检查混合补线条件
print(f"\n── 混合补线条件检查 ──")
upper_trigger = (
    lu_src == "diff" and ru_src == "diff"
    and lu >= 0 and ru >= 0
    and abs(lu - ru) <= algo.upper_cross_pair_row_diff
)
print(f"  上拐点触发: {'✓' if upper_trigger else '✗'}")
if upper_trigger:
    # 检查 right_has_pair
    right_has_pair = (
        rd_src == "diff"
        and rd >= 2 and ru <= h - 3 and rd < ru
    )
    print(f"  right_has_pair: {'✓' if right_has_pair else '✗'}")
    print(f"    rd_src=='diff': {rd_src == 'diff'}")
    print(f"    rd>=2: {rd >= 2} ({rd})")
    print(f"    ru<=h-3: {ru <= h - 3} ({ru}<={h-3})")
    print(f"    rd<ru: {rd < ru} ({rd}<{ru})")
    
    if not right_has_pair:
        # 检查右侧远端补线条件
        point_count = algo.upper_cross_fit_points
        right_rows = list(range(ru, min(ru + point_count, h)))
        last_row = right_rows[-1] if right_rows else -1
        all_valid = all(car_right_ok[r] for r in right_rows)
        print(f"\n  右侧远端补线条件:")
        print(f"    采样行 {right_rows}:")
        for r in right_rows:
            print(f"      row{r}: edge={car_right[r]}, valid={car_right_ok[r]}")
        print(f"    最后一行={last_row} < h={h}: {last_row < h}")
        print(f"    全部有效: {all_valid}")
        
        if last_row >= h or not all_valid:
            print(f"  ⚠️  混合补线也无法通过右侧！")
            if last_row >= h:
                print(f"      上拐点ru={ru}离画面顶端太近，无法取{point_count}个远端点")
            if not all_valid:
                invalid = [r for r in right_rows if not car_right_ok[r]]
                print(f"      无效行: {invalid}")
