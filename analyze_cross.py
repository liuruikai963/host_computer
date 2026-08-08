"""
analyze_cross.py

通用十字拐点分析脚本。
用法：
  python analyze_cross.py bmp <BMP路径>
  python analyze_cross.py sd <记录目录> <帧号>

详细检查每个拐点的检测条件，定位十字补线失败的原因。
注意：PVC数据集BMP已经是MCU视角（row0=近处），无需旋转180°。
"""

from __future__ import annotations

import sys
import os

# 添加上位机代码路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from algorithm_interface import AlgorithmParams
from algorithms.mycar_algorithm import MyCarLineFitAlgorithm
from image_io import adapt_image, load_bmp_gray


def check_right_up_conditions(right, right_valid, h, w):
    """检查右上拐点的6个子条件。"""
    print("\n" + "=" * 70)
    print("右上拐点检测条件检查:")
    print("=" * 70)
    print("条件: edge[i] - edge[i-1] > 3  (向右突增)")
    print("      AND abs(edge[i+1] - edge[i]) < 4  (右侧平稳)")
    print("      AND abs(edge[i+2] - edge[i+1]) < 4  (右侧继续平稳)")
    print("      AND valid[i]  (该行有效)")
    print("      AND edge[i] > 2  (不能太靠近左边界)")
    print("      AND (down_y < 0 or i > down_y)  (在下拐点之上)")
    print("-" * 70)
    
    found = []
    for i in range(1, h - 2):
        c1 = right[i] - right[i - 1] > 3
        c2 = abs(right[i + 1] - right[i]) < 4
        c3 = abs(right[i + 2] - right[i + 1]) < 4
        c4 = right_valid[i]
        c5 = right[i] > 2
        c6 = True  # 先假设，后面检查
        
        all_pass = c1 and c2 and c3 and c4 and c5 and c6
        
        if c1 or all_pass:  # 只显示有向右突增的行
            print(f"\n  行 {i}:")
            print(f"    edge[{i-1}]={right[i-1]:3d}, edge[{i}]={right[i]:3d}, "
                  f"edge[{i+1}]={right[i+1]:3d}, edge[{i+2}]={right[i+2]:3d}")
            print(f"    差分: {right[i] - right[i-1]:3d}, "
                  f"{right[i+1] - right[i]:3d}, "
                  f"{right[i+2] - right[i+1]:3d}")
            print(f"    [{'PASS' if c1 else 'FAIL'}] 条件1: edge[i] - edge[i-1] > 3  → {right[i] - right[i-1]} > 3")
            print(f"    [{'PASS' if c2 else 'FAIL'}] 条件2: abs(edge[i+1] - edge[i]) < 4  → {abs(right[i+1] - right[i])} < 4")
            print(f"    [{'PASS' if c3 else 'FAIL'}] 条件3: abs(edge[i+2] - edge[i+1]) < 4  → {abs(right[i+2] - right[i+1])} < 4")
            print(f"    [{'PASS' if c4 else 'FAIL'}] 条件4: valid[i]  → {c4}")
            print(f"    [{'PASS' if c5 else 'FAIL'}] 条件5: edge[i] > 2  → {right[i]} > 2")
            
            if all_pass:
                found.append(i)
                print(f"    >>> 所有条件通过！可能的右上拐点候选")
    
    if found:
        print(f"\n找到 {len(found)} 个可能的右上拐点候选: 行 {found}")
    else:
        print("\n未找到任何满足所有条件的右上拐点候选")
    
    return found


def check_left_up_conditions(left, left_valid, h, w):
    """检查左上拐点的6个子条件。"""
    print("\n" + "=" * 70)
    print("左上拐点检测条件检查:")
    print("=" * 70)
    print("条件: edge[i] - edge[i-1] < -3  (向左突增)")
    print("      AND abs(edge[i+1] - edge[i]) < 4  (右侧平稳)")
    print("      AND abs(edge[i+2] - edge[i+1]) < 4  (右侧继续平稳)")
    print("      AND valid[i]  (该行有效)")
    print("      AND edge[i] < w - 7  (不能太靠近右边界)")
    print("      AND (down_y < 0 or i > down_y)  (在下拐点之上)")
    print("-" * 70)
    
    found = []
    for i in range(1, h - 2):
        c1 = left[i] - left[i - 1] < -3
        c2 = abs(left[i + 1] - left[i]) < 4
        c3 = abs(left[i + 2] - left[i + 1]) < 4
        c4 = left_valid[i]
        c5 = left[i] < w - 7
        c6 = True
        
        all_pass = c1 and c2 and c3 and c4 and c5 and c6
        
        if c1 or all_pass:  # 只显示有向左突增的行
            print(f"\n  行 {i}:")
            print(f"    edge[{i-1}]={left[i-1]:3d}, edge[{i}]={left[i]:3d}, "
                  f"edge[{i+1}]={left[i+1]:3d}, edge[{i+2}]={left[i+2]:3d}")
            print(f"    差分: {left[i] - left[i-1]:3d}, "
                  f"{left[i+1] - left[i]:3d}, "
                  f"{left[i+2] - left[i+1]:3d}")
            print(f"    [{'PASS' if c1 else 'FAIL'}] 条件1: edge[i] - edge[i-1] < -3  → {left[i] - left[i-1]} < -3")
            print(f"    [{'PASS' if c2 else 'FAIL'}] 条件2: abs(edge[i+1] - edge[i]) < 4  → {abs(left[i+1] - left[i])} < 4")
            print(f"    [{'PASS' if c3 else 'FAIL'}] 条件3: abs(edge[i+2] - edge[i+1]) < 4  → {abs(left[i+2] - left[i+1])} < 4")
            print(f"    [{'PASS' if c4 else 'FAIL'}] 条件4: valid[i]  → {c4}")
            print(f"    [{'PASS' if c5 else 'FAIL'}] 条件5: edge[i] < w - 7  → {left[i]} < {w - 7}")
            
            if all_pass:
                found.append(i)
                print(f"    >>> 所有条件通过！可能的左上拐点候选")
    
    if found:
        print(f"\n找到 {len(found)} 个可能的左上拐点候选: 行 {found}")
    else:
        print("\n未找到任何满足所有条件的左上拐点候选")
    
    return found


def check_right_down_conditions(right, right_valid, h, up, w):
    """检查右下拐点的5个子条件（从右上拐点反向搜索）。"""
    print("\n" + "=" * 70)
    print(f"右下拐点检测条件检查 (从右上拐点行{up}反向搜索):")
    print("=" * 70)
    print("搜索范围: [up-1, 1]  (从右上拐点向上，即向近处)")
    print("条件: abs(edge[i] - edge[i-1]) < 3  (左侧平稳)")
    print("      AND abs(edge[i+1] - edge[i]) < 3  (当前点平稳)")
    print("      AND edge[i+2] - edge[i+1] < -3  (下一个点向右突增)")
    print("      AND valid[i+1]  (中间行有效)")
    print("      AND edge[i+1] > 2  (不能太靠近左边界)")
    print("-" * 70)
    
    if up <= 0:
        print("右上拐点行 <= 0，无法搜索下拐点")
        return []
    
    found = []
    for i in range(up - 1, 0, -1):
        c1 = abs(right[i] - right[i - 1]) < 3
        c2 = abs(right[i + 1] - right[i]) < 3
        c3 = right[i + 2] - right[i + 1] < -3
        c4 = right_valid[i + 1]
        c5 = right[i + 1] > 2
        
        all_pass = c1 and c2 and c3 and c4 and c5
        
        if c3 or all_pass:  # 只显示有向右突增的行
            print(f"\n  行 {i} (检查行{i+1}是否为拐点):")
            print(f"    edge[{i-1}]={right[i-1]:3d}, edge[{i}]={right[i]:3d}, "
                  f"edge[{i+1}]={right[i+1]:3d}, edge[{i+2}]={right[i+2]:3d}")
            print(f"    差分: {right[i] - right[i-1]:3d}, "
                  f"{right[i+1] - right[i]:3d}, "
                  f"{right[i+2] - right[i+1]:3d}")
            print(f"    [{'PASS' if c1 else 'FAIL'}] 条件1: abs(edge[i] - edge[i-1]) < 3  → {abs(right[i] - right[i-1])} < 3")
            print(f"    [{'PASS' if c2 else 'FAIL'}] 条件2: abs(edge[i+1] - edge[i]) < 3  → {abs(right[i+1] - right[i])} < 3")
            print(f"    [{'PASS' if c3 else 'FAIL'}] 条件3: edge[i+2] - edge[i+1] < -3  → {right[i+2] - right[i+1]} < -3")
            print(f"    [{'PASS' if c4 else 'FAIL'}] 条件4: valid[i+1]  → {c4}")
            print(f"    [{'PASS' if c5 else 'FAIL'}] 条件5: edge[i+1] > 2  → {right[i+1]} > 2")
        
        if all_pass:
            found.append(i + 1)
            print(f"    >>> 所有条件通过！右下拐点候选: 行 {i + 1}")
            break
    
    if not found:
        print("\n未找到任何满足所有条件的右下拐点候选")
    
    return found


def check_left_down_conditions(left, left_valid, h, up, w):
    """检查左下拐点的5个子条件（从左上拐点反向搜索）。"""
    print("\n" + "=" * 70)
    print(f"左下拐点检测条件检查 (从左上拐点行{up}反向搜索):")
    print("=" * 70)
    print("搜索范围: [up-1, 1]  (从左上拐点向上，即向近处)")
    print("条件: abs(edge[i] - edge[i-1]) < 3  (左侧平稳)")
    print("      AND abs(edge[i+1] - edge[i]) < 3  (当前点平稳)")
    print("      AND edge[i+2] - edge[i+1] > 3  (下一个点向左突增)")
    print("      AND valid[i+1]  (中间行有效)")
    print("      AND edge[i+1] < w - 8  (不能太靠近右边界)")
    print("-" * 70)
    
    if up <= 0:
        print("左上拐点行 <= 0，无法搜索下拐点")
        return []
    
    found = []
    for i in range(up - 1, 0, -1):
        c1 = abs(left[i] - left[i - 1]) < 3
        c2 = abs(left[i + 1] - left[i]) < 3
        c3 = left[i + 2] - left[i + 1] > 3
        c4 = left_valid[i + 1]
        c5 = left[i + 1] < w - 8
        
        all_pass = c1 and c2 and c3 and c4 and c5
        
        if c3 or all_pass:  # 只显示有向左突增的行
            print(f"\n  行 {i} (检查行{i+1}是否为拐点):")
            print(f"    edge[{i-1}]={left[i-1]:3d}, edge[{i}]={left[i]:3d}, "
                  f"edge[{i+1}]={left[i+1]:3d}, edge[{i+2}]={left[i+2]:3d}")
            print(f"    差分: {left[i] - left[i-1]:3d}, "
                  f"{left[i+1] - left[i]:3d}, "
                  f"{left[i+2] - left[i+1]:3d}")
            print(f"    [{'PASS' if c1 else 'FAIL'}] 条件1: abs(edge[i] - edge[i-1]) < 3  → {abs(left[i] - left[i-1])} < 3")
            print(f"    [{'PASS' if c2 else 'FAIL'}] 条件2: abs(edge[i+1] - edge[i]) < 3  → {abs(left[i+1] - left[i])} < 3")
            print(f"    [{'PASS' if c3 else 'FAIL'}] 条件3: edge[i+2] - edge[i+1] > 3  → {left[i+2] - left[i+1]} > 3")
            print(f"    [{'PASS' if c4 else 'FAIL'}] 条件4: valid[i+1]  → {c4}")
            print(f"    [{'PASS' if c5 else 'FAIL'}] 条件5: edge[i+1] < w - 8  → {left[i+1]} < {w - 8}")
        
        if all_pass:
            found.append(i + 1)
            print(f"    >>> 所有条件通过！左下拐点候选: 行 {i + 1}")
            break
    
    if not found:
        print("\n未找到任何满足所有条件的左下拐点候选")
    
    return found


def check_cross_repair_conditions(corners, corner_sources, left, right, center, 
                                  left_valid, right_valid, h, w, algo):
    """检查十字补线的触发条件。"""
    left_down, left_up, right_down, right_up = corners
    
    print("\n" + "=" * 70)
    print("十字补线触发条件检查:")
    print("=" * 70)
    
    # 检查丢线情况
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
    
    print(f"  左边界最长连续丢线: {left_longest_lost}")
    print(f"  右边界最长连续丢线: {right_longest_lost}")
    print(f"  最大丢线: {longest_lost}")
    
    # 四拐点模式触发条件
    print("\n--- 四拐点模式触发条件 ---")
    c1 = longest_lost >= 4
    c2 = all(source == "diff" for source in corner_sources)
    c3 = min(corners) >= 0
    c4 = left_down < left_up
    c5 = right_down < right_up
    c6 = abs(left_up - right_up) <= 30
    c7 = abs(left_down - right_down) <= 30
    
    print(f"  [{'PASS' if c1 else 'FAIL'}] 条件1: longest_lost >= 4  → {longest_lost} >= 4")
    print(f"  [{'PASS' if c2 else 'FAIL'}] 条件2: 所有拐点由差分找到  → {corner_sources}")
    print(f"  [{'PASS' if c3 else 'FAIL'}] 条件3: min(corners) >= 0  → {min(corners)} >= 0")
    print(f"  [{'PASS' if c4 else 'FAIL'}] 条件4: left_down < left_up  → {left_down} < {left_up}")
    print(f"  [{'PASS' if c5 else 'FAIL'}] 条件5: right_down < right_up  → {right_down} < {right_up}")
    print(f"  [{'PASS' if c6 else 'FAIL'}] 条件6: abs(left_up - right_up) <= 30  → {abs(left_up - right_up)} <= 30")
    print(f"  [{'PASS' if c7 else 'FAIL'}] 条件7: abs(left_down - right_down) <= 30  → {abs(left_down - right_down)} <= 30")
    
    four_corner_trigger = c1 and c2 and c3 and c4 and c5 and c6 and c7
    print(f"\n  四拐点模式: {'触发' if four_corner_trigger else '未触发'}")
    
    # 上拐点模式触发条件
    print("\n--- 上拐点模式触发条件 ---")
    u1 = corner_sources[1] == "diff"
    u2 = corner_sources[3] == "diff"
    u3 = left_up >= 0
    u4 = right_up >= 0
    u5 = abs(left_up - right_up) <= algo.upper_cross_pair_row_diff
    
    print(f"  [{'PASS' if u1 else 'FAIL'}] 条件1: 左上拐点由差分找到  → {corner_sources[1]}")
    print(f"  [{'PASS' if u2 else 'FAIL'}] 条件2: 右上拐点由差分找到  → {corner_sources[3]}")
    print(f"  [{'PASS' if u3 else 'FAIL'}] 条件3: left_up >= 0  → {left_up} >= 0")
    print(f"  [{'PASS' if u4 else 'FAIL'}] 条件4: right_up >= 0  → {right_up} >= 0")
    print(f"  [{'PASS' if u5 else 'FAIL'}] 条件5: abs(left_up - right_up) <= {algo.upper_cross_pair_row_diff}  → {abs(left_up - right_up)} <= {algo.upper_cross_pair_row_diff}")
    
    upper_corner_trigger = u1 and u2 and u3 and u4 and u5
    print(f"\n  上拐点模式: {'触发' if upper_corner_trigger else '未触发'}")
    
    # 如果上拐点模式触发，检查补线的具体条件
    if upper_corner_trigger and not four_corner_trigger:
        print("\n--- 上拐点模式补线细节 ---")
        # 检查左侧
        left_has_pair = (
            corner_sources[0] == "diff"
            and left_down >= 2
            and left_up <= h - 3
            and left_down < left_up
        )
        print(f"  左侧有完整拐点对: {left_has_pair}")
        if not left_has_pair:
            print(f"    corner_sources[0]={corner_sources[0]}, left_down={left_down}, left_up={left_up}")
        
        # 检查右侧
        right_has_pair = (
            corner_sources[2] == "diff"
            and right_down >= 2
            and right_up <= h - 3
            and right_down < right_up
        )
        print(f"  右侧有完整拐点对: {right_has_pair}")
        if not right_has_pair:
            print(f"    corner_sources[2]={corner_sources[2]}, right_down={right_down}, right_up={right_up}")
        
        # 如果没有完整拐点对，检查远端8点拟合条件
        if not right_has_pair:
            print(f"\n  --- 检查右侧远端8点拟合条件 ---")
            right_rows = list(range(right_up, right_up + algo.upper_cross_fit_points))
            print(f"    拟合行范围: {right_rows[0]} - {right_rows[-1]}")
            
            if right_rows[-1] >= h:
                print(f"    [FAIL] 条件1: 拟合范围超出图像高度  → {right_rows[-1]} >= {h}")
            else:
                print(f"    [PASS] 条件1: 拟合范围在图像内")
            
            all_valid = all(right_valid[row] for row in right_rows)
            print(f"    [{'PASS' if all_valid else 'FAIL'}] 条件2: 拟合范围内所有行有效  → {all_valid}")
            
            if right_rows[-1] < h and not all_valid:
                invalid_rows = [r for r in right_rows if not right_valid[r]]
                print(f"    无效行: {invalid_rows}")
    
    return four_corner_trigger or upper_corner_trigger


def analyze_bmp(filepath: str, algo: MyCarLineFitAlgorithm, params: AlgorithmParams) -> None:
    """BMP 模式：复现上位机 process() 完整链路。

    注意：PVC/数据集 BMP 已经是 MCU 视角（row0=近处），
    只做 stretch 拉伸到 188x70，不旋转 180°，
    再走 otsu -> scan_edges -> find_cross_turn_points。
    """
    print(f"\n{'='*70}")
    print(f"分析 BMP 文件: {filepath}")
    print(f"{'='*70}")

    # 加载图片
    loaded = load_bmp_gray(filepath)
    print(f"原图尺寸: {loaded.original_width}x{loaded.original_height}")

    # 与 main.py _adapt_loaded_image 的拉伸步骤一致：
    # width=188, height=120, adapt_mode=stretch, simulation_height=70
    mcu_rows = min(params.image_height, algo.simulation_height)  # min(120,70)=70
    mcu_image = adapt_image(
        loaded.gray, "stretch", params.image_width, mcu_rows)

    h = len(mcu_image)
    w = len(mcu_image[0])
    print(f"拉伸后: {w}x{h} (MCU视角, row0=近处)")
    
    # 与上位机 process() 完全一致：Otsu 阈值
    threshold = algo._otsu_threshold(mcu_image, h, w)
    print(f"Otsu 阈值: {threshold}")
    
    # 与上位机 process() 完全一致：扫描边界
    (array_left, array_right, center, array_left_ok, array_right_ok,
     valid_count, left_max_col, right_max_col,
     left_max_count, right_max_count) = algo._scan_edges(
        mcu_image, h, w, threshold)
    print(f"有效行(双侧真实边界): {valid_count}/{h}")
    print(f"左最长白列: 列{left_max_col} (连续白点数: {left_max_count})")
    print(f"右最长白列: 列{right_max_col} (连续白点数: {right_max_count})")
    
    # 打印关键边界数据
    print(f"\n--- 关键行的边界数据 (MCU视角, row0=近处) ---")
    for row in [0, 5, 10, 20, 30, 40, 50, 60, 69]:
        if row < h:
            print(f"  行{row:2d}: left={array_left[row]:3d}, right={array_right[row]:3d}, "
                  f"center={center[row]:3d}, left_ok={array_left_ok[row]}, right_ok={array_right_ok[row]}")
    
    # 检测拐点
    corner_groups = algo._find_cross_turn_points(
        array_left, array_right, array_left_ok, array_right_ok, h, w)
    
    print(f"\n找到 {len(corner_groups)} 组拐点")
    
    for group_idx, group in enumerate(corner_groups, 1):
        ld, lu, rd, ru, ld_src, lu_src, rd_src, ru_src = group
        print(f"\n--- 拐点组 {group_idx} ---")
        print(f"  左下: 行{ld} (来源: {ld_src})")
        print(f"  左上: 行{lu} (来源: {lu_src})")
        print(f"  右下: 行{rd} (来源: {rd_src})")
        print(f"  右上: 行{ru} (来源: {ru_src})")
        
        # 详细检查右上拐点条件
        check_right_up_conditions(array_right, array_right_ok, h, w)
        
        # 如果找到右上拐点，检查右下拐点
        if ru >= 0:
            check_right_down_conditions(array_right, array_right_ok, h, ru, w)
        
        # 详细检查左上拐点条件
        check_left_up_conditions(array_left, array_left_ok, h, w)
        
        # 如果找到左上拐点，检查左下拐点
        if lu >= 0:
            check_left_down_conditions(array_left, array_left_ok, h, lu, w)
        
        # 检查十字补线条件
        check_cross_repair_conditions(
            (ld, lu, rd, ru),
            (ld_src, lu_src, rd_src, ru_src),
            array_left, array_right, center,
            array_left_ok, array_right_ok, h, w, algo)
    
    # 如果没有找到拐点组，详细检查两个方向
    if not corner_groups:
        print("\n--- 未找到任何拐点组，详细检查两个方向 ---")
        print("\n" + "=" * 70)
        print("注意：十字检测需要左右两侧都找到上拐点才能配对！")
        print("=" * 70)
        
        print("\n检查右上拐点条件:")
        check_right_up_conditions(array_right, array_right_ok, h, w)
        
        print("\n检查左上拐点条件:")
        check_left_up_conditions(array_left, array_left_ok, h, w)
        
        # 分析根因
        right_ups = [
            i for i in range(1, h - 2)
            if (array_right[i] - array_right[i - 1] > 3
                and abs(array_right[i + 1] - array_right[i]) < 4
                and abs(array_right[i + 2] - array_right[i + 1]) < 4
                and array_right_ok[i] and array_right[i] > 2)
        ]
        left_ups = [
            i for i in range(1, h - 2)
            if (array_left[i] - array_left[i - 1] < -3
                and abs(array_left[i + 1] - array_left[i]) < 4
                and abs(array_left[i + 2] - array_left[i + 1]) < 4
                and array_left_ok[i] and array_left[i] < w - 7)
        ]
        
        print(f"\n根因分析:")
        print(f"  - 右上拐点候选: {right_ups}")
        print(f"  - 左上拐点候选: {left_ups}")
        
        if right_ups and not left_ups:
            print(f"\n  右上拐点已找到，但左上拐点未找到！")
            print(f"  十字检测需要左右拐点配对才能形成拐点组。")
            print(f"  左边界可能是平滑变化的（弯道），没有形成明显的拐点。")
            print(f"  右边界在行{right_ups}处有明显跳变（从0跳到{array_right[right_ups[0]]}），")
            print(f"  但由于左边界没有对应拐点，导致无法触发十字补线。")
        elif not right_ups and left_ups:
            print(f"\n  左上拐点已找到，但右上拐点未找到！")
            print(f"  十字检测需要左右拐点配对才能形成拐点组。")
    
    # 最终调用 process() 确认结果
    print(f"\n{'='*70}")
    print("调用 process() 最终确认:")
    print(f"{'='*70}")
    result = algo.process(mcu_image, params)
    print(f"  cross_active: {result.cross_active}")
    print(f"  scene_name: {result.scene_name}")
    print(f"  valid_rows: {result.valid_rows}")
    
    if result.cross_turn_points:
        print(f"\n  检测到的拐点:")
        for point in result.cross_turn_points:
            print(f"    {point[2]}: 行{point[1]}, 列{point[0]} (来源: {point[3]})")


def analyze_sd(record_dir: str, frame_num: int, algo: MyCarLineFitAlgorithm, 
               params: AlgorithmParams) -> None:
    """SD 记录模式：加载指定帧进行分析。"""
    print(f"\n{'='*70}")
    print(f"分析 SD 记录: {record_dir}, 帧号: {frame_num}")
    print(f"{'='*70}")
    print("SD 记录分析功能开发中...")
    print("请使用 BMP 模式分析 PVC 数据集图片。")


def main() -> None:
    if len(sys.argv) < 3:
        print("用法:")
        print("  python analyze_cross.py bmp <BMP路径>")
        print("  python analyze_cross.py sd <记录目录> <帧号>")
        sys.exit(1)
    
    mode = sys.argv[1]
    algo = MyCarLineFitAlgorithm()
    params = AlgorithmParams()
    
    if mode == "bmp":
        if len(sys.argv) < 3:
            print("错误: BMP 模式需要提供文件路径")
            sys.exit(1)
        filepath = sys.argv[2]
        if not os.path.exists(filepath):
            print(f"错误: 文件不存在: {filepath}")
            sys.exit(1)
        analyze_bmp(filepath, algo, params)
    
    elif mode == "sd":
        if len(sys.argv) < 4:
            print("错误: SD 模式需要提供记录目录和帧号")
            sys.exit(1)
        record_dir = sys.argv[2]
        frame_num = int(sys.argv[3])
        analyze_sd(record_dir, frame_num, algo, params)
    
    else:
        print(f"错误: 未知模式 {mode}，支持 bmp 和 sd")
        sys.exit(1)


if __name__ == "__main__":
    main()
