import networkx as nx
import heapq
import math
import random
from collections import defaultdict


# ==========================================
# 核心算法实现：基于图2流程的 Q-CSP
# ==========================================

class QuantumCSP:
    def __init__(self, G, F_min=0.9):
        """
        初始化算法
        G: NetworkX 图对象
        F_min: 端到端最低保真度要求
        """
        self.G = G
        self.F_min = F_min
        # 转换约束值为加性阈值: Phi_max = -log(F_min)
        self.Phi_max = -math.log(F_min) if F_min > 0 else float('inf')

    def _transform_metrics(self, u, v, data):
        """
        根据图1：把乘积变可加 (数值稳定)
        phi_e = -log(F_e)  (保真度损耗)
        c_e = -log(p_e)    (概率成本，目标是最小化这个，即最大化成功率)
        """
        # 如果边没有保真度属性，默认给一个高保真度 (例如 0.99)
        fidelity = data.get('fidelity', 0.99)
        prob = data.get('entanglement_prob', 0.0)

        # 防止 math.log(0)
        phi_e = -math.log(fidelity) if fidelity > 0 else float('inf')
        c_e = -math.log(prob) if prob > 0 else float('inf')

        return phi_e, c_e

    def _dijkstra_lookahead(self, target, metric_type):
        """
        步骤 2 & 3: 以 c 或 phi 为权跑最短路 => LB(.)
        注意：我们需要计算的是"从当前点到终点"的下界。
        对于无向图，这等同于以终点为源点跑一次 Dijkstra。
        """
        weight_func = None
        if metric_type == 'c':
            def weight_func(u, v, d):
                _, c = self._transform_metrics(u, v, d)
                return c
        elif metric_type == 'phi':
            def weight_func(u, v, d):
                phi, _ = self._transform_metrics(u, v, d)
                return phi

        try:
            # 计算从 target 到所有节点的距离 (作为 Lookahead Lower Bound)
            lengths = nx.single_source_dijkstra_path_length(self.G, target, weight=weight_func)
            return lengths
        except nx.NetworkXNoPath:
            return {}

    def find_path(self, source, target, resource_usage):
        """
        执行图2的完整算法流程 (步骤 5-17)
        """
        # 步骤 1: 预处理删不可用点/边 (在搜索过程中动态检查资源即可)
        # 这里先检查源宿是否可用
        if (resource_usage['nodes'].get(source, 0) < 1 or
                resource_usage['nodes'].get(target, 0) < 1):
            return None, None

        # 步骤 2 & 3: 计算下界 LB_c 和 LB_phi
        LB_c = self._dijkstra_lookahead(target, 'c')
        LB_phi = self._dijkstra_lookahead(target, 'phi')

        if source not in LB_c or source not in LB_phi:
            return None, None  # 不连通

        # 步骤 4: (可选) 找一条可行路设 UB。这里初始化为无穷大
        UB = float('inf')
        best_path = None
        best_path_metrics = None

        # 步骤 5: 初始化
        # 标签结构: (Total_Cost_C, Total_Cost_Phi, Current_Node, Path_List)
        # 堆存储: (Priority_Key, Label)
        # Priority_Key = Total_Cost_C + LB_c(Current_Node)

        start_label = {'v': source, 'C': 0.0, 'R': 0.0, 'path': [source]}
        priority = 0.0 + LB_c[source]

        pq = [(priority, start_label)]  # 堆

        # 用于支配性剪枝的集合: node -> list of (C, R)
        dominated_labels = defaultdict(list)
        dominated_labels[source].append((0.0, 0.0))

        # 步骤 6: 循环
        while pq:
            # 检查堆顶键值是否 >= UB
            if pq[0][0] >= UB:
                break

            # 步骤 7: 弹出键最小的标签
            key, current_label = heapq.heappop(pq)
            u = current_label['v']
            C = current_label['C']
            R = current_label['R']
            path = current_label['path']

            # 再次检查 UB (因为 UB 可能在循环中被更新)
            if C + LB_c.get(u, 0) >= UB:
                continue

            # 步骤 15: 若 u = t 且 C' < UB (这里是处理到达目标的情况)
            if u == target:
                if C < UB:
                    UB = C
                    best_path = path
                    best_path_metrics = {'SumLogProb': C, 'SumLogFidelity': R}
                continue

            # 步骤 8: 对每条出边 e = (u, v)
            for v in self.G.neighbors(u):
                # 检查资源约束 (资源: 沿途每条边 C_e >= 1, 每个经过节点 M_v >= 1)
                # 边资源检查
                edge_key = tuple(sorted([u, v]))
                if resource_usage['edges'].get(edge_key, 0) < 1:
                    continue
                # 节点资源检查 (除了源点，因为源点在进来前可能已经扣过或者不影响下一步)
                # 注意：路径中间节点通常需要 2 个单位内存(一进一出)，端点需要 1 个
                required_mem = 1 if v == target else 2
                if resource_usage['nodes'].get(v, 0) < required_mem:
                    continue

                # 避免成环
                if v in path:
                    continue

                # 计算 C', R'
                edge_data = self.G[u][v]
                phi_e, c_e = self._transform_metrics(u, v, edge_data)

                C_new = C + c_e
                R_new = R + phi_e

                # 步骤 9: 检查保真度约束上限
                if R_new > self.Phi_max + 1e-9:  # 加一点容差处理浮点误差
                    continue

                # 步骤 10: 保真度下界前瞻 (Lookahead)
                if v not in LB_phi or R_new + LB_phi[v] > self.Phi_max + 1e-9:
                    continue

                # 步骤 11: 成本下界前瞻 (Pruning by UB)
                if v not in LB_c or C_new + LB_c[v] >= UB:
                    continue

                # 步骤 12: 支配性检查 (Dominance Check)
                # 如果在 v 处，已经存在一个标签 (C_old, R_old) 使得 C_old <= C_new 且 R_old <= R_new
                # 那么当前新路径是被支配的，无需继续。
                is_dominated = False
                existing_labels = dominated_labels[v]
                for (C_old, R_old) in existing_labels:
                    if C_old <= C_new and R_old <= R_new:
                        is_dominated = True
                        break
                if is_dominated:
                    continue

                # 步骤 13: 删除 v 上被 (C', R') 支配的旧标签
                # 这一步是为了保持 stored labels 的集合最小化
                # Python 中直接修改列表比较慢，这里采取简单的策略：只添加不被支配的
                # 严格算法会在这里清理 `dominated_labels[v]`，移除那些 C_old >= C_new 且 R_old >= R_new 的

                # 更新支配集合
                # 简单的帕累托前沿维护：移除被新标签支配的，加入新标签
                new_dominated_list = []
                for (C_old, R_old) in existing_labels:
                    # 如果旧标签比新标签更差（全方位劣势），则丢弃旧标签
                    if C_new <= C_old and R_new <= R_old:
                        continue
                    new_dominated_list.append((C_old, R_old))
                new_dominated_list.append((C_new, R_new))
                dominated_labels[v] = new_dominated_list

                # 步骤 14: 插入新标签到堆
                new_priority = C_new + LB_c[v]
                new_label = {
                    'v': v,
                    'C': C_new,
                    'R': R_new,
                    'path': path + [v]
                }
                heapq.heappush(pq, (new_priority, new_label))

            # 步骤 16: 重复 6-15 (由 While 循环控制)

        # 步骤 17: 若 UB < inf, 回溯输出路径与成本
        if best_path:
            # 转换回原始指标方便阅读
            final_prob = math.exp(-best_path_metrics['SumLogProb'])
            final_fidelity = math.exp(-best_path_metrics['SumLogFidelity'])
            metrics = {
                'Probability': final_prob,
                'Fidelity': final_fidelity,
                'SumLogProb': best_path_metrics['SumLogProb'],
                'Phi': best_path_metrics['SumLogFidelity']
            }
            return best_path, metrics
        else:
            return None, None


# ==========================================
# 算法运行主逻辑 (模拟 Q-PASS/Q-CAST 的调用方式)
# ==========================================

def q_csp_main_logic(G, sd_requests, F_min=0.9):
    """
    Q-CSP 的主调度逻辑
    对每个请求，在当前资源约束下寻找满足 Fidelity 约束且 Probability 最大的路径
    """
    algo = QuantumCSP(G, F_min)

    # 初始化资源占用表
    resource_usage = {
        'nodes': {},
        'edges': {}
    }
    for node in G.nodes():
        resource_usage['nodes'][node] = G.nodes[node].get('quantum_memory', 0)
    for u, v, data in G.edges(data=True):
        edge_key = tuple(sorted([u, v]))
        resource_usage['edges'][edge_key] = data.get('width', 0)

    selected_paths = []

    print("\n===== Q-CSP 算法开始 =====")
    print(f"目标: 最大化成功率乘积, 约束: 端到端保真度 >= {F_min}")

    for s, d in sd_requests:
        print(f"处理请求 {s} -> {d}...")

        # 执行核心算法
        path, metrics = algo.find_path(s, d, resource_usage)

        if path:
            print(f"  找到路径: {path}")
            print(f"  指标: {metrics}")

            # 资源分配 (简单策略: 每条边占用1个带宽，节点根据位置占用1或2个内存)
            # 根据图1，目标是最小化 cost，满足约束即可。
            # 这里假设每个请求只建立一条连接(width=1)
            alloc_width = 1

            # 更新资源表
            for i, node in enumerate(path):
                req_mem = 1 if (i == 0 or i == len(path) - 1) else 2
                resource_usage['nodes'][node] -= req_mem

            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_key = tuple(sorted([u, v]))
                resource_usage['edges'][edge_key] -= alloc_width

            selected_paths.append((s, d, path, metrics))
        else:
            print(f"  未找到满足保真度 {F_min} 或资源不足的路径")

    return selected_paths, resource_usage


# ==========================================
# 对比测试与辅助代码
# ==========================================

def setup_comparison_graph():
    """
    建立一个包含 Fidelity 属性的测试图
    """
    G = nx.Graph()
    # 使用 Q-PASS 示例中的拓扑结构，但添加 fidelity 属性
    # 假设 fidelity 与距离或概率有关，这里随机生成 0.95 - 0.99 之间
    random.seed(42)

    edges = [
        (1, 2, {'weight': 3, 'entanglement_prob': 0.8, 'width': 5}),
        (1, 3, {'weight': 4, 'entanglement_prob': 0.75, 'width': 4}),
        (1, 4, {'weight': 2, 'entanglement_prob': 0.85, 'width': 6}),
        (2, 5, {'weight': 5, 'entanglement_prob': 0.7, 'width': 3}),
        (2, 6, {'weight': 3, 'entanglement_prob': 0.8, 'width': 7}),
        (3, 7, {'weight': 4, 'entanglement_prob': 0.7, 'width': 5}),
        (3, 8, {'weight': 2, 'entanglement_prob': 0.85, 'width': 4}),
        (4, 9, {'weight': 3, 'entanglement_prob': 0.8, 'width': 6}),
        (4, 10, {'weight': 5, 'entanglement_prob': 0.7, 'width': 3}),
        (5, 11, {'weight': 4, 'entanglement_prob': 0.75, 'width': 5}),
        (5, 12, {'weight': 2, 'entanglement_prob': 0.85, 'width': 4}),
        (6, 13, {'weight': 3, 'entanglement_prob': 0.8, 'width': 7}),
        (6, 14, {'weight': 5, 'entanglement_prob': 0.7, 'width': 3}),
        (7, 15, {'weight': 4, 'entanglement_prob': 0.75, 'width': 5}),
        (7, 16, {'weight': 2, 'entanglement_prob': 0.85, 'width': 4}),
        (8, 17, {'weight': 3, 'entanglement_prob': 0.8, 'width': 6}),
        (8, 18, {'weight': 5, 'entanglement_prob': 0.7, 'width': 3}),
        (9, 19, {'weight': 4, 'entanglement_prob': 0.75, 'width': 5}),
        (9, 20, {'weight': 2, 'entanglement_prob': 0.85, 'width': 4}),
        (10, 11, {'weight': 3, 'entanglement_prob': 0.8, 'width': 7}),
        (11, 13, {'weight': 2, 'entanglement_prob': 0.85, 'width': 6}),
        (12, 14, {'weight': 4, 'entanglement_prob': 0.75, 'width': 3}),
        (13, 15, {'weight': 3, 'entanglement_prob': 0.8, 'width': 5}),
        (14, 16, {'weight': 5, 'entanglement_prob': 0.7, 'width': 4}),
        (15, 17, {'weight': 2, 'entanglement_prob': 0.85, 'width': 7}),
        (16, 18, {'weight': 4, 'entanglement_prob': 0.75, 'width': 3}),
        (17, 19, {'weight': 3, 'entanglement_prob': 0.8, 'width': 5}),
        (18, 20, {'weight': 5, 'entanglement_prob': 0.7, 'width': 4}),
        (19, 20, {'weight': 2, 'entanglement_prob': 0.85, 'width': 6})
    ]

    # 添加 Fidelity 属性
    edges_with_fidelity = []
    for u, v, data in edges:
        # 随机生成 fidelity，模拟真实链路
        data['fidelity'] = round(random.uniform(0.96, 0.995), 3)
        edges_with_fidelity.append((u, v, data))

    G.add_edges_from(edges_with_fidelity)

    # 节点内存资源
    node_memory = {
        1: 12, 2: 11, 3: 14, 4: 10, 5: 13, 6: 12, 7: 11, 8: 14, 9: 10, 10: 13,
        11: 12, 12: 11, 13: 14, 14: 10, 15: 13, 16: 12, 17: 11, 18: 14, 19: 10, 20: 13
    }
    nx.set_node_attributes(G, node_memory, 'quantum_memory')

    return G


# 简易导入/模拟 qpass 和 qcast 的核心功能用于对比 (这里简化引用)
# 在实际运行中，你可以直接 import qpass 和 qcast 模块
def run_comparison_benchmark():
    import qpass
    import qcast

    print("\n*********************************")
    print("      ALGORITHM COMPARISON       ")
    print("*********************************")

    G = setup_comparison_graph()
    sd_requests = [(1, 20), (2, 15), (3, 19), (4, 13)]

    print(f"请求列表: {sd_requests}")

    # 1. 运行 Q-PASS (Benchmark 1)
    print("\n--- Running Q-PASS ---")
    G_qpass = G.copy()
    candidate_paths = qpass.q_pass_offline(G_qpass, metric='SumDist')  # 离线计算
    qp_paths, _, _, _ = qpass.q_pass_p2(candidate_paths, sd_requests, G_qpass, metric='SumDist')

    # 2. 运行 Q-CAST (Benchmark 2)
    print("\n--- Running Q-CAST ---")
    G_qcast = G.copy()
    qc_paths, _, _ = qcast.q_cast_p2_greedy_path_selection(G_qcast, sd_requests)

    # 3. 运行 Q-CSP (Your Algorithm)
    print("\n--- Running Q-CSP (Proposed) ---")
    G_qcsp = G.copy()
    # 设定保真度阈值 F_min (例如需要很高保真度 0.85)
    # 注意：如果 F_min 设得太高，可能导致无解，这正是 CSP 算法的特性
    F_min_threshold = 0.85
    qcsp_paths, _ = q_csp_main_logic(G_qcsp, sd_requests, F_min=F_min_threshold)

    # --- 结果摘要 ---
    print("\n\n===== 结果对比摘要 =====")
    print(f"{'Algorithm':<10} | {'Served':<10} | {'First Path (1->20) Info'}")
    print("-" * 60)

    # QPASS Info
    qp_served = len(qp_paths)
    qp_p1 = "N/A"
    for s, d, p, m in qp_paths:
        if s == 1 and d == 20: qp_p1 = f"Len={len(p)}, Cost={m.get('SumDist')}"
    print(f"{'Q-PASS':<10} | {qp_served:<10} | {qp_p1}")

    # QCAST Info
    qc_served = len(qc_paths)
    qc_p1 = "N/A"
    for s, d, p, w, ext in qc_paths:
        if s == 1 and d == 20: qc_p1 = f"Len={len(p)}, EXT={ext:.4f}"
    print(f"{'Q-CAST':<10} | {qc_served:<10} | {qc_p1}")

    # Q-CSP Info
    qcsp_served = len(qcsp_paths)
    qcsp_p1 = "N/A"
    for s, d, p, m in qcsp_paths:
        if s == 1 and d == 20: qcsp_p1 = f"Len={len(p)}, P={m['Probability']:.4f}, F={m['Fidelity']:.4f}"
    print(f"{'Q-CSP':<10} | {qcsp_served:<10} | {qcsp_p1}")


if __name__ == "__main__":
    run_comparison_benchmark()