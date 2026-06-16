import networkx as nx
from itertools import islice
import heapq
import random
from scipy.special import comb


def q_cast_p2_greedy_path_selection(G, sd_requests, k=200):
    """
    Q-CAST的P2阶段主路径选择逻辑（G-EDA算法）
    
    参数:
        G: 网络图
        sd_requests: 当前时隙需要建立长距离纠缠的S-D请求对集合
        k: 最大路径数上限
    返回:
        selected_paths: 选定的路径列表
    """
    # 初始化残差图
    G_res = G.copy()
    # 复制节点和边的属性到残差图
    for node in G.nodes():
        if 'quantum_memory' in G.nodes[node]:
            G_res.nodes[node]['qubits'] = G.nodes[node]['quantum_memory']
    
    for u, v in G.edges():
        G_res[u][v]['width'] = G[u][v]['width']
        G_res[u][v]['entanglement_prob'] = G[u][v]['entanglement_prob']
    # 资源占用表
    resource_usage = {
        'nodes': {},  # 节点剩余量子比特数
        'edges': {}   # 边占用情况
    }
    # 初始化节点资源占用表（假设所有节点初始时量子内存全部可用）
    for node in G_res.nodes():
        resource_usage['nodes'][node] = G_res.nodes[node].get('quantum_memory', 0)

    # 初始化边资源占用表（假设所有边初始时带宽全部可用）
    for u, v, data in G_res.edges(data=True):
        # 对于无向图，确保边的表示是一致的（较小节点在前）
        edge_key = tuple(sorted([u, v]))
        resource_usage['edges'][edge_key] = data.get('width', 0)
    print("初始节点量子比特数:")
    for node, qm in resource_usage['nodes'].items():
        print(f"  节点 {node}: {qm} 个量子内存")
    print("初始边占用情况:")
    for edge, width in resource_usage['edges'].items():
        print(f"  边 {edge}: 剩余带宽 {width}")
    
    # 初始化已选路径列表
    selected_paths = []
    
    # 跟踪已处理的请求对，避免重复处理
    processed_requests = set()
    
    # 贪婪路径选择（G-EDA 算法）
    while len(selected_paths) < k:
        best_path_info = None
        max_ext = -1
        
        # 对每个S-D对执行扩展Dijkstra算法（EDA）
        for s, d in sd_requests:
            # 跳过已处理的请求对
            if (s, d) in processed_requests:
                continue
            
            # 计算候选路径  返回这个S-D对的最大EXT路径
            candidates = cal_candidates_eda(G_res, s, d)
            
            # 判断当前路径是否存在
            if candidates:
                ext, width, path = candidates
                # 如果当前路径的EXT值大于最大EXT值，则将当前路径确认为最佳路径
                if ext > max_ext:
                    max_ext = ext
                    best_path_info = (s, d, path, width, ext)
        
        # 如果没有找到合适的路径，则退出循环
        if best_path_info is None:
            break
        
        # 选择当前所有请求对的EXT值最高的路径
        s, d, path, path_width, ext = best_path_info
        
        # 预留该路径所需资源（量子比特和信道）
        resources_available = True

        # 检查节点资源
        for i, node in enumerate(path):
            # 目的节点只需要1个量子比特，其他节点需要2个量子比特
            required_qubits = 1 if i == len(path) - 1 else 2
            if G_res.nodes[node]['qubits'] < required_qubits * path_width:
                resources_available = False
                # 标记该请求对为已处理，避免重复尝试
                processed_requests.add((s, d))
                break
        
        # 检查边资源
        if resources_available:
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                # 边的带宽必须至少为path_width
                if G_res[u][v]['width'] < path_width:
                    resources_available = False
                    # 标记该请求对为已处理，避免重复尝试
                    processed_requests.add((s, d))
                    break
        
        # 检查资源是否足够
        if resources_available:
            # 占用节点量子比特
            for i, node in enumerate(path):
                # 目的节点只需要1个量子比特，其他节点需要2个量子比特
                required_qubits = 1 if i == len(path) - 1 else 2
                G_res.nodes[node]['quantum_memory'] -= required_qubits * path_width
            
            # 占用边信道，消耗与path_width成比例的带宽
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                G_res[u][v]['width'] -= path_width
            
            # 输出路径选择信息，用于调试
            print(f"--------选择路径: {path}, EXT值: {ext:.4f}, 宽度: {path_width}")
        else:
            print(f"路径 {path} 资源不足，标记请求对 {(s, d)} 为已处理")
            break

        # 将路径加入已选路径列表
        selected_paths.append((s, d, path, path_width, ext))
    
    # 输出已选路径总数
    print(f"总共选择了 {len(selected_paths)} 条路径")
    
    
    # 剩余节点资源表
    for node in G_res.nodes():
        resource_usage['nodes'][node] = G_res.nodes[node].get('quantum_memory', 0)

    # 剩余边资源表
    for u, v, data in G_res.edges(data=True):
        # 对于无向图，确保边的表示是一致的（较小节点在前）
        edge_key = tuple(sorted([u, v]))
        resource_usage['edges'][edge_key] = data.get('width', 0)
    
    return selected_paths, resource_usage, G_res


def cal_candidates_eda(G, src, dst):
    """
    EDA算法：计算候选路径和EXT值
    使用类似于Dijkstra算法的逻辑构建以源节点为根的最优生成树
    参数:
        G: 网络图
        src: 源节点
        dst: 目的节点
    返回:
        候选路径信息：(EXT值, 路径宽度, 路径)
    """
    
    # 初始化距离字典，存储到每个节点的最大EXT值
    ext_dict = {node: 0 for node in G.nodes()}
    ext_dict[src] = 0  # 源节点的EXT值初始化为0
    
    # 初始化路径字典，存储到每个节点的路径
    path_dict = {node: [] for node in G.nodes()}
    path_dict[src] = [src]  # 源节点的路径初始化为仅包含自身
    
    # 初始化路径宽度字典
    width_dict = {node: 0 for node in G.nodes()}
    
    # 使用优先队列，按照EXT值从大到小排序
    # 优先队列中存储 (-ext_value, node, path, width)
    pq = [(-ext_dict[src], src, path_dict[src], width_dict[src])]
    heapq.heapify(pq)
    
    # 跟踪已访问的节点-路径组合，避免重复处理
    visited = set()
    
    while pq:
        # 取出EXT值最大的节点
        neg_ext, current_node, current_path, current_width = heapq.heappop(pq)
        current_ext = -neg_ext
        
        # 跳过已访问的节点-路径组合
        path_tuple = tuple(current_path)
        if (current_node, path_tuple) in visited:
            continue
        visited.add((current_node, path_tuple))
        
        # 如果当前节点是目标节点，返回结果
        if current_node == dst:
            # 计算路径宽度（路径上最小的边宽度和节点内存）
            path_width = float('inf')
            if len(current_path) >= 1:
                # 考虑路径上所有节点的内存
                for i, node in enumerate(current_path):
                    node_memory = G.nodes[node].get('quantum_memory', 0)
                    # 目的节点只需要1个量子比特，其他节点需要2个量子比特
                    required_qubits = 1 if i == len(current_path) - 1 else 2
                    path_width = min(path_width, node_memory // required_qubits)
                # 考虑路径上所有边的宽度
                if len(current_path) > 1:
                    for i in range(len(current_path) - 1):
                        u, v = current_path[i], current_path[i + 1]
                        edge_width = G[u][v].get('width', 0)
                        path_width = min(path_width, edge_width)
                else:
                    # 源节点和目标节点相同时
                    path_width = G.nodes[src].get('quantum_memory', 0) // 1
            else:
                path_width = 0
            
            # 统计每跳的纠缠成功率
            p_list = []
            if len(current_path) > 1:
                for i in range(len(current_path) - 1):
                    u, v = current_path[i], current_path[i + 1]
                    entanglement_prob = G[u][v].get('entanglement_prob', 0)
                    p_list.append(entanglement_prob)
            
            # 计算完整路径的EXT值
            ext_value = calculate_ext(path_width, p_list)
            print(f"找到路径: {current_path}, EXT值: {ext_value:.4f}, 宽度: {path_width}")
            return (ext_value, path_width, current_path)
        
        # 遍历当前节点的邻居
        for neighbor in G.neighbors(current_node):
            # 构造新路径
            new_path = current_path + [neighbor]
            
            # 计算新路径的宽度（路径上最小的边宽度和节点内存）
            new_width = float('inf')
            if len(new_path) >= 1:
                # 考虑路径上所有节点的内存
                for i, node in enumerate(new_path):
                    node_memory = G.nodes[node].get('quantum_memory', 0)
                    if node_memory == 0:
                        new_width = 0
                        break
                    # 目的节点只需要1个量子比特，其他节点需要2个量子比特
                    required_qubits = 1 if i == len(new_path) - 1 else 2
                    new_width = min(new_width, node_memory // required_qubits)
                
                # 只有当节点内存都满足时，才考虑边宽度
                if new_width > 0 and len(new_path) > 1:
                    for i in range(len(new_path) - 1):
                        u, v = new_path[i], new_path[i + 1]
                        edge_width = G[u][v].get('width', 0)
                        if edge_width == 0:
                            new_width = 0
                            break
                        new_width = min(new_width, edge_width)
                elif len(new_path) <= 1:
                    # 单节点路径宽度为节点内存
                    pass
                else:
                    new_width = 0
            else:
                new_width = 0
            
            # 计算新路径每跳的纠缠成功率
            new_p_list = []
            if len(new_path) > 1:
                for i in range(len(new_path) - 1):
                    u, v = new_path[i], new_path[i + 1]
                    prob = G[u][v].get('entanglement_prob', 0)
                    new_p_list.append(prob)
            
            # 计算新路径的EXT值作为评估值
            new_ext = calculate_ext(new_width, new_p_list)
            
            # 如果新路径的评估值更大，则更新
            if new_ext > ext_dict[neighbor]:
                ext_dict[neighbor] = new_ext
                path_dict[neighbor] = new_path
                width_dict[neighbor] = new_width
                heapq.heappush(pq, (-new_ext, neighbor, new_path, new_width))
    
    # 如果没有找到路径，返回None
    print(f"未找到从节点 {src} 到节点 {dst} 的路径")
    return None


def calculate_ext(W, p_list, q=0.95):
    """
    计算路径的预期吞吐量 (EXT)
    
    参数:
        W: 路径宽度 (每跳的信道数)
        p_list: 每跳的信道成功率列表 (p_1, p_2, ..., p_h)
        q: 交换操作成功率 (默认0.95)
        
    返回:
        EXT值 (E_t)
    """
    h = len(p_list)  # 路径跳数
    if h == 0:
        return 0.0
    
    # 初始化概率矩阵 (h x (W+1))
    Q = [[0.0] * (W+1) for _ in range(h)]
    P = [[0.0] * (W+1) for _ in range(h)]
    
    # P k,i = P[K-1][i]  Q k,i = Q[K-1][i]
    # i = 1,2,3,...,W      k = 1,2,3,...,h


    # 计算第一跳的概率P (k=1)和所有的Q k,i

    # for i in range(1, W+1):
    #     # Q k,i = comb(W, i) * ( p_k ** i ) * ( (1 - p_k) ** (W - i) )
    #     Q[0][i] = comb(W, i) * (p_list[0] ** i) * ((1 - p_list[0]) ** (W - i))
    #     # P 1,i = Q 1,i
    #     P[0][i] = Q[0][i]
    #     for k in range(2, h+1):
    #         Q[k-1][i] = comb(W, i) * (p_list[k-1] ** i) * ((1 - p_list[k-1]) ** (W - i))
    for k in range(1, h+1):
        for i in range(1, W+1):
            Q[k-1][i] = comb(W, i) * (p_list[k-1] ** i) * ((1 - p_list[k-1]) ** (W - i))
    for i in range(1, W+1):
        # P 1,i = Q 1,i
        P[0][i] = Q[0][i]

    
    # 递归计算后续跳的概率 (k=2 to h) (i=1 to W)
    for k in range(2, h+1):
        for i in range(1, W+1):
            # sum_Q = Q k,l l:i-W 
            sum_Q = sum(Q[k-1][l] for l in range(i, W+1))
            # sum_P = P k-1,l l:i+1-W 
            sum_P = sum(P[k-2][l] for l in range(i+1, W+1))
            # P k,i = P k-1,i * sum_Q + Q k,i * sum_P
            P[k-1][i] = P[k-2][i] * sum_Q + Q[k-1][i] * sum_P
    
    # 计算最终EXT值
    ext = 0.0
    ext = sum(i * P[h-1][i] for i in range(1, W+1))
    # 乘以交换成功率
    ext *= (q ** (h-1))
    
    return ext


def q_cast_p2_recovery_path(G, selected_paths, resource_usage, k=3):
    """
    Q-CAST的P2阶段恢复路径选择逻辑
    
    参数:
        G: 主路径计算后剩余网络资源图
        selected_paths: 已选择的主路径列表
        resource_usage: 资源使用情况（剩余资源）
        k: 最大子段长度
    返回:
        recovery_paths: 恢复路径列表
    """
    recovery_paths = []
    
    print(f"\n开始寻找恢复路径，共有{len(selected_paths)}条主路径需要检查")
    
    # 使用优先队列存储所有路径段，按EXT值从小到大排序
    segment_queue = []
    
    # 创建一个字典来存储每个子段对应的原始请求
    segment_to_request = {}
    
    for s, d, path, width, ext in selected_paths:  # 每条主路径
        print(f"  检查主路径: 源{path[0]}->目的{path[-1]}, 路径={path}, 宽度={width}, EXT={ext:.4f}")
        for l in range(1, k+1):                     # 子段长度1到k
            for i in range(len(path)-l):            # 滑动窗口
                src = path[i]                       # 子段起点
                dst = path[i+l]                     # 子段终点
                print(f"    记录子段: {src}->{dst}, 段长度={l}, 起始索引={i}")
                
                # 记录子段对应的原始请求
                segment_to_request[(src, dst)] = (s, d)
                
                # 计算该段的EXT值
                p_list = []
                for j in range(i, i + l):
                    if j + 1 < len(path):  # 确保不越界
                        u = path[j]
                        v = path[j+1]
                        # 获取边的纠缠概率
                        p = G[u][v].get('entanglement_prob', 0)  
                        p_list.append(p)
                
                # 计算EXT值
                if p_list:
                    segment_ext = calculate_ext(W=width, p_list=p_list)
                    # 将子段信息添加到优先队列中（按EXT值从小到大排序）
                    heapq.heappush(segment_queue, (segment_ext, src, dst, path, i, l, width))
                    print(f"      子段{src}->{dst}的EXT值: {segment_ext:.4f}")
    
    # 按EXT值从小到大处理所有子段
    print(f"\n按EXT值从小到大处理{len(segment_queue)}个子段")
    while segment_queue:
        segment_ext, src, dst, path, start_idx, segment_length, width = heapq.heappop(segment_queue)
        print(f"  处理子段: {src}->{dst}, EXT值: {segment_ext:.4f}")
        
        # 为子段寻找恢复路径
        result = find_recovery_path(G, src, dst, resource_usage, width)
        if result:
            recovery_path, try_width = result
            print(f"    成功找到恢复路径: {recovery_path}, 宽度={try_width}")

            # 获取该子段对应的原始请求
            original_request = segment_to_request.get((src, dst), (src, dst))
            original_s, original_d = original_request
            
            # 将恢复路径的源目的节点改为原始请求的源目的节点
            recovery_paths.append((original_s, original_d, recovery_path, try_width, src, dst))
            print(try_width == width)
            # 更新资源使用情况，预留资源
            update_resource_usage(recovery_path, resource_usage, try_width)
        else:
            print(f"    未找到恢复路径")
    
    print(f"\n恢复路径查找完成，共找到{len(recovery_paths)}条恢复路径")
    return recovery_paths

def needs_recovery(G, src, dst, path, start_idx, segment_length, width, k=3, EXT_threshold=0.5):
    """
    检查是否需要为指定路径段寻找恢复路径
    
    参数:
        G: 网络图
        src: 子段起点
        dst: 子段终点
        path: 主路径
        start_idx: 子段在主路径中的起始索引
        segment_length: 子段长度
        width: 主路径宽度
        k: 最大子段长度
        EXT_threshold: EXT阈值
    返回:
        是否需要恢复路径
    """
    try:
        # 条件1：主路径段长度 ≤ k（链路状态传播范围）
        if segment_length > k:
            return False
        
        # 条件2：该段的EXT预期值低于阈值
        # 提取路径段的边
        p_list = []
        for j in range(start_idx, start_idx + segment_length):
            if j + 1 < len(path):  # 确保不越界
                u = path[j]
                v = path[j+1]
                # 获取边的纠缠概率
                p = G[u][v].get('entanglement_prob', 0.7)  # 使用默认值0.7避免无法计算
                p_list.append(p)
        
        # 计算EXT值
        if p_list:
            ext = calculate_ext(W=width, p_list=p_list)
            # 打印调试信息
            print(f"    子段{src}->{dst}的EXT计算: p_list={p_list}, EXT={ext:.4f}, 阈值={EXT_threshold}")
            result = ext < EXT_threshold
            print(f"    子段{src}->{dst}是否需要恢复: {result} (EXT={ext:.4f} {'<' if result else '>='} {EXT_threshold})")
            return result
        return False
    except Exception as e:
        print(f"needs_recovery函数错误: {e}")
        return False

def find_recovery_path(G, src, dst, resource_usage, width):
    """
    寻找恢复路径
    
    参数:
        G: 网络图
        src: 源节点
        dst: 目的节点
        resource_usage: 资源使用情况
        width: 路径宽度
    返回:
        恢复路径或None
    """
    try:
        # 打印调试信息
        print(f"尝试寻找恢复路径: 从{src}到{dst}, 需求宽度={width}")
        
        # 资源检查 - 确保源节点和目的节点在资源使用表中
        if src not in resource_usage['nodes'] or dst not in resource_usage['nodes']:
            print(f"节点{src}或{dst}不在资源使用表中")
            return None
        
        # 先尝试直接使用NetworkX的最短路径算法寻找任何可能的路径
        try:
            # 首先使用简单的最短路径算法
            recovery_path = nx.shortest_path(G, src, dst, weight=None)  # 不考虑权重，只找最短路径
            print(f"找到基本路径: {recovery_path}")
            
            # 尝试使用最小可能的宽度1
            try_width = 1
            print(f"  尝试使用最小宽度={try_width}")
            
            # 检查路径上的资源是否足够支持最小宽度
            # 简化资源检查逻辑，只检查节点是否至少有1个量子比特，边是否至少有1个带宽
            path_valid = True
            
            # 检查节点资源
            for node in recovery_path:
                if resource_usage['nodes'].get(node, 0) < 1:
                    print(f"    节点{node}资源严重不足，需要至少1个量子比特，现有{resource_usage['nodes'].get(node, 0)}")
                    path_valid = False
                    break
            
            # 检查边资源
            if path_valid:
                for i in range(len(recovery_path) - 1):
                    u, v = recovery_path[i], recovery_path[i + 1]
                    edge_key = tuple(sorted([u, v]))
                    if resource_usage['edges'].get(edge_key, 0) < 1:
                        print(f"    边{edge_key}资源严重不足，需要至少1个带宽，现有{resource_usage['edges'].get(edge_key, 0)}")
                        path_valid = False
                        break
            
            if path_valid:
                print(f"找到可用的恢复路径: {recovery_path}, 宽度={try_width}")
                return recovery_path, try_width

        except nx.NetworkXNoPath:
            print("  基本最短路径算法未找到路径")
        
        # 如果基本路径不可用，尝试使用cal_candidates_eda函数
        print(f"  尝试使用cal_candidates_eda函数寻找路径")
        result = cal_candidates_eda(G, src, dst)
        
        if result:
            ext_value, path_width, recovery_path = result
            # 验证路径是否有效
            if len(recovery_path) >= 2 and recovery_path[0] == src and recovery_path[-1] == dst:
                print(f"找到EDA路径: {recovery_path}, 宽度={path_width}, EXT={ext_value:.4f}")
                
                # 再次尝试使用最小宽度1
                try_width = 1
                print(f"  尝试使用最小宽度={try_width}")
                
                # 简化的资源检查
                path_valid = True
                
                # 检查节点资源
                for node in recovery_path:
                    if resource_usage['nodes'].get(node, 0) < 1:
                        print(f"    节点{node}资源严重不足，需要至少1个量子比特，现有{resource_usage['nodes'].get(node, 0)}")
                        path_valid = False
                        break
                
                # 检查边资源
                if path_valid:
                    for i in range(len(recovery_path) - 1):
                        u, v = recovery_path[i], recovery_path[i + 1]
                        edge_key = tuple(sorted([u, v]))
                        if resource_usage['edges'].get(edge_key, 0) < 1:
                            print(f"    边{edge_key}资源严重不足，需要至少1个带宽，现有{resource_usage['edges'].get(edge_key, 0)}")
                            path_valid = False
                            break
                
                if path_valid:
                    print(f"找到可用的恢复路径: {recovery_path}, 宽度={try_width}, EXT={ext_value:.4f}")
                    return recovery_path, try_width
        
        print(f"未找到从{src}到{dst}的恢复路径")
        return None
    except Exception as e:
        print(f"find_recovery_path函数错误: {e}")
        return None

def update_resource_usage(path, resource_usage, width):
    """
    更新资源使用情况，确保资源不会变为负值
    
    参数:
        path: 路径
        resource_usage: 资源使用情况字典
        width: 路径宽度
    """
    try:
        print(f"更新资源使用情况: 路径{path}, 宽度{width}")
        
        # 首先检查所有资源是否足够，避免部分更新后出现资源不足
        sufficient_resources = True
        node_updates = {}
        edge_updates = {}
        
        # 检查并计算节点资源更新
        for i, node in enumerate(path):
            required_qubits = 1 
            total_required = required_qubits * width
            if node in resource_usage['nodes']:
                if resource_usage['nodes'][node] < total_required:
                    print(f"    节点{node}资源不足，无法更新")
                    sufficient_resources = False
                    break
                node_updates[node] = total_required
            else:
                print(f"    节点{node}不在资源使用表中")
                sufficient_resources = False
                break
        
        # 检查并计算边资源更新
        if sufficient_resources:
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_key = tuple(sorted([u, v]))
                if edge_key in resource_usage['edges']:
                    if resource_usage['edges'][edge_key] < width:
                        print(f"    边{edge_key}资源不足，无法更新")
                        sufficient_resources = False
                        break
                    edge_updates[edge_key] = width
                else:
                    print(f"    边{edge_key}不在资源使用表中")
                    sufficient_resources = False
                    break
        
        # 只有在所有资源都足够的情况下才进行实际更新
        if sufficient_resources:
            # 更新节点资源
            for node, amount in node_updates.items():
                original = resource_usage['nodes'][node]
                resource_usage['nodes'][node] -= amount
                print(f"  节点{node}: 从{original}减至{resource_usage['nodes'][node]}")
            
            # 更新边资源
            for edge_key, amount in edge_updates.items():
                original = resource_usage['edges'][edge_key]
                resource_usage['edges'][edge_key] -= amount
                print(f"  边{edge_key}: 从{original}减至{resource_usage['edges'][edge_key]}")
        else:
            print("    资源不足，取消更新")
    except Exception as e:
        print(f"update_resource_usage函数错误: {e}")

# 添加纠缠生成逻辑
def generate_entanglement_for_paths(selected_paths, recovery_paths, G):
    """
    根据主路径和恢复路径在对应链路上按照纠缠生成成功率生成纠缠
    
    参数:
        selected_paths: 主路径列表
        recovery_paths: 恢复路径列表
        G: 网络图
    
    返回:
        entanglement_resources: 生成的纠缠资源总情况
        path_resources: 主路径上的纠缠资源情况

    """
    # 初始化纠缠资源字典
    entanglement_resources = {
        'nodes': {},  # 节点纠缠资源
        'edges': {}   # 边纠缠资源
    }
    
    path_specific_resources = {}
    path_resources = {
        'edges': {},
        'nodes': {}
    }  
    recover_path_specific_resources = {}
    recover_path_resources = {
        'edges': {},
        'nodes': {}
    } 

    # 初始化节点纠缠资源
    for node in G.nodes():
        entanglement_resources['nodes'][node] = 0
        path_resources['nodes'][node] = 0
        recover_path_resources['nodes'][node] = 0


    
    # 初始化边纠缠资源
    for u, v in G.edges():
        edge_key = tuple(sorted([u, v]))
        entanglement_resources['edges'][edge_key] = 0
        recover_path_resources['edges'][edge_key] = 0
        path_resources['edges'][edge_key] = 0

    
    # 为每个主路径生成纠缠
    print("\n===== 主路径纠缠生成 =====")
    for s, d, path, width, ext in selected_paths:
        print(f"处理主路径 ({s}->{d}): {path}")
        bot_cap_threshold = width
        # 主路径上的所有链路都会生成纠缠
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_key = tuple(sorted([u, v]))
            
            # 获取边的纠缠生成成功率
            edge_data = G[u][v]
            entanglement_prob = edge_data.get('entanglement_prob', 0.0)
            
            # 每条信道只能生成一对纠缠，主路径有bot_cap_threshold条信道资源
            # 按照成功率生成纠缠
            entangled_pairs = 0
            for _ in range(int(bot_cap_threshold)):
                if random.random() < entanglement_prob:
                    entangled_pairs += 1
            
            # 记录生成的纠缠对
            entanglement_resources['edges'][edge_key] += entangled_pairs
            path_resources['edges'][edge_key] += entangled_pairs
            
            # 更新节点纠缠资源
            entanglement_resources['nodes'][u] += entangled_pairs
            entanglement_resources['nodes'][v] += entangled_pairs
            path_resources['nodes'][u] += entangled_pairs
            path_resources['nodes'][v] += entangled_pairs
            
            print(f"  边 {edge_key}: 成功率 {entanglement_prob:.2f}, 生成 {entangled_pairs} 对纠缠")
        path_specific_resources[(s, d, ','.join(map(str, path)))] = path_resources

    
    # 为每个恢复路径生成纠缠
    print("\n===== 恢复路径纠缠生成 =====")
    recovery_paths_with_resources = []  # 用于存储有资源生成的恢复路径
    for src, dst, path, width, orig_src, orig_dst in recovery_paths:
        print(f"处理恢复路径 ({src}->{dst}): {path}")
        
        bot_cap_threshold = width
        total_entangled_pairs = 0  # 用于跟踪该路径上生成的总纠缠对数
        
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_key = tuple(sorted([u, v]))
            
            # 获取边的纠缠生成成功率
            edge_data = G[u][v]
            entanglement_prob = edge_data.get('entanglement_prob', 0.0)
            
            # 每条信道只能生成一对纠缠，主路径有bot_cap_threshold条信道资源
            # 按照成功率生成纠缠
            entangled_pairs = 0
            for _ in range(int(bot_cap_threshold)):
                if random.random() < entanglement_prob:
                    entangled_pairs += 1
            
            # 记录生成的纠缠对
            entanglement_resources['edges'][edge_key] += entangled_pairs
            
            # 更新节点纠缠资源
            entanglement_resources['nodes'][u] += entangled_pairs
            entanglement_resources['nodes'][v] += entangled_pairs
            
            print(f"  边 {edge_key}: 成功率 {entanglement_prob:.2f}, 生成 {entangled_pairs} 对纠缠")
            recover_path_resources['edges'][edge_key] += entangled_pairs
            
            # 累计总纠缠对数
            total_entangled_pairs += entangled_pairs
        
        # 只有当路径上生成了纠缠资源时，才将该恢复路径添加到列表中
        if total_entangled_pairs > 0:
            recover_path_specific_resources[(src, dst, ','.join(map(str, path)))] = recover_path_resources.copy()
            recovery_paths_with_resources.append((src, dst, path, width, orig_src, orig_dst))
            print(f"  恢复路径 {path} 成功生成 {total_entangled_pairs} 对纠缠资源")
        else:
            print(f"  恢复路径 {path} 未能生成纠缠资源")
    
    return entanglement_resources, path_specific_resources, recover_path_specific_resources, recovery_paths_with_resources


# 添加纠缠交换逻辑
def perform_entanglement_swapping(selected_paths, recovery_paths, sd_requests, entanglement_resources, path_specific_resources, recover_path_specific_resources, G, swapping_prob=0.9):
    """
    根据主路径和恢复路径生成的纠缠资源执行纠缠交换操作生成长距离纠缠
    
    参数:
        selected_paths: 主路径列表
        recovery_paths: 恢复路径列表
        path_specific_resources: 每个路径的独立资源情况
        entanglement_resources: 生成的纠缠资源情况
        G: 网络图
        swapping_prob: 纠缠交换成功率
    
    返回:
        long_distance_entanglement: 各请求生成的长距离纠缠数量
    """
    # 初始化长距离纠缠字典
    long_distance_entanglement = {}
    # 根据sd_requests当前请求初始化long_distance_entanglement
    long_distance_entanglement = {sd: 0 for sd in sd_requests}

    # 先处理主路径的纠缠交换
    print("\n===== 主路径纠缠交换 =====")
    for s, d, path, width, ext in selected_paths:
        print(f"处理主路径 ({s}->{d}): {path}")
        
        # 获取该路径的独立资源
        path_resources = path_specific_resources[(s, d, ','.join(map(str, path)))]

        
        # 如果路径只有两个节点(一条边)，则当前纠缠资源就是长距离纠缠，无需交换
        if len(path) == 2:
            # 直接计算这条边上的纠缠资源
            u, v = path[0], path[1]
            edge_key = tuple(sorted([u, v]))
            entanglement_count = path_resources['edges'].get(edge_key, 0)
            
            # 记录该请求对生成的长距离纠缠数量
            long_distance_entanglement[(s, d)] += entanglement_count
            
            # 扣除资源
            if edge_key in path_resources['edges']:
                path_resources['edges'][edge_key] -= entanglement_count
            if edge_key in entanglement_resources['edges']:
                entanglement_resources['edges'][edge_key] -= entanglement_count
            
            print(f"  路径只有两个节点，直接生成 {entanglement_count} 对长距离纠缠")
        else:
            # 计算路径上可以执行的纠缠交换次数
            # 取路径上所有边的纠缠资源的最小值
            min_entanglement = float('inf')
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_key = tuple(sorted([u, v]))
                entanglement_count = path_resources['edges'].get(edge_key, 0)
                if entanglement_count < min_entanglement:
                    min_entanglement = entanglement_count
            
            # 如果路径上没有纠缠资源，则无法执行纠缠交换
            if min_entanglement == 0 or min_entanglement == float('inf'):
                print(f"  无法执行纠缠交换: 路径上没有足够的纠缠资源")
                successful_swaps = 0
            else:
                # 根据纠缠交换成功率计算成功生成的长距离纠缠数量
                # 由于生成长距离纠缠需要路径上每个节点的纠缠交换都成功，
                # 设路径长度为 n，则需 n-1 次交换，每次交换成功率为 swapping_prob，
                # 整体成功率为 swapping_prob^(n-1)
                successful_swaps = 0
                path_length = len(path)
                overall_swapping_prob = swapping_prob ** (path_length - 1)
                for _ in range(int(min_entanglement)):
                    if random.random() < overall_swapping_prob:
                        successful_swaps += 1
                
                # 在执行完纠缠交换操作之后，扣除当前路径上每条边 min_entanglement 个纠缠资源
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge_key = tuple(sorted([u, v]))
                    if edge_key in path_resources['edges']:
                        path_resources['edges'][edge_key] -= int(min_entanglement)
                    # 同时更新全局资源
                    if edge_key in entanglement_resources['edges']:
                        entanglement_resources['edges'][edge_key] -= int(min_entanglement)
                
            # 记录该请求对生成的长距离纠缠数量
            long_distance_entanglement[(s, d)] += successful_swaps
            print(f"  生成 {successful_swaps} 对长距离纠缠")
    
    # 输出主路径纠缠交换后的剩余边纠缠资源
    print("\n===== 主路径纠缠交换后剩余边纠缠资源 =====")
    for edge, count in entanglement_resources['edges'].items():
        if count > 0:
            print(f"  边 {edge}: {count} 对纠缠")
        elif count < 0:
            print(f"  边 {edge}: {count} 对纠缠 (警告: 资源为负)")
    
    # 再处理恢复路径的纠缠交换
    # 根据当前剩余纠缠资源自动组成请求的完整路径并执行交换
    print("\n===== 恢复路径纠缠交换 =====")
    
    # 创建一个字典来存储每个SD对的恢复路径资源
    sd_recovery_resources = {}
    
    # 遍历所有恢复路径，收集每个SD对的恢复路径资源
    for src, dst, path, width, orig_src, orig_dst in recovery_paths:
        print(f"处理恢复路径 ({src}->{dst}): {path}")
        
        # 获取该恢复路径的资源
        if (src, dst, ','.join(map(str, path))) in recover_path_specific_resources:
            recovery_resources = recover_path_specific_resources[(src, dst, ','.join(map(str, path)))]
            
            # 将恢复路径资源添加到对应SD对的资源列表中
            if (src, dst) not in sd_recovery_resources:
                sd_recovery_resources[(src, dst)] = []
            sd_recovery_resources[(src, dst)].append({
                'path': path,
                'resources': recovery_resources,
                'width': width
            })
            
            print(f"  恢复路径 {path} 有纠缠资源")
        else:
            print(f"  恢复路径 {path} 没有纠缠资源")
    
    # 遍历每个SD对的恢复路径资源
    for (src, dst), recovery_info_list in sd_recovery_resources.items():
        print(f"\n处理SD对 ({src}->{dst}) 的恢复路径资源")
        
        # 查找与恢复路径源目的节点匹配的主路径资源
        main_path_resources = None
        main_path = None
        main_src, main_dst = None, None
        for s, d, path, width, ext in selected_paths:
            if s == src and d == dst:
                main_path = path
                main_src, main_dst = s, d
                main_path_resources = path_specific_resources.get((s, d, ','.join(map(str, path))), None)
                break
        
        # 如果没有找到完全匹配的主路径，尝试查找部分匹配的主路径
        # 即恢复路径的源或目的节点在主路径的端点上
        if not main_path_resources:
            print(f"  未找到完全匹配的主路径，尝试查找部分匹配的主路径")
            for s, d, path, width, ext in selected_paths:
                # 检查恢复路径的源或目的节点是否与主路径的端点匹配
                if (src == s or src == d or dst == s or dst == d):
                    main_path = path
                    main_src, main_dst = s, d
                    main_path_resources = path_specific_resources.get((s, d, ','.join(map(str, path))), None)
                    print(f"    找到部分匹配的主路径 ({s}->{d}): {path}")
                    break
        
        # 如果找到了主路径资源，则尝试整合资源进行纠缠交换
        if main_path_resources and main_path:
            print(f"  找到主路径 {main_path} 的资源，尝试整合资源进行纠缠交换")
            
            # 遍历该SD对的所有恢复路径
            for recovery_info in recovery_info_list:
                recovery_path = recovery_info['path']
                recovery_resources = recovery_info['resources']
                recovery_width = recovery_info['width']
                
                print(f"    尝试使用恢复路径 {recovery_path} 的资源")
                
                # 创建整合后的资源字典
                combined_resources = {
                    'nodes': {},
                    'edges': {}
                }
                
                # 复制主路径资源到整合资源中
                for node, count in main_path_resources['nodes'].items():
                    combined_resources['nodes'][node] = count
                for edge, count in main_path_resources['edges'].items():
                    combined_resources['edges'][edge] = count
                
                # 添加恢复路径资源到整合资源中
                for node, count in recovery_resources['nodes'].items():
                    if node in combined_resources['nodes']:
                        combined_resources['nodes'][node] += count
                    else:
                        combined_resources['nodes'][node] = count
                
                for edge, count in recovery_resources['edges'].items():
                    if edge in combined_resources['edges']:
                        combined_resources['edges'][edge] += count
                    else:
                        combined_resources['edges'][edge] = count
                
                # 检查整合后的资源是否足够执行主路径的纠缠交换
                min_entanglement = float('inf')
                for i in range(len(main_path) - 1):
                    u, v = main_path[i], main_path[i + 1]
                    edge_key = tuple(sorted([u, v]))
                    entanglement_count = combined_resources['edges'].get(edge_key, 0)
                    if entanglement_count < min_entanglement:
                        min_entanglement = entanglement_count
                
                # 如果资源足够，则执行纠缠交换
                if min_entanglement > 0 and min_entanglement != float('inf'):
                    print(f"      整合后的资源足够，执行纠缠交换")
                    
                    # 计算成功交换的纠缠对数
                    successful_swaps = 0
                    path_length = len(main_path)
                    overall_swapping_prob = swapping_prob ** (path_length - 1)
                    for _ in range(int(min_entanglement)):
                        if random.random() < overall_swapping_prob:
                            successful_swaps += 1
                    
                    # 更新资源
                    # 扣除主路径资源
                    for i in range(len(main_path) - 1):
                        u, v = main_path[i], main_path[i + 1]
                        edge_key = tuple(sorted([u, v]))
                        if edge_key in main_path_resources['edges']:
                            main_path_resources['edges'][edge_key] -= int(min_entanglement)
                        if edge_key in entanglement_resources['edges']:
                            entanglement_resources['edges'][edge_key] -= int(min_entanglement)
                    
                    # 扣除恢复路径资源
                    for i in range(len(recovery_path) - 1):
                        u, v = recovery_path[i], recovery_path[i + 1]
                        edge_key = tuple(sorted([u, v]))
                        if edge_key in recovery_resources['edges']:
                            recovery_resources['edges'][edge_key] -= int(min_entanglement)
                        if edge_key in entanglement_resources['edges']:
                            entanglement_resources['edges'][edge_key] -= int(min_entanglement)
                    
                    # 更新节点资源
                    for node in main_path:
                        if node in main_path_resources['nodes']:
                            main_path_resources['nodes'][node] -= int(min_entanglement)
                        if node in entanglement_resources['nodes']:
                            entanglement_resources['nodes'][node] -= int(min_entanglement)
                    
                    for node in recovery_path:
                        if node in recovery_resources['nodes']:
                            recovery_resources['nodes'][node] -= int(min_entanglement)
                        if node in entanglement_resources['nodes']:
                            entanglement_resources['nodes'][node] -= int(min_entanglement)
                    
                    # 记录生成的长距离纠缠
                    long_distance_entanglement[(main_src, main_dst)] += successful_swaps
                    print(f"      生成 {successful_swaps} 对长距离纠缠")
                    
                    # 跳出当前SD对的恢复路径循环，处理下一个SD对
                    break
                else:
                    print(f"      整合后的资源不足，尝试下一个恢复路径")
        else:
            print(f"  未找到SD对 ({src}->{dst}) 的主路径资源")
    
    # 处理剩余的纠缠资源，构建新的拓扑图
    print("\n===== 处理剩余纠缠资源 =====")
    
    # 创建剩余资源图
    residual_graph = nx.Graph()
    
    # 添加节点和其剩余资源
    for node, count in entanglement_resources['nodes'].items():
        if count > 0:
            residual_graph.add_node(node, entanglement_count=count)
    
    # 添加边和其剩余资源
    for edge, count in entanglement_resources['edges'].items():
        if count > 0:
            u, v = edge
            residual_graph.add_edge(u, v, entanglement_count=count)
    
    print(f"  剩余资源图节点数: {residual_graph.number_of_nodes()}")
    print(f"  剩余资源图边数: {residual_graph.number_of_edges()}")
    
    # 使用剩余资源尝试满足请求
    print("\n使用剩余资源尝试满足请求:")
    
    # 遍历所有请求
    for src, dst in sd_requests:
        print(f"  尝试为请求 ({src}->{dst}) 构建路径")
        
        # 检查源节点和目的节点是否在剩余资源图中
        if src not in residual_graph.nodes() or dst not in residual_graph.nodes():
            print(f"    源节点或目的节点不在剩余资源图中")
            continue
        
        # 尝试在剩余资源图中找到路径
        try:
            # 使用简单的最短路径算法
            path = nx.shortest_path(residual_graph, src, dst)
            print(f"    找到路径: {path}")
            
            # 检查路径上的资源是否足够
            min_entanglement = float('inf')
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_data = residual_graph[u][v]
                entanglement_count = edge_data.get('entanglement_count', 0)
                if entanglement_count < min_entanglement:
                    min_entanglement = entanglement_count
            
            # 如果资源足够，则执行纠缠交换
            if min_entanglement > 0 and min_entanglement != float('inf'):
                print(f"    路径资源足够，执行纠缠交换")
                
                # 计算成功交换的纠缠对数
                successful_swaps = 0
                path_length = len(path)
                overall_swapping_prob = swapping_prob ** (path_length - 1)
                for _ in range(int(min_entanglement)):
                    if random.random() < overall_swapping_prob:
                        successful_swaps += 1
                
                # 扣除资源
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    # 更新剩余资源图中的资源
                    if 'entanglement_count' in residual_graph[u][v]:
                        residual_graph[u][v]['entanglement_count'] -= int(min_entanglement)
                    
                    # 更新全局资源
                    edge_key = tuple(sorted([u, v]))
                    if edge_key in entanglement_resources['edges']:
                        entanglement_resources['edges'][edge_key] -= int(min_entanglement)
                
                # 更新节点资源
                for node in path:
                    # 更新剩余资源图中的资源
                    if 'entanglement_count' in residual_graph.nodes[node]:
                        residual_graph.nodes[node]['entanglement_count'] -= int(min_entanglement)
                    
                    # 更新全局资源
                    if node in entanglement_resources['nodes']:
                        entanglement_resources['nodes'][node] -= int(min_entanglement)
                
                # 记录生成的长距离纠缠
                long_distance_entanglement[(src, dst)] += successful_swaps
                print(f"    生成 {successful_swaps} 对长距离纠缠")
            else:
                print(f"    路径资源不足")
        except nx.NetworkXNoPath:
            print(f"    无法找到从 {src} 到 {dst} 的路径")
        except Exception as e:
            print(f"    寻找路径时出错: {e}")
    
    # 继续处理剩余的恢复路径（如果有的话）
    # 这里可以添加更复杂的逻辑来处理剩余的恢复路径
    
    return long_distance_entanglement


def q_cast_main(G, sd_requests):
    """
    Q-CAST算法主函数
    """
    print("===== Q-CAST算法开始执行 =====")
    
    
    # 使用P2阶段的EDA算法选择路径
    print("\n--- P2阶段：G-EDA算法路径选择 ---")
    # 计算主路径
    print("\n--- 主路径计算 ---")
    # 返回主路径列表selected_paths和剩余资源resource_usage
    selected_paths, resource_usage, G_res = q_cast_p2_greedy_path_selection(G, sd_requests)

    print("主路径选择后节点量子比特数:")
    for node, qm in resource_usage['nodes'].items():
        print(f"  节点 {node}: {qm} 个量子内存")
    print("主路径选择后边占用情况:")
    for edge, width in resource_usage['edges'].items():
        print(f"  边 {edge}: 剩余带宽 {width}")
    
    # 输出主路径列表
    print("\n--- 主路径列表 ---")
    for i, (s, d, path, width, ext) in enumerate(selected_paths):
        print(f"路径 {i+1}: 源节点 {s} -> 目的节点 {d}, 路径: {path}, 宽度: {width}, EXT值: {ext:.4f}")

    # 计算恢复路径
    print("\n--- 恢复路径计算 ---")
    recovery_paths = q_cast_p2_recovery_path(G_res, selected_paths, resource_usage, k=3)

    # 输出恢复路径列表
    print("\n--- 恢复路径列表 ---")
    if recovery_paths:
        for i, (src, dst, path, width, orig_src, orig_dst) in enumerate(recovery_paths):
            print(f"恢复路径 {i+1}: 源节点 {src} -> 目的节点 {dst}, 路径: {path}, 宽度: {width}, 原始子段: {orig_src} -> {orig_dst}")
    else:
        print("没有找到需要恢复的路径")
    
    # 更新资源使用情况统计
    # 注意：资源使用情况已经在q_cast_p2_recovery_path函数中更新
    print("\n恢复路径选择后节点量子比特数:")
    for node, qm in resource_usage['nodes'].items():
        print(f"  节点 {node}: {qm} 个量子内存")
    print("恢复路径选择后边占用情况:")
    for edge, width in resource_usage['edges'].items():
        print(f"  边 {edge}: 剩余带宽 {width}")

    # P3阶段：纠缠生成
    print("\n--- P3阶段：纠缠生成 ---")
    # 执行纠缠生成
    entanglement_resources, path_specific_resources, recover_path_specific_resources, recovery_paths_with_resources = generate_entanglement_for_paths(selected_paths, recovery_paths, G)

    
    # 输出纠缠资源情况
    print("\n===== 纠缠资源情况 =====")
    print("节点纠缠资源:")
    for node, count in entanglement_resources['nodes'].items():
        if count > 0:
            print(f"  节点 {node}: {count} 对纠缠")
    print("边纠缠资源:")
    for edge, count in entanglement_resources['edges'].items():
        if count > 0:
            print(f"  边 {edge}: {count} 对纠缠")

    print("\n============================\n")

    # P4阶段：纠缠交换
    print("\n--- P4阶段：纠缠交换 ---")
    # 执行纠缠交换
    long_distance_entanglement = perform_entanglement_swapping(selected_paths, recovery_paths_with_resources, sd_requests, entanglement_resources, path_specific_resources, recover_path_specific_resources, G, swapping_prob=0.9)



    # 输出长距离纠缠情况
    print("\n===== 长距离纠缠情况 =====")
    for sd_pair, count in long_distance_entanglement.items():
        print(f"请求 {sd_pair}: 生成 {count} 对长距离纠缠")

    print("\n============================\n")
    
    print("\n===== Q-CAST算法执行结束 =====")
    

def qcast():
    """
    测试Q-CAST算法（使用P2阶段的贪婪路径选择算法）
    """
    # # 示例拓扑1
    # G = nx.Graph()  # 创建无向图
    # edges = [
    #     (1, 2, {'weight': 4, 'entanglement_prob': 0.9, 'width': 2}),
    #     (1, 3, {'weight': 2, 'entanglement_prob': 0.8, 'width': 3}),
    #     (1, 5, {'weight': 5, 'entanglement_prob': 0.7, 'width': 2}),
    #     (2, 3, {'weight': 5, 'entanglement_prob': 0.7, 'width': 1}),
    #     (2, 4, {'weight': 1, 'entanglement_prob': 0.5, 'width': 2}),
    #     (2, 6, {'weight': 3, 'entanglement_prob': 0.8, 'width': 3}),
    #     (3, 4, {'weight': 1, 'entanglement_prob': 0.6, 'width': 4}),
    #     (3, 6, {'weight': 2, 'entanglement_prob': 0.85, 'width': 2}),
    #     (3, 7, {'weight': 6, 'entanglement_prob': 0.65, 'width': 1}),
    #     (4, 7, {'weight': 4, 'entanglement_prob': 0.75, 'width': 3}),
    #     (4, 8, {'weight': 3, 'entanglement_prob': 0.8, 'width': 2}),
    #     (5, 6, {'weight': 2, 'entanglement_prob': 0.9, 'width': 3}),
    #     (5, 9, {'weight': 4, 'entanglement_prob': 0.7, 'width': 2}),
    #     (6, 7, {'weight': 3, 'entanglement_prob': 0.8, 'width': 3}),
    #     (6, 9, {'weight': 5, 'entanglement_prob': 0.6, 'width': 1}),
    #     (6, 10, {'weight': 6, 'entanglement_prob': 0.55, 'width': 2}),
    #     (7, 8, {'weight': 2, 'entanglement_prob': 0.85, 'width': 3}),
    #     (7, 10, {'weight': 4, 'entanglement_prob': 0.7, 'width': 2}),
    #     (8, 10, {'weight': 3, 'entanglement_prob': 0.8, 'width': 3}),
    #     (9, 10, {'weight': 2, 'entanglement_prob': 0.85, 'width': 2})
    # ]
    # G.add_edges_from(edges)

    # # 定义节点量子内存资源列表，方便直观查看
    # node_memory = {
    #     1: 12,
    #     2: 10,
    #     3: 14,
    #     4: 11,
    #     5: 13,
    #     6: 12,
    #     7: 10,
    #     8: 14,
    #     9: 11,
    #     10: 13
    # }
    # # 设置节点属性
    # nx.set_node_attributes(G, node_memory, 'quantum_memory')

    # 示例拓扑2
    G = nx.Graph()  # 创建无向图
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
    G.add_edges_from(edges)

    # 定义节点量子内存资源列表，方便直观查看
    node_memory = {
        1: 12,
        2: 11,
        3: 14,
        4: 10,
        5: 13,
        6: 12,
        7: 11,
        8: 14,
        9: 10,
        10: 13,
        11: 12,
        12: 11,
        13: 14,
        14: 10,
        15: 13,
        16: 12,
        17: 11,
        18: 14,
        19: 10,
        20: 13
    }
    # 设置节点属性
    nx.set_node_attributes(G, node_memory, 'quantum_memory')

    # # 为每个节点添加量子内存数量属性
    # # 生成节点的量子内存数量（5-20之间的随机数）
    # quantum_memory = {}
    # for node in G.nodes():
    #     quantum_memory[node] = random.randint(10, 14)

    # # 设置节点属性
    # nx.set_node_attributes(G, quantum_memory, 'quantum_memory')
    
    # 定义S-D请求对
    # sd_requests = [(1, 6), (2, 7), (3, 8), (4, 9), (5, 10), (6, 11), (7, 12)]
    sd_requests = [(1, 6)]
    
    # 执行Q-CAST算法（使用P2阶段的贪婪路径选择算法）
    q_cast_main(G, sd_requests)

if __name__ == "__main__":
    
    # 测试使用P2阶段贪婪路径选择算法的Q-CAST算法
    qcast()