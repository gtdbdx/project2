import networkx as nx
from itertools import islice
import heapq
import random


def yen_k_shortest_paths(G, source, target, K=25, metric_func=None):
    def _gen_paths():
        A = []  # Store the best-known kth shortest path
        B = set()  # Use a set to store potential kth shortest paths for uniqueness

        # Find the shortest path from source to target
        try:
            sp = nx.dijkstra_path(G, source, target, weight=metric_func)
            A.append(sp)
        except nx.NetworkXNoPath:
            return []

        while len(A) < K:
            for i in range(len(A[-1]) - 1):
                spur_node = A[-1][i]
                root_path = A[-1][:i + 1]

                # Create a copy of the graph to store removed edges
                G_spur = G.copy()

                # Remove the links that are part of the previous shortest paths which share the same root path
                for p in A:
                    if len(p) > i and root_path == p[:i + 1]:
                        u, v = p[i], p[i + 1]
                        if G_spur.has_edge(u, v):
                            G_spur.remove_edge(u, v)
                            # For undirected graphs, also remove the reverse edge
                            if not G.is_directed() and G_spur.has_edge(v, u):
                                G_spur.remove_edge(v, u)

                # Calculate the spur path from the spur node to the target
                try:
                    spur_path = nx.dijkstra_path(G_spur, spur_node, target, weight=metric_func)
                    total_path = root_path[:-1] + spur_path
                    # Check for duplicate nodes in the path
                    if len(total_path) == len(set(total_path)) and total_path not in A and tuple(total_path) not in B:
                        B.add(tuple(total_path))
                except nx.NetworkXNoPath:
                    pass

            if not B:
                break

            # Sort the potential kth shortest path by cost
            if metric_func == bot_cap_metric:
                # For BotCap, we want to maximize the minimum width
                B_sorted = sorted(B, key=lambda p: min(bot_cap_metric(p[j], p[j + 1], G[p[j]][p[j + 1]]) for j in range(len(p) - 1)), reverse=True)
            else:
                B_sorted = sorted(B, key=lambda p: sum(metric_func(p[j], p[j + 1], G[p[j]][p[j + 1]]) for j in range(len(p) - 1)))

            # Add the lowest cost path into the shortest paths and remove it from B
            A.append(list(B_sorted[0]))
            B.remove(B_sorted[0])

        return A

    return _gen_paths()


def sum_dist_metric(u, v, edge_data):
    return edge_data['weight']


def cr_metric(u, v, edge_data):
    return 1 / edge_data['entanglement_prob']


def bot_cap_metric(u, v, edge_data):
    return edge_data['width']  # Return positive width for shortest path calculation

# 添加计算路径指标的函数

def calculate_path_metrics(path, G):
    sum_dist = 0
    cr = 0
    bot_cap = float('inf')  # 初始化为无穷大，然后找最小值
    
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edge_data = G[u][v]
        
        sum_dist += sum_dist_metric(u, v, edge_data)
        cr += cr_metric(u, v, edge_data)
        # 取最小值
        current_width = bot_cap_metric(u, v, edge_data)
        if current_width < bot_cap:
            bot_cap = current_width
    
    return {
        'SumDist': sum_dist,
        'CR': cr,
        'BotCap': bot_cap
    }


def calculate_path_metrics_with_resources(path, G, resource_usage, metrics):

    '''
    仅调整路径的 BotCap 指标，因为通常来说sum_dist和CR随着路径确定下来就不变了，
    只有BotCap会随着路径资源的变化而改变。
    '''
    sum_dist = metrics['SumDist']
    cr = metrics['CR']
    bot_cap = float('inf')  # 初始化为无穷大，然后找最小值
    
    # 遍历路径中的每一条边，统计每个节点需要分配的量子内存总数
    node_qubit_demand = {node: 0 for node in path}
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        # 对于路径中的每个节点，除了最后一个节点，都需要为相邻的边各分配一个量子内存
        # 即中间节点需要分配2个量子内存，最后一个节点只需要分配1个
        if i < len(path) - 2:
            node_qubit_demand[u] += 2
        else:
            node_qubit_demand[u] += 1
            node_qubit_demand[v] += 1

    # 遍历路径中的每一条边
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edge_key = tuple(sorted([u, v]))
        
        # 确保边存在
        if not G.has_edge(u, v):
            bot_cap = 0
            break
        
        # 获取边当前剩余带宽
        remaining_bandwidth = resource_usage['edges'].get(edge_key, 0)
        
        # 检查节点量子内存是否足够
        u_qubits = resource_usage['nodes'].get(u, 0)
        v_qubits = resource_usage['nodes'].get(v, 0)
        
        # 计算当前边上可分配的量子比特对数量，考虑路径上所有边对节点量子内存的需求
        # 计算节点 u 基于当前量子内存数量和需求可分配的量子比特对数量。
        # Python 中的 // 运算符是整除运算符，会进行向下取整操作。
        # 若 node_qubit_demand[u] 大于 0，则用 u 的量子内存数量除以该节点需求，获取向下取整后的整数结果；
        # 若 node_qubit_demand[u] 为 0，则表示无需求限制，可分配数量设为无穷大。
        allocatable_pairs_based_on_u = u_qubits // node_qubit_demand[u] if node_qubit_demand[u] > 0 else float('inf')
        allocatable_pairs_based_on_v = v_qubits // node_qubit_demand[v] if node_qubit_demand[v] > 0 else float('inf')
        
        # 实际可用带宽受限于剩余带宽和两端节点的量子内存数量
        available_bandwidth = min(remaining_bandwidth, allocatable_pairs_based_on_u, allocatable_pairs_based_on_v)
        
        # 更新bot_cap为最小值
        if available_bandwidth < bot_cap:
            bot_cap = available_bandwidth

    # 如果路径中没有边，bot_cap保持为无穷大，需要修正为0
    if len(path) <= 1:
        bot_cap = 0
    return {
        'SumDist': sum_dist,
        'CR': cr,
        'BotCap': bot_cap
    }
    

def q_pass_offline(G, N=25, metric='SumDist', treat_sd_as_independent=False):
    candidate_paths = {}  # 存储 (路径, 指标) 的元组
    V = sorted(G.nodes())  # 排序节点以确保一致性

    if metric == 'SumDist':
        metric_func = sum_dist_metric
    elif metric == 'CR':
        metric_func = cr_metric
    elif metric == 'BotCap':
        metric_func = bot_cap_metric
    else:
        raise ValueError("Unsupported metric")

    # 检查图是否为无向图
    is_undirected = not G.is_directed()

    for i, s in enumerate(V):
        for j, d in enumerate(V):
            if s != d:
                # 如果不将(s,d)和(d,s)视为独立请求且是无向图，则避免重复计算
                if not treat_sd_as_independent and is_undirected and i > j:
                    continue

                paths = yen_k_shortest_paths(G, s, d, K=N, metric_func=metric_func)
                # 计算每条路径的指标
                paths_with_metrics = []
                for path in paths:
                    metrics = calculate_path_metrics(path, G)
                    paths_with_metrics.append((path, metrics))
                
                # 按指定指标排序
                if metric == 'SumDist':
                    sorted_paths = sorted(paths_with_metrics, key=lambda x: x[1]['SumDist'])
                elif metric == 'CR':
                    sorted_paths = sorted(paths_with_metrics, key=lambda x: x[1]['CR'])
                elif metric == 'BotCap':
                    sorted_paths = sorted(paths_with_metrics, key=lambda x: x[1]['BotCap'], reverse=True)
                
                candidate_paths[(s, d)] = sorted_paths

                # 如果不将(s,d)和(d,s)视为独立请求且是无向图，则为(d,s)添加反转路径
                if not treat_sd_as_independent and is_undirected:
                    reversed_paths_with_metrics = []
                    for path, metrics in paths_with_metrics:
                        reversed_path = path[::-1]
                        reversed_paths_with_metrics.append((reversed_path, metrics))
                    
                    # 排序（指标值相同，仅路径顺序相反）
                    if metric == 'SumDist':
                        reversed_sorted = sorted(reversed_paths_with_metrics, key=lambda x: x[1]['SumDist'])
                    elif metric == 'CR':
                        reversed_sorted = sorted(reversed_paths_with_metrics, key=lambda x: x[1]['CR'])
                    elif metric == 'BotCap':
                        reversed_sorted = sorted(reversed_paths_with_metrics, key=lambda x: x[1]['BotCap'], reverse=True)
                    
                    candidate_paths[(d, s)] = reversed_sorted

    return candidate_paths


# 添加Q-PASS的P2算法实现
def q_pass_p2(candidate_paths, sd_requests, G, metric='SumDist', max_paths=None):
    """
    Q-PASS的P2算法实现
    
    参数:
        candidate_paths: 离线预计算的所有S-D对的候选路径
        sd_requests: 当前时隙需要建立长距离纠缠的S-D请求对集合
        G: 网络图，用于获取节点和边的初始资源信息
        metric: 路由度量，默认为'SumDist'
        max_paths: 最大路径数量限制，默认为None（无限制）
    
    返回:
        selected_paths: 选定的路径列表
        resource_usage: 资源占用表
        priority_queue: 优先队列
        recovery_queue: 恢复路径候选集合队列
    """
    # 初始化已选路径列表
    selected_paths = []
    
    # 初始化资源占用表
    resource_usage = {
        'nodes': {},  # 节点剩余量子比特数
        'edges': {}   # 边占用情况
    }
    
    # 初始化节点资源占用表（假设所有节点初始时量子内存全部可用）
    for node in G.nodes():
        resource_usage['nodes'][node] = G.nodes[node].get('quantum_memory', 0)
    
    # 初始化边资源占用表（假设所有边初始时带宽全部可用）
    for u, v, data in G.edges(data=True):
        # 对于无向图，确保边的表示是一致的（较小节点在前）
        edge_key = tuple(sorted([u, v]))
        resource_usage['edges'][edge_key] = data.get('width', 0)
    
    print("初始节点量子比特数:")
    for node, qm in resource_usage['nodes'].items():
        print(f"  节点 {node}: {qm} 个量子内存")
    print("初始边占用情况:")
    for edge, width in resource_usage['edges'].items():
        print(f"  边 {edge}: 剩余带宽 {width}")

    # 创建优先队列（最小堆）
    priority_queue = []
    
    # 创建恢复路径候选集合队列
    recovery_queue = []
    
    # 填充优先队列
    for s, d in sd_requests:
        if (s, d) in candidate_paths:
            paths_with_metrics = candidate_paths[(s, d)]
            for path, metrics in paths_with_metrics:
                # 根据不同的度量标准排序
                if metric == 'SumDist':
                    priority = metrics['SumDist']
                elif metric == 'CR':
                    priority = metrics['CR']
                elif metric == 'BotCap':
                    # BotCap越大越好，但heapq是最小堆，所以取负值
                    priority = -metrics['BotCap']
                else:
                    raise ValueError(f"不支持的度量标准: {metric}")
                
                # 将路径添加到优先队列
                heapq.heappush(priority_queue, (priority, s, d, path, metrics))
    
    # 主路径选择逻辑
    while priority_queue and (max_paths is None or len(selected_paths) < max_paths):
        # 从优先队列中取出路径
        priority, s, d, path, metrics = heapq.heappop(priority_queue)
        
        # 根据BotCap阈值检查资源是否足够
        bot_cap_threshold = metrics['BotCap']
        resources_available = True
        
        # 检查节点资源
        for i, node in enumerate(path):
            # 目的节点只需要1个量子比特，其他节点需要2个量子比特
            required_qubits = 1 if i == len(path) - 1 else 2
            if resource_usage['nodes'][node] < required_qubits * bot_cap_threshold:
                resources_available = False
                break
        
        # 检查边资源
        if resources_available:
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_key = tuple(sorted([u, v]))
                # 边的带宽必须至少为BotCap阈值
                if resource_usage['edges'][edge_key] < bot_cap_threshold:
                    resources_available = False
                    break
        
        if resources_available:
            # 预留资源
            # 占用节点量子比特
            for i, node in enumerate(path):
                # 目的节点只需要1个量子比特，其他节点需要2个量子比特
                required_qubits = 1 if i == len(path) - 1 else 2
                resource_usage['nodes'][node] -= required_qubits * bot_cap_threshold
            
            # 占用边信道，消耗与BotCap成比例的带宽
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_key = tuple(sorted([u, v]))
                resource_usage['edges'][edge_key] -= bot_cap_threshold
            
            # 将路径加入已选路径列表
            selected_paths.append((s, d, path, metrics))
        else:
            # 资源不足，更新路径指标
            updated_metrics = calculate_path_metrics_with_resources(path, G, resource_usage, metrics)
            if metric == 'SumDist':
                updated_priority = updated_metrics['SumDist']
            elif metric == 'CR':
                updated_priority = updated_metrics['CR']
            elif metric == 'BotCap':
                updated_priority = -updated_metrics['BotCap']
            else:
                raise ValueError(f"不支持的度量标准: {metric}")
            # 如果BotCap为0或者资源需求超过可用资源，则将其插入恢复路径候选集合队列中
            # 否则将其重新插入当前优先级队列中
            if updated_metrics['BotCap'] == 0 or not resources_available:
                # 插入恢复路径候选集合队列
                recovery_queue.append((updated_priority, s, d, path, updated_metrics))
            else:  
                heapq.heappush(priority_queue, (updated_priority, s, d, path, updated_metrics))
     
    return selected_paths, resource_usage, priority_queue, recovery_queue


def process_recovery_queue(recovery_queue, resource_usage, G, metric='SumDist'):
    """
    处理恢复路径队列，为恢复路径预留资源
    
    参数:
        recovery_queue: 恢复路径候选集合队列
        resource_usage: 资源占用表
        G: 网络图
        metric: 路由度量
    
    返回:
        reserved_recovery_paths: 预留资源后的恢复路径列表
    """
    # 初始化预留资源后的恢复路径列表
    reserved_recovery_paths = []
    
    # 创建资源占用表的副本，避免修改原始资源表
    resource_usage_copy = {
        'nodes': resource_usage['nodes'],  # 使用.copy()创建副本
        'edges': resource_usage['edges']   # 使用.copy()创建副本
    }
    
    # 按优先级排序恢复队列
    sorted_recovery_queue = sorted(recovery_queue, key=lambda x: x[0])
    
    # 处理恢复路径队列（类似Kotlin代码中的P2Recovery逻辑）
    for priority, s, d, path, metrics in sorted_recovery_queue:
        # 如果路径只有一个节点，则跳过该路径
        if len(path) <= 1:
            continue
        
        # 遍历路径上的每条边，检查可用资源并分配
        allocated_resources = []  # 记录为哪些节点和边分配了资源
        
        # 用于跟踪已分配资源的节点
        allocated_nodes = set()
        
        # 遍历路径中的节点对（边）
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_key = tuple(sorted([u, v]))
            
            # 获取该边的带宽资源
            edge_bandwidth = resource_usage_copy['edges'].get(edge_key, 0)
            
            # 检查边上的可用资源（类似于Kotlin代码中的available.size）
            # 在Python实现中，我们直接使用边的剩余带宽作为可用资源
            if edge_bandwidth > 0:
                # 检查节点是否有足够的量子比特
                u_qubits = resource_usage_copy['nodes'].get(u, 0)
                v_qubits = resource_usage_copy['nodes'].get(v, 0)
                
                # 计算可以在这条边上分配的量子比特对数量
                # 受限于边带宽和两端节点的量子比特数量
                allocatable_pairs = min(edge_bandwidth, u_qubits , v_qubits )
                
                # 如果可以分配资源
                if allocatable_pairs > 0:
                    # 分配资源（减少节点量子比特和边带宽）
                    resource_usage_copy['edges'][edge_key] -= allocatable_pairs
                    
                    resource_usage_copy['nodes'][u] -= allocatable_pairs 
                    allocated_nodes.add(u)
                    
                    resource_usage_copy['nodes'][v] -= allocatable_pairs
                    allocated_nodes.add(v)
                    
                    # 记录分配的资源信息
                    allocated_resources.append({
                        'edge': edge_key,
                        'nodes': (u, v),
                        'pairs': allocatable_pairs
                    })
        
        # 如果有资源被分配，则添加到预留资源后的恢复路径列表
        if allocated_resources:
            # 创建包含分配信息的路径条目
            allocated_metrics = metrics.copy()
            allocated_metrics['AllocatedResources'] = allocated_resources
            reserved_recovery_paths.append((s, d, path, allocated_metrics))
    
    return reserved_recovery_paths


# 添加纠缠生成逻辑
def generate_entanglement_for_paths(selected_paths, reserved_recovery_paths, G):
    """
    根据主路径和恢复路径在对应链路上按照纠缠生成成功率生成纠缠
    
    参数:
        selected_paths: 主路径列表
        reserved_recovery_paths: 恢复路径列表
        G: 网络图
    
    返回:
        entanglement_resources: 生成的纠缠资源情况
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

    # 初始化节点纠缠资源
    for node in G.nodes():
        entanglement_resources['nodes'][node] = 0
        path_resources['nodes'][node] = 0


    
    # 初始化边纠缠资源
    for u, v in G.edges():
        edge_key = tuple(sorted([u, v]))
        entanglement_resources['edges'][edge_key] = 0
        path_resources['edges'][edge_key] = 0

    
    # 为每个主路径生成纠缠
    print("\n===== 主路径纠缠生成 =====")
    for s, d, path, metrics in selected_paths:
        print(f"处理主路径 ({s}->{d}): {path}")
        bot_cap_threshold = metrics['BotCap']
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
    for s, d, path, metrics in reserved_recovery_paths:
        print(f"处理恢复路径 ({s}->{d}): {path}")
        
        # 只有被分配了资源的链路会生成纠缠资源
        if 'AllocatedResources' in metrics:
            for allocation in metrics['AllocatedResources']:
                edge = allocation['edge']
                nodes = allocation['nodes']
                pairs = allocation['pairs']
                
                # 获取边的纠缠生成成功率
                u, v = nodes
                edge_data = G[u][v]
                entanglement_prob = edge_data.get('entanglement_prob', 0.0)
                
                # 按照成功率生成纠缠
                entangled_pairs = 0
                for _ in range(pairs):
                    if random.random() < entanglement_prob:
                        entangled_pairs += 1
                
                # 记录生成的纠缠对
                entanglement_resources['edges'][edge] += entangled_pairs
                
                # 更新节点纠缠资源
                entanglement_resources['nodes'][u] += entangled_pairs
                entanglement_resources['nodes'][v] += entangled_pairs
                
                print(f"  边 {edge}: 成功率 {entanglement_prob:.2f}, 分配 {pairs} 对资源, 生成 {entangled_pairs} 对纠缠")
        else:
            print(f"  无资源分配信息")
    
    return entanglement_resources, path_specific_resources


# 添加纠缠交换逻辑
def perform_entanglement_swapping(selected_paths, reserved_recovery_paths, entanglement_resources, path_specific_resources, G, swapping_prob=0.9):

    """
    根据主路径和恢复路径生成的纠缠资源执行纠缠交换操作生成长距离纠缠
    
    参数:
        selected_paths: 主路径列表
        reserved_recovery_paths: 恢复路径列表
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
    for s, d, path, metrics in selected_paths:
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
    
    # 获取所有请求对
    all_requests = set()
    for s, d, path, metrics in selected_paths:
        all_requests.add((s, d))
    for s, d, path, metrics in reserved_recovery_paths:
        all_requests.add((s, d))
    
    # 根据当前剩余纠缠资源构建新拓扑
    # 创建一个新的图，只包含还有纠缠资源的边
    residual_graph = nx.Graph()
    residual_graph.add_nodes_from(G.nodes())
    
    for (u, v), count in entanglement_resources['edges'].items():
        if count > 0:
            # 获取原图中边的属性
            if G.has_edge(u, v):
                edge_data = G[u][v]
                residual_graph.add_edge(u, v, **edge_data)
    
    # 为每个请求尝试寻找完整路径并执行纠缠交换
    for s, d in all_requests:
        print(f"处理请求 ({s},{d}) 的恢复路径纠缠交换")
        
        # 使用Yen's K-shortest paths算法寻找路径
        try:
            paths = yen_k_shortest_paths(residual_graph, s, d, K=5, metric_func=sum_dist_metric)
            
            # 遍历找到的路径，选择第一条可以执行纠缠交换的路径
            for path in paths:
                # 计算路径上可以执行的纠缠交换次数
                # 取路径上所有边的纠缠资源的最小值
                min_entanglement = float('inf')
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge_key = tuple(sorted([u, v]))
                    entanglement_count = entanglement_resources['edges'].get(edge_key, 0)
                    if entanglement_count < min_entanglement:
                        min_entanglement = entanglement_count
                
                # 如果路径上没有纠缠资源，则无法执行纠缠交换
                if min_entanglement == 0 or min_entanglement == float('inf'):
                    continue  # 尝试下一条路径
                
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
                    # 更新全局资源
                    if edge_key in entanglement_resources['edges']:
                        entanglement_resources['edges'][edge_key] -= int(min_entanglement)
                
                # 更新长距离纠缠数量
                if (s, d) in long_distance_entanglement:
                    long_distance_entanglement[(s, d)] += successful_swaps
                else:
                    long_distance_entanglement[(s, d)] = successful_swaps
                
                print(f"  在路径 {path} 上生成 {successful_swaps} 对长距离纠缠")
                
                # 更新residual_graph中的资源
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge_key = tuple(sorted([u, v]))
                    if entanglement_resources['edges'].get(edge_key, 0) <= 0:
                        if residual_graph.has_edge(u, v):
                            residual_graph.remove_edge(u, v)
                
                # 找到一条可行路径后，跳出循环
                break
        except nx.NetworkXNoPath:
            print(f"  无法为请求 ({s},{d}) 找到完整路径")
            # 如果之前没有为这个请求生成过长距离纠缠，则设置为0
            if (s, d) not in long_distance_entanglement:
                long_distance_entanglement[(s, d)] = 0
    
    # 输出恢复路径纠缠交换后的剩余边纠缠资源
    print("\n===== 恢复路径纠缠交换后剩余边纠缠资源 =====")
    for edge, count in entanglement_resources['edges'].items():
        if count > 0:
            print(f"  边 {edge}: {count} 对纠缠")
        elif count < 0:
            print(f"  边 {edge}: {count} 对纠缠 (警告: 资源为负)")
    
    return long_distance_entanglement

# 示例拓扑1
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

# Example usage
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
# 以下示例展示如何使用Dijkstra算法对图G的请求节点对基于边属性做路由
# 假设我们有一个源节点 source 和目标节点 target，以及度量函数 metric_func
# 首先确保图添加了边
G.add_edges_from(edges)

# 示例：使用Dijkstra算法查找最短路径
# 这里假设 source 和 target 是已知的请求节点对，metric_func 是对应的度量函数
# source = 1
# target = 6
# metric_func = sum_dist_metric
# try:
#     shortest_path = nx.dijkstra_path(G, source, target, weight=metric_func)
#     print(f"从节点 {source} 到节点 {target} 的最短路径: {shortest_path}")
# except nx.NetworkXNoPath:
#     print(f"从节点 {source} 到节点 {target} 没有路径")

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
# # 生成1到10节点的量子内存数量（5-20之间的随机数）
# quantum_memory = {}
# for node in G.nodes():
#     quantum_memory[node] = random.randint(10, 14)

# # 设置节点属性
# nx.set_node_attributes(G, quantum_memory, 'quantum_memory')

# 将节点量子内存信息写入文件
with open('node_quantum_memory.txt', 'w', encoding='utf-8') as f:
    f.write("===== 节点量子内存信息 ======\n")
    for node in sorted(G.nodes()):
        f.write(f"节点 {node}: {G.nodes[node]['quantum_memory']} 个量子内存\n")
    f.write("============================\n")

print("节点量子内存信息已保存到 node_quantum_memory.txt 文件中\n")

# 添加一个参数来控制是否限制输出路径数量
limit_output = False  # 设置为False可显示所有路径
max_paths_to_show = 3  # 限制显示的最大路径数

# 示例1: 不将(s,d)和(d,s)视为独立请求（默认行为）
candidate_paths = q_pass_offline(G, metric='SumDist')

# 将输出写入文件
with open('path_output_SumDist_not_independent.txt', 'w', encoding='utf-8') as f:
    f.write("\nCandidate Paths with SumDist Metric (Not Independent):\n")
    for sd_pair, paths_with_metrics in candidate_paths.items():
        f.write(f"{sd_pair}: (找到 {len(paths_with_metrics)} 条路径)\n")
        paths_to_show = paths_with_metrics[:max_paths_to_show] if limit_output else paths_with_metrics
        for path, metrics in paths_to_show:
            f.write(f"  Path: {path}, SumDist: {metrics['SumDist']:.2f}, CR: {metrics['CR']:.2f}, BotCap: {metrics['BotCap']}\n")
        if limit_output and len(paths_with_metrics) > max_paths_to_show:
            f.write(f"  ... 省略 {len(paths_with_metrics) - max_paths_to_show} 条路径 ...\n")

print("SumDist Metric (Not Independent) 路径信息已保存到 path_output_SumDist_not_independent.txt 文件中\n")

# 示例2: 将(s,d)和(d,s)视为独立请求
treat_independent = True
candidate_paths_independent = q_pass_offline(G, metric='SumDist', treat_sd_as_independent=treat_independent)

# 将输出写入文件
with open('path_output_SumDist_independent.txt', 'w', encoding='utf-8') as f:
    f.write("\nCandidate Paths with SumDist Metric (Independent):\n")
    for sd_pair, paths_with_metrics in candidate_paths_independent.items():
        f.write(f"{sd_pair}: (找到 {len(paths_with_metrics)} 条路径)\n")
        paths_to_show = paths_with_metrics[:max_paths_to_show] if limit_output else paths_with_metrics
        for path, metrics in paths_to_show:
            f.write(f"  Path: {path}, SumDist: {metrics['SumDist']:.2f}, CR: {metrics['CR']:.2f}, BotCap: {metrics['BotCap']}\n")
        if limit_output and len(paths_with_metrics) > max_paths_to_show:
            f.write(f"  ... 省略 {len(paths_with_metrics) - max_paths_to_show} 条路径 ...\n")

print("SumDist Metric (Independent) 路径信息已保存到 path_output_SumDist_independent.txt 文件中\n")

# 其他指标示例略，可根据需要添加
candidate_paths_cr = q_pass_offline(G, metric='CR')

# 将输出写入文件
with open('path_output_CR.txt', 'w', encoding='utf-8') as f:
    f.write("\nCandidate Paths with CR Metric:\n")
    for sd_pair, paths_with_metrics in candidate_paths_cr.items():
        f.write(f"{sd_pair}: (找到 {len(paths_with_metrics)} 条路径)\n")
        paths_to_show = paths_with_metrics[:max_paths_to_show] if limit_output else paths_with_metrics
        for path, metrics in paths_to_show:
            f.write(f"  Path: {path}, SumDist: {metrics['SumDist']:.2f}, CR: {metrics['CR']:.2f}, BotCap: {metrics['BotCap']}\n")
        if limit_output and len(paths_with_metrics) > max_paths_to_show:
            f.write(f"  ... 省略 {len(paths_with_metrics) - max_paths_to_show} 条路径 ...\n")
    
print("CR Metric 路径信息已保存到 path_output_CR.txt 文件中\n")
    
candidate_paths_botcap = q_pass_offline(G, metric='BotCap')

# 将输出写入文件
with open('path_output_BotCap.txt', 'w', encoding='utf-8') as f:
    f.write("\nCandidate Paths with BotCap Metric:\n")
    for sd_pair, paths_with_metrics in candidate_paths_botcap.items():
        f.write(f"{sd_pair}: (找到 {len(paths_with_metrics)} 条路径)\n")
        paths_to_show = paths_with_metrics[:max_paths_to_show] if limit_output else paths_with_metrics
        for path, metrics in paths_to_show:
            f.write(f"  Path: {path}, SumDist: {metrics['SumDist']:.2f}, CR: {metrics['CR']:.2f}, BotCap: {metrics['BotCap']}\n")
        if limit_output and len(paths_with_metrics) > max_paths_to_show:
            f.write(f"  ... 省略 {len(paths_with_metrics) - max_paths_to_show} 条路径 ...\n")

print("BotCap Metric 路径信息已保存到 path_output_BotCap.txt 文件中\n")


# 测试Q-PASS的P2算法
# 定义当前时隙需要建立长距离纠缠的S-D请求对集合
# 这里选择一些示例请求对
# sd_requests = [(1, 6), (2, 7), (3, 8), (4, 9), (5, 10), (6, 11), (7, 12)]
sd_requests = [(1, 6)]

# 使用SumDist度量调用P2算法
selected_paths, resource_usage, priority_queue, recovery_queue = q_pass_p2(
    candidate_paths, sd_requests, G, metric='SumDist', max_paths=10
)

# 输出结果
print("===== Q-PASS P2算法结果 =====")
print(f"主要路径数量: {len(selected_paths)}")
if selected_paths:
    print("主要路径列表:")
    for i, (s, d, path, metrics) in enumerate(selected_paths):
        print(f"  {i+1}. 路径 ({s}->{d}): {path}, 指标: {metrics}")
print("节点剩余量子比特数:")
for node, qm in resource_usage['nodes'].items():
    print(f"  节点 {node}: {qm} 个量子内存")
print("边占用情况:")
for edge, width in resource_usage['edges'].items():
    print(f"  边 {edge}: 剩余带宽 {width}")
print(f"\n恢复路径候选集合队列中的路径数量: {len(recovery_queue)}")
if recovery_queue:
    print("恢复路径候选集合队列中的前5条路径:")
    for i in range(min(5, len(recovery_queue))):
        priority, s, d, path, metrics = recovery_queue[i]
        print(f"  {i+1}. 路径 ({s}->{d}): {path}, 优先级: {priority:.2f}, 指标: {metrics}")

# 处理恢复路径队列
reserved_recovery_paths = process_recovery_queue(recovery_queue, resource_usage, G, metric='SumDist')

# 输出结果
print("\n最终资源占用表:")
print("节点剩余量子比特数:")
for node, qm in resource_usage['nodes'].items():
    print(f"  节点 {node}: {qm} 个量子内存")
print("边占用情况:")
for edge, width in resource_usage['edges'].items():
    print(f"  边 {edge}: 剩余带宽 {width}")
print(f"\n预留资源后的恢复路径数量: {len(reserved_recovery_paths)}")
if reserved_recovery_paths:
    print("预留资源后的恢复路径列表:")
    for i, (s, d, path, metrics) in enumerate(reserved_recovery_paths):
        print(f"  {i+1}. 路径 ({s}->{d}): {path}, 指标: {metrics}")

# 统计资源分配总和
print("\n===== 资源分配统计 =====")

# 获取初始资源
initial_nodes = {}
initial_edges = {}
for node in G.nodes():
    initial_nodes[node] = G.nodes[node].get('quantum_memory', 0)
for u, v, data in G.edges(data=True):
    edge_key = tuple(sorted([u, v]))
    initial_edges[edge_key] = data.get('width', 0)

# 计算主路径消耗的资源
main_path_node_consumption = {node: 0 for node in G.nodes()}
main_path_edge_consumption = {tuple(sorted([u, v])): 0 for u, v in G.edges()}

for s, d, path, metrics in selected_paths:
    bot_cap_threshold = metrics['BotCap']
    # 计算节点资源消耗
    for i, node in enumerate(path):
        required_qubits = 1 if i == len(path) - 1 else 2
        main_path_node_consumption[node] += required_qubits * bot_cap_threshold
    # 计算边资源消耗
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edge_key = tuple(sorted([u, v]))
        main_path_edge_consumption[edge_key] += bot_cap_threshold

# 计算恢复路径消耗的资源
recovery_path_node_consumption = {node: 0 for node in G.nodes()}
recovery_path_edge_consumption = {tuple(sorted([u, v])): 0 for u, v in G.edges()}

for s, d, path, metrics in reserved_recovery_paths:
    if 'AllocatedResources' in metrics:
        for allocation in metrics['AllocatedResources']:
            edge = allocation['edge']
            nodes = allocation['nodes']
            pairs = allocation['pairs']
            
            # 计算边资源消耗
            recovery_path_edge_consumption[edge] += pairs
            
            # 计算节点资源消耗
            recovery_path_node_consumption[nodes[0]] += pairs
            recovery_path_node_consumption[nodes[1]] += pairs

# 计算总资源消耗
total_node_consumption = {node: main_path_node_consumption[node] + recovery_path_node_consumption[node] for node in G.nodes()}
total_edge_consumption = {edge: main_path_edge_consumption[edge] + recovery_path_edge_consumption[edge] for edge in main_path_edge_consumption.keys()}

print("主路径资源消耗:")
print("  节点量子比特消耗:")
for node, consumption in main_path_node_consumption.items():
    if consumption > 0:
        print(f"    节点 {node}: {consumption} 个量子比特")
print("  边带宽消耗:")
for edge, consumption in main_path_edge_consumption.items():
    if consumption > 0:
        print(f"    边 {edge}: {consumption} 带宽")
        
print("\n恢复路径资源消耗:")
print("  节点量子比特消耗:")
for node, consumption in recovery_path_node_consumption.items():
    if consumption > 0:
        print(f"    节点 {node}: {consumption} 个量子比特")
print("  边带宽消耗:")
for edge, consumption in recovery_path_edge_consumption.items():
    if consumption > 0:
        print(f"    边 {edge}: {consumption} 带宽")
        
print("\n总资源消耗:")
print("  节点量子比特消耗:")
for node, consumption in total_node_consumption.items():
    if consumption > 0:
        print(f"    节点 {node}: {consumption} 个量子比特")
print("  边带宽消耗:")
for edge, consumption in total_edge_consumption.items():
    if consumption > 0:
        print(f"    边 {edge}: {consumption} 带宽")

# 验证资源消耗是否与资源占用表变化一致
print("\n资源消耗验证:")
nodes_consistent = True
edges_consistent = True

for node in G.nodes():
    expected_remaining = initial_nodes[node] - total_node_consumption[node]
    actual_remaining = resource_usage['nodes'][node]
    if expected_remaining != actual_remaining:
        print(f"  节点 {node} 资源不一致: 期望剩余 {expected_remaining}, 实际剩余 {actual_remaining}")
        nodes_consistent = False

for u, v, data in G.edges(data=True):
    edge_key = tuple(sorted([u, v]))
    expected_remaining = initial_edges[edge_key] - total_edge_consumption[edge_key]
    actual_remaining = resource_usage['edges'][edge_key]
    if expected_remaining != actual_remaining:
        print(f"  边 {edge_key} 资源不一致: 期望剩余 {expected_remaining}, 实际剩余 {actual_remaining}")
        edges_consistent = False

if nodes_consistent and edges_consistent:
    print("  所有资源消耗均与资源占用表变化一致")
else:
    print("  存在资源消耗与资源占用表变化不一致的情况")

print("============================\n")

# 执行纠缠生成
entanglement_resources, path_specific_resources = generate_entanglement_for_paths(selected_paths, reserved_recovery_paths, G)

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

# 执行纠缠交换
long_distance_entanglement = perform_entanglement_swapping(selected_paths, reserved_recovery_paths, entanglement_resources, path_specific_resources, G, swapping_prob=0.9)

# 输出长距离纠缠情况
print("\n===== 长距离纠缠情况 =====")
for sd_pair, count in long_distance_entanglement.items():
    print(f"请求 {sd_pair}: 生成 {count} 对长距离纠缠")

print("\n============================\n")