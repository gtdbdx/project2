import math
import pulp as pl
import networkx as nx


# ------------------------------------------------
# 1. 读入网络与资源
G = nx.Graph()  # 创建无向图
# weight: 链路长度
# entanglement_prob: 纠缠生成成功概率
# width: 量子信道数量（即最多能存在多少纠缠）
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
# 先使用少量SD对进行测试
sd_requests = [(1, 6), (2, 7), (3, 8), (4, 9), (5, 10), (6, 11), (7, 12)]

# ------------------------------------------------
# 2. 把无向边拆成双向弧，但 x_uv 仍按无向边唯一存储
edges_dir = [(u, v, d) for u, v, d in G.edges(data=True)] + \
            [(v, u, d) for u, v, d in G.edges(data=True)]

# ------------------------------------------------
# 3.  PFT 实现 
def solve_pft(G, sd_pairs):
    # 资源
    # 创建这些字典时是从 G 中获取值并创建新的字典，修改这些字典里的值不会改变 G 里面的值
    # 因为这些操作是值的复制，而非引用复制
    c_uv = {(u, v): G[u][v]['width'] for u, v in G.edges()}
    p_uv = {(u, v): G[u][v]['entanglement_prob'] for u, v in G.edges()}
    m_u  = {u: G.nodes[u]['quantum_memory'] for u in G.nodes()}

    nodes = list(G.nodes())
    n_sd  = len(sd_pairs)

    # 最终整数解
    # 为有向边创建 f_final 字典
    f_final = {}  # 对应算法中的 f̂(u,v)
    f_try = {}
    for i in range(n_sd):
        for u, v in G.edges():
            f_final[(i, u, v)] = 0
            f_final[(i, v, u)] = 0
            f_try[(i, u, v)] = 0
            f_try[(i, v, u)] = 0
    t_final = {i: 0 for i in range(n_sd)}  # 对应算法中的 t̂_i

    # 步骤1: 放松整数约束并初始化
    # f_relax 对应算法中的 f^l(u,v)
    # t_relax 对应算法中的 t^l_i

    max_iterations = 10  # 添加最大迭代次数限制
    iteration_count = 0

    while iteration_count < max_iterations:
        iteration_count += 1
        # 步骤2: 求解松弛问题
        prob = pl.LpProblem('PFT', pl.LpMaximize)

        # 变量定义
        x = {(u, v): pl.LpVariable(f'x_{u}_{v}', lowBound=0) for u, v in G.edges()}
        f = {}  # 分数流变量 f^l(u,v)
        for i in range(n_sd):
            for u, v in G.edges():
                f[(i, u, v)] = pl.LpVariable(f'f_{i}_{u}_{v}', lowBound=0)
                f[(i, v, u)] = pl.LpVariable(f'f_{i}_{v}_{u}', lowBound=0)
        t = {i: pl.LpVariable(f't_{i}', lowBound=0) for i in range(n_sd)}  # t^l_i

        prob += pl.lpSum(t[i] for i in range(n_sd))

        # 流守恒约束
        for i, (s, d) in enumerate(sd_pairs):
            for u in nodes:
                out_edges = [(u, v) for v in G[u]]
                in_edges  = [(v, u) for v in G[u]]
                rhs = 0
                if u == s: rhs = t[i]
                elif u == d: rhs = -t[i]
                prob += (pl.lpSum(f[(i, u, v)] for u, v in out_edges) - \
                         pl.lpSum(f[(i, v, u)] for v, u in in_edges)) == rhs

        # 成功链路约束
        for u, v in G.edges():
            prob += (pl.lpSum(f[(i, u, v)] + f[(i, v, u)] for i in range(n_sd)) \
                     <= p_uv[(u, v)] * x[(u, v)])

        # 边容量约束
        for u, v in G.edges():
            prob += x[(u, v)] <= c_uv[(u, v)]

        # 节点内存约束
        for u in m_u:
            prob += (pl.lpSum(x[(a, b)] for a, b in G.edges() if a == u or b == u)) <= m_u[u]


        prob.solve(pl.PULP_CBC_CMD(msg=0))  # 增加输出信息，减少时间限制，设置msg=0以关闭输出信息
        if pl.value(prob.objective) == 0:
            print("松弛问题目标函数值为0，终止迭代")
            break

        # 提取松弛解
        # f_relax里面的值为（i，u，v）：num 其中i为请求i，u和v指的是边（u，v），num指的是请求i在边（u，v）上希望建立的纠缠数量。
        # t_relax里面的值为i：num 其中i为请求i，num指的是请求i期望建立的长距离纠缠数量。
        f_relax = {k: pl.value(v) for k, v in f.items()}
        t_relax = {i: pl.value(t[i]) for i in range(n_sd)}
        # print("线性规划求解结果：")
        # print("松弛流变量 f^l(u,v) 的值：", f_relax)
        # print("松弛变量 t^l_i 的值：", t_relax)

        added = False
        # 步骤3: 重复直到没有新路径建立
        # 收集所有SD对的路径
        all_paths = []
        for i, (s, d) in enumerate(sd_pairs):
            # 构建流网络以提取路径
            flow_graph = nx.DiGraph()
            flow_graph.add_node(s)
            flow_graph.add_node(d)
            for u, v in G.edges():
                f_uv = f_relax[(i, u, v)]
                f_vu = f_relax[(i, v, u)]
                if f_uv > 0:
                    flow_graph.add_edge(u, v, capacity=f_uv)
                if f_vu > 0:
                    flow_graph.add_edge(v, u, capacity=f_vu)
            
            # 查找路径 (算法步骤4)
            try:
                while True:
                    if not nx.has_path(flow_graph, source=s, target=d):
                        # print(f'SD对 {i} ({s}-{d}) 没有可行路径')
                        break
                    path = nx.shortest_path(flow_graph, source=s, target=d, weight=None)
                    # # 这里使用任意路径而非最短路径，更符合算法描述
                    # path = next(nx.all_simple_paths(flow_graph, source=s, target=d), None)
                    if not path:
                        break
                    min_flow = float('inf')
                    for j in range(len(path)-1):
                        u, v = path[j], path[j+1]
                        min_flow = min(min_flow, flow_graph[u][v]['capacity'])
                    all_paths.append((i, path, min_flow))
                    # 减少路径上的流量
                    for j in range(len(path)-1):
                        u, v = path[j], path[j+1]
                        flow_graph[u][v]['capacity'] -= min_flow
                        if flow_graph[u][v]['capacity'] <= 0:
                            flow_graph.remove_edge(u, v)
            except nx.NetworkXNoPath:
                pass

        if not all_paths:
            print("未找到任何路径，终止迭代")
            break
        print(f"当前迭代: {iteration_count}, 已找到路径数: {len(all_paths)}", all_paths)

        # 步骤5: 更新整数解和剩余路径
        # 根据松弛线性规划模型求解得到的路径，对路径上期望生成的纠缠数量进行------向下取整-------，并记录到最终的资源生成表f_final中
        for i, path, flow in all_paths:
            k = int(flow)  # int() 函数会将浮点数向下取整，即直接截断小数部分
            if k > 0:
                added = True
                # 更新f_final
                for j in range(len(path)-1):
                    u, v = path[j], path[j+1]
                    # 确保更新正确的方向
                    if (i, u, v) in f_final:
                        f_final[(i, u, v)] += k
                    else:
                        f_final[(i, v, u)] += k
                print('SD对', i, '的路径', path, '的流量为', k)
                t_final[i] += k
        
        # 步骤6: 更新资源
        # 类似上一步更新整数解的过程，这一步需要对得到的路径去进行资源分配
        # 对路径上的每一条边，计算需要消耗的资源，然后根据资源的消耗情况，更新边的容量和节点的内存
        # 具体分配规则如下：对于边（u，v）期望生成k个纠缠，平均需要消耗的资源则为  k/p_uv（u，v）的------向上取整-------
        # 其中p_uv（u，v）为边（u，v）的成功概率，这条边对应的两个节点和边上的资源则需扣减k/p_uv（u，v）
        for i, path, flow in all_paths:
            k = int(flow)
            if k > 0:
                for j in range(len(path)-1):
                    u, v = path[j], path[j+1]
                    # 更新边容量
                    edge = (u, v) if (u, v) in c_uv else (v, u)
                    # 计算需要消耗的资源
                    prob = p_uv[edge]
                    # 每个单位流需要的尝试次数
                    # math.ceil 是向上取整函数，会返回大于或等于 k / prob 的最小整数
                    tries = math.ceil(k / prob)
                    c_uv[edge] -= tries
                    # 更新节点内存
                    m_u[u] -= tries
                    m_u[v] -= tries
                    # 更新f_try
                    if (i, u, v) in f_try:
                        f_try[(i, u, v)] += tries
                    else:
                        f_try[(i, v, u)] += tries

        # 步骤7: 按降序排序路径
        all_paths.sort(key=lambda x: x[2], reverse=True)

        added2 = False 
        # 步骤8-12: 贪心+1
        for i, path, flow in all_paths:
            # 检查是否可以为该路径增加一个单位
            possible = True
            # 计算需要的资源
            required_tries = 0
            edge_tries = []
            for j in range(len(path)-1):
                u, v = path[j], path[j+1]
                edge = (u, v) if (u, v) in c_uv else (v, u)
                prob = p_uv[edge]
                # 增加1个单位需要的尝试次数
                tries = math.ceil(1 / prob)
                edge_tries.append((edge, u, v, tries))
                required_tries += tries

            # 检查资源是否足够
            for edge, u, v, tries in edge_tries:
                if c_uv[edge] < tries or m_u[u] < tries or m_u[v] < tries:
                    possible = False
                    break

            if possible:
                added2 = True
                # 更新f_final
                for j in range(len(path)-1):
                    u, v = path[j], path[j+1]
                    if (i, u, v) in f_final:
                        f_final[(i, u, v)] += 1
                    else:
                        f_final[(i, v, u)] += 1
                # 更新f_try
                for edge, u, v, tries in edge_tries:
                    if (i, u, v) in f_try:
                        f_try[(i, u, v)] += tries
                    else:
                        f_try[(i, v, u)] += tries
                # 更新资源
                for edge, u, v, tries in edge_tries:
                    c_uv[edge] -= tries
                    m_u[u] -= tries
                    m_u[v] -= tries
                t_final[i] += 1
                print('SD对', i, '的路径', path, '的流量加1')

        # 步骤14: 用剩余资源重新求解松弛问题 (下一次循环)
        # 如果在这一次迭代中，没有新的路径被添加到整数解中，或者在这一次迭代中，没有新的路径被添加到整数解中，
        # 那么就说明，当前的整数解已经是最优解，不需要再进行迭代了
        if added or added2:
            continue
        else:
            break

    return f_final, t_final, f_try, c_uv, m_u


# 4. f_plan为预计每条边上生成的纠缠资源数量，t_plan为预计每个SD对成功生成的长距离纠缠数量，f_try为要达到f_plan的生成纠缠数量每条边真正需要尝试生成纠缠的数量，c_uv_remain为剩余的边容量，m_u_remain为剩余的节点内存
f_plan, t_plan, f_try, c_uv_remain, m_u_remain = solve_pft(G, sd_requests)

print('=== PFT 输出（Phase-1 计划）===')
for i, (s, d) in enumerate(sd_requests):
    print(f'SD {s}-{d}: 计划成功连接 t = {t_plan[i]:.2f}')
# for (i, u, v), val in f_plan.items():
#     if val > 0 and u < v:
#         print(f'预计创建  f_{i}_{u}_{v} = {val} ')
# for (i, u, v), val in f_try.items():
#     if val > 0 and u < v:
#         print(f'尝试创建  f_try_{i}_{u}_{v} = {val}')
# print('=== PFT 输出（Phase-1 剩余资源）===')
# for (u, v), val in c_uv_remain.items():
#     print(f'剩余容量  c_uv_{u}_{v} = {val}')
# for u, val in m_u_remain.items():
#     print(f'剩余内存  m_u_{u} = {val}')
# 初始化初始边容量和节点内存
initial_c_uv = {(u, v): G[u][v]['width'] for u, v in G.edges()}
initial_m_u = {u: G.nodes[u]['quantum_memory'] for u in G.nodes()}

# 计算消耗的边容量和节点内存
consumed_c_uv = {k: initial_c_uv[k] - c_uv_remain[k] for k in initial_c_uv}
consumed_m_u = {k: initial_m_u[k] - m_u_remain[k] for k in initial_m_u}

# 计算 f_try 中尝试消耗的边容量和节点内存
f_try_c_uv = {k: 0 for k in initial_c_uv}
f_try_m_u = {k: 0 for k in initial_m_u}

for (i, u, v), val in f_try.items():
    edge = (u, v) if (u, v) in initial_c_uv else (v, u)
    f_try_c_uv[edge] += val
    f_try_m_u[u] += val
    f_try_m_u[v] += val

# 检查消耗的资源是否与 f_try 中尝试消耗的资源一致
c_uv_match = all(consumed_c_uv[k] == f_try_c_uv[k] for k in initial_c_uv)
m_u_match = all(consumed_m_u[k] == f_try_m_u[k] for k in initial_m_u)

print('=== 资源消耗验证 ===')
print(f'边容量消耗是否与 f_try 一致: {"是" if c_uv_match else "否"}')
print(f'节点内存消耗是否与 f_try 一致: {"是" if m_u_match else "否"}')
