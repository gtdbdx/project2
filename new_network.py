from queue import PriorityQueue
import pandas as pd
from scipy.special import comb
import random
import itertools

def calfgn(t1, t2):  # 提纯操作后保真度公式
    """
    若俩者中的较小者大于0.5，提纯后比俩者都大。
    若俩者中的较大者小于0.5，提纯后比俩者都小。
    当min(t1, t2)大于0.5时，提纯后的结果大于max(t1, t2)
    当max(t1, t2)小于0.5时，提纯后的结果小于min(t1, t2)
    """
    return t1 * t2 / (t1 * t2 + (1 - t2) * (1 - t1))


def parse_graph_file(file_path):
    # 初始化用于存储节点和边的列表
    graph = {
        'node': [],
        'edge': []
    }

    # 初始化用于临时存储当前正在处理的节点或边的字典
    current_node = {}
    current_edge = {}
    current_type = 0  # 0 node 1 edge

    with open(file_path, 'r') as file:
        lines = file.readlines()

    # 逐行解析
    for line in lines:
        # 去除首尾空白字符
        line = line.strip()

        # 检查是否是节点开始
        if line.startswith('node ['):
            current_type = 0
        # 检查是否是边开始
        elif line.startswith('edge ['):
            current_type = 1
        # 检查是否是节点或边结束
        elif line == ']':
            # 如果关闭的是节点
            if current_type == 0:
                graph['node'].append(current_node)
                current_node = {}
            # 如果关闭的是边
            elif current_type == 1:
                graph['edge'].append(current_edge)
                current_edge = {}
            # 检查是否是属性行
        else:
            # 分割键值对
            key, value = line.split(' ', 1)
            # 移除首尾引号（如果有的话）
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            # 添加到当前处理的节点或边字典中
            if current_type == 0:
                current_node[key] = value
            elif current_type == 1:
                current_edge[key] = value
    return graph

# network=[['Vancouver', 'LosAngeles', 'SanFrancisco', 'LasVegas', 'SaltLakeCity', 'ElPaso', 'Dallas', 'Houston',
#                  'OklahomaCity', 'Minneapolis', 'KansasCity', 'Denver', 'Chicago', 'Indianapolis', 'Detroit', 'StLouis',
#                  'Nashville', 'Cleveland', 'NewYork', 'Montreal', 'Charlotte', 'NewOrleans', 'Boston', 'Atlanta',
#                  'Miami',
#                  'WashingtonDC', 'Philadelphia', 'Toronto', 'Pittsburgh', 'Cincinnati', 'Tampa', 'Memphis', 'Winnipeg',
#                  'Calgary', 'Seattle', 'Portland', 'Sacrameto', 'Phoenix', 'SanDiego'],[('Vancouver', 'Calgary'), ('Vancouver', 'Seattle'), ('LosAngeles', 'SanFrancisco'),
#                  ('LosAngeles', 'LasVegas'),
#                  ('LosAngeles', 'SanDiego'), ('SanFrancisco', 'LosAngeles'), ('SanFrancisco', 'Portland'),
#                  ('SanFrancisco', 'Sacrameto'), ('LasVegas', 'LosAngeles'), ('LasVegas', 'SaltLakeCity'),
#                  ('LasVegas', 'Sacrameto'), ('LasVegas', 'Phoenix'), ('SaltLakeCity', 'LasVegas'),
#                  ('SaltLakeCity', 'Denver'),
#                  ('SaltLakeCity', 'Calgary'), ('SaltLakeCity', 'Portland'), ('SaltLakeCity', 'Sacrameto'),
#                  ('ElPaso', 'Dallas'),
#                  ('ElPaso', 'Houston'), ('ElPaso', 'Phoenix'), ('Dallas', 'ElPaso'), ('Dallas', 'Houston'),
#                  ('Dallas', 'OklahomaCity'), ('Dallas', 'Denver'), ('Dallas', 'Memphis'), ('Houston', 'ElPaso'),
#                  ('Houston', 'Dallas'), ('Houston', 'NewOrleans'), ('OklahomaCity', 'Dallas'),
#                  ('OklahomaCity', 'KansasCity'),
#                  ('Minneapolis', 'KansasCity'), ('Minneapolis', 'Chicago'), ('Minneapolis', 'Winnipeg'),
#                  ('KansasCity', 'OklahomaCity'), ('KansasCity', 'Minneapolis'), ('KansasCity', 'Denver'),
#                  ('KansasCity', 'StLouis'), ('Denver', 'SaltLakeCity'), ('Denver', 'Dallas'), ('Denver', 'KansasCity'),
#                  ('Chicago', 'Minneapolis'), ('Chicago', 'Indianapolis'), ('Chicago', 'Detroit'),
#                  ('Chicago', 'StLouis'),
#                  ('Indianapolis', 'Chicago'), ('Indianapolis', 'StLouis'), ('Indianapolis', 'Nashville'),
#                  ('Indianapolis', 'Cincinnati'), ('Detroit', 'Chicago'), ('Detroit', 'Cleveland'),
#                  ('Detroit', 'Toronto'),
#                  ('StLouis', 'KansasCity'), ('StLouis', 'Chicago'), ('StLouis', 'Indianapolis'), ('StLouis', 'Memphis'),
#                  ('Nashville', 'Indianapolis'), ('Nashville', 'Charlotte'), ('Nashville', 'Atlanta'),
#                  ('Nashville', 'Memphis'),
#                  ('Cleveland', 'Detroit'), ('Cleveland', 'NewYork'), ('Cleveland', 'Pittsburgh'),
#                  ('Cleveland', 'Cincinnati'),
#                  ('NewYork', 'Cleveland'), ('NewYork', 'Boston'), ('NewYork', 'Philadelphia'), ('NewYork', 'Toronto'),
#                  ('Montreal', 'Boston'), ('Montreal', 'Toronto'), ('Charlotte', 'Nashville'), ('Charlotte', 'Atlanta'),
#                  ('Charlotte', 'WashingtonDC'), ('Charlotte', 'Tampa'), ('NewOrleans', 'Houston'),
#                  ('NewOrleans', 'Atlanta'),
#                  ('NewOrleans', 'Miami'), ('NewOrleans', 'Memphis'), ('Boston', 'NewYork'), ('Boston', 'Montreal'),
#                  ('Atlanta', 'Nashville'), ('Atlanta', 'Charlotte'), ('Atlanta', 'NewOrleans'), ('Atlanta', 'Tampa'),
#                  ('Miami', 'NewOrleans'), ('Miami', 'Tampa'), ('WashingtonDC', 'Charlotte'),
#                  ('WashingtonDC', 'Philadelphia'),
#                  ('WashingtonDC', 'Pittsburgh'), ('Philadelphia', 'NewYork'), ('Philadelphia', 'WashingtonDC'),
#                  ('Toronto', 'Detroit'), ('Toronto', 'NewYork'), ('Toronto', 'Montreal'), ('Pittsburgh', 'Cleveland'),
#                  ('Pittsburgh', 'WashingtonDC'), ('Cincinnati', 'Indianapolis'), ('Cincinnati', 'Cleveland'),
#                  ('Tampa', 'Charlotte'), ('Tampa', 'Atlanta'), ('Tampa', 'Miami'), ('Memphis', 'Dallas'),
#                  ('Memphis', 'StLouis'), ('Memphis', 'Nashville'), ('Memphis', 'NewOrleans'),
#                  ('Winnipeg', 'Minneapolis'),
#                  ('Winnipeg', 'Calgary'), ('Calgary', 'Vancouver'), ('Calgary', 'SaltLakeCity'),
#                  ('Calgary', 'Winnipeg'),
#                  ('Seattle', 'Vancouver'), ('Seattle', 'Portland'), ('Portland', 'SanFrancisco'),
#                  ('Portland', 'SaltLakeCity'),
#                  ('Portland', 'Seattle'), ('Sacrameto', 'SanFrancisco'), ('Sacrameto', 'LasVegas'),
#                  ('Sacrameto', 'SaltLakeCity'), ('Phoenix', 'LasVegas'), ('Phoenix', 'ElPaso'), ('Phoenix', 'SanDiego'),
#                  ('SanDiego', 'LosAngeles'), ('SanDiego', 'Phoenix')]]
# print(len(network[0]),len(network[1]))

# print(calfgn(0.4,0.49))
# a=[0]
# a.pop()
# print(a)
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
    Q = [[0.0] * (W + 1) for _ in range(h)]
    P = [[0.0] * (W + 1) for _ in range(h)]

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
    for k in range(1, h + 1):
        for i in range(1, W + 1):
            Q[k - 1][i] = comb(W, i) * (p_list[k - 1] ** i) * ((1 - p_list[k - 1]) ** (W - i))
    for i in range(1, W + 1):
        # P 1,i = Q 1,i
        P[0][i] = Q[0][i]

    # 递归计算后续跳的概率 (k=2 to h) (i=1 to W)
    for k in range(2, h + 1):
        for i in range(1, W + 1):
            # sum_Q = Q k,l l:i-W
            sum_Q = sum(Q[k - 1][l] for l in range(i, W + 1))
            # sum_P = P k-1,l l:i+1-W
            sum_P = sum(P[k - 2][l] for l in range(i + 1, W + 1))
            # P k,i = P k-1,i * sum_Q + Q k,i * sum_P
            P[k - 1][i] = P[k - 2][i] * sum_Q + Q[k - 1][i] * sum_P

    # 计算最终EXT值
    ext = 0.0
    ext = sum(i * P[h - 1][i] for i in range(1, W + 1))
    # 乘以交换成功率
    ext *= (q ** (h - 1))

    return ext


# # print(calculate_ext(W=3, p_list=[0.9]))
# a = '0.9'
# print(a.split(' '))
# print('1' if '' else '2')
# print([' '.join(['0.9'])])
# print([int(float(x)) for x in [' '.join(['0.9'])]])
# for i in range(2,5):
#     print(i)
# for _ in range(5):
#     print(1)
# df = pd.read_excel('./convergence_ratio.xlsx')
# # print(df)
# print(df['dis.1'])




# for i in range(5):
#     print(i)
# test = [1,2,3,4,5]
# print(test[1])
# satisfied_link = 1
# print('{}qb'.format(satisfied_link))
# print('{}ad'.format(satisfied_link))
# a='1'
# b=int(a)
# c=str(b)
# print(b)


# q = PriorityQueue()
# q.put((1,'11'))
# # q.put((1,1))
# q.put((1,'101'))
# q.put((4,'4'))
# q.put((3,'3'))
# q.put((1,'120'))
# q.put((5,'5'))
# while not q.empty():
#     print(q.get())
# graph = parse_graph_file('./network.txt')
# # print(graph)
# # print(len(graph['node']),len(graph['edge']))
# data = []
# node_data = []
# edge_data = []
# for node in graph['node']:
#     node_data.append(node['label'])
# for edge in graph['edge']:
#     edge_data.append((node_data[int(edge['source'])], node_data[int(edge['target'])]))
# data.append(node_data)
# data.append(edge_data)
# # print(data)
# with open('./data.txt', 'w') as file:
#     # 将数组转换为字符串并写入文件
#     file.write(str(data))


def generate_unique_node_pairs(node_count, pair_count):
    """
    在指定节点数的拓扑中自动生成指定数量的不重复节点对（原始版本）
    
    参数:
        node_count: 拓扑中的节点数量
        pair_count: 需要生成的节点对数量
    
    返回:
        包含不重复节点对的列表，每个节点对是一个元组 (source_node, target_node)
    
    异常:
        ValueError: 当请求的节点对数量超过可能的最大不重复节点对数量时
    """
    # 检查请求的节点对数量是否超过最大可能数量
    max_pairs = node_count * (node_count - 1) // 2
    if pair_count > max_pairs:
        raise ValueError(f"请求的节点对数量 {pair_count} 超过最大可能数量 {max_pairs}")
    
    # 生成所有可能的节点对
    all_pairs = list(itertools.combinations(range(node_count), 2))
    
    # 随机选择指定数量的节点对
    selected_pairs = random.sample(all_pairs, pair_count)
    
    return selected_pairs


def generate_unique_node_pairs_optimized(node_count, pair_count, excluded_nodes=None):
    """
    在指定节点数的拓扑中自动生成指定数量的不重复节点对（优化版本）
    避免生成所有可能的节点对，适合节点数量大但需要的节点对数量相对较少的情况
    
    参数:
        node_count: 拓扑中的节点数量
        pair_count: 需要生成的节点对数量
        excluded_nodes: 可选参数，不希望被选中的节点ID数组，默认为None
    
    返回:
        包含不重复节点对的列表，每个节点对是一个元组 (source_node, target_node)
    
    异常:
        ValueError: 当请求的节点对数量超过可能的最大不重复节点对数量时
    """
    # 初始化排除节点集合
    excluded = set(excluded_nodes) if excluded_nodes else set()
    
    # 检查节点数量是否有效
    available_nodes = node_count - len(excluded)
    if available_nodes < 2:
        raise ValueError(f"排除后可用节点数量为{available_nodes}，无法生成节点对")
    
    # 检查请求的节点对数量是否超过最大可能数量
    max_pairs = available_nodes * (available_nodes - 1) // 2
    if pair_count > max_pairs:
        raise ValueError(f"请求的节点对数量 {pair_count} 超过最大可能数量 {max_pairs}（排除了{len(excluded)}个节点）")
    
    # 使用集合来存储已生成的节点对，确保唯一性
    selected_pairs = set()
    
    # 随机生成节点对，直到达到所需数量
    while len(selected_pairs) < pair_count:
        # 随机选择两个不同的节点，确保不在排除列表中
        node1 = random.randint(0, node_count - 1)
        while node1 in excluded:
            node1 = random.randint(0, node_count - 1)
        
        node2 = random.randint(0, node_count - 1)
        while node2 in excluded or node2 == node1:
            node2 = random.randint(0, node_count - 1)
        
        # 保持一致的顺序（小ID在前，大ID在后）以避免重复
        if node1 < node2:
            pair = (node1, node2)
        else:
            pair = (node2, node1)
        
        selected_pairs.add(pair)
    
    # 将集合转换为列表并返回
    return list(selected_pairs)
