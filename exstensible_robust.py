import copy

from simulator.simulator import Simulator
from network.topology import RandomTopology
from network.protocol.entanglement_distribution import EntanglementDistributionApp
from network import QuantumNetwork
from network.route.dijkstra import DijkstraRouteAlgorithm
from network.topology.topo import ClassicTopology
import utils.log as log
import math
import random
from models.delay import UniformDelayModel
from qnicp import qnicpAPP
from request import request_createAPP, request_createAPP_jiuchan
from simulator.event import Event
from simulator.ts import Time
import json
import pandas as pd
import networkx as nx
from itertools import islice
import heapq


def build_shortest_path_tree(paths):
    """
    根据一组最短路径构建最短路径树

    参数:
        paths: 包含最短路径的列表，每条路径是一个节点列表（从根节点到目标节点）

    返回:
        tree: 字典表示的最短路径树，key为节点，value为子节点列表
        parent_map: 字典表示每个节点的父节点（根节点的父节点为None）
    """
    # 初始化数据结构
    tree = {}
    parent_map = {}
    visited = set()

    # 处理每条路径
    for path in paths:
        # 确保路径有效
        if not path:
            continue

        # 设置根节点
        root = path[0]
        if root not in visited:
            visited.add(root)
            tree[root] = []  # 初始化根节点的子节点列表
            parent_map[root] = None  # 根节点无父节点

        # 遍历路径中的节点
        for i in range(1, len(path)):
            node = path[i]
            # 如果节点未访问过
            if node not in visited:
                visited.add(node)
                parent = path[i - 1]  # 前一个节点是父节点
                parent_map[node] = parent
                # 将当前节点添加到父节点的子节点列表中
                if parent not in tree:
                    tree[parent] = []
                tree[parent].append(node)
                # 初始化当前节点的子节点列表
                tree[node] = []

    return tree, parent_map


def create_lines_number(nodes_number):
    # 计算下限（nlogn）并向上取整
    lower = math.ceil(nodes_number * 1.5)

    # 计算上限（n²/4）并向下取整
    upper = math.floor(nodes_number * 3)

    # 完全图的最大边数
    max_possible = nodes_number * (nodes_number - 1) // 2
    upper = min(upper, max_possible)

    if lower >= upper:
        print(f"error:{lower}大于{upper},请重新调整节点数量计算边的数量")
    # print(f"{lower},{upper}")
    lines_number = random.randint(lower, upper)  # the number of quantum channels
    print('edge number:', lines_number)

    return lines_number


def generate_unique_node_pairs_optimized(node_count, pair_count):
    """
    在指定节点数的拓扑中自动生成指定数量的不重复节点对（优化版本）
    避免生成所有可能的节点对，适合节点数量大但需要的节点对数量相对较少的情况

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

    # 使用集合来存储已生成的节点对，确保唯一性
    selected_pairs = set()

    # 随机生成节点对，直到达到所需数量
    while len(selected_pairs) < pair_count:
        # 随机选择两个不同的节点
        node1 = random.randint(0, node_count - 1)
        node2 = random.randint(0, node_count - 1)

        # 确保两个节点不同，并保持一致的顺序（小ID在前，大ID在后）以避免重复
        if node1 != node2:
            if node1 < node2:
                pair = (node1, node2)
            else:
                pair = (node2, node1)

            selected_pairs.add(pair)

    # 将集合转换为列表并返回
    return list(selected_pairs)


def generate_unique_node_pairs_optimized1(node_count, pair_count, excluded_nodes=None):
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


def sum_dist_metric(u, v, edge_data):
    # 确保宽度为正值，防止出现负权重
    width = max(0.0001, edge_data['width']) if 'width' in edge_data else 0.0001
    return 1/width



for times in range(8):
    # 单纯的收敛实验，无情求路由执行，主要测试数据：不同拓扑规模下的收敛时间和收敛信令带宽开销
    # 运行8组收敛实验
    qls = []
    nodes_number = 200  # the number of nodes
    # lines_number = create_lines_number(nodes_number)
    lines_number = 518
    # qchannel_delay = 0.05 # the delay of quantum channels
    # cchannel_delay = 0.05 # the delay of classic channels
    memory_capacity = 50  # the size of quantum memories
    exec_rate = 10  # 信息收敛执行间隔1/exec_rate秒

    # generate a random topology using the parameters above
    topo = RandomTopology(nodes_number=nodes_number,
                          lines_number=lines_number,
                          qchannel_args={},
                          cchannel_args={"delay": UniformDelayModel(min_delay=1, max_delay=3)},
                          memory_args=[{"capacity": memory_capacity}],
                          nodes_apps=[qnicpAPP(exec_rate=exec_rate),
                                      # request_createAPP(),
                                      # request_createAPP_jiuchan(),
                                      ]
                          )
    # build the network, with Dijkstra's routing algorithm
    net = QuantumNetwork(topo=topo, classic_topo=ClassicTopology.Follow, route=DijkstraRouteAlgorithm())

    # 选出经典信道数最多的节点为集中式的中心节点
    max_cchannels = -1  # 初始化最大通道数为-1（确保任何节点都能覆盖它）
    central_node = None  # 初始化中央控制器节点
    for node in net.nodes:
        current_length = len(node.cchannels)
        # 如果当前节点的通道数更大，则更新最大值和节点名称
        if current_length > max_cchannels:
            max_cchannels = current_length
            central_node = node.name
    # print(central_node)
    # print(net.get_node(central_node))
    # print(max_cchannels)
    net.center = net.get_node(central_node)

    # 构建网络的初始路由表
    net.build_route()
    xsl_data = {
        'time': [],
        'request_success_rate0': [],
        'request_success_rate1': [],
        'request_success_rate2': [],
        'request_success_rate3': [],
        'request_success_rate4': [],
        'request_success_rate5': [],
        'request_success_rate6': [],
        'request_success_rate7': [],
        'avg': []
    }
    for _ in range(8):
        print(_)
        # generate the simulator
        s = Simulator(0, 0.2)

        # path = net.query_route(net.nodes[0], net.nodes[1])[0][2]
        # 生成全局的最短路径树
        shortest_paths_tree = {}
        for node, routes in net.route.route_table.items():
            # print(node.name, routes)
            paths = []
            for dest, route in routes.items():
                # print(dest.name, route)
                path = []
                if dest.name == node.name:
                    continue
                else:
                    for route_node in route[1]:
                        path.append(route_node.name)
                    path.reverse()
                    paths.append(path)
            # print(paths)
            tree, parent_map = build_shortest_path_tree(paths)
            # print(tree)
            # print(parent_map)
            shortest_paths_tree[node.name] = tree
        net.spt = shortest_paths_tree

        # 初始化分布式、集中式收敛数量，用来统计收敛比例情况
        net.cen_num = 0
        net.dis_num = 0
        net.dis_num_spt = 0
        # 初始化请求总数和请求完成数
        net.request_fulfilled = 0
        net.request_num = 0
        net.request_fulfilled1 = 0
        net.request_fulfilled2 = 0
        net.request_fulfilled3 = 0
        net.request_fulfilled4 = 0
        net.request_fulfilled5 = 0  # qleap_em请求完成数
        net.request_fulfilled6 = 0  # qpath_em请求完成数
        net.request_num1 = 0
        # 初始化网络总吞吐量
        net.qleap_throughput = 0
        net.qpath_throughput = 0
        net.qleap_em_throughput = 0
        net.qpath_em_throughput = 0
        # 初始化算法执行时间
        net.times = 0
        net.qleap_time = 0
        net.qpath_time = 0
        net.qleap_em_time = 0
        net.qpath_em_time = 0
        # 统计消耗纠缠资源数
        net.consum_qleap_em = 0
        net.consum_qpath_em = 0
        net.error_path = []
        net.selected_numbers = []

        class PrintEvent(Event):
            def invoke(self) -> None:
                # 每隔10ms执行一次
                t = self.t + Time(sec=1/100)
                e = PrintEvent(t=t)
                s.add_event(e)
                request_num = 100
                requests = []
                # 生成请求
                if self.t < Time(sec=0.13):
                    requests = generate_unique_node_pairs_optimized(nodes_number, request_num)
                else:
                    requests = generate_unique_node_pairs_optimized1(nodes_number, request_num, net.selected_numbers)
                success_num = 0
                for node in net.nodes:
                    node.qnicpAPP.lsdb_dis.back()
                for request in requests:
                    if request[0] in net.selected_numbers:
                        # print(1, self.t)
                        continue
                    if request[1] in net.selected_numbers:
                        # print(2, self.t)
                        continue
                    node1 = net.nodes[request[0]]
                    node2 = net.nodes[request[1]]
                    source = node1.name
                    target = node2.name
                    edges = node1.qnicpAPP.lsdb_dis.links_to_edges1()
                    metric_func = sum_dist_metric
                    new_G = copy.deepcopy(net.G)
                    for key1, key2, width, state in edges:
                        if state:
                            edge_key = tuple(sorted([key1, key2]))
                            new_G.edges[edge_key[0], edge_key[1]]['width'] = width
                        else:
                            edge_key = tuple(sorted([key1, key2]))
                            new_G.remove_edge(edge_key[0], edge_key[1])
                    try:
                        path = nx.dijkstra_path(new_G, source, target, weight=metric_func)
                        # print(f"从节点 {source} 到节点 {target} 的最短路径: {shortest_path}")
                        request_links = random.randint(1, 5)
                        qcast_pool = {}
                        path_pool = {}
                        flag_qcast = True
                        # 计算需要为请求分配的量子内存对数量ql_num
                        # ql_num = math.ceil(request.attr['request_link'] / request.attr['request_times'])
                        ql_num = request_links
                        # 1. ---------占用内存资源-------------
                        for i in range(len(path) - 1):
                            ql = net.get_node(path[i]).get_qchannel(net.get_node(path[i + 1]))
                            ql_name = ql.name
                            # 如果链路上的量子内存对资源足够分配，则进行资源的占用扣减
                            if ql.c_qcast >= ql_num:
                                ql.c_qcast -= ql_num
                                qcast_pool[ql_name] = ql_num
                                path_pool[ql_name] = i
                            else:
                                flag_qcast = False
                                break
                        if flag_qcast:
                            # -------------------------进行纠缠资源视图的更新------------------------------
                            success_num += 1
                            # 修改其他节点的资源信息
                            for i in range(len(path)):
                                if i == 0:
                                    n = net.get_node(path[i])
                                    n_pos = net.get_node(path[i + 1])
                                    n.qnicpAPP.lsdb_dis.links[n.qnicpAPP.lsdb_dis.get_edge_key(n_pos.name, n.name)][
                                        'link_state'][
                                        'capacity'] -= ql_num
                                elif i == len(path) - 1:
                                    n_pre = net.get_node(path[i - 1])
                                    n = net.get_node(path[i])
                                    n.qnicpAPP.lsdb_dis.links[n.qnicpAPP.lsdb_dis.get_edge_key(n_pre.name, n.name)][
                                        'link_state'][
                                        'capacity'] -= ql_num
                                else:
                                    n_pre = net.get_node(path[i - 1])
                                    n = net.get_node(path[i])
                                    n_pos = net.get_node(path[i + 1])
                                    n.qnicpAPP.lsdb_dis.links[n.qnicpAPP.lsdb_dis.get_edge_key(n_pre.name, n.name)][
                                        'link_state'][
                                        'capacity'] -= ql_num
                                    n.qnicpAPP.lsdb_dis.links[n.qnicpAPP.lsdb_dis.get_edge_key(n_pos.name, n.name)][
                                        'link_state'][
                                        'capacity'] -= ql_num
                        else:
                            # 2.------------释放内存资源-----------------
                            if len(qcast_pool) != 0:
                                for ql_name, ql_num in qcast_pool.items():
                                    ql = net.get_qchannel(ql_name)
                                    ql.c_qcast += ql_num
                    except nx.NetworkXNoPath:
                        print(f"从节点 {source} 到节点 {target} 没有路径, {self.t}")
                success_rate = success_num/request_num
                # 恢复网络资源供下一批请求处理
                for node in net.nodes:
                    node.qnicpAPP.lsdb_dis.anti_back()
                    # 初始化————网络中的链路纠缠资源
                for name, f, entanglement_num in qls:
                    if net.error_path and name in net.error_path:
                        continue
                    qchannel = net.get_qchannel(name)
                    qchannel.c_qcast = entanglement_num
                if _ == 0:
                    xsl_data['time'].append(self.t)
                xsl_data[f'request_success_rate{_}'].append('{}%'.format(round(success_rate * 100, 4)))


        # 从30ms开始每10ms处理一批请求，并统计该时间段内的请求成功率
        te = PrintEvent(t=Time(sec=(0.03)), name=f"resolve request")
        s.add_event(te)

        class error_event(Event):
            def invoke(self) -> None:
                # 选取20个故障节点
                net.selected_numbers = random.sample(range(0, 200), 50)
                for n in net.selected_numbers:
                    node = net.nodes[n]
                    # print(node.name)
                    for ql in node.qchannels:
                        net.error_path.append(ql.name)
                        # 将故障节点所连链路资源置0
                        ql.c_qcast = 0
                        # 更新对应故障节点lsdb中的链路状态,使链路可用性在下次qnicp收敛时同步到其他节点
                        node.qnicpAPP.lsdb_dis.links[node.qnicpAPP.lsdb_dis.get_edge_key(ql.node_list[0].name, ql.node_list[1].name)]['state'] = False
                        node.qnicpAPP.lsdb_dis.links[
                            node.qnicpAPP.lsdb_dis.get_edge_key(ql.node_list[0].name, ql.node_list[1].name)][
                            'ver'] += 1


        # 节点故障
        te = error_event(t=Time(sec=(0.06)), name=f"error")
        s.add_event(te)

        if _ == 0:
            # 初始化————网络中的链路纠缠资源
            for qchannel in net.qchannels:
                qchannel.f = 0.8
                entanglement_num = random.randint(5, 10)
                qls.append((qchannel.name, qchannel.f, entanglement_num))
        # 初始化————网络中的链路纠缠资源
        for name, f, entanglement_num in qls:
            qchannel = net.get_qchannel(name)
            qchannel.c = entanglement_num
            qchannel.c_qcast = entanglement_num
        # 将net转换成G拓扑
        G = nx.Graph()
        edges = []
        for node in net.nodes:
            G.add_node(node.name)
        for qchannel in net.qchannels:
            edge_key = tuple(sorted([qchannel.node_list[0].name, qchannel.node_list[1].name]))
            edges.append((edge_key[0], edge_key[1], {'entanglement_prob': qchannel.f, 'width': qchannel.c}))
        G.add_edges_from(edges)
        net.G = G
        print('start')
        # all entities in the network will install the simulator and do initiate works.
        net.install(s)
        s.run()
        print(len(net.error_path)/lines_number)
        print('end')
        print("\n============================\n")
    for i in range(len(xsl_data['time'])):
        avg = 0
        for j in range(8):
            # 将字符串类型的成功率转换为浮点数进行计算
            success_rate_str = xsl_data[f'request_success_rate{j}'][i]
            success_rate_float = float(success_rate_str.strip('%'))
            avg += success_rate_float
        xsl_data['avg'].append('{}%'.format(round(avg/8, 4)))
    df = pd.DataFrame(xsl_data)
    df.to_excel(f'robust{times}.xlsx', index=False)
