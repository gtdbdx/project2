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

def cr_metric(u, v, edge_data):
    return 1 / edge_data['entanglement_prob']


def bot_cap_metric(u, v, edge_data):
    return edge_data['width']  # Return positive width for shortest path calculation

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


def calculate_path_metrics(path, G):
    cr = 0
    bot_cap = float('inf')  # 初始化为无穷大，然后找最小值
    
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edge_data = G[u][v]
        
        cr += cr_metric(u, v, edge_data)
        # 取最小值
        current_width = bot_cap_metric(u, v, edge_data)
        if current_width < bot_cap:
            bot_cap = current_width
    
    return {
        'CR': cr,
        'BotCap': bot_cap
    }


def q_pass_offline(G, N=25):
    candidate_paths = {}  # 存储 (路径, 指标) 的元组
    V = sorted(G.nodes())  # 排序节点以确保一致性

    # 检查图是否为无向图
    is_undirected = not G.is_directed()
    print('是否为无向图:', is_undirected)

    for i, s in enumerate(V):
        for j, d in enumerate(V):
            if s != d:
                paths = yen_k_shortest_paths(G, s, d, K=N, metric_func=cr_metric)
                # 计算每条路径的指标
                paths_with_metrics = []
                for path in paths:
                    metrics = calculate_path_metrics(path, G)
                    paths_with_metrics.append((path, metrics))
                
                sorted_paths = sorted(paths_with_metrics, key=lambda x: x[1]['CR'])
                
                candidate_paths[(s, d)] = sorted_paths

    return candidate_paths


flag = False
if flag:
    # 单纯的收敛实验，无情求路由执行，主要测试数据：不同拓扑规模下的收敛时间和收敛信令带宽开销
    # 收敛时间数据统计
    xsl_data2 = {
        'edge_num': [],
        'dis': [],
        'dis_spt': [],
        'cen': []
    }
    # 运行8组收敛实验
    for i in range(8):
        nodes_number = 250  # the number of nodes
        lines_number = create_lines_number(nodes_number)
        # lines_number = 400
        # qchannel_delay = 0.05 # the delay of quantum channels
        # cchannel_delay = 0.05 # the delay of classic channels
        memory_capacity = 50  # the size of quantum memories
        exec_rate = 1  # 信息收敛执行间隔1/exec_rate秒

        # generate the simulator
        s = Simulator(0, 1)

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
        # print(shortest_paths_tree['n1'])
        # print(net.nodes)
        # {'n1': ['n2', 'n3', 'n4', 'n7', 'n8', 'n9', 'n10'], 'n2': ['n6'], 'n3': ['n5'], 'n4': [], 'n5': [], 'n6': [], 'n7': [], 'n8': [], 'n9': [], 'n10': []}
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

        file = open(f'./bandwidth_use.txt', 'w')
        file.close()

        file = open(f'./convergence_ratio.txt', 'w')
        file.close()
        with open("convergence_ratio.txt", "a") as f:
            formatted_row = "".join([f"{str(item):<{width}}" for item, width in
                                     zip(['cen', 'dis', 'dis_spt', 'time'],
                                         [15, 15, 15, 15])])
            f.write(formatted_row + "\n")

        file = open(f'./memory.txt', 'w')
        file.close()
        data3 = ['time']
        column_widths_new = [8]
        for ql in net.qchannels:
            data3.append(ql.name)
            column_widths_new.append(8)
        with open("qleap_memory.txt", "w") as f:
            formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(data3, column_widths_new)])
            f.write(formatted_row + "\n")
            f.write("\n")
        with open("qpath_memory.txt", "w") as f:
            formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(data3, column_widths_new)])
            f.write(formatted_row + "\n")
            f.write("\n")
        # 收敛信令带宽开销数据统计
        xsl_data = {
            'time': [],
            'dis': [],
            'dis_spt': [],
            'cen': []
        }
        # 收敛比例数据统计
        xsl_data1 = {
            'time': [],
            'dis': [],
            'dis_spt': [],
            'cen': []
        }

        # 输出链路带宽占用情况、收敛比例到bandwidth_use.txt、convergence_ratio.txt文件中
        class PrintEvent(Event):
            def invoke(self) -> None:
                t = self.t + Time(sec=1/2000)
                if t <= Time(sec=30/1000):
                    e = PrintEvent(t=t)
                    s.add_event(e)
                # 定义列宽（例如：第一列15字符，第二列5字符，第三列20字符）
                column_widths = [15, 15, 15, 15]
                # 收敛信令带宽开销数据统计

                data = []
                sum_dis_bandwidth = 0
                sum_cen_bandwidth = 0
                sum_dis_bandwidth_spt = 0
                for cl in net.cchannels:
                    data.append([cl.name, cl.dis_bandwidth, cl.cen_bandwidth, cl.dis_bandwidth_spt])
                    sum_dis_bandwidth += cl.dis_bandwidth
                    sum_cen_bandwidth += cl.cen_bandwidth
                    sum_dis_bandwidth_spt += cl.dis_bandwidth_spt
                data.append(['sum', round(sum_dis_bandwidth), round(sum_cen_bandwidth), round(sum_dis_bandwidth_spt)])
                data.append(['avg', round(sum_dis_bandwidth/len(net.cchannels), 2), round(sum_cen_bandwidth/len(net.cchannels), 2), round(sum_dis_bandwidth_spt/len(net.cchannels), 2)])
                xsl_data['time'].append(self.t)
                xsl_data['dis'].append(round(sum_dis_bandwidth/len(net.cchannels), 2))
                xsl_data['dis_spt'].append(round(sum_dis_bandwidth_spt/len(net.cchannels), 2))
                xsl_data['cen'].append(round(sum_cen_bandwidth/len(net.cchannels), 2))

                # with open("bandwidth_use.txt", "a") as f:
                #     formatted_row = "".join([f"{str(item):<{width}}" for item, width in
                #                              zip(['name', 'dis', 'cen', 'dis_spt'],
                #                                  column_widths)])
                #     f.write(formatted_row + "\n")
                # # with open('./bandwidth_use.txt', 'a') as f:
                # #     json.dump(data, f, indent=4)
                # with open("bandwidth_use.txt", "a") as f:
                #     for row in data:
                #         # 将每列按固定宽度左对齐
                #         formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(row, column_widths)])
                #         f.write(formatted_row + "\n")
                #     f.write("\n")
                #     f.write("\n")

                # 收敛比例数据统计
                # data2 = [net.cen_num, net.dis_num, net.dis_num_spt, self.t]
                # with open("convergence_ratio.txt", "a") as f:
                #     formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(data2, column_widths)])
                #     f.write(formatted_row + "\n")
                #     f.write("\n")
                xsl_data1['time'].append(self.t)
                xsl_data1['dis'].append(round(net.dis_num/len(net.nodes), 4))
                xsl_data1['dis_spt'].append(round(net.dis_num_spt/len(net.nodes), 4))
                xsl_data1['cen'].append(round(net.cen_num/(len(net.nodes) - 1), 4))


        te = PrintEvent(t=Time(sec=(0)), name=f"print event")
        s.add_event(te)


        # 输出节点内存信息到memory.txt文件中
        class PrintEvent1(Event):
            def invoke(self) -> None:
                t = self.t + Time(sec=0.5)
                if t <= Time(sec=15.0):
                    e = PrintEvent1(t=t)
                    s.add_event(e)
                # data=[]
                #
                # for i in range(len(net.nodes)):
                #     data.append(net.nodes[i].memories[0].capacity_available)
                # data.append(self.t)
                # with open("memory.txt", "a") as f:
                #     formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(data, [4,4,4,4,4,4,4,4,4,4,4])])
                #     f.write(formatted_row + "\n")
                #     f.write("\n")
                data3 = [self.t]
                data4 = [self.t]
                # print(column_widths_new)
                for ql in net.qchannels:
                    data3.append(ql.mem_unused_qleap)
                    data4.append(ql.mem_unused_qpath)
                with open("qleap_memory.txt", "a") as f:
                    formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(data3, column_widths_new)])
                    f.write(formatted_row + "\n")
                    f.write("\n")
                with open("qpath_memory.txt", "a") as f:
                    formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(data4, column_widths_new)])
                    f.write(formatted_row + "\n")
                    f.write("\n")


        # te = PrintEvent1(t=Time(sec=0.0), name=f"print event1")
        # s.add_event(te)


        class LinkConfig(Event):
            def invoke(self) -> None:
                # 每隔一秒配置链路纠缠资源信息
                # t = self.t + Time(sec=1.0)
                # e = PrintEvent(t=t)
                # s.add_event(e)

                # 初始化直接配置链路纠缠数量及其保真度
                for qchannel in net.qchannels:
                    # 随机生成链路纠缠保真度 (0.7,1)
                    t = round(random.normalvariate(0.85, 0.12), 6)
                    if 1 > t > 0.7:
                        qchannel.f = t
                    # 1.纠缠数量取量子节点内存数量除以节点边数的较大值
                    # qchannel._c = math.floor(memory_capacity/max(len(qchannel.node_list[0].qchannels),len(qchannel.node_list[1].qchannels)))
                    # 2.纠缠数量20
                    qchannel.c = 20
                #每隔1s补充链路纠缠资源  ?????  等待完成
        #
        #
        # te = LinkConfig(t=Time(sec=0), name=f"link_config")
        # s.add_event(te)


        # 初始化————网络中的链路纠缠资源
        for qchannel in net.qchannels:
            # 随机生成链路纠缠保真度 (0.7,1)
            while True:
                t = round(random.normalvariate(0.85, 0.12), 5)
                if 1 > t > 0.7:
                    qchannel.f = t
                    break
            # 1.纠缠数量取量子节点内存数量除以节点边数的较大值
            # qchannel._c = math.floor(memory_capacity/max(len(qchannel.node_list[0].qchannels),len(qchannel.node_list[1].qchannels)))
            # 2.纠缠数量20
            # qchannel.c = 20
            # 每条链路初始设置entanglement_num个纠缠资源
            entanglement_num = random.randint(15, 25)
            qchannel.c = entanglement_num
            qchannel.c_qleap = entanglement_num
            qchannel.c_qleap_without_qnicp = entanglement_num
            qchannel.c_qpath = entanglement_num
            qchannel.c_qpath_without_qnicp = entanglement_num
            # 链路量子内存对容量
            qchannel.mem_capacity = entanglement_num
            qchannel.mem_unused_qleap = entanglement_num
            qchannel.mem_unused_qpath = entanglement_num

        print('start')
        # all entities in the network will install the simulator and do initiate works.
        net.install(s)
        s.run()

        # 统计剩余纠缠资源数
        remain_sum = 0
        remain_sum1 = 0
        remain_sum2 = 0
        remain_sum3 = 0

        for ql in net.qchannels:
            remain_sum += ql.c_qleap
            remain_sum1 += ql.c_qleap_without_qnicp
            remain_sum2 += ql.c_qpath
            remain_sum3 += ql.c_qpath_without_qnicp

        print('分布式收敛时间', net.final_dis, '分布式(spt)收敛时间', net.final_dis_spt, '集中式收敛时间', net.final_cen)
        print('----------------------------------------')
        # print('请求总数', net.request_num, '请求完成数', net.request_fulfilled)
        #
        # print('请求总数', net.request_num1)
        # print('qleap请求完成数:', net.request_fulfilled1, '{}%'.format(round(net.request_fulfilled1/net.request_num1, 4)*100))
        # print('qpath请求完成数:', net.request_fulfilled4, '{}%'.format(round(net.request_fulfilled4/net.request_num1, 4)*100))
        # # print('qleap_qnicp请求完成数', net.request_fulfilled2, '{}%'.format(round(net.request_fulfilled2/net.request_num1, 4)*100))
        # # print('qpath_qnicp请求完成数', net.request_fulfilled3, '{}%'.format(round(net.request_fulfilled3/net.request_num1, 4)*100))
        # # print('资源总数：', remain_sum, 'qleap剩余资源:', remain_sum1, 'qleap_qnicp剩余资源:', remain_sum, 'qpath_qnicp剩余资源:', remain_sum2, 'qpath剩余资源:', remain_sum3)
        # print('qleap_em请求完成数', net.request_fulfilled5, '{}%'.format(round(net.request_fulfilled5/net.request_num1, 4)*100))
        # print('qpath_em请求完成数', net.request_fulfilled6, '{}%'.format(round(net.request_fulfilled6/net.request_num1, 4)*100))
        # print('----------------------------------------')
        # print('qleap吞吐量:', net.qleap_throughput, 'qpath吞吐量:', net.qpath_throughput)
        # print('qleap_em吞吐量:', net.qleap_em_throughput, 'qpath_em吞吐量:', net.qpath_em_throughput)
        # print('qleap消耗纠缠数:', remain_sum - remain_sum1, 'qpath消耗纠缠数:', remain_sum - remain_sum3)
        # print('qleap_em消耗纠缠数:', net.consum_qleap_em, 'qpath_em消耗纠缠数:', net.consum_qpath_em)
        # print('----------------------------------------')
        # print('qleap平均执行时间：', net.qleap_time/net.times)
        # print('qpath平均执行时间：', net.qpath_time/net.times)
        # print('qleap_em平均执行时间：', net.qleap_em_time/net.times)
        # print('qpath_em平均执行时间：', net.qpath_em_time/net.times)
        print('end')
        # print(net.nodes[0].qnicpAPP.lsdb_dis.links)
        # print(net.nodes[0].qnicpAPP.lsdb_dis.links_to_graph())
        # with open("memory.txt", "a") as f:
        #     f.write(net.nodes[0].qnicpAPP.lsdb_dis.links)
        # print(net.nodes[0].requests)

        df = pd.DataFrame(xsl_data)
        df.to_excel(f'bandwidth{i}.xlsx', index=False)
        # df1 = pd.DataFrame(xsl_data1)
        # df1.to_excel(f'convergence_ratio{i}.xlsx', index=False)
        # xsl_data2['edge_num'].append(lines_number)
        # xsl_data2['dis'].append(net.final_dis)
        # xsl_data2['dis_spt'].append(net.final_dis_spt)
        # xsl_data2['cen'].append(net.final_cen)
    # df2 = pd.DataFrame(xsl_data2)
    # df2.to_excel('convergence_time.xlsx', index=False)
else:
    # 自动生成请求的纠缠路由实验
    nodes_number = 80  # the number of nodes
    lines_number = 148
    # lines_number = 400
    # qchannel_delay = 0.05 # the delay of quantum channels
    # cchannel_delay = 0.05 # the delay of classic channels
    memory_capacity = 50  # the size of quantum memories
    exec_rate = 1  # 信息收敛执行间隔1/exec_rate秒



    # generate a random topology using the parameters above
    topo = RandomTopology(nodes_number=nodes_number,
                          lines_number=lines_number,
                          qchannel_args={},
                          cchannel_args={"delay": UniformDelayModel(min_delay=1, max_delay=3)},
                          memory_args=[{"capacity": memory_capacity}],
                          nodes_apps=[qnicpAPP(exec_rate=exec_rate),
                                      # request_createAPP(),
                                      request_createAPP_jiuchan(),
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
    qls = []
    q_pass_offline_result = None
    for _ in range(16):
        print(_)
        # generate the simulator
        s = Simulator(0, 10)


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
        # print(shortest_paths_tree['n1'])
        # print(net.nodes)
        # {'n1': ['n2', 'n3', 'n4', 'n7', 'n8', 'n9', 'n10'], 'n2': ['n6'], 'n3': ['n5'], 'n4': [], 'n5': [], 'n6': [], 'n7': [], 'n8': [], 'n9': [], 'n10': []}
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
        net.request_fulfilled7 = 0  # qpass请求完成数
        net.request_fulfilled8 = 0  # qcast请求完成数
        net.request_fulfilled9 = 0  # qpass_without_qnicp请求完成数
        net.request_fulfilled10 = 0  # qcast_without_qnicp请求完成数
        net.request_num1 = 0
        # 初始化网络总吞吐量
        net.qleap_throughput = 0
        net.qpath_throughput = 0
        net.qleap_em_throughput = 0
        net.qpath_em_throughput = 0
        net.qpass_throughput = 0
        net.qcast_throughput = 0
        net.qpass_without_qnicp_throughput = 0
        net.qcast_without_qnicp_throughput = 0
        # 初始化算法执行时间
        net.times = 0
        net.qleap_time = 0
        net.qpath_time = 0
        net.qleap_em_time = 0
        net.qpath_em_time = 0
        net.qpass_time = 0
        net.qcast_time = 0
        net.qpass_without_qnicp_time = 0
        net.qcast_without_qnicp_time = 0
        # 统计消耗纠缠资源数
        net.consum_qleap_em = 0
        net.consum_qpath_em = 0
        net.consum_qpass = 0
        net.consum_qcast = 0
        net.consum_qpass_without_qnicp = 0
        net.consum_qcast_without_qnicp = 0

        if _ == 0:
            # 初始化————网络中的链路纠缠资源
            for qchannel in net.qchannels:
                # 随机生成链路纠缠保真度 (0.7,1)
                while True:
                    t = round(random.normalvariate(0.85, 0.12), 5)
                    if 1 > t > 0.7:
                        qchannel.f = t
                        break
                # 1.纠缠数量取量子节点内存数量除以节点边数的较大值
                # qchannel._c = math.floor(memory_capacity/max(len(qchannel.node_list[0].qchannels),len(qchannel.node_list[1].qchannels)))
                # 2.纠缠数量20
                # qchannel.c = 20
                # 每条链路初始设置entanglement_num个纠缠资源
                # ----------每条链路初始化纠缠数量服从15,20之间的随机数---------------
                # entanglement_num = random.randint(15, 20)
                # ----------每条链路初始化纠缠数量固定为10---------------
                entanglement_num = 38
                qls.append((qchannel.name, qchannel.f, entanglement_num))
        for name, f, entanglement_num in qls:
            qchannel = net.get_qchannel(name)
            qchannel.c = entanglement_num
            qchannel.c_qleap = entanglement_num
            qchannel.c_qleap_without_qnicp = entanglement_num
            qchannel.c_qpath = entanglement_num
            qchannel.c_qpath_without_qnicp = entanglement_num
            qchannel.c_qpass = entanglement_num
            qchannel.c_qcast = entanglement_num
            # 链路量子内存对容量
            qchannel.mem_capacity = entanglement_num
            qchannel.mem_unused_qleap = entanglement_num
            qchannel.mem_unused_qpath = entanglement_num
            qchannel.mem_unused_qpass = entanglement_num
            qchannel.mem_unused_qcast = entanglement_num

        # Q-PASS 和 Q-CAST算法 所需初始化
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
        # 计算Q-PASS离线路径集
        if _ == 0:
            q_pass_offline_result = q_pass_offline(G)
            net.candidate_paths_cr = q_pass_offline_result
            print('离线路径计算完毕')
        else:
            net.candidate_paths_cr = q_pass_offline_result
            print('直接赋值')

        print('start')
        # all entities in the network will install the simulator and do initiate works.
        net.install(s)
        s.run()

        # 统计剩余纠缠资源数
        remain_sum = 0
        remain_sum1 = 0
        remain_sum2 = 0
        remain_sum3 = 0
        remain_sum4 = 0
        remain_sum5 = 0

        for ql in net.qchannels:
            remain_sum += ql.c_qleap
            remain_sum1 += ql.c_qleap_without_qnicp
            remain_sum2 += ql.c_qpath
            remain_sum3 += ql.c_qpath_without_qnicp
            remain_sum4 += ql.c_qpass
            remain_sum5 += ql.c_qcast

        xsl_data = {
            'type': ['请求完成率', '吞吐量', '消耗纠缠数', '算法平均执行时间', '请求总数'],
            'qleap': [],
            'qpath': [],
            'qleap_em': [],
            'qpath_em': [],
        }
        xsl_data_new = {
            'type': ['请求完成率', '吞吐量', '消耗纠缠数', '算法平均执行时间', '请求总数'],
            'qpass': [],
            'qcast': [],
            'qpass_em': [],
            'qcast_em': [],
        }
        print("\n============================\n")
        print('分布式收敛时间', net.final_dis, '分布式(spt)收敛时间', net.final_dis_spt, '集中式收敛时间', net.final_cen)
        print('----------------------------------------')
        # print('请求总数', net.request_num, '请求完成数', net.request_fulfilled)
        #
        print('请求总数', net.request_num1)
        print('qleap请求完成数:', net.request_fulfilled1, '{}%'.format(round(net.request_fulfilled1/net.request_num1, 4)*100))
        print('qpath请求完成数:', net.request_fulfilled4, '{}%'.format(round(net.request_fulfilled4/net.request_num1, 4)*100))
        # print('qleap_qnicp请求完成数', net.request_fulfilled2, '{}%'.format(round(net.request_fulfilled2/net.request_num1, 4)*100))
        # print('qpath_qnicp请求完成数', net.request_fulfilled3, '{}%'.format(round(net.request_fulfilled3/net.request_num1, 4)*100))
        # print('资源总数：', remain_sum, 'qleap剩余资源:', remain_sum1, 'qleap_qnicp剩余资源:', remain_sum, 'qpath_qnicp剩余资源:', remain_sum2, 'qpath剩余资源:', remain_sum3)
        print('qleap_em请求完成数', net.request_fulfilled5, '{}%'.format(round(net.request_fulfilled5/net.request_num1, 4)*100))
        print('qpath_em请求完成数', net.request_fulfilled6, '{}%'.format(round(net.request_fulfilled6/net.request_num1, 4)*100))
        print('qpass请求完成数', net.request_fulfilled7,
              '{}%'.format(round(net.request_fulfilled7 / net.request_num1, 4) * 100))
        print('qcast请求完成数', net.request_fulfilled8,
              '{}%'.format(round(net.request_fulfilled8 / net.request_num1, 4) * 100))
        print('qpass_without_qnicp请求完成数', net.request_fulfilled9,
              '{}%'.format(round(net.request_fulfilled9 / net.request_num1, 4) * 100))
        print('qcast_without_qnicp请求完成数', net.request_fulfilled10,
              '{}%'.format(round(net.request_fulfilled10 / net.request_num1, 4) * 100))
        print('----------------------------------------')
        print('qleap吞吐量:', net.qleap_throughput, 'qpath吞吐量:', net.qpath_throughput)
        print('qleap_em吞吐量:', net.qleap_em_throughput, 'qpath_em吞吐量:', net.qpath_em_throughput)
        print('qpass吞吐量:', net.qpass_throughput, 'qcast吞吐量:', net.qcast_throughput)
        print('qpass_without_qnicp吞吐量:', net.qpass_without_qnicp_throughput, 'qcast_without_qnicp吞吐量:', net.qcast_without_qnicp_throughput)
        print('----------------------------------------')
        print('qleap消耗纠缠数:', remain_sum - remain_sum1, 'qpath消耗纠缠数:', remain_sum - remain_sum3)
        print('qleap_em消耗纠缠数:', net.consum_qleap_em, 'qpath_em消耗纠缠数:', net.consum_qpath_em)
        print('qpass消耗纠缠数:', net.consum_qpass, 'qcast消耗纠缠数:', net.consum_qcast)
        print('qpass_without_qnicp消耗纠缠数:', remain_sum - remain_sum4, 'qcast_without_qnicp消耗纠缠数:', remain_sum - remain_sum5)
        print('----------------------------------------')
        print('qleap平均执行时间：', round(net.qleap_time/net.times * 1000, 5), 'ms')
        print('qpath平均执行时间：', round(net.qpath_time/net.times * 1000, 5), 'ms')
        print('qleap_em平均执行时间：', round(net.qleap_em_time/net.times * 1000, 5), 'ms')
        print('qpath_em平均执行时间：', round(net.qpath_em_time/net.times * 1000, 5), 'ms')
        print('qpass平均执行时间：', round(net.qpass_time/net.times * 1000, 5), 'ms')
        print('qcast平均执行时间：', round(net.qcast_time/net.times * 1000, 5), 'ms')
        print('qpass_without_qnicp平均执行时间：', round(net.qpass_without_qnicp_time/net.times * 1000, 5), 'ms')
        print('qcast_without_qnicp平均执行时间：', round(net.qcast_without_qnicp_time/net.times * 1000, 5), 'ms')
        print('end')

        # # 添加请求完成率数据
        # xsl_data['qleap'].append('{}%'.format(round(net.request_fulfilled1 / net.request_num1 * 100, 4)))
        # xsl_data['qpath'].append('{}%'.format(round(net.request_fulfilled4 / net.request_num1 * 100, 4)))
        # xsl_data['qleap_em'].append('{}%'.format(round(net.request_fulfilled5 / net.request_num1 * 100, 4)))
        # xsl_data['qpath_em'].append('{}%'.format(round(net.request_fulfilled6 / net.request_num1 * 100, 4)))
        # # 添加吞吐量数据
        # xsl_data['qleap'].append(net.qleap_throughput)
        # xsl_data['qpath'].append(net.qpath_throughput)
        # xsl_data['qleap_em'].append(net.qleap_em_throughput)
        # xsl_data['qpath_em'].append(net.qpath_em_throughput)
        # # 添加消耗纠缠数数据
        # xsl_data['qleap'].append(remain_sum - remain_sum1)
        # xsl_data['qpath'].append(remain_sum - remain_sum3)
        # xsl_data['qleap_em'].append(net.consum_qleap_em)
        # xsl_data['qpath_em'].append(net.consum_qpath_em)
        # # 添加算法平均执行时间数据
        # xsl_data['qleap'].append(net.qleap_time / net.times)
        # xsl_data['qpath'].append(net.qpath_time / net.times)
        # xsl_data['qleap_em'].append(net.qleap_em_time / net.times)
        # xsl_data['qpath_em'].append(net.qpath_em_time / net.times)
        # # 添加请求总数数据
        # xsl_data['qleap'].append(net.request_num1)
        # xsl_data['qpath'].append(net.request_num1)
        # xsl_data['qleap_em'].append(net.request_num1)
        # xsl_data['qpath_em'].append(net.request_num1)
        # df1 = pd.DataFrame(xsl_data)
        # df1.to_excel(f'entanglement_routing{_}.xlsx', index=False)

        # 添加请求完成率数据
        xsl_data_new['qpass'].append('{}%'.format(round(net.request_fulfilled9 / net.request_num1 * 100, 4)))
        xsl_data_new['qcast'].append('{}%'.format(round(net.request_fulfilled10 / net.request_num1 * 100, 4)))
        xsl_data_new['qpass_em'].append('{}%'.format(round(net.request_fulfilled7 / net.request_num1 * 100, 4)))
        xsl_data_new['qcast_em'].append('{}%'.format(round(net.request_fulfilled8 / net.request_num1 * 100, 4)))
        # 添加吞吐量数据
        xsl_data_new['qpass_em'].append(net.qpass_throughput)
        xsl_data_new['qcast_em'].append(net.qcast_throughput)
        xsl_data_new['qpass'].append(net.qpass_without_qnicp_throughput)
        xsl_data_new['qcast'].append(net.qcast_without_qnicp_throughput)
        # 添加消耗纠缠数数据
        xsl_data_new['qpass_em'].append(net.consum_qpass)
        xsl_data_new['qcast_em'].append(net.consum_qcast)
        xsl_data_new['qpass'].append(remain_sum - remain_sum4)
        xsl_data_new['qcast'].append(remain_sum - remain_sum5)
        # 添加算法平均执行时间数据
        xsl_data_new['qpass_em'].append(round(net.qpass_time/net.times * 1000, 5))
        xsl_data_new['qcast_em'].append(round(net.qcast_time/net.times * 1000, 5))
        xsl_data_new['qpass'].append(round(net.qpass_without_qnicp_time/net.times * 1000, 5))
        xsl_data_new['qcast'].append(round(net.qcast_without_qnicp_time/net.times * 1000, 5))
        # 添加请求总数数据
        xsl_data_new['qpass_em'].append(net.request_num1)
        xsl_data_new['qcast_em'].append(net.request_num1)
        xsl_data_new['qpass'].append(net.request_num1)
        xsl_data_new['qcast'].append(net.request_num1)
        df2 = pd.DataFrame(xsl_data_new)
        df2.to_excel(f'entanglement_routing_new{_}.xlsx', index=False)
        print("\n============================\n")
