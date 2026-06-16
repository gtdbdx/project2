from network.requests import Request
from entity.node.app import Application
from entity.node.node import QNode
from simulator.simulator import Simulator
from network import QuantumNetwork
from simulator.event import func_to_event
from typing import Optional
from simulator.ts import Time
from utils.rnd import get_rand
import random
import numpy as np
from vlink import *
from pud import *
import heapq
from updatetopo import *
from pathf import *
import copy
from queue import PriorityQueue
from spfmincost import *
import time
from scipy.special import comb


class request_createAPP(Application):
    def __init__(self):
        super().__init__()
        self.net: QuantumNetwork = None
        self.own: QNode = None

    def install(self, node: QNode, simulator: Simulator):
        super().install(node, simulator)
        self.own: QNode = self._node
        self.net = self.own.network
        self.own.request_createAPP = self

        # 协议初始化，执行事件放入离散事件仿真器中 /分布式 -- 信息传递通过Dijkstra算法的路由结果进行转发
        # t = simulator.ts
        event = func_to_event(Time(sec=1.0), self.auto_request, by=self)
        self._simulator.add_event(event)

    def auto_request(self):
        if self._simulator.tc <= Time(sec=10.0):
            # 确保协议定时执行
            t = self._simulator.tc + Time(sec=round(get_rand(0, 2), 3))
            event = func_to_event(t, self.auto_request, by=self)
            self._simulator.add_event(event)

            # 生成请求
            rqst = self.request_create(len(self.net.nodes))
            rqst['attr']['create_time'] = self._simulator.tc
            request = Request(src=self.own, dest=self.net.nodes[rqst['dest']], attr=rqst['attr'])
            self.own.requests.append(request)

            # 处理请求
            t = self._simulator.tc
            event = func_to_event(t, self.resolve_request, by=self, request=request)
            self._simulator.add_event(event)

    def resolve_request(self, *args, **kwargs):
        request = kwargs['request']
        # 根据节点本地的拓扑信息执行路由操作
        # 1.执行路由操作得到一条路径   !!!!!!!切换路由
        # print(request.src.name, request.dest.name)
        path = self.net.query_route(request.src, request.dest)[0][2]
        process_flag = False
        # 2.遍历路径上的每条链路
        for i in range(len(path)-1):
            # 3.对于每条链路，判断此链路上的两个节点可分配的量子内存是否够用  ? 够用成功分配，否则返还之前分配的资源，延迟请求重新处理
            node1 = path[i]
            node2 = path[i+1]
            if node1.memories[0].capacity_available < request.attr['memory_demand']:
                # print('{}量子内存不足'.format(node1.name))
                process_flag = True
                break
            elif node2.memories[0].capacity_available < request.attr['memory_demand']:
                # print('{}量子内存不足'.format(node2.name))
                process_flag = True
                break
            else:
                self.quantum_memory_update(node1, node2, use=True, memory_demand=request.attr['memory_demand'])
        # 如果分配失败,返还之前分配的内存资源,并重新注册请求处理事件，过一段时间处理
        if process_flag:
            for j in range(i-1):
                node1 = path[j]
                node2 = path[j + 1]
                self.quantum_memory_update(node1, node2, use=False, memory_demand=request.attr['memory_demand'])
            if self._simulator.tc - request.attr['create_time'] <= Time(sec=request.attr['wait_time']):
                # 未超过请求需求时间，下一秒继续处理请求
                t = self._simulator.tc + Time(sec=1.0)
                event = func_to_event(t, self.resolve_request, by=self, request=request)
                self._simulator.add_event(event)
            else:
                # 超出请求处理时间，请求处理失败
                # print(request, '请求处理失败')
                pass
        else:
            # 资源分配成功，请求处理，注册请求结束事件
            # 统计请求完成数
            self.net.request_fulfilled += 1
            t = self._simulator.tc + Time(sec=request.attr['process_time'])
            event = func_to_event(t, self.finish_request, by=self, request=request, path=path)
            self._simulator.add_event(event)

        # 4.路径上的所有链路量子内存分配给当前请求  ?   成功分配，处理请求  |   分配失败？？？
        # 5.处理请求，根据处理时间注册内存释放事件
    def finish_request(self, **kwargs):
        # # 统计请求完成数
        # self.net.request_fulfilled += 1
        request = kwargs['request']
        path = kwargs['path']
        request.attr['fulfilled'] = True
        for j in range(len(path)-1):
            node1 = path[j]
            node2 = path[j + 1]
            self.quantum_memory_update(node1, node2, use=False, memory_demand=request.attr['memory_demand'])

    def quantum_memory_update(self, n1, n2, use=True, memory_demand=1):
        if use:
            # 内存占用
            # 1.链路两段节点量子内存数各减1
            n1.memories[0].capacity_available -= memory_demand
            n2.memories[0].capacity_available -= memory_demand
            # 2.链路两端节点的lsdb中的链路状态更新，版本更新
            link_key = n1.qnicpAPP.lsdb_dis.get_edge_key(n1.name, n2.name)
            n1.qnicpAPP.lsdb_dis.links[link_key]['ver'] += 1
            n1.qnicpAPP.lsdb_dis.links[link_key]['memory'] += memory_demand
            n2.qnicpAPP.lsdb_dis.links[link_key]['ver'] += 1
            n2.qnicpAPP.lsdb_dis.links[link_key]['memory'] += memory_demand
        else:
            # 内存释放
            # 1.链路两段节点量子内存数各加1
            n1.memories[0].capacity_available += memory_demand
            n2.memories[0].capacity_available += memory_demand
            # 2.链路两端节点的lsdb中的链路状态更新，版本更新
            link_key = n1.qnicpAPP.lsdb_dis.get_edge_key(n1.name, n2.name)
            n1.qnicpAPP.lsdb_dis.links[link_key]['ver'] += 1
            n1.qnicpAPP.lsdb_dis.links[link_key]['memory'] -= memory_demand
            n2.qnicpAPP.lsdb_dis.links[link_key]['ver'] += 1
            n2.qnicpAPP.lsdb_dis.links[link_key]['memory'] -= memory_demand
        # 3、启动qnicp，更新状态到其他节点    ????? 是否需要

    def request_create(self, length):
        # 统计总生成请求数
        self.net.request_num += 1

        # src = random.randint(0, len(node_list) - 1)
        dest = random.randint(0, length - 1)
        # print('n' + str(dest), self.own.name)
        while 'n' + str(dest+1) == self.own.name:
            dest = random.randint(0, length - 1)
        # print('n' + str(dest), self.own.name)

        # 1.内存实验参数
        fidelity = round(random.normalvariate(0.85, 0.12), 6)
        # 请求允许等待处理时间1-5s
        wait_time = random.randint(1, 5)
        # 请求处理占用时间1-3s
        process_time = random.randint(1, 3)
        memory_demand = random.randint(1, 5)

        # 2.纠缠资源实验参数
        # 请求保真度阈值
        fth = np.arange(0.5, 0.95, 0.05)[random.randint(0, 7)]
        # 请求需求纠缠数量
        request_link = random.randint(1, 3)
        return {'dest': dest, 'attr': {'throughput': 0, 'fidelity': fidelity, 'wait_time': wait_time, 'create_time': 0,
                                       'fulfilled': False, 'process_time': process_time,
                                       'memory_demand': memory_demand, 'fth': fth, 'request_link': request_link}}


class request_createAPP_jiuchan(Application):
    def __init__(self):
        super().__init__()
        self.net: QuantumNetwork = None
        self.own: QNode = None
        self.edges = None
        self.edges1 = None
        self.g = None
        self.g1 = None
        self.dictnode = {}
        self.neighbors = {}

    def install(self, node: QNode, simulator: Simulator):
        super().install(node, simulator)
        self.own: QNode = self._node
        self.net = self.own.network
        self.own.request_createAPP_jiuchan = self

        for cl in self.own.cchannels:
            n1, n2 = cl.node_list
            if n1.name == self.own.name:
                self.neighbors[n2.name] = 0
            else:
                self.neighbors[n1.name] = 0
        self.neighbors[self.own.name] = 0
        # 协议初始化
        # t = simulator.ts
        event = func_to_event(Time(sec=0.9), self.graph_init, by=self)
        self._simulator.add_event(event)
        event = func_to_event(self._simulator.tc + Time(sec=1.0), self.auto_request_new, by=self)
        self._simulator.add_event(event)

    def graph_init(self):
        # print(1)
        self.edges = copy.deepcopy(self.own.qnicpAPP.lsdb_dis.links)
        self.edges1 = copy.deepcopy(self.own.qnicpAPP.lsdb_dis.links)
        # Q-PASS Q-CAST初始纠缠路径集
        self.edges2 = copy.deepcopy(self.own.qnicpAPP.lsdb_dis.links)
        self.edges3 = copy.deepcopy(self.own.qnicpAPP.lsdb_dis.links)
        self.g_update()
        self.g_update1()

    def g_update(self):
        self.g = self.creatvtopo([self.net.get_node_list(), self.links_to_graph(self.edges)])

    def g_update1(self):
        self.g1 = self.creatvtopo([self.net.get_node_list(), self.links_to_graph(self.edges1)])

    def get_edge_key(self, node_id, neighbor_id):
        """生成无向边的唯一键"""
        return "-".join(sorted([node_id, neighbor_id]))

    def links_to_graph(self, links):
        newedge = []
        for key, value in links.items():
            key1, key2 = key.split('-')
            newedge.append(Link(key1, key2, value['link_state']['num'], value['link_state']['fidelity'], 1, True))
            newedge.append(Link(key2, key1, value['link_state']['num'], value['link_state']['fidelity'], 1, True))
        return newedge

    def heapdijkstra(self, g, source, des):
        self._passed = []
        self._nopass = []
        self._prev = []  # 记录从源点V0到终点Vi的当前最短路径上终点Vi的直接前驱顶点序号，若V0到Vi之间有边前驱为V0否则为-1
        self._cost = []  # 记录源点到终点之间最短路径的保真度，存在记V0到Vi的边的保真度，否则记0
        self._path = []  # 源点到目的点的路径
        # 初始化起点
        self._passed.append(source)
        self.g = g
        self._visited = [0] * len(g)
        # 初始化前驱列表以及代价
        for i in range(len(g)):
            if i == source:
                self._cost.append(1)
            else:
                self._cost.append(0)
            self._prev.append(-1)
        heap = []
        for i in self.g[source]:
            self._prev[i[0]] = source
            self._cost[i[0]] = i[1]
            heapq.heappush(heap, (1 - i[1], i[0]))  # 要将高保真度的优先级提高，将key值转化为1-f
        while heap != []:
            # 弹出最大保真度边
            tmpe = heapq.heappop(heap)
            tmp = list(tmpe)
            tmp[0] = 1 - tmp[0]  # 重新转化为保真度f
            tmpe = tuple(tmp)
            if self._visited[tmpe[1]] == 1:  # 如果该点已到过，就进行下一次循环
                continue
            self._visited[tmpe[1]] = 1
            for i in self.g[tmpe[1]]:
                if self._cost[tmpe[1]] * i[1] > self._cost[i[0]]:
                    self._cost[i[0]] = self._cost[tmpe[1]] * i[1]
                    self._prev[i[0]] = tmpe[1]
                    heapq.heappush(heap, (1 - self._cost[i[0]], i[0]))
        # 总体路径确定
        path = self.getpath(des)
        if path[0] == source and len(path) >= 2:
            return path
        else:
            return []

    def getpath(self, u):  # 获取到当前点u的路径
        tmp = u
        li = []
        while u != -1:
            li.append(u)
            u = self._prev[u]

        li.reverse()
        return li

    def auto_request_new(self):
        if self._simulator.tc <= self._simulator.te - Time(sec=2.5):
            # 确保请求不定时产生
            t = self._simulator.tc + Time(sec=round(get_rand(1, 1.125), 3))
            event = func_to_event(t, self.auto_request_new, by=self)
            self._simulator.add_event(event)

            # 生成请求
            rqst = self.request_create(len(self.net.nodes))
            rqst['attr']['create_time'] = self._simulator.tc
            request = Request(src=self.own, dest=self.net.nodes[rqst['dest']], attr=rqst['attr'])
            self.own.requests1.append(request)

            # 处理请求
            t = self._simulator.tc
            event = func_to_event(t, self.resolve_request_new, by=self, request=request)
            self._simulator.add_event(event)

    def creatvtopo(self, network):  # 返回邻接矩阵
        node = network[0]
        edge = network[1]
        topo = []
        for i in range(len(node)):
            t = []
            for j in range(len(node)):
                t.append(Link())
            topo.append(t)
        i = 0

        for n in node:
            self.dictnode[n] = i
            i += 1
        for e in edge:
            topo[self.dictnode.get(e.fr)][self.dictnode.get(e.to)] = e

        return topo # 返回邻接矩阵和边的数量

    def resolve_request_new(self, *args, **kwargs):
        request = kwargs['request']
        # 1.没有qnicp时的请求处理
        # 执行qleap、qpath算法 --- 未完成  ?????????
        # qleap算法得到  路由路径li  和   提纯决策d_li

        # t1 = time.time()
        # self.qleap_without_qnicp(request)
        # t2 = time.time()
        # self.qpath_without_qnicp(request)
        #
        # # 2.有qnicp时的请求处理
        # # self.qleap(request)
        # # self.qpath(request)
        # t3 = time.time()
        # self.qleap_em(request)
        # t4 = time.time()
        # self.qpath_em(request)
        # t5 = time.time()

        self.net.times += 1

        # self.net.qleap_time += t2 - t1
        # self.net.qpath_time += t3 - t2
        # self.net.qleap_em_time += t4 - t3
        # self.net.qpath_em_time += t5 - t4

        # qpass 和qcast不能与上述算法一同执行，因为他俩用的lsdb与上述重复
        t6 = time.time()
        self.qpass(request)
        t7 = time.time()
        self.qcast(request)
        t8 = time.time()
        self.qpass_without_qnicp(request)
        t9 = time.time()
        self.qcast_without_qnicp(request)
        t10 = time.time()

        self.net.qpass_time += t7 -t6
        self.net.qcast_time += t8 - t7
        self.net.qpass_without_qnicp_time += t9 - t8
        self.net.qcast_without_qnicp_time += t10 - t9

        # print('qleap执行时间：', t2 - t1)
        # print('qpath执行时间：', t3 - t2)
        # print('qleap_em执行时间：', t4 - t3)
        # print('qpath_em执行时间：', t5 - t4)

    def calculate_path_metrics_with_resources(self, path, G, resource_usage, metrics):

        '''
        仅调整路径的 BotCap 指标，因为通常来说sum_dist和CR随着路径确定下来就不变了，
        只有BotCap会随着路径资源的变化而改变。
        '''
        cr = metrics['CR']
        bot_cap = float('inf')  # 初始化为无穷大，然后找最小值
        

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
            
            # 更新bot_cap为最小值
            if remaining_bandwidth < bot_cap:
                bot_cap = remaining_bandwidth

        # 如果路径中没有边，bot_cap保持为无穷大，需要修正为0
        if len(path) <= 1:
            bot_cap = 0
        return {
            'CR': cr,
            'BotCap': bot_cap
        }

    # 添加Q-PASS的P2算法实现
    def q_pass_p2(self, candidate_paths, sd_requests, G, metric='CR', max_paths=None):
        """
        Q-PASS的P2算法实现
        
        参数:
            candidate_paths: 离线预计算的所有S-D对的候选路径
            sd_requests: 当前时隙需要建立长距离纠缠的S-D请求对集合
            G: 网络图，用于获取节点和边的初始资源信息
            metric: 路由度量，默认为'CR'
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
            'edges': {}   # 边占用情况
        }
        
        # 初始化边资源占用表（假设所有边初始时带宽全部可用）
        for u, v, data in G.edges(data=True):
            # 对于无向图，确保边的表示是一致的（较小节点在前）
            edge_key = tuple(sorted([u, v]))
            resource_usage['edges'][edge_key] = data.get('width', 0)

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
                
                # 占用边信道，消耗与BotCap成比例的带宽
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge_key = tuple(sorted([u, v]))
                    resource_usage['edges'][edge_key] -= bot_cap_threshold
                
                # 将路径加入已选路径列表
                selected_paths.append((s, d, path, metrics))
            else:
                # 资源不足，更新路径指标
                updated_metrics = self.calculate_path_metrics_with_resources(path, G, resource_usage, metrics)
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

    def process_recovery_queue(self, recovery_queue, resource_usage, G, metric='CR'):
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
                    # 分配资源（减少节点量子比特和边带宽）
                    resource_usage_copy['edges'][edge_key] -= edge_bandwidth
                    
                    # 记录分配的资源信息
                    allocated_resources.append({
                        'edge': edge_key,
                        'nodes': (u, v),
                        'pairs': edge_bandwidth
                    })
            
            # 如果有资源被分配，则添加到预留资源后的恢复路径列表
            if allocated_resources:
                # 创建包含分配信息的路径条目
                allocated_metrics = metrics.copy()
                allocated_metrics['AllocatedResources'] = allocated_resources
                reserved_recovery_paths.append((s, d, path, allocated_metrics))
        
        return reserved_recovery_paths

    def qpass(self, request):
        # 所用数据库lsdb不能与qcast一致 ！！！！！！！！！！！！！
        G = self.net.G.copy()
        candidate_paths_cr = self.net.candidate_paths_cr.copy()
        edges = self.own.qnicpAPP.lsdb_dis_spt.links_to_edges()
        for key1, key2, width in edges:
            edge_key = tuple(sorted([key1, key2]))
            G.edges[edge_key[0], edge_key[1]]['width'] = width
        # 请求目的地址
        dest = request.dest.name
        # 请求纠缠需求数
        num = request.attr['request_link']
        # 请求允许纠缠生成次数
        times = request.attr['request_times']

        # Q-PASS算法找主要路径和恢复路径
        sd_requests = [[self.own.name, dest]]
        # 使用cr度量调用P2算法
        selected_paths, resource_usage, priority_queue, recovery_queue = self.q_pass_p2(candidate_paths_cr, sd_requests, G, metric='CR', max_paths=10)
        # 处理恢复路径队列
        reserved_recovery_paths = self.process_recovery_queue(recovery_queue, resource_usage, G, metric='CR')
        if len(reserved_recovery_paths) != 0:
            selected_paths.append(reserved_recovery_paths.pop())
        # 根据选取的主路径和恢复路径进行量子资源分配占用
        if len(selected_paths) == 0:
            # print('Q-PASS没有找到路')
            # data1 = []
            # for u, v, data in G.edges(data=True):
            #     # print(data['width'])
            #     data1.append([u, v, data['width']])
            # with open("qpass_test.txt", "a") as f:
            #     formatted_row = "".join([f"{str(item):<{width}}" for item, width in zip(data1, [18, 18, 18])])
            #     f.write(formatted_row + "\n")
            #     f.write("\n")
            return
        else:
            # 按照主路径各路径的链路瓶颈进行排序
            # selected_paths.sort(key=lambda x: x[3]['BotCap'], reverse=True)
            # 优先对瓶颈更大的路径进行资源分配
            for s, d, path, metrics in selected_paths:
                # 确保路径源节点与目的节点与请求一致
                if path[0] == request.src.name and path[-1] == request.dest.name:
                    qpath_pool = {}
                    path_pool = {}
                    path_f = []  # 所选路径每条链路的纠缠保真度
                    flag_qpass = True
                    tf = 1
                    # 1. ---------占用内存资源-------------
                    for i in range(len(path) - 1):
                        ql = self.net.get_node(path[i]).get_qchannel(self.net.get_node(path[i + 1]))
                        ql_name = ql.name
                        path_f.append(ql.f)
                        tf *= ql.f
                        # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                        # 计算需要为请求分配的量子内存对数量ql_num
                        ql_num = math.ceil(request.attr['request_link'] / request.attr['request_times'])
                        # ql_num = math.ceil(ql_num * get_rand(1.0, request.attr['request_times']))
                        # ql = self.net.get_qchannel(ql_name)
                        # 如果链路上的量子内存对资源足够分配，则进行资源的占用扣减
                        if ql.mem_unused_qpass >= ql_num:
                            ql.mem_unused_qpass -= ql_num
                            qpath_pool[ql_name] = ql_num
                            path_pool[ql_name] = i
                        else:
                            flag_qpass = False
                            # print('qpass内存不足')
                            break
                    # if tf < request.attr['fth']:
                    #     # print('路径保真度不够')
                    #     if len(qpath_pool) != 0:
                    #         for ql_name, ql_num in qpath_pool.items():
                    #             ql = self.net.get_qchannel(ql_name)
                    #             ql.mem_unused_qpass += ql_num
                    #     continue
                    if flag_qpass:
                        # -------------------------1.进行内存资源视图的更新------------------------------
                        self.qpass_lsdbupdate(path=path, qpath_pool=qpath_pool)
                        # -------------------------2.执行em模块，运用分配给请求的内存进行远距离纠缠的生成操作------------------
                        # 注册em模块执行结束事件：执行em模块过程，根据执行结果去记录请求的完成情况，并释放占用的内存资源
                        # em模块执行时间0.5-2.5s之间波动
                        t = self._simulator.tc + Time(sec=round(get_rand(0.5, 2.5), 3))
                        if t >= self._simulator.te:
                            print('任务超出时间')
                        event = func_to_event(t, self.qpass_finish, by=self, request=request, path_f=path_f,
                                               qpath_pool=qpath_pool, path=path, path_pool=path_pool)
                        self._simulator.add_event(event)
                        break
                    else:
                    # 2.------------释放内存资源-----------------
                        if len(qpath_pool) != 0:
                            for ql_name, ql_num in qpath_pool.items():
                                ql = self.net.get_qchannel(ql_name)
                                ql.mem_unused_qpass += ql_num

    def qpass_lsdbupdate(self, path, qpath_pool):
        # 修改本地lsdb资源信息
        for ql_name, ql_num in qpath_pool.items():
            n1, n2 = self.net.get_qchannel(ql_name).node_list
            # self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
            self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['link_state'][
                'capacity'] = self.net.get_qchannel(ql_name).mem_unused_qpass
            self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
        # 修改其他节点的lsdb资源信息
        for i in range(len(path)):
            if i == 0:
                continue
            elif i == len(path) - 1:
                n_pre = self.net.get_node(path[i - 1])
                n = self.net.get_node(path[i])
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qpass
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
            else:
                n_pre = self.net.get_node(path[i - 1])
                n = self.net.get_node(path[i])
                n_pos = self.net.get_node(path[i + 1])
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qpass
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                # ql_num = request.attr['request_link'] * (1 + d_li[i])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pos).mem_unused_qpass
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pos.name, n.name)]['ver'] += 1

    def qpass_finish(self, *args, **kwargs):
        # 执行em模块进行纠缠资源的产生、提纯等操作
        request = kwargs['request']
        path_f = kwargs['path_f']
        qpath_pool = kwargs['qpath_pool']
        path_pool = kwargs['path_pool']
        path = kwargs['path']
        # print('Q-PASS请求完成')
        self.net.request_fulfilled7 += 1
        self.net.qpass_throughput += request.attr['request_link']
        self.net.consum_qpass += request.attr['request_link'] * len(path)
        #  不管em执行结果如何，需要释放占用的内存资源
        if len(qpath_pool) != 0:
            for ql_name, ql_num in qpath_pool.items():
                ql = self.net.get_qchannel(ql_name)
                ql.mem_unused_qpass += ql_num
        # 进行内存资源视图的更新
        self.qpass_lsdbupdate(path=path, qpath_pool=qpath_pool)

    def q_cast_p2_greedy_path_selection(self, G, sd_requests, k=200):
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

        for u, v in G.edges():
            G_res[u][v]['width'] = G[u][v]['width']
            G_res[u][v]['entanglement_prob'] = G[u][v]['entanglement_prob']
        # 资源占用表
        resource_usage = {
            'edges': {}  # 边占用情况
        }

        # 初始化边资源占用表（假设所有边初始时带宽全部可用）
        for u, v, data in G_res.edges(data=True):
            # 对于无向图，确保边的表示是一致的（较小节点在前）
            edge_key = tuple(sorted([u, v]))
            resource_usage['edges'][edge_key] = data.get('width', 0)
        # print("初始节点量子比特数:")
        # for node, qm in resource_usage['nodes'].items():
        #     print(f"  节点 {node}: {qm} 个量子内存")
        # print("初始边占用情况:")
        # for edge, width in resource_usage['edges'].items():
        #     print(f"  边 {edge}: 剩余带宽 {width}")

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
                candidates = self.cal_candidates_eda(G_res, s, d)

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
                # 占用边信道，消耗与path_width成比例的带宽
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    G_res[u][v]['width'] -= path_width
            else:
                break

            # 将路径加入已选路径列表
            selected_paths.append((s, d, path, path_width, ext))


        # 剩余边资源表
        for u, v, data in G_res.edges(data=True):
            # 对于无向图，确保边的表示是一致的（较小节点在前）
            edge_key = tuple(sorted([u, v]))
            resource_usage['edges'][edge_key] = data.get('width', 0)

        return selected_paths, resource_usage, G_res

    def cal_candidates_eda(self, G, src, dst):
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
                # 统计每跳的纠缠成功率
                p_list = []
                if len(current_path) >= 1:
                    for i in range(len(current_path) - 1):
                        u, v = current_path[i], current_path[i + 1]
                        edge_width = G[u][v].get('width', 0)
                        path_width = min(path_width, edge_width)
                        entanglement_prob = G[u][v].get('entanglement_prob', 0)
                        p_list.append(entanglement_prob)
                else:
                    path_width = 0

                # 计算完整路径的EXT值
                ext_value = self.calculate_ext(path_width, p_list)
                # print(f"找到路径: {current_path}, EXT值: {ext_value:.4f}, 宽度: {path_width}")
                return (ext_value, path_width, current_path)

            # 遍历当前节点的邻居
            for neighbor in G.neighbors(current_node):
                # 构造新路径
                new_path = current_path + [neighbor]

                # 计算新路径的宽度（路径上最小的边宽度和节点内存）
                new_width = float('inf')
                # 计算新路径每跳的纠缠成功率
                new_p_list = []
                if len(new_path) >= 1:
                    for i in range(len(new_path) - 1):
                        u, v = new_path[i], new_path[i + 1]
                        edge_width = G[u][v].get('width', 0)
                        if edge_width == 0:
                            new_width = 0
                            break
                        new_width = min(new_width, edge_width)
                        prob = G[u][v].get('entanglement_prob', 0)
                        new_p_list.append(prob)
                else:
                    new_width = 0

                # 计算新路径的EXT值作为评估值
                new_ext = self.calculate_ext(new_width, new_p_list)

                # 如果新路径的评估值更大，则更新
                if new_ext > ext_dict[neighbor]:
                    ext_dict[neighbor] = new_ext
                    path_dict[neighbor] = new_path
                    width_dict[neighbor] = new_width
                    heapq.heappush(pq, (-new_ext, neighbor, new_path, new_width))

        # 如果没有找到路径，返回None
        # print(f"未找到从节点 {src} 到节点 {dst} 的路径")
        return None

    def calculate_ext(self, W, p_list, q=0.95):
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

    def links_to_edges1(self):
        edges = []
        for key, value in self.edges2.items():
            key1, key2 = key.split('-')
            edges.append((key1, key2, value['link_state']['num']))
        return edges

    def links_to_edges2(self):
        edges = []
        for key, value in self.edges3.items():
            key1, key2 = key.split('-')
            edges.append((key1, key2, value['link_state']['num']))
        return edges

    def qcast(self, request):
        # 所用数据库lsdb不能与qcast一致 ！！！！！！！！！！！！！
        G = self.net.G.copy()
        edges = self.own.qnicpAPP.lsdb_dis.links_to_edges()
        for key1, key2, width in edges:
            edge_key = tuple(sorted([key1, key2]))
            G.edges[edge_key[0], edge_key[1]]['width'] = width
        # 请求目的地址
        dest = request.dest.name
        # 请求纠缠需求数
        num = request.attr['request_link']
        # 请求允许纠缠生成次数
        times = request.attr['request_times']

        # Q-PASS算法找主要路径和恢复路径
        sd_requests = [[self.own.name, dest]]
        selected_paths, resource_usage, G_res = self.q_cast_p2_greedy_path_selection(G, sd_requests)
        # 根据选取的主路径和恢复路径进行量子资源分配占用
        if len(selected_paths) == 0:
            # print('Q-CAST没有找到路')
            return
        else:
            # 按照主路径各路径的链路瓶颈进行排序
            selected_paths.sort(key=lambda x: x[4], reverse=True)
            # 优先对瓶颈更大的路径进行资源分配
            for s, d, path, width, ext in selected_paths:
                # 确保路径源节点与目的节点与请求一致
                if path[0] == request.src.name and path[-1] == request.dest.name:
                    qpath_pool = {}
                    path_pool = {}
                    path_f = []  # 所选路径每条链路的纠缠保真度
                    flag_qpass = True
                    tf = 1
                    # 1. ---------占用内存资源-------------
                    for i in range(len(path) - 1):
                        ql = self.net.get_node(path[i]).get_qchannel(self.net.get_node(path[i + 1]))
                        ql_name = ql.name
                        path_f.append(ql.f)
                        tf *= ql.f
                        # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                        # 计算需要为请求分配的量子内存对数量ql_num
                        ql_num = math.ceil(request.attr['request_link'] / request.attr['request_times'])
                        # ql_num = math.ceil(ql_num * get_rand(1.0, request.attr['request_times']))
                        # ql = self.net.get_qchannel(ql_name)
                        # 如果链路上的量子内存对资源足够分配，则进行资源的占用扣减
                        if ql.mem_unused_qcast >= ql_num:
                            ql.mem_unused_qcast -= ql_num
                            qpath_pool[ql_name] = ql_num
                            path_pool[ql_name] = i
                        else:
                            flag_qpass = False
                            # print('qcast内存不足')
                            break
                    # if tf < request.attr['fth']:
                    #     # print('路径保真度不够')
                    #     if len(qpath_pool) != 0:
                    #         for ql_name, ql_num in qpath_pool.items():
                    #             ql = self.net.get_qchannel(ql_name)
                    #             ql.mem_unused_qcast += ql_num
                    #     continue
                    if flag_qpass:
                        # -------------------------1.进行内存资源视图的更新------------------------------
                        self.qcast_lsdbupdate(path=path, qpath_pool=qpath_pool)
                        # -------------------------2.执行em模块，运用分配给请求的内存进行远距离纠缠的生成操作------------------
                        # 注册em模块执行结束事件：执行em模块过程，根据执行结果去记录请求的完成情况，并释放占用的内存资源
                        # em模块执行时间0.5-2.5s之间波动
                        t = self._simulator.tc + Time(sec=round(get_rand(0.5, 2.5), 3))
                        if t >= self._simulator.te:
                            print('任务超出时间')
                        event = func_to_event(t, self.qcast_finish, by=self, request=request, path_f=path_f,
                                              qpath_pool=qpath_pool, path=path, path_pool=path_pool)
                        self._simulator.add_event(event)
                        break
                    else:
                        # 2.------------释放内存资源-----------------
                        if len(qpath_pool) != 0:
                            for ql_name, ql_num in qpath_pool.items():
                                ql = self.net.get_qchannel(ql_name)
                                ql.mem_unused_qcast += ql_num

    def qcast_lsdbupdate(self, path, qpath_pool):
        # 修改本地lsdb资源信息
        for ql_name, ql_num in qpath_pool.items():
            n1, n2 = self.net.get_qchannel(ql_name).node_list
            # self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
            self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state'][
                'capacity'] = self.net.get_qchannel(ql_name).mem_unused_qcast
            self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
        # 修改其他节点的lsdb资源信息
        for i in range(len(path)):
            if i == 0:
                continue
            elif i == len(path) - 1:
                n_pre = self.net.get_node(path[i - 1])
                n = self.net.get_node(path[i])
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qcast
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
            else:
                n_pre = self.net.get_node(path[i - 1])
                n = self.net.get_node(path[i])
                n_pos = self.net.get_node(path[i + 1])
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qcast
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                # ql_num = request.attr['request_link'] * (1 + d_li[i])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pos).mem_unused_qcast
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['ver'] += 1

    def qcast_finish(self, *args, **kwargs):
        # 执行em模块进行纠缠资源的产生、提纯等操作
        request = kwargs['request']
        path_f = kwargs['path_f']
        qpath_pool = kwargs['qpath_pool']
        path_pool = kwargs['path_pool']
        path = kwargs['path']
        # print('Q-PASS请求完成')
        self.net.request_fulfilled8 += 1
        self.net.qcast_throughput += request.attr['request_link']
        self.net.consum_qcast += request.attr['request_link'] * len(path)
        #  不管em执行结果如何，需要释放占用的内存资源
        if len(qpath_pool) != 0:
            for ql_name, ql_num in qpath_pool.items():
                ql = self.net.get_qchannel(ql_name)
                ql.mem_unused_qcast += ql_num
        # 进行内存资源视图的更新
        self.qpass_lsdbupdate(path=path, qpath_pool=qpath_pool)

    def em(self, request, path_f, d_li, typeis, scale, path_pool, pattern=0):
        link = request.attr['request_link']  # 请求所需长距离纠缠数量
        times = request.attr['request_times']  # 每个量子内存允许生成纠缠的次数
        fth = request.attr['fth']  # 远距离纠缠的保真度阈值
        mem_num = math.ceil(link / times)  # 每条链路量子内存的数量（单位，可能还有提纯辅助内存 即1+d_li[i]）---即每条链路一次性能够生成多少量子纠缠
        length = len(path_f)  # 路径的链路数量
        if pattern == 0:
            # 默认同一链路的量子内存对内保存的纠缠的保真度一致  都为 path_f中保存的每条链路设置的保真度qchannel.f
            tmpf = 1
            # f = 1
            for i in range(length):
                # 统计消耗纠缠数量
                ql_num = mem_num * (1 + d_li[i])
                if typeis == 'qpath':
                    self.net.consum_qpath_em += ql_num * request.attr['request_times']
                elif typeis == 'qleap':
                    self.net.consum_qleap_em += ql_num * request.attr['request_times']
                # f *= path_f[i]
                if d_li[i] == 0:
                    tmpf *= path_f[i]
                elif d_li[i] == 1:
                    tmpf *= self.calfgn(path_f[i], path_f[i])
                else:
                    tmpf1 = path_f[i]
                    for j in range(d_li[i]):
                        tmpf1 = self.calfgn(tmpf1, path_f[i])
                    tmpf *= tmpf1
            # if f < fth:
            #     print('false')
            if tmpf >= fth:
                return True
            else:
                print('false')
                return False
        if pattern == 1:
            # 此模式下先生成路径上的一份基本纠缠资源，然后重复实验times * mem_num * scale次，判断能否建立满足请求数量的长距离纠缠
            # 每条链路生成的纠缠都服从同一正态分布
            satisfied_link = 0
            # 初始化链路可提纯次数优先队列q
            q = PriorityQueue()
            # flist用来储存各链路生成的所有纠缠资源的保真度
            flist = []
            for m in range(length):
                flist.append([])
            for i in range(times):
                # 执行times轮
                for j in range(mem_num * scale):
                    # 每一轮有mem_num组
                    flag = True
                    for m in range(length):
                        if d_li[m] != 0:
                            q.put((d_li[m], str(m)))  # d_li[i]为剩余提纯次数，i为链路序号
                    # 统计消耗纠缠数量
                    if typeis == 'qpath':
                        self.net.consum_qpath_em += length
                    elif typeis == 'qleap':
                        self.net.consum_qleap_em += length
                    # 初始化一组不含提纯的链路纠缠保真度fl
                    fl = self.calculate_fidelity(path_f)
                    # 将纠缠保真度加到flist当中
                    for m in range(len(fl)):
                        flist[m].append(fl[m])
                    # print(self.calf(fl))
                    while self.calf(fl) < fth:
                        # 如果当前链路建立的长距离纠缠保真度不满足阈值则进行提纯
                        if not q.empty():
                            # 如果路径上还有链路可以进行提纯（按照剩余提纯次数进行提纯，优先队列的get方法返回次数少的链路序号）
                            a, b = q.get()  # a为剩余提纯次数，b为链路序号
                            a -= 1
                            if a > 0:
                                # 如果还有提纯次数则加入提纯队列
                                q.put((a, b))
                            # 将纠缠保真度加到flist当中
                            fnew = self.fidelity_make(mu=path_f[int(b)])
                            flist[int(b)].append(fnew)
                            # 对b链路的纠缠进行提纯
                            fl[int(b)] = self.calfgn(fl[int(b)], fnew)
                            # 统计消耗纠缠数量
                            if typeis == 'qpath':
                                self.net.consum_qpath_em += 1
                            elif typeis == 'qleap':
                                self.net.consum_qleap_em += 1
                        else:
                            # 路径上没有提纯链路了，当前轮数建立满足阈值的长距离纠缠失败
                            flag = False
                            break
                    if flag:
                        # 当前轮数建立长距离纠缠成功
                        # print('wancheng')
                        satisfied_link += 1
                if satisfied_link == link:
                    # 建立的满足阈值的长距离纠缠数量达到请求所需数目
                    break
            #  记录链路生成的纠缠的平均保真度avg_f以及与链路保真度的差距path_f[i] - avg_f
            for ql_name, i in path_pool.items():
                n1, n2 = self.net.get_qchannel(ql_name).node_list
                avg_f = self.cal_avg_f(flist[i])
                if typeis == 'qleap':
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['avg_f'].append(avg_f)
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['diff'].append(
                        round(path_f[i] - avg_f, 5))
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
                elif typeis == 'qpath':
                    self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['avg_f'].append(
                        avg_f)
                    self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['diff'].append(
                        round(path_f[i] - avg_f, 5))
                    self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
            if satisfied_link < link:
                print('建立了{}长距离纠缠,需求{},内存{},次数{}'.format(satisfied_link, link, mem_num * scale, times))
                return False
            else:
                return True
        if pattern == 2:
            # 此模式下先直接生成路径上能够产生的所有纠缠资源，然后根据这些纠缠资源去建立长距离纠缠，最后判断能否满足请求
            # 每条链路生成的纠缠都服从同一正态分布
            satisfied_link = 0
            # 初始化链路可提纯次数优先队列q
            q = PriorityQueue()
            # flist用来储存各链路生成的所有纠缠资源的保真度
            flist = []
            flag = False
            for i in range(length):
                tmp = []
                for j in range(mem_num * (1 + d_li[i]) * times * scale):
                    tmp.append(self.fidelity_make(mu=path_f[i]))
                flist.append(tmp)
            #  记录链路生成的纠缠的平均保真度avg_f以及与链路保真度的差距path_f[i] - avg_f
            for ql_name, i in path_pool.items():
                n1, n2 = self.net.get_qchannel(ql_name).node_list
                avg_f = self.cal_avg_f(flist[i])
                if typeis == 'qleap':
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['avg_f'].append(avg_f)
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['diff'].append(
                        round(path_f[i] - avg_f, 5))
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
                elif typeis == 'qpath':
                    self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['avg_f'].append(avg_f)
                    self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['diff'].append(
                        round(path_f[i] - avg_f, 5))
                    self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
            while True:
                flag1 = True
                tmp = []
                for i in range(length):
                    # 初始化提纯次数优先队列
                    if d_li[i] != 0:
                        q.put((d_li[i], str(i)))  # d_li[i]为剩余提纯次数，i为链路序号
                    # 获取一整条路径中的所有纠缠保真度到tmp队列中计算生成的长距离纠缠保真度
                    if len(flist[i]) != 0:
                        tmp.append(flist[i].pop())
                        # 统计消耗纠缠数量
                        if typeis == 'qpath':
                            self.net.consum_qpath_em += 1
                        elif typeis == 'qleap':
                            self.net.consum_qleap_em += 1
                    else:
                        # 所剩纠缠资源数不足以构成一整条完整路径
                        flag = True
                        break
                if flag:
                    # 剩余资源不足，退出
                    break
                while self.calf(tmp) < fth:
                    # 如果当前链路建立的长距离纠缠保真度不满足阈值，则按照优先队列q进行提纯
                    if not q.empty():
                        # 如果路径上还有链路可以进行提纯（按照剩余提纯次数进行提纯，优先队列的get方法返回次数少的链路序号）
                        a, b = q.get()  # a为剩余提纯次数，b为链路序号
                        a -= 1
                        if a > 0:
                            # 如果还有提纯次数则加入提纯队列
                            q.put((a, b))
                        # 对b链路的纠缠进行提纯
                        tmp[int(b)] = self.calfgn(tmp[int(b)], flist[int(b)].pop())
                        # 统计消耗纠缠数量
                        if typeis == 'qpath':
                            self.net.consum_qpath_em += 1
                        elif typeis == 'qleap':
                            self.net.consum_qleap_em += 1
                    else:
                        # 路径上没有提纯链路了，当前轮数建立满足阈值的长距离纠缠失败
                        flag1 = False
                        break
                if flag1:
                    # 当前轮数建立长距离纠缠成功
                    # print('wancheng')
                    satisfied_link += 1
                if satisfied_link == link:
                    # 建立的满足阈值的长距离纠缠数量达到请求所需数目
                    break
            if satisfied_link < link:
                print('建立了{}长距离纠缠,需求{},内存{},次数{}'.format(satisfied_link, link, mem_num, times))
                return False
            else:
                return True

    def cal_avg_f(self, fl):
        fsum = 0
        for i in range(len(fl)):
            fsum += fl[i]
        return round(fsum/len(fl), 5)

    def calculate_fidelity(self, mu_list):
        """
        计算每条链路的保真度
        """
        fl = []
        for mu in mu_list:
            fl.append(self.fidelity_make(mu=mu))
        return fl

    def calf(self, fl):
        """
        计算路径保真度
        输入：fl为路径上的链路纠缠保真度组成的数组
        输出：最终形成的长距离纠缠的保真度
        """
        f = 1
        for i in range(len(fl)):
            f *= fl[i]
        return f

    def fidelity_make(self, mu, sigma=0.12):
        """
        随机生成大于0.7的保真度数值，生成的数组服从mu为均值，sigma为方差的正态分布
        """
        while True:
            t = round(random.normalvariate(mu, sigma), 5)
            if 1 > t > 0.7:
                return t

    def calfgn(self, t1, t2):  # 提纯操作后保真度公式
        """
        若俩者中的较小者大于0.5，提纯后比俩者都大。
        若俩者中的较大者小于0.5，提纯后比俩者都小。
        当min(t1, t2)大于0.5时，提纯后的结果大于max(t1, t2)
        当max(t1, t2)小于0.5时，提纯后的结果小于min(t1, t2)
        """
        return t1*t2/(t1*t2+(1-t2)*(1-t1))

    def qpath_em(self, request):
        pattern = 0
        scale = random.randint(1, request.attr['request_times'])
        flag_qpath = False
        # 所用数据库lsdb不能与qleap一致 ！！！！！！！！！！！！！
        g = self.creatvtopo([self.net.get_node_list(), self.own.qnicpAPP.lsdb_dis_spt.links_to_graph1()])
        g_qpath = copy.deepcopy(g)
        a = []
        b = []
        q = PriorityQueue()  # 路径的优先级队列，根据路径的纠缠消耗数量成本进行排序，成本少的优先被弹出
        # 计算ftable
        Pud().calftable(g_qpath)
        # 删边
        Udtp().udtp(g_qpath, request.attr['fth'])
        # cost转为跳数
        hopg = Udtp().topocost(g_qpath)
        # 转为临接表
        tng = Udtp().topoljb(hopg)
        # 计算最小跳数
        minhop = len(Spfmc().heapdijkstra(copy.deepcopy(tng), self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))) - 1
        # # 提前将cost小于minhop的路径遍历
        # notfound = Spfmc().spfmc2(tng, self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name), minhop - 1)  # 长度为cost但无法到达目的节点的路径
        for cost in range(minhop, 16):  # 按cost搜索路径
            # print(cost)
            hopg = Udtp().topocost(g_qpath)
            ng = Udtp().topoljb(hopg)
            if len(Spfmc().heapdijkstra(copy.deepcopy(ng), self.dictnode.get(request.src.name),
                                        self.dictnode.get(request.dest.name))) == 0:
                break
            if cost <= len(g_qpath) - 1:
                #   用k最短路径算法找到k条路径
                pathset, a, b = Spfmc().costsearch(copy.deepcopy(ng), self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name), cost, a, b)
                # print(len(pathset))
                if len(pathset) >= 1:   # 找到了路径
                    for path in pathset:
                        if Udtp().ispathconnect(g_qpath, path):
                            # scost, tmpde = Pathf()._bfpathmincost(g, path, request.attr['fth'])  # 暴力提纯
                            scost, tmpde = Pathf()._mostup(g_qpath, path, request.attr['fth'])    # 提纯最大化
                            if scost >= 0:
                                # 当前路径可以满足保真度需求，添加到优先队列中
                                q.put((scost, [path, tmpde]))
                            # if tmpde != []:
                            #     q.put((scost, [path, tmpde]))
            else:
                break
            if q.qsize() >= 3:
                # 设置路径数量上限，超过数量就停止找路
                break
        # print(q.qsize())
        if q.empty():
            print('qpath未找到路')
        while not q.empty():
            _, pl = q.get()
            if pl[0]: #确保有路径
                # 确保路径源节点与目的节点与请求一致
                if pl[0][0] == self.dictnode.get(request.src.name) and pl[0][-1] == self.dictnode.get(request.dest.name):
                    li = pl[0]
                    d_li = pl[1]
                    if d_li == []:
                        d_li = [0] * (len(li) - 1)
                    qpath_pool = {}
                    path_pool = {}
                    path_f = []  # 所选路径每条链路的纠缠保真度
                    flag_qpath = True
                    # 1. ---------占用内存资源-------------
                    for i in range(len(li) - 1):
                        ql = self.net.nodes[li[i]].get_qchannel(self.net.nodes[li[i + 1]])
                        ql_name = ql.name
                        path_f.append(ql.f)
                        # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                        # 计算需要为请求分配的量子内存对数量ql_num
                        ql_num = math.ceil(request.attr['request_link'] / request.attr['request_times']) * (1 + d_li[i])
                        if pattern == 1:
                            ql_num *= scale
                            # ql_num = math.ceil(ql_num * get_rand(1.0, request.attr['request_times']))
                        # ql = self.net.get_qchannel(ql_name)
                        # 如果链路上的量子内存对资源足够分配，则进行资源的占用扣减
                        if ql.mem_unused_qpath >= ql_num:
                            ql.mem_unused_qpath -= ql_num
                            qpath_pool[ql_name] = ql_num
                            path_pool[ql_name] = i
                        else:
                            flag_qpath = False
                            # print('qpath_em内存不足')
                            break
                    if flag_qpath:
                        # 所选路径的量子内存对充足，足够被分配
                        request.attr['path_qpath_em'].append(li)
                        request.attr['path_qpath_em'].append(d_li)
                        # -------------------------1.进行内存资源视图的更新------------------------------
                        self.qpath_em_lsdbupdate(li=li, qpath_pool=qpath_pool)
                        # -------------------------2.执行em模块，运用分配给请求的内存进行远距离纠缠的生成操作------------------
                        # 注册em模块执行结束事件：执行em模块过程，根据执行结果去记录请求的完成情况，并释放占用的内存资源
                        # em模块执行时间0.5-2.5s之间波动
                        t = self._simulator.tc + Time(sec=round(get_rand(0.5, 2.5), 3))
                        if t >= self._simulator.te:
                            print('任务超出时间')
                        event = func_to_event(t, self.qpath_em_finish, by=self, request=request, path_f=path_f,
                                              d_li=d_li, qpath_pool=qpath_pool, li=li, pattern=pattern, scale=scale, path_pool=path_pool)
                        self._simulator.add_event(event)
                        break
                    else:
                    # 2.------------释放内存资源-----------------
                        request.attr['path_qpath_em'].append(li)
                        request.attr['path_qpath_em'].append(d_li)
                        if len(qpath_pool) != 0:
                            for ql_name, ql_num in qpath_pool.items():
                                ql = self.net.get_qchannel(ql_name)
                                ql.mem_unused_qpath += ql_num

    def qpath_em_lsdbupdate(self, li, qpath_pool):
        # 修改本地lsdb资源信息
        for ql_name, ql_num in qpath_pool.items():
            n1, n2 = self.net.get_qchannel(ql_name).node_list
            # self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
            self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['link_state'][
                'capacity'] = self.net.get_qchannel(ql_name).mem_unused_qpath
            self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
        # 修改其他节点的lsdb资源信息
        for i in range(len(li)):
            if i == 0:
                continue
            elif i == len(li) - 1:
                n_pre = self.net.nodes[li[i - 1]]
                n = self.net.nodes[li[i]]
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qpath
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
            else:
                n_pre = self.net.nodes[li[i - 1]]
                n = self.net.nodes[li[i]]
                n_pos = self.net.nodes[li[i + 1]]
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qpath
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                # ql_num = request.attr['request_link'] * (1 + d_li[i])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pos).mem_unused_qpath
                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pos.name, n.name)]['ver'] += 1

    def qpath_em_finish(self, *args, **kwargs):
        # 执行em模块进行纠缠资源的产生、提纯等操作
        request = kwargs['request']
        path_f = kwargs['path_f']
        d_li = kwargs['d_li']
        qpath_pool = kwargs['qpath_pool']
        path_pool = kwargs['path_pool']
        li = kwargs['li']
        if self.em(request, path_f, d_li, typeis='qpath', pattern=kwargs['pattern'], scale=kwargs['scale'], path_pool=path_pool):
            self.net.request_fulfilled6 += 1
            self.net.qpath_em_throughput += request.attr['request_link']
            # 请求处理成功,更新网络中的资源，消耗资源的节点更新其掌握的资源信息
            request.attr['fulfilled_qpath_em'] = True
        #  不管em执行结果如何，需要释放占用的内存资源
        if len(qpath_pool) != 0:
            for ql_name, ql_num in qpath_pool.items():
                ql = self.net.get_qchannel(ql_name)
                ql.mem_unused_qpath += ql_num
                # self.net.consum_qpath_em += ql_num * request.attr['request_times']
        # 进行内存资源视图的更新
        self.qpath_em_lsdbupdate(li=li, qpath_pool=qpath_pool)

    def qleap_em(self, request):
        pattern = 0
        scale = random.randint(1, request.attr['request_times'])
        flag_qleap = True
        g = self.creatvtopo([self.net.get_node_list(), self.own.qnicpAPP.lsdb_dis.links_to_graph1()])
        g_qleap = copy.deepcopy(g)
        # 计算ftable
        Pud().calftable(g_qleap)
        # 删边
        Udtp().udtp(g_qleap, request.attr['fth'])
        # print(request.attr['fth'])
        # 拓扑转换为邻接表
        ng = Udtp().topoljbf(g_qleap)
        # print(self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))
        li = self.heapdijkstra(ng, self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))
        if len(li) <= 1:  # 判断是否找到一条路
            # 未找到路，请求处理失败，返回
            print('qleap_em未找到路')
            flag_qleap = False
        else:
            # 计算fave
            fave = Pud().calfthave(request.attr['fth'], len(li) - 1)
            # 提纯决定
            if Pathf().pathf(g_qleap, li) < request.attr['fth']:
                # 返回每条边的提纯次数d_li
                d_li = Pud().calpud(g_qleap, li, fave)
            else:
                d_li = [0] * (len(li) - 1)
            qleap_pool = {}
            path_pool = {}
            path_f = []  #所选路径每条链路的纠缠保真度
            # 1. ---------占用内存资源-------------
            for i in range(len(li) - 1):
                ql = self.net.nodes[li[i]].get_qchannel(self.net.nodes[li[i + 1]])
                ql_name = ql.name
                path_f.append(ql.f)
                # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                # 计算需要为请求分配的量子内存对数量ql_num
                ql_num = math.ceil(request.attr['request_link'] / request.attr['request_times']) * (1 + d_li[i])
                if pattern == 1:
                    ql_num *= scale
                    # ql_num = math.ceil(ql_num * get_rand(1.0, request.attr['request_times']))
                # 如果链路上的量子内存对资源足够分配，则进行资源的占用扣减
                if ql.mem_unused_qleap >= ql_num:
                    ql.mem_unused_qleap -= ql_num
                    qleap_pool[ql_name] = ql_num
                    path_pool[ql_name] = i
                else:
                    flag_qleap = False
                    # print('qleap_em内存不足')
                    break
            if flag_qleap:
                # 所选路径上的所有量子内存对分配成功
                request.attr['path_qleap_em'].append(li)
                # -------------------------1.进行内存资源视图的更新------------------------------
                self.qleap_em_lsdbupdate(li=li, qleap_pool=qleap_pool)
                # -------------------------2.执行em模块，运用分配给请求的内存进行远距离纠缠的生成操作------------------
                # 注册em模块执行结束事件：执行em模块过程，根据执行结果去记录请求的完成情况，并释放占用的内存资源
                # em模块执行时间0.5-2.5s之间波动
                t = self._simulator.tc + Time(sec=round(get_rand(0.5, 2.5), 3))
                if t >= self._simulator.te:
                    print('任务超出时间')
                event = func_to_event(t, self.qleap_em_finish, by=self, request=request, path_f=path_f, d_li=d_li,
                                      qleap_pool=qleap_pool, li=li, pattern=pattern, scale=scale, path_pool=path_pool)
                self._simulator.add_event(event)
            else:
            # 2.------------释放内存资源-----------------
                request.attr['path_qleap_em'].append(li)
                request.attr['path_qleap_em'].append(d_li)
                if len(qleap_pool) != 0:
                    for ql_name, ql_num in qleap_pool.items():
                        ql = self.net.get_qchannel(ql_name)
                        ql.mem_unused_qleap += ql_num

    def qleap_em_lsdbupdate(self, li, qleap_pool):
        # 修改本地lsdb资源信息
        for ql_name, ql_num in qleap_pool.items():
            n1, n2 = self.net.get_qchannel(ql_name).node_list
            # self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
            self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state'][
                'capacity'] = self.net.get_qchannel(ql_name).mem_unused_qleap
            self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
        # 修改其他节点的lsdb资源信息
        for i in range(len(li)):
            if i == 0:
                continue
            elif i == len(li) - 1:
                n_pre = self.net.nodes[li[i - 1]]
                n = self.net.nodes[li[i]]
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qleap
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
            else:
                n_pre = self.net.nodes[li[i - 1]]
                n = self.net.nodes[li[i]]
                n_pos = self.net.nodes[li[i + 1]]
                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pre).mem_unused_qleap
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                # ql_num = request.attr['request_link'] * (1 + d_li[i])
                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state']['num'] -= ql_num
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                    'capacity'] = n.get_qchannel(n_pos).mem_unused_qleap
                n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['ver'] += 1

    def qleap_em_finish(self, *args, **kwargs):
        # 执行em模块进行纠缠资源的产生、提纯等操作
        request = kwargs['request']
        path_f = kwargs['path_f']
        d_li = kwargs['d_li']
        qleap_pool = kwargs['qleap_pool']
        path_pool = kwargs['path_pool']
        li = kwargs['li']
        if self.em(request, path_f, d_li, typeis='qleap', pattern=kwargs['pattern'], scale=kwargs['scale'], path_pool=path_pool):
            self.net.request_fulfilled5 += 1
            self.net.qleap_em_throughput += request.attr['request_link']
            # 请求处理成功,更新网络中的资源，消耗资源的节点更新其掌握的资源信息
            request.attr['fulfilled_qleap_em'] = True
        #  不管em执行结果如何，需要释放占用的内存资源
        if len(qleap_pool) != 0:
            for ql_name, ql_num in qleap_pool.items():
                ql = self.net.get_qchannel(ql_name)
                ql.mem_unused_qleap += ql_num
                # self.net.consum_qleap_em += ql_num * request.attr['request_times']
        # 进行内存资源视图的更新
        self.qleap_em_lsdbupdate(li=li, qleap_pool=qleap_pool)

    def qpath(self, request):
        flag_qpath = False
        # 所用数据库lsdb不能与qleap一致 ！！！！！！！！！！！！！
        g = self.creatvtopo([self.net.get_node_list(), self.own.qnicpAPP.lsdb_dis_spt.links_to_graph()])
        g_qpath = copy.deepcopy(g)
        a = []
        b = []
        q = PriorityQueue()  # 路径的优先级队列，根据路径的纠缠消耗数量成本进行排序，成本少的优先被弹出
        # 计算ftable
        Pud().calftable(g_qpath)
        # 删边
        Udtp().udtp(g_qpath, request.attr['fth'])
        # cost转为跳数
        hopg = Udtp().topocost(g_qpath)
        # 转为临接表
        tng = Udtp().topoljb(hopg)
        # 计算最小跳数
        minhop = len(Spfmc().heapdijkstra(copy.deepcopy(tng), self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))) - 1
        # # 提前将cost小于minhop的路径遍历
        # notfound = Spfmc().spfmc2(tng, self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name), minhop - 1)  # 长度为cost但无法到达目的节点的路径
        for cost in range(minhop, sys.maxsize):  # 按cost搜索路径
            # print(cost)
            hopg = Udtp().topocost(g_qpath)
            ng = Udtp().topoljb(hopg)
            if len(Spfmc().heapdijkstra(copy.deepcopy(ng), self.dictnode.get(request.src.name),
                                        self.dictnode.get(request.dest.name))) == 0:
                break
            if cost <= len(g_qpath) - 1:
                #   用k最短路径算法找到k条路径
                pathset, a, b = Spfmc().costsearch(copy.deepcopy(ng), self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name), cost, a, b)
                # print(len(pathset))
                if len(pathset) >= 1:   # 找到了路径
                    for path in pathset:
                        if Udtp().ispathconnect(g_qpath, path):
                            # scost, tmpde = Pathf()._bfpathmincost(g, path, request.attr['fth'])  # 暴力提纯
                            scost, tmpde = Pathf()._mostup(g_qpath, path, request.attr['fth'])    # 提纯最大化
                            if scost >=0 :
                                # 当前路径可以满足保真度需求，添加到优先队列中
                                q.put((scost, [path, tmpde]))
                            # if tmpde != []:
                            #     q.put((scost, [path, tmpde]))
            else:
                break
            if q.qsize() >= 3:
                # 设置路径数量上限，超过数量就停止找路
                break
        # print(q.qsize())
        while not q.empty():
            _, pl = q.get()
            if pl[0]: #确保有路径
                # 确保路径源节点与目的节点与请求一致
                if pl[0][0] == self.dictnode.get(request.src.name) and pl[0][-1] == self.dictnode.get(request.dest.name):
                    li = pl[0]
                    d_li = pl[1]
                    if d_li == []:
                        d_li = [0] * (len(li) - 1)
                    qpath_pool = {}
                    flag_qpath = True
                    # 消耗纠缠资源
                    for i in range(len(li) - 1):
                        ql = self.net.nodes[li[i]].get_qchannel(self.net.nodes[li[i + 1]])
                        ql_name = ql.name
                        # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                        ql_num = request.attr['request_link'] * (1 + d_li[i])
                        # ql = self.net.get_qchannel(ql_name)
                        if ql.c_qpath >= ql_num:
                            ql.c_qpath -= ql_num
                            qpath_pool[ql_name] = ql_num
                        else:
                            flag_qpath = False
                            break
                    if flag_qpath:
                        self.net.request_fulfilled3 += 1
                        # 请求处理成功,更新网络中的资源，消耗资源的节点更新其掌握的资源信息
                        request.attr['fulfilled_qpath_qnicp'] = True
                        request.attr['path_qpath_qnicp'].append(li)
                        request.attr['path_qpath_qnicp'].append(d_li)
                        # 修改本地lsdb资源信息
                        for ql_name, ql_num in qpath_pool.items():
                            n1, n2 = self.net.get_qchannel(ql_name).node_list
                            # self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
                            self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['link_state'][
                                'num'] = self.net.get_qchannel(ql_name).c_qpath
                            self.own.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
                        # 修改其他节点的lsdb资源信息
                        for i in range(len(li)):
                            if i == 0:
                                continue
                            elif i == len(li) - 1:
                                n_pre = self.net.nodes[li[i - 1]]
                                n = self.net.nodes[li[i]]
                                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] = n.get_qchannel(n_pre).c_qpath
                                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                            else:
                                n_pre = self.net.nodes[li[i - 1]]
                                n = self.net.nodes[li[i]]
                                n_pos = self.net.nodes[li[i + 1]]
                                # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] = n.get_qchannel(n_pre).c_qpath
                                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                                # ql_num = request.attr['request_link'] * (1 + d_li[i])
                                # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state']['num'] -= ql_num
                                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                                    'num'] = n.get_qchannel(n_pos).c_qpath
                                n.qnicpAPP.lsdb_dis_spt.links[self.get_edge_key(n_pos.name, n.name)]['ver'] += 1
                        break
                    else:
                        # 请求处理失败，返还分配资源
                        request.attr['path_qpath_qnicp'].append(li)
                        request.attr['path_qpath_qnicp'].append(d_li)
                        if len(qpath_pool) != 0:
                            for ql_name, ql_num in qpath_pool.items():
                                ql = self.net.get_qchannel(ql_name)
                                ql.c_qpath += ql_num

    def qpath_without_qnicp(self, request):
        flag_qpath = False
        self.g_update1()
        g_qpath = copy.deepcopy(self.g1)
        a = []
        b = []
        q = PriorityQueue()  # 路径的优先级队列，根据路径的纠缠消耗数量成本进行排序，成本少的优先被弹出
        # 计算ftable
        Pud().calftable(g_qpath)
        # 删边
        Udtp().udtp(g_qpath, request.attr['fth'])
        # cost转为跳数
        hopg = Udtp().topocost(g_qpath)
        # 转为临接表
        tng = Udtp().topoljb(hopg)
        # 计算最小跳数
        minhop = len(Spfmc().heapdijkstra(copy.deepcopy(tng), self.dictnode.get(request.src.name),
                                          self.dictnode.get(request.dest.name))) - 1
        # # 提前将cost小于minhop的路径遍历
        # notfound = Spfmc().spfmc2(tng, self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name), minhop - 1)  # 长度为cost但无法到达目的节点的路径
        for cost in range(minhop, sys.maxsize):  # 按cost搜索路径
            # print(cost)
            hopg = Udtp().topocost(g_qpath)
            ng = Udtp().topoljb(hopg)
            if len(Spfmc().heapdijkstra(copy.deepcopy(ng), self.dictnode.get(request.src.name),
                                        self.dictnode.get(request.dest.name))) == 0:
                break
            if cost <= len(g_qpath) - 1:
                #   用k最短路径算法找到k条路径
                pathset, a, b = Spfmc().costsearch(copy.deepcopy(ng), self.dictnode.get(request.src.name),
                                                   self.dictnode.get(request.dest.name), cost, a, b)
                # print(len(pathset))
                if len(pathset) >= 1:  # 找到了路径
                    for path in pathset:
                        if Udtp().ispathconnect(g_qpath, path):
                            # scost, tmpde = Pathf()._bfpathmincost(g, path, request.attr['fth'])  # 暴力提纯
                            scost, tmpde = Pathf()._mostup(g_qpath, path, request.attr['fth'])  # 提纯最大化
                            if scost >= 0:
                                # 当前路径可以满足保真度需求，添加到优先队列中
                                q.put((scost, [path, tmpde]))
                            # if tmpde != []:
                            #     q.put((scost, [path, tmpde]))
            else:
                break
            if q.qsize() >= 3:
                # 设置路径数量上限，超过数量就停止找路
                break
        # print(q.qsize())
        # while not q.empty():
        if not q.empty():
            _, pl = q.get()
            if pl[0]: #确保有路径
                # 确保路径源节点与目的节点与请求一致
                if pl[0][0] == self.dictnode.get(request.src.name) and pl[0][-1] == self.dictnode.get(request.dest.name):
                    li = pl[0]
                    d_li = pl[1]
                    if d_li == []:
                        d_li = [0] * (len(li) - 1)
                    qpath_pool = {}
                    flag_qpath = True
                    # 消耗纠缠资源
                    for i in range(len(li) - 1):
                        ql = self.net.nodes[li[i]].get_qchannel(self.net.nodes[li[i + 1]])
                        ql_name = ql.name
                        # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                        ql_num = request.attr['request_link'] * (1 + d_li[i])
                        # ql = self.net.get_qchannel(ql_name)
                        if ql.c_qpath_without_qnicp >= ql_num:
                            ql.c_qpath_without_qnicp -= ql_num
                            qpath_pool[ql_name] = ql_num
                        else:
                            flag_qpath = False
                            break
                    if flag_qpath:
                        self.net.request_fulfilled4 += 1
                        self.net.qpath_throughput += request.attr['request_link']
                        # 请求处理成功,更新网络中的资源，消耗资源的节点更新其掌握的资源信息
                        request.attr['fulfilled_qpath'] = True
                        request.attr['path_qpath'].append(li)
                        request.attr['path_qpath'].append(d_li)
                        # 修改本地资源信息
                        for ql_name, ql_num in qpath_pool.items():
                            n1, n2 = self.net.get_qchannel(ql_name).node_list
                            self.edges1[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
                            self.g_update1()
                        # 修改其他节点的资源信息
                        for i in range(len(li)):
                            if i == 0:
                                continue
                            elif i == len(li) - 1:
                                n_pre = self.net.nodes[li[i - 1]]
                                n = self.net.nodes[li[i]]
                                ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                                n.request_createAPP_jiuchan.edges1[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                                n.request_createAPP_jiuchan.g_update1()
                            else:
                                n_pre = self.net.nodes[li[i - 1]]
                                n = self.net.nodes[li[i]]
                                n_pos = self.net.nodes[li[i + 1]]
                                ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                                n.request_createAPP_jiuchan.edges1[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                                ql_num = request.attr['request_link'] * (1 + d_li[i])
                                n.request_createAPP_jiuchan.edges1[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                                n.request_createAPP_jiuchan.g_update1()
                        # break
                    else:
                        # 请求处理失败，返还分配资源
                        request.attr['path_qpath'].append(li)
                        request.attr['path_qpath'].append(d_li)
                        if len(qpath_pool) != 0:
                            for ql_name, ql_num in qpath_pool.items():
                                ql = self.net.get_qchannel(ql_name)
                                ql.c_qpath_without_qnicp += ql_num

    def qleap(self, request):
        flag_qleap = True
        g = self.creatvtopo([self.net.get_node_list(), self.own.qnicpAPP.lsdb_dis.links_to_graph()])
        g_qleap = copy.deepcopy(g)
        # 计算ftable
        Pud().calftable(g_qleap)
        # 删边
        Udtp().udtp(g_qleap, request.attr['fth'])
        # print(request.attr['fth'])
        # 拓扑转换为邻接表
        ng = Udtp().topoljbf(g_qleap)
        # print(self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))
        li = self.heapdijkstra(ng, self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))
        if len(li) <= 1:  # 判断是否找到一条路
            # 未找到路，请求处理失败，返回
            flag_qleap = False
        else:
            # 计算fave
            fave = Pud().calfthave(request.attr['fth'], len(li) - 1)
            # 提纯决定
            if Pathf().pathf(g_qleap, li) < request.attr['fth']:
                # 返回每条边的提纯次数d_li
                d_li = Pud().calpud(g_qleap, li, fave)
            else:
                d_li = [0] * (len(li) - 1)
            qleap_pool = {}
            # 消耗纠缠资源
            for i in range(len(li) - 1):
                ql = self.net.nodes[li[i]].get_qchannel(self.net.nodes[li[i + 1]])
                ql_name = ql.name
                # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                ql_num = request.attr['request_link'] * (1 + d_li[i])
                # ql = self.net.get_qchannel(ql_name)
                if ql.c_qleap >= ql_num:
                    ql.c_qleap -= ql_num
                    qleap_pool[ql_name] = ql_num
                else:
                    flag_qleap = False
                    break
            if flag_qleap:
                self.net.request_fulfilled2 += 1
                # 请求处理成功,更新网络中的资源，消耗资源的节点更新其掌握的资源信息
                request.attr['fulfilled_qncip'] = True
                request.attr['path_qnicp'].append(li)
                request.attr['path_qnicp'].append(d_li)
                # 修改本地lsdb资源信息
                for ql_name, ql_num in qleap_pool.items():
                    n1, n2 = self.net.get_qchannel(ql_name).node_list
                    # self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] = self.net.get_qchannel(ql_name).c_qleap
                    self.own.qnicpAPP.lsdb_dis.links[self.get_edge_key(n1.name, n2.name)]['ver'] += 1
                # 修改其他节点的lsdb资源信息
                for i in range(len(li)):
                    if i == 0:
                        continue
                    elif i == len(li) - 1:
                        n_pre = self.net.nodes[li[i - 1]]
                        n = self.net.nodes[li[i]]
                        # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                        # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                        n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] = n.get_qchannel(n_pre).c_qleap
                        n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                    else:
                        n_pre = self.net.nodes[li[i - 1]]
                        n = self.net.nodes[li[i]]
                        n_pos = self.net.nodes[li[i + 1]]
                        # ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                        # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                        n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                            'num'] = n.get_qchannel(n_pre).c_qleap
                        n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pre.name, n.name)]['ver'] += 1
                        # ql_num = request.attr['request_link'] * (1 + d_li[i])
                        # n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state']['num'] -= ql_num
                        n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                            'num'] = n.get_qchannel(n_pos).c_qleap
                        n.qnicpAPP.lsdb_dis.links[self.get_edge_key(n_pos.name, n.name)]['ver'] += 1
            else:
                # 请求处理失败，返还分配资源
                request.attr['path_qnicp'].append(li)
                request.attr['path_qnicp'].append(d_li)
                if len(qleap_pool) != 0:
                    for ql_name, ql_num in qleap_pool.items():
                        ql = self.net.get_qchannel(ql_name)
                        ql.c_qleap += ql_num

    def qleap_without_qnicp(self, request):
        flag_qleap = True
        self.g_update()
        g_qleap = copy.deepcopy(self.g)
        # 计算ftable
        Pud().calftable(g_qleap)
        # 删边
        Udtp().udtp(g_qleap, request.attr['fth'])
        # print(request.attr['fth'])
        # 拓扑转换为邻接表
        ng = Udtp().topoljbf(g_qleap)
        # print(self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))
        li = self.heapdijkstra(ng, self.dictnode.get(request.src.name), self.dictnode.get(request.dest.name))
        if len(li) <= 1:  # 判断是否找到一条路
            # 未找到路，请求处理失败，返回
            self.g_update()
            flag_qleap = False
        else:
            # 计算fave
            fave = Pud().calfthave(request.attr['fth'], len(li) - 1)
            # 提纯决定
            if Pathf().pathf(g_qleap, li) < request.attr['fth']:
                # 返回每条边的提纯次数d_li
                d_li = Pud().calpud(g_qleap, li, fave)
            else:
                d_li = [0] * (len(li) - 1)

            qleap_pool = {}
            # 消耗纠缠资源
            for i in range(len(li) - 1):
                ql = self.net.nodes[li[i]].get_qchannel(self.net.nodes[li[i+1]])
                ql_name = ql.name
                # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                ql_num = request.attr['request_link'] * (1 + d_li[i])
                # ql = self.net.get_qchannel(ql_name)
                if ql.c_qleap_without_qnicp >= ql_num:
                    ql.c_qleap_without_qnicp -= ql_num
                    qleap_pool[ql_name] = ql_num
                else:
                    flag_qleap = False
                    break
            if flag_qleap:
                self.net.request_fulfilled1 += 1
                self.net.qleap_throughput += request.attr['request_link']
                # 请求处理成功,更新网络中的资源，消耗资源的节点更新其掌握的资源信息
                request.attr['fulfilled'] = True
                request.attr['path'].append(li)
                request.attr['path'].append(d_li)
                # 修改本地资源信息
                for ql_name, ql_num in qleap_pool.items():
                    n1, n2 = self.net.get_qchannel(ql_name).node_list
                    self.edges[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
                    self.g_update()
                # 修改其他节点的资源信息
                for i in range(len(li)):
                    if i == 0:
                        continue
                    elif i == len(li) - 1:
                        n_pre = self.net.nodes[li[i - 1]]
                        n = self.net.nodes[li[i]]
                        ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                        n.request_createAPP_jiuchan.edges[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                        n.request_createAPP_jiuchan.g_update()
                    else:
                        n_pre = self.net.nodes[li[i-1]]
                        n = self.net.nodes[li[i]]
                        n_pos = self.net.nodes[li[i+1]]
                        ql_num = request.attr['request_link'] * (1 + d_li[i - 1])
                        n.request_createAPP_jiuchan.edges[self.get_edge_key(n_pre.name, n.name)]['link_state']['num'] -= ql_num
                        ql_num = request.attr['request_link'] * (1 + d_li[i])
                        n.request_createAPP_jiuchan.edges[self.get_edge_key(n_pos.name, n.name)]['link_state']['num'] -= ql_num
                        n.request_createAPP_jiuchan.g_update()
            else:
                self.g_update()
                # 请求处理失败，返还分配资源
                request.attr['path'].append(li)
                request.attr['path'].append(d_li)
                if len(qleap_pool) != 0:
                    for ql_name, ql_num in qleap_pool.items():
                        ql = self.net.get_qchannel(ql_name)
                        ql.c_qleap_without_qnicp += ql_num

    def qpass_without_qnicp(self, request):
        # 所用数据库lsdb不能与qcast一致 ！！！！！！！！！！！！！
        G = self.net.G.copy()
        candidate_paths_cr = self.net.candidate_paths_cr.copy()
        edges = self.links_to_edges1()
        for key1, key2, width in edges:
            edge_key = tuple(sorted([key1, key2]))
            G.edges[edge_key[0], edge_key[1]]['width'] = width
        # 请求目的地址
        dest = request.dest.name
        # 请求纠缠需求数
        num = request.attr['request_link']
        # 请求允许纠缠生成次数
        times = request.attr['request_times']

        # Q-PASS算法找主要路径和恢复路径
        sd_requests = [[self.own.name, dest]]
        # 使用cr度量调用P2算法
        selected_paths, resource_usage, priority_queue, recovery_queue = self.q_pass_p2(candidate_paths_cr, sd_requests, G, metric='CR', max_paths=10)
        # 处理恢复路径队列
        reserved_recovery_paths = self.process_recovery_queue(recovery_queue, resource_usage, G, metric='CR')

        # 根据选取的主路径和恢复路径进行量子资源分配占用
        if len(selected_paths) == 0:
            # print('Q-PASS_without_qnicp没有找到路')
            return
        else:
            # 按照主路径各路径的链路瓶颈进行排序
            selected_paths.sort(key=lambda x: x[3]['BotCap'], reverse=True)
            # 优先对瓶颈更大的路径进行资源分配
            for s, d, path, metrics in selected_paths:
                # 确保路径源节点与目的节点与请求一致
                if path[0] == request.src.name and path[-1] == request.dest.name:
                    qpass_pool = {}
                    path_pool = {}
                    path_f = []  # 所选路径每条链路的纠缠保真度
                    flag_qpass = True
                    tf = 1
                    ql_num = 0
                    # 1. ---------消耗纠缠资源-------------
                    for i in range(len(path) - 1):
                        ql = self.net.get_node(path[i]).get_qchannel(self.net.get_node(path[i + 1]))
                        ql_name = ql.name
                        path_f.append(ql.f)
                        tf *= ql.f
                        # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                        # 计算需要为请求分配的量子内存对数量ql_num
                        # ql_num = math.ceil(request.attr['request_link'] / request.attr['request_times'])
                        ql_num = request.attr['request_link']
                        # ql_num = math.ceil(ql_num * get_rand(1.0, request.attr['request_times']))
                        # ql = self.net.get_qchannel(ql_name)
                        # 如果链路上的量子内存对资源足够分配，则进行资源的占用扣减
                        if ql.c_qpass >= ql_num:
                            ql.c_qpass -= ql_num
                            qpass_pool[ql_name] = ql_num
                            path_pool[ql_name] = i
                        else:
                            flag_qpass = False
                            # print('qpass_without_qnicp内存不足')
                            break
                    # if tf < request.attr['fth']:
                    #     # print('路径保真度不够')
                    #     if len(qpath_pool) != 0:
                    #         for ql_name, ql_num in qpath_pool.items():
                    #             ql = self.net.get_qchannel(ql_name)
                    #             ql.mem_unused_qpass += ql_num
                    #     continue
                    if flag_qpass:
                        # -------------------------进行纠缠资源视图的更新------------------------------
                        self.net.request_fulfilled9 += 1
                        self.net.qpass_without_qnicp_throughput += request.attr['request_link']
                        # 修改本地资源信息
                        for ql_name, ql_num in qpass_pool.items():
                            n1, n2 = self.net.get_qchannel(ql_name).node_list
                            self.edges2[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
                        # 修改其他节点的资源信息
                        for i in range(len(path)):
                            if i == 0:
                                continue
                            elif i == len(path) - 1:
                                n_pre = self.net.get_node(path[i - 1])
                                n = self.net.get_node(path[i])
                                n.request_createAPP_jiuchan.edges2[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                            else:
                                n_pre = self.net.get_node(path[i - 1])
                                n = self.net.get_node(path[i])
                                n_pos = self.net.get_node(path[i + 1])
                                n.request_createAPP_jiuchan.edges2[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                                n.request_createAPP_jiuchan.edges2[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                        break
                    else:
                    # 2.------------撤回消耗纠缠资源-----------------
                        if len(qpass_pool) != 0:
                            for ql_name, ql_num in qpass_pool.items():
                                ql = self.net.get_qchannel(ql_name)
                                ql.c_qpass += ql_num

    def qcast_without_qnicp(self, request):
        # 所用数据库lsdb不能与qcast一致 ！！！！！！！！！！！！！
        G = self.net.G.copy()
        edges = self.links_to_edges2()
        for key1, key2, width in edges:
            edge_key = tuple(sorted([key1, key2]))
            G.edges[edge_key[0], edge_key[1]]['width'] = width
        # 请求目的地址
        dest = request.dest.name
        # 请求纠缠需求数
        num = request.attr['request_link']
        # 请求允许纠缠生成次数
        times = request.attr['request_times']

        # Q-PASS算法找主要路径和恢复路径
        sd_requests = [[self.own.name, dest]]
        selected_paths, resource_usage, G_res = self.q_cast_p2_greedy_path_selection(G, sd_requests)
        # 根据选取的主路径和恢复路径进行量子资源分配占用
        if len(selected_paths) == 0:
            # print('Q-CAST_without_qnicp没有找到路')
            return
        else:
            # 按照主路径各路径的链路瓶颈进行排序
            selected_paths.sort(key=lambda x: x[4], reverse=True)
            # 优先对瓶颈更大的路径进行资源分配
            for s, d, path, width, ext in selected_paths:
                # 确保路径源节点与目的节点与请求一致
                if path[0] == request.src.name and path[-1] == request.dest.name:
                    qcast_pool = {}
                    path_pool = {}
                    path_f = []  # 所选路径每条链路的纠缠保真度
                    flag_qcast = True
                    tf = 1
                    ql_num = 0
                    # 1. ---------占用内存资源-------------
                    for i in range(len(path) - 1):
                        ql = self.net.get_node(path[i]).get_qchannel(self.net.get_node(path[i + 1]))
                        ql_name = ql.name
                        path_f.append(ql.f)
                        tf *= ql.f
                        # ql_name = 'l{},{}'.format(li[i]+1, li[i+1]+1)
                        # 计算需要为请求分配的量子内存对数量ql_num
                        # ql_num = math.ceil(request.attr['request_link'] / request.attr['request_times'])
                        ql_num = request.attr['request_link']
                        # ql_num = math.ceil(ql_num * get_rand(1.0, request.attr['request_times']))
                        # ql = self.net.get_qchannel(ql_name)
                        # 如果链路上的量子内存对资源足够分配，则进行资源的占用扣减
                        if ql.c_qcast >= ql_num:
                            ql.c_qcast -= ql_num
                            qcast_pool[ql_name] = ql_num
                            path_pool[ql_name] = i
                        else:
                            flag_qcast = False
                            # print('qcast_without_qnicp内存不足')
                            break
                    # if tf < request.attr['fth']:
                    #     # print('路径保真度不够')
                    #     if len(qpath_pool) != 0:
                    #         for ql_name, ql_num in qpath_pool.items():
                    #             ql = self.net.get_qchannel(ql_name)
                    #             ql.mem_unused_qcast += ql_num
                    #     continue
                    if flag_qcast:
                        # -------------------------进行纠缠资源视图的更新------------------------------
                        self.net.request_fulfilled10 += 1
                        self.net.qcast_without_qnicp_throughput += request.attr['request_link']
                        # 修改本地资源信息
                        for ql_name, ql_num in qcast_pool.items():
                            n1, n2 = self.net.get_qchannel(ql_name).node_list
                            self.edges3[self.get_edge_key(n1.name, n2.name)]['link_state']['num'] -= ql_num
                        # 修改其他节点的资源信息
                        for i in range(len(path)):
                            if i == 0:
                                continue
                            elif i == len(path) - 1:
                                n_pre = self.net.get_node(path[i - 1])
                                n = self.net.get_node(path[i])
                                n.request_createAPP_jiuchan.edges3[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                            else:
                                n_pre = self.net.get_node(path[i - 1])
                                n = self.net.get_node(path[i])
                                n_pos = self.net.get_node(path[i + 1])
                                n.request_createAPP_jiuchan.edges3[self.get_edge_key(n_pre.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                                n.request_createAPP_jiuchan.edges3[self.get_edge_key(n_pos.name, n.name)]['link_state'][
                                    'num'] -= ql_num
                        break
                    else:
                        # 2.------------释放内存资源-----------------
                        if len(qcast_pool) != 0:
                            for ql_name, ql_num in qcast_pool.items():
                                ql = self.net.get_qchannel(ql_name)
                                ql.c_qcast += ql_num

    def request_create(self, length):
        # 统计总生成请求数
        self.net.request_num1 += 1

        # src = random.randint(0, len(node_list) - 1)
        dest = random.randint(0, length - 1)
        # print('n' + str(dest), self.own.name)
        # while 'n' + str(dest+1) == self.own.name:
        #     dest = random.randint(0, length - 1)
        while 'n' + str(dest + 1) in self.neighbors:
            dest = random.randint(0, length - 1)
        # print('n' + str(dest), self.own.name)

        # 纠缠资源实验参数
        # 请求保真度阈值
        fth = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95][random.randint(0, 7)]
        # fth = 0.5
        # 请求需求纠缠数量
        request_link = random.randint(6, 12)
        request_times = random.randint(2, 4)
        return {'dest': dest, 'attr': {'throughput': 0,  'create_time': 0,
                                       'fulfilled': False, 'fulfilled_qncip': False,
                                       'fulfilled_qpath': False, 'fulfilled_qpath_qnicp': False,
                                       'fulfilled_qleap_em': False, 'fulfilled_qpath_em': False,
                                       'fth': fth, 'request_link': request_link, 'request_times': request_times,
                                       'path': [], 'path_qnicp': [], 'path_qpath': [], 'path_qpath_qnicp': [],
                                       'path_qleap_em': [], 'path_qpath_em': []}}
