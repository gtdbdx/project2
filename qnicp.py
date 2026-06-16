from entity.node.app import Application
from entity.node.node import QNode
from simulator.simulator import Simulator
from network import QuantumNetwork
from simulator.event import func_to_event
from typing import Optional
from simulator.ts import Time
from utils.rnd import get_rand
from vlink import *
import copy


# quantum network information convergence protocol qnicp
# 每隔一段时间向其他节点发送本地的量子信息（e.g. 量子内存信息、节点状态信息）
class qnicpAPP(Application):
    def __init__(self, exec_rate=100):
        super().__init__()
        self.net: QuantumNetwork = None
        self.own: QNode = None
        self.exec_rate: int = exec_rate #执行速率，节点每隔多长时间向其他节点发送本地量子信息，默认每10ms发送一次
        self.received_num = 0
        self.received_num_spt = 0

    def install(self, node: QNode, simulator: Simulator):
        super().install(node, simulator)
        self.own: QNode = self._node
        self.net = self.own.network
        self.own.qnicpAPP = self
        self.lsdb_dis = LSDB()
        self.lsdb_cen = LSDB()
        self.lsdb_dis_spt = LSDB()

        # 初始化lsdb
        # for cl in self.own.cchannels:
        #     self.lsdb_dis.update_link(cl.node_list[0].name, cl.node_list[1].name)
        #     self.lsdb_cen.update_link(cl.node_list[0].name, cl.node_list[1].name)
        #     self.lsdb_dis_spt.update_link(cl.node_list[0].name, cl.node_list[1].name)
        for ql in self.own.qchannels:
            self.lsdb_dis.update_link(ql.node_list[0].name, ql.node_list[1].name, link_state={'fidelity': ql.f, 'num': ql.c, 'capacity': ql.mem_capacity})
            self.lsdb_cen.update_link(ql.node_list[0].name, ql.node_list[1].name, link_state={'fidelity': ql.f, 'num': ql.c, 'capacity': ql.mem_capacity})
            self.lsdb_dis_spt.update_link(ql.node_list[0].name, ql.node_list[1].name, link_state={'fidelity': ql.f, 'num': ql.c, 'capacity': ql.mem_capacity})

        # 协议初始化，执行事件放入离散事件仿真器中 /分布式 -- 信息传递通过Dijkstra算法的路由结果进行转发
        t = simulator.ts
        event = func_to_event(t, self.send_to_others, by=self)
        self._simulator.add_event(event)

        # 协议初始化，执行事件放入离散事件仿真器中 /集中式
        if self.own.name != self.net.center.name:
            event2 = func_to_event(t, self.send_to_center, by=self)
            self._simulator.add_event(event2)

        # 协议初始化，执行事件放入离散事件仿真器中 /分布式 -- 信息传递通过最短路径树的方式发送到其他所有节点
        t = simulator.ts
        event3 = func_to_event(t, self.send_to_others_spt, by=self)
        self._simulator.add_event(event3)

    def send_to_others_spt(self):
        # 确保协议定时执行
        t = self._simulator.tc + Time(sec=1 / self.exec_rate)
        event = func_to_event(t, self.send_to_others_spt, by=self)
        self._simulator.add_event(event)

        self.received_num_spt = 0
        # 执行向其他节点发送信息的函数（向离散事件仿真器中加入处理包发送转发的事件）
        # print(f"{self.own.name} send to others at {self._simulator.tc}")
        spt = self.net.spt[self.own.name]
        self.send_by_spt(packet=self.lsdb_dis_spt.links, typeis='dis_spt', spt=spt)
        # self.lsdb_dis_spt.sequence_num += 1
        # for cl in self.own.cchannels:
        #     self.lsdb_dis_spt.update_link(cl.node_list[0].name, cl.node_list[1].name, ver=self.lsdb_dis_spt.sequence_num)

    def send_by_spt(self, packet, typeis, spt):
        # print(f"{self.own.name} send to {dest.name} at {self._simulator.tc} by {route[0][1].name}")
        nexthops = spt[self.own.name]
        if nexthops != []:
            for nthp in nexthops:
                nexthop = self.net.get_node(nthp)
                send_cchannel = self.own.get_cchannel(nexthop)
                send_delay = round(send_cchannel.delay_model.calculate(), 7)
                packet_size = round(get_rand(50, 60), 3)

                # 计算通过该信道的传播时延，写入接收事件到离散事件仿真器中，保证经过这么多时延后包到达了下一个节点
                # print(f"{self.own.name} send to {dest.name} at {self._simulator.tc} by {route[0][1].name} from {src.name}, expected time is {send_delay}ms")
                t = self._simulator.tc + Time(sec=send_delay/1000)
                event = func_to_event(t, nexthop.qnicpAPP.receive, by=nexthop, packet=packet, spt=spt, typeis=typeis,
                                      packet_size=packet_size, send_cchannel=send_cchannel)
                self._simulator.add_event(event)
                # 增加发送信道带宽占用
                send_cchannel.dis_bandwidth_spt = round(send_cchannel.dis_bandwidth_spt + packet_size, 3)

    def send_to_others(self):
        # 确保协议定时执行
        t = self._simulator.tc + Time(sec=1 / self.exec_rate)
        event = func_to_event(t, self.send_to_others, by=self)
        self._simulator.add_event(event)

        self.received_num = 0
        # 执行向其他节点发送信息的函数（向离散事件仿真器中加入处理包发送转发的事件）
        # print(f"{self.own.name} send to others at {self._simulator.tc}")
        for node in self.net.nodes:
            if node.name != self.own.name:
                self.send_by_route(self.own, node, packet=self.lsdb_dis.links, typeis='dis')
        # self.lsdb_dis.sequence_num += 1
        # for cl in self.own.cchannels:
        #     self.lsdb_dis.update_link(cl.node_list[0].name, cl.node_list[1].name, ver=self.lsdb_dis.sequence_num)

    def send_to_center(self):
        # 确保协议定时执行
        t = self._simulator.tc + Time(sec=1 / self.exec_rate)
        event = func_to_event(t, self.send_to_center, by=self)
        self._simulator.add_event(event)

        # self.received_num = 0
        # 执行向其他节点发送信息的函数（向离散事件仿真器中加入处理包发送转发的事件）
        # print(f"{self.own.name} send to others at {self._simulator.tc}")
        self.send_by_route(self.own, self.net.center, packet=self.lsdb_cen.links, typeis='cen')
        # self.lsdb_cen.sequence_num += 1
        # for cl in self.own.cchannels:
        #     self.lsdb_cen.update_link(cl.node_list[0].name, cl.node_list[1].name, ver=self.lsdb_cen.sequence_num)

    def send_by_route(self, src, dest, packet, typeis):
        # 先查询路由进行包的转发
        route = self.net.query_route(self.own, dest)
        # print(f"{self.own.name} send to {dest.name} at {self._simulator.tc} by {route[0][1].name}")
        nexthop = route[0][1]
        send_cchannel = self.own.get_cchannel(nexthop)
        send_delay = round(send_cchannel.delay_model.calculate(), 8)
        packet_size = round(get_rand(50, 60), 3)
        # print(packet_size)

        # 计算通过该信道的传播时延，写入接收事件到离散事件仿真器中，保证经过这么多时延后包到达了下一个节点
        # print(f"{self.own.name} send to {dest.name} at {self._simulator.tc} by {route[0][1].name} from {src.name}, expected time is {send_delay}ms")
        t = self._simulator.tc + Time(sec=send_delay/1000)
        event = func_to_event(t, nexthop.qnicpAPP.receive, by=nexthop, packet=packet, src=src, dest=dest, typeis=typeis,
                              packet_size=packet_size, send_cchannel=send_cchannel)
        self._simulator.add_event(event)
        # 增加发送信道带宽占用
        if typeis == 'dis':
            send_cchannel.dis_bandwidth = round(send_cchannel.dis_bandwidth+packet_size, 3)
        if typeis == 'cen':
            send_cchannel.cen_bandwidth = round(send_cchannel.cen_bandwidth+packet_size, 3)

    def receive(self, *args, **kwargs):
        # print(f"{kwargs}")
        # 消除发送信息所占用信道资源
        if kwargs['typeis'] == 'dis_spt':
            kwargs['send_cchannel'].dis_bandwidth_spt = round(kwargs['send_cchannel'].dis_bandwidth_spt - kwargs['packet_size'], 3)
            for key, value in kwargs['packet'].items():
                if key in self.lsdb_dis_spt.links:
                    if self.lsdb_dis_spt.links[key]['ver'] < value['ver']:
                        self.lsdb_dis_spt.links[key] = value
                else:
                    self.lsdb_dis_spt.links[key] = value
            self.net.final_dis_spt = self._simulator.tc
            self.received_num_spt += 1
            if self.received_num_spt == len(self.net.nodes) - 1:
                # 当前节点已收敛，分布式收敛数加一
                self.net.dis_num_spt += 1
            self.send_by_spt(packet=kwargs['packet'], typeis='dis_spt', spt=kwargs['spt'])
        else:
            if kwargs['typeis'] == 'dis':
                kwargs['send_cchannel'].dis_bandwidth = round(kwargs['send_cchannel'].dis_bandwidth - kwargs['packet_size'], 3)
            if kwargs['typeis'] == 'cen':
                kwargs['send_cchannel'].cen_bandwidth = round(kwargs['send_cchannel'].cen_bandwidth - kwargs['packet_size'], 3)
            if kwargs['dest'].name == self.own.name:
                # 包到达终点，将信息合并到本地节点
                for key, value in kwargs['packet'].items():
                    if kwargs['typeis'] == 'dis':
                        if key in self.lsdb_dis.links:
                            if self.lsdb_dis.links[key]['ver'] < value['ver']:
                                self.lsdb_dis.links[key] = value
                        else:
                            self.lsdb_dis.links[key] = value
                    if kwargs['typeis'] == 'cen':
                        if key in self.lsdb_cen.links:
                            if self.lsdb_cen.links[key]['ver'] < value['ver']:
                                self.lsdb_cen.links[key] = value
                        else:
                            self.lsdb_cen.links[key] = value
                # 记录最终收敛时间
                if kwargs['typeis'] == 'dis':
                    self.net.final_dis = self._simulator.tc
                    self.received_num += 1
                    if self.received_num == len(self.net.nodes) - 1:
                        # 当前节点已收敛，分布式收敛数加一
                        self.net.dis_num += 1
                if kwargs['typeis'] == 'cen':
                    self.net.final_cen = self._simulator.tc
                    # 中心节点收到其他节点的信息，收敛数加一
                    self.net.cen_num += 1
                # print(f"{kwargs['dest'].name} receive from {kwargs['src'].name} at {self._simulator.tc}--{kwargs['typeis']}")
            else:
                # 包还未到终点，将包转发给下一个节点
                self.send_by_route(kwargs['src'], kwargs['dest'], kwargs['packet'], kwargs['typeis'])


class LSDB(object):
    # 保存了网络信息（links）本节点的邻居有谁（neighbor）、
    # 记录自身发起信息洪泛的次数（sequence_num）、记录收到来自其他节点的洪泛信息的次数（receivednum）
    def __init__(self):
        self.links = {}  # lsdb保存的内容使用字典定义的无向图
        self.links_copy = {}
        # self.sequence_num = 0
        # # 记录来自所有节点的lsdb更新次数，避免洪泛带来的过多数据更新
        # self.received_num = {}

    def back(self):
        self.links_copy = copy.deepcopy(self.links)

    def anti_back(self):
        self.links = copy.deepcopy(self.links_copy)

    def links_to_edges(self):
        edges = []
        for key, value in self.links.items():
            key1, key2 = key.split('-')
            edges.append((key1, key2, value['link_state']['capacity']))
        return edges

    def links_to_edges1(self):
        edges = []
        for key, value in self.links.items():
            key1, key2 = key.split('-')
            edges.append((key1, key2, value['link_state']['capacity'], value['state']))
        return edges

    def links_to_graph(self):
        """
        返回链路纠缠资源视图
        """
        newedge = []
        for key, value in self.links.items():
            key1, key2 = key.split('-')
            newedge.append(Link(key1, key2, value['link_state']['num'], value['link_state']['fidelity'], 1, True))
            newedge.append(Link(key2, key1, value['link_state']['num'], value['link_state']['fidelity'], 1, True))
        return newedge

    def links_to_graph1(self):
        """
        返回链路内存资源视图
        """
        newedge = []
        for key, value in self.links.items():
            key1, key2 = key.split('-')
            newedge.append(Link(key1, key2, value['link_state']['capacity'], value['link_state']['fidelity'], 1, True))
            newedge.append(Link(key2, key1, value['link_state']['capacity'], value['link_state']['fidelity'], 1, True))
        return newedge

    def get_edge_key(self, node_id, neighbor_id):
        """生成无向边的唯一键"""
        return "-".join(sorted([node_id, neighbor_id]))

    # def add_link(self, node_id, neighbor_id, link_state):
    #     """添加链路状态信息"""
    #     edge_key = self._get_edge_key(node_id, neighbor_id)
    #     self.links[edge_key] = link_state

    def update_link(self, node_id, neighbor_id, link_state=None):
        """更新链路状态信息"""
        edge_key = self.get_edge_key(node_id, neighbor_id)
        self.links[edge_key] = {"link_state": link_state, "ver": 0, 'memory': 0, 'avg_f': [], 'diff': [], 'state': True}
        # self.links[edge_key][node_id] = 0
        # self.links[edge_key][neighbor_id] = 0

    def remove_link(self, node_id, neighbor_id):
        """删除链路状态信息"""
        edge_key = self.get_edge_key(node_id, neighbor_id)
        if edge_key in self.links:
            del self.links[edge_key]

    def get_link_state(self, node_id, neighbor_id):
        """查询链路状态信息"""
        edge_key = self.get_edge_key(node_id, neighbor_id)
        return self.links.get(edge_key, None)

    def get_all_links(self):
        """获取所有链路状态信息"""
        return self.links
