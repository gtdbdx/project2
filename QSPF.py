from entity.node.app import Application
from entity.node.node import QNode
from simulator.simulator import Simulator
from network import QuantumNetwork
from simulator.event import func_to_event
from typing import Optional
from simulator.ts import Time
import networkx as nx
import matplotlib.pyplot as plt
import socket
from copy import deepcopy
import os


class LSDB(object):
    def __init__(self, node: QNode):
        #获取保存这个的节点，初始化：通过节点查询节点的qchannel获取到该节点的所有邻居
        self.own = node
        node.LSDB = self
        self.neighbors = self.mkneighbor(node)
        self.topo = None
        self.topo_others = []
        self.topo_buff = []
        G = nx.Graph()
        G.add_node(node.name, node=node)
        for name in self.neighbors:
            G.add_node(name, node=self.neighbors[name][0])
            G.add_edge(node.name, name, link=self.neighbors[name][1], weight=self.neighbors[name][1].entanglement_num)
        self.topo = G

        self.topo_buff.append(deepcopy(G))
        # plt.clf()
        # plt.close()
        # nx.draw(G, with_labels=True)
        # plt.savefig(f'{node.name}.png')

    def link_test(self, threshold, t):
        for name in self.neighbors:
            link = self.neighbors[name][1]
            if link.entanglement_num < threshold:
                print(f'{link.name} is unavailable now :{link.entanglement_num} {self.own.name} at {t}')

    def mkneighbor(self, node: QNode):
        neighbors = {}
        for ql in node.qchannels:
            n1,n2 = ql.node_list
            if n1.name == node.name:
                neighbors[n2.name] = [n2, ql]
            else:
                neighbors[n1.name] = [n1, ql]
        return neighbors

    def output_topo_buff(self):
        num = 0
        node = self.own
        current_file_path = os.path.abspath(__file__)
        current_directory = os.path.dirname(current_file_path)
        subdir_path = os.path.join(current_directory, f'{node.name}')
        # 确保子目录存在
        if not os.path.exists(subdir_path):
            os.makedirs(subdir_path)
        # 定义要保存的文件名

        for topo in self.topo_buff:
            plt.clf()
            plt.close()
            nx.draw(topo, with_labels=True)

            file_to_save = f'{node.name}_{num}.png'
            # 完整的文件路径
            full_path_to_save = os.path.join(subdir_path, file_to_save)

            plt.savefig(full_path_to_save)
            num = num + 1

        plt.clf()
        plt.close()


class QSPF(Application):
    def __init__(self,exec_rate: Optional[int] = 10):
        super().__init__()
        self.net: QuantumNetwork = None
        self.own: QNode = None
        self.exec_rate: int = exec_rate
        self.LSDB: LSDB = None

    def install(self, node: QNode, simulator: Simulator):
        super().install(node, simulator)
        self.own: QNode = self._node
        self.net = self.own.network
        self.LSDB = LSDB(node)
        self.own.QSPF = self

        t = simulator.ts
        event = func_to_event(t, self.qspfexec, by=self)
        self._simulator.add_event(event)

    def qspfexec(self):
        t = self._simulator.tc + Time(sec=1 / self.exec_rate)
        event = func_to_event(t, self.qspfexec, by=self)
        self._simulator.add_event(event)

        self.qspfexec_send()

        self.qspfexec_receive()

        # self.LSDB.link_test(5,t)

    # 向相邻节点发送自己的链路状态数据
    def qspfexec_send(self):
        # print(f'{self.own.name} send at {self._simulator.tc}')
        self.own.LSDB_buff = self.own.LSDB

    # 收集处理来自相邻节点的链路状态数据
    def qspfexec_receive(self):
        # print(f'{self.own.name} receive at {self._simulator.tc}')
        node = self.own
        neighbors = node.LSDB.neighbors
        for name in neighbors:
            node.LSDB.topo_others.append(neighbors[name][0].LSDB.topo)
        # 更新topo
        G = nx.Graph()
        for topo in node.LSDB.topo_others:
            G.update(topo)
        node.LSDB.topo.update(G)

        node.LSDB.topo_buff.append(nx.Graph(node.LSDB.topo))
        # plt.clf()
        # plt.close()
        # nx.draw(node.LSDB.topo, with_labels=True)
        # plt.savefig(f'{node.name}2.png')
        node.LSDB.topo_others = []


