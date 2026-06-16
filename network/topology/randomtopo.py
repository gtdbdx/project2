

from entity.node.app import Application
from entity.qchannel.qchannel import QuantumChannel
from entity.node.node import QNode
from typing import Dict, List, Optional, Tuple
from .topo import Topology
from utils.rnd import get_randint

class RandomTopology(Topology):
    """
    RandomTopology includes `nodes_number` Qnodes. The topology is randomly generated.
    """
    def __init__(self, nodes_number, lines_number: int, nodes_apps: List[Application] = [],
                 qchannel_args: Dict = {}, cchannel_args: Dict = {},
                 memory_args: Optional[List[Dict]] = {}):
        """
        Args:
            nodes_number: the number of Qnodes
            lines_number: the number of lines (QuantumChannel)
        """
        super().__init__(nodes_number, nodes_apps, qchannel_args, cchannel_args, memory_args)
        self.lines_number = lines_number

    def build(self) -> Tuple[List[QNode], List[QuantumChannel]]:
        """
        构建随机拓扑

        Returns:
            一个包含QNode和QuantumChannel列表的元组
        """
        nl: List[QNode] = []  # QNode列表
        ll: List[QuantumChannel] = []  # QuantumChannel列表
        # 邻接矩阵，用于表示节点之间的连接关系
        mat = [[0 for i in range(self.nodes_number)] for j in range(self.nodes_number)]

        if self.nodes_number >= 1:
            n = QNode(f"n{1}")  # 创建第一个QNode
            nl.append(n)

        for i in range(self.nodes_number - 1):
            n = QNode(f"n{i + 2}")  # 创建其他QNode
            nl.append(n)
            #与序号idx的节点建立连接
            idx = get_randint(0, i)
            while idx==i+1:
                idx = get_randint(0, i)
            pn = nl[idx]
            mat[idx][i + 1] = 1
            mat[i + 1][idx] = 1

            link = QuantumChannel(name=f"l{idx + 1},{i + 2}", **self.qchannel_args)  # 创建QuantumChannel
            ll.append(link)
            #将 QuantumChannel 对象 link 添加到两个不同的 QNode 对象 pn 和 n 之间，
            #以构建随机拓扑结构中的连接关系。这样，pn 和 n 之间就可以通过 link 进行量子通信。
            pn.add_qchannel(link)
            n.add_qchannel(link)

        if self.lines_number > self.nodes_number - 1:
            for i in range(self.nodes_number - 1, self.lines_number):
                while True:
                    a = get_randint(0, self.nodes_number - 1)
                    b = get_randint(0, self.nodes_number - 1)
                    if mat[a][b] == 0 and a!=b:
                        break
                mat[a][b] = 1
                mat[b][a] = 1
                n = nl[a]
                pn = nl[b]
                link = QuantumChannel(name=f"l{a + 1},{b + 1}", **self.qchannel_args)  # 创建额外的QuantumChannel
                ll.append(link)
                pn.add_qchannel(link)
                n.add_qchannel(link)

        self._add_apps(nl)  # 在QNode上添加应用程序
        self._add_memories(nl)  # 在QNode上添加内存
        #返回包含QNode和QuantumChannel列表的元组
        return nl, ll
