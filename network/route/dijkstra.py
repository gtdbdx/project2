
from typing import Callable, Dict, List, Tuple, Union
import math

from entity.node.node import QNode
from entity.qchannel.qchannel import QuantumChannel
from entity.cchannel.cchannel import ClassicChannel
from .route import RouteImpl, NetworkRouteError


class DijkstraRouteAlgorithm(RouteImpl):
    """
    This is the dijkstra route algorithm implement
    """

    INF = math.inf

    def __init__(self, name: str = "dijkstra",
                 metric_func: Callable[[Union[QuantumChannel, ClassicChannel]], float] = None) -> None:
        """
        Args:
            name: the routing algorithm's name
            metric_func: the function that returns the metric for each channel.
                The default is the const function m(l)=1
        """
        self.name = name
        self.route_table = {}
        if metric_func is None:
            self.metric_func = lambda _: 1
        else:
            self.metric_func = metric_func

    # def build(self, nodes: List[QNode], channels: List[Union[QuantumChannel, ClassicChannel]]):
    #
    #     for n in nodes:
    #         selected = []
    #         unselected = [u for u in nodes]
    #
    #         d = {}
    #         for nn in nodes:
    #             if nn == n:
    #                 d[n] = [0, []]
    #             else:
    #                 d[nn] = [self.INF, [nn]]
    #
    #         while len(unselected) != 0:
    #             ms = unselected[0]
    #             mi = d[ms][0]
    #
    #             for s in unselected:
    #                 if d[s][0] < mi:
    #                     ms = s
    #                     mi = d[s][0]
    #
    #             # d[ms] = [d[ms][0], d[ms][1]]
    #             selected.append(ms)
    #             unselected.remove(ms)
    #
    #             for link in channels:
    #                 if ms not in link.node_list:
    #                     continue
    #                 if len(link.node_list) < 2:
    #                     raise NetworkRouteError("broken link")
    #                 idx = link.node_list.index(ms)
    #                 idx_s = 1 - idx
    #                 s = link.node_list[idx_s]
    #                 if s in unselected and d[s][0] > d[ms][0] + self.metric_func(link):
    #                     d[s] = [d[ms][0] + self.metric_func(link), [ms] + d[ms][1]]
    #
    #         for nn in nodes:
    #             d[nn][1] = [nn] + d[nn][1]
    #         self.route_table[n] = d

    def build(self, nodes: List[QNode], channels: List[Union[QuantumChannel, ClassicChannel]]):
        #List列表中的元素可以是 QuantumChannel 类型或 ClassicChannel 类型。
        # 遍历每个节点
        for n in nodes:
            selected = []  # 已选择的节点列表
            unselected = [u for u in nodes]  # 未选择的节点列表，初始时包含所有节点

            d = {}  # 路由表，记录节点之间的最短路径和路径信息
            for nn in nodes:
                if nn == n:
                    d[n] = [0, []]  # 当前节点到自身的距离为0，路径为空列表
                else:
                    d[nn] = [self.INF, [nn]]  # 其他节点到当前节点的距离初始为无穷大，路径为包含当前节点的列表

            while len(unselected) != 0:
                ms = unselected[0]  # 选取未选择节点中的第一个节点作为当前节点
                mi = d[ms][0]  # 当前节点到起始节点的最短距离
                for s in unselected:
                    if d[s][0] < mi:
                        ms = s  # 更新当前节点为距离更短的节点
                        mi = d[s][0]
                # d[ms] = [d[ms][0], d[ms][1]]
                selected.append(ms)  # 将当前节点加入已选择节点列表
                unselected.remove(ms)  # 将当前节点从未选择节点列表中移除

                for link in channels:
                    if ms not in link.node_list:
                        continue
                    if len(link.node_list) < 2:
                        raise NetworkRouteError("broken link")  # 如果连接中的节点数量小于2，表示连接中断，抛出异常
                    idx = link.node_list.index(ms)
                    idx_s = 1 - idx
                    s = link.node_list[idx_s]  # 获取与当前节点相连的另一个节点
                    if s in unselected and d[s][0] > d[ms][0] + self.metric_func(link):
                        # 如果另一个节点未被选择且经过当前节点到达另一个节点的距离更短
                        d[s] = [d[ms][0] + self.metric_func(link), [ms] + d[ms][1]]  # 更新最短距离和路径信息

            for nn in nodes:
                d[nn][1] = [nn] + d[nn][1]  # 更新每个节点的路径信息，将当前节点加入路径的起始位置
            self.route_table[n] = d  # 将路由表添加到拓扑的路由表字典中

    # def query(self, src: QNode, dest: QNode) -> List[Tuple[float, QNode, List[QNode]]]:
    #
    #     ls: Dict[QNode, List[float, List[QNode]]] = self.route_table.get(src, None)
    #     if ls is None:
    #         return []
    #     le = ls.get(dest, None)
    #     if le is None:
    #         return []
    #     try:
    #         metric = le[0]
    #         path: List[QNode] = le[1]
    #         path = path.copy()
    #         path.reverse()
    #         if len(path) <= 1 or metric == self.INF:
    #             next_hop = None
    #             return []
    #         else:
    #             next_hop = path[1]
    #             return [(metric, next_hop, path)]
    #     except Exception:
    #         return []

    def query(self, src: QNode, dest: QNode) -> List[Tuple[float, QNode, List[QNode]]]:
        """
        query the metric, nexthop and the path

        Args:
            src: the source node
            dest: the destination node

        Returns:
            A list of route paths. The result should be sortted by the priority.
            The element is a tuple containing: metric, the next-hop and the whole path.
        """
        #类型注解
        ls: Dict[QNode, List[float, List[QNode]]] = self.route_table.get(src, None)
        # 获取源节点的路由表条目
        if ls is None:
            return []

        le = ls.get(dest, None)
        # 获取源节点到目标节点的路由表条目
        if le is None:
            return []

        try:
            metric = le[0]
            path: List[QNode] = le[1]
            path = path.copy()
            path.reverse()
            # 获取度量值和路径，并将路径反转为从源节点到目标节点的顺序

            if len(path) <= 1 or metric == self.INF:
                next_hop = None
                return []
            else:
                next_hop = path[1]
                # 下一跳节点为路径中的第二个节点
                return [(metric, next_hop, path)]
                # 返回包含度量值、下一跳节点和路径的元组列表
        except Exception:
            return []