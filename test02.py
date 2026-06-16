from network.topology import RandomTopology
from network.network import QuantumNetwork
from network.route import DijkstraRouteAlgorithm
from network.topology.topo import ClassicTopology
from simulator.simulator import Simulator
from models.epr import BellStateEntanglement
from simulator.event import Event
from simulator.ts import Time
from QSPF import QSPF
import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import os
import random
import threading
import time

# matplotlib.use('Agg')
qspf_exec_rate = 4
flag = True
s = Simulator(0, 2, accuracy=10000000000)
topo = RandomTopology(
    nodes_number=10,
    lines_number=15,
    qchannel_args={"delay": 0.05, "bandwidth": 10},
    cchannel_args={"delay": 0.05},
    memory_args=[{"capacity": 43}],
    nodes_apps=[QSPF(exec_rate=qspf_exec_rate)]
    )

# use the ``DijkstraRouteAlgorithm``, using the bandwidth as the ``metric_func``
route = DijkstraRouteAlgorithm()

# build the network, classic topology follows the quantum topology
net = QuantumNetwork(topo=topo, route=route, classic_topo=ClassicTopology.Follow)
net.install(s)
net.build_route()


def entanglement_genAndDis():
    for qchannel in net.qchannels:
        node1, node2 = qchannel.node_list
        if node1.memories[0].is_full() or node2.memories[0].is_full():
            continue
        else:
            qchannel.entanglement_num += 1
            q0, q1 = BellStateEntanglement(fidelity=1.0).to_qubits(name=qchannel.name, sequence=qchannel.entanglement_num)
            node1.memories[0].write(q0)
            node2.memories[0].write(q1)
        qchannel.update_ent_idx_l()


class PrintEvent(Event):
    def invoke(self) -> None:
        # global sequence  # 声明sequence是全局变量
        # sequence += 1
        # entanglement_genAndDis(sequence)
        entanglement_genAndDis()
        t = self.t + Time(sec=0.5)
        if t <= Time(sec=10.0):
            e = PrintEvent(t=t, name=f"test event at {t}", by=None)
            s.add_event(e)
            # self.print()

    def print(self) -> None:
        for node in net.nodes:
            for index in range(0, node.memories[0].count):
                print(node.name+str(node.memories[0].read(index).name))


te = PrintEvent(t=Time(sec=(0)), name=f"test event", by=None)
s.add_event(te)


# 给每条链路生成随机数量的纠缠对
def random_entanglement_dis():
    for qchannel in net.qchannels:
        for i in range(random.randint(1,10)):
            node1, node2 = qchannel.node_list
            if node1.memories[0].is_full() or node2.memories[0].is_full():
                continue
            else:
                qchannel.entanglement_num += 1
                q0, q1 = BellStateEntanglement(fidelity=1.0).to_qubits(name=qchannel.name, sequence=qchannel.entanglement_num)
                node1.memories[0].write(q0)
                node2.memories[0].write(q1)
            qchannel.update_ent_idx_l()


random_entanglement_dis()


def node_update_thread():
    global flag
    while flag:
        for node in net.nodes:
            node.is_alive = random.choice([True, False])
        time.sleep(0.1)


def qchannel_update_thread(threshold):
    global flag
    while flag:
        for qchannel in net.qchannels:
            if qchannel.entanglement_num < threshold:
                qchannel.is_available_pre = qchannel.is_available
                qchannel.is_available = False
                if qchannel.is_available_pre == qchannel.is_available:
                    continue
                else:
                    # 对该条链路的两个节点执行一次qspf
                    n1, n2 = qchannel.node_list
                    n1.QSPF.qspfexec_send()
                    n1.QSPF.qspfexec_receive()
                    n2.QSPF.qspfexec_send()
                    n2.QSPF.qspfexec_receive()
            else:
                qchannel.is_available = True


thread1 = threading.Thread(target=node_update_thread)
thread2 = threading.Thread(target=qchannel_update_thread, args=(5,))
thread1.daemon = True  # 设置为守护线程，以便主程序退出时线程也随之退出
thread1.start()
thread2.daemon = True  # 设置为守护线程，以便主程序退出时线程也随之退出
thread2.start()


def mk_custom_weight(topo):
    def custom_weight(u, v, data):

        weight = data.get('weight', 0)  # 默认权重为 0
        link = data.get('link', None)  # 如果没有 link 属性，则为 None

        # 检查链路是否可用以及两端节点是否活跃
        if link is not None and link.is_available and topo.nodes[u]['node'].is_alive and topo.nodes[v][
                'node'].is_alive:
            # 如果所有条件都满足，返回实际权重
            return weight
        else:
            # 如果任一条件不满足，返回无穷大，相当于这条边不存在
            # print(f'{link.name} is unusable')
            return float('inf')
    return custom_weight


def dijkstra_path(topo, source_node: str, target_node: str):
    weight_func = mk_custom_weight(topo)
    return nx.dijkstra_path(topo, source=source_node, target=target_node, weight=weight_func)


# n1=net.get_node('n1')
# n2=net.get_node('n2')
# subax1 = plt.subplot(121)
# nx.draw(n1.LSDB.topo,with_labels=True)
# subax2 = plt.subplot(122)
# nx.draw(n2.LSDB.topo,with_labels=True)
# plt.show()
# plt.clf()
# plt.close()
# nx.draw(n2.LSDB.topo,with_labels=True)
# plt.show()


s.run()
# print(1)
flag = False

# n1 = net.get_node('n1')
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n2'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n3'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n4'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n5'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n6'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n7'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n8'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n9'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n10'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n20'))
# print(dijkstra_path(n1.LSDB.topo, 'n1', 'n40'))

# net.get_node('n1').LSDB.output_topo_buff()
# net.get_node('n2').LSDB.output_topo_buff()
# current_file_path = os.path.abspath(__file__)
# current_directory = os.path.dirname(current_file_path)
# print(current_file_path)
# print(current_directory)


