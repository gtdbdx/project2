

from typing import Dict, Optional
import uuid

from entity.cchannel.cchannel import ClassicChannel, ClassicPacket, RecvClassicPacket
from entity.memory.memory import QuantumMemory
from entity.node.app import Application
from entity.node.node import QNode
from entity.qchannel.qchannel import QuantumChannel, RecvQubitPacket
from models.core.backend import QuantumModel
from ..requests import Request
from simulator.event import Event, func_to_event
from simulator.simulator import Simulator
from ..network import QuantumNetwork
from models.epr import WernerStateEntanglement
from simulator.ts import Time
from utils import log as log


class Transmit():
    def __init__(self, id: str, src: QNode, dst: QNode,
                 first_epr_name: Optional[str] = None, second_epr_name: Optional[str] = None):
        self.id = id
        self.src = src
        self.dst = dst
        self.first_epr_name = first_epr_name
        self.second_epr_name = second_epr_name

    def __repr__(self) -> str:
        return f"<transmit {self.id}: {self.src} -> {self.dst},\
             epr: {self.first_epr_name}, {self.second_epr_name}>"

#EntanglementDistributionApp：为每个节点上安装。源节点以恒定的发送率启动纠缠分发，然后所有节点将按照路由算法选择的路径逐跳执行纠缠交换。
class EntanglementDistributionApp(Application):
    def __init__(self, send_rate: Optional[int] = None, init_fidelity: int = 0.99):
        super().__init__()
        self.init_fidelity = init_fidelity
        self.net: QuantumNetwork = None
        self.own: QNode = None
        self.memory: QuantumMemory = None
        self.src: Optional[QNode] = None
        self.dst: Optional[QNode] = None
        self.send_rate: int = send_rate

        self.state: Dict[str, Transmit] = {}

        self.success = []
        self.success_count = 0
        self.send_count = 0

        self.add_handler(self.RecvQubitHandler, [RecvQubitPacket])
        self.add_handler(self.RecvClassicPacketHandler, [RecvClassicPacket])
    #在安装过程中对节点进行初始化，并设置发送方的定时事件。
    def install(self, node: QNode, simulator: Simulator):
        super().install(node, simulator)
        self.own: QNode = self._node
        self.memory: QuantumMemory = self.own.memories[0]
        self.net = self.own.network
        try:
            request: Request = self.own.requests[0]
            if self.own == request.src:
                self.dst = request.dest
            elif self.own == request.dest:
                self.src = request.src
            self.send_rate = request.attr.get("send_rate")
        except IndexError:
            pass
        # 根据当前模拟器的时间戳（simulator.ts），
        # 创建一个定时事件（event），
        # 该事件将在当前时间触发调用self.new_distribution方法，
        # 并将其添加到模拟器的事件列表中（self._simulator.add_event(event)）。
        if self.dst is not None:
            # I am a sender
            t = simulator.ts
            event = func_to_event(t, self.new_distribution, by=self)
            self._simulator.add_event(event)


    def RecvQubitHandler(self, node: QNode, event: Event):
        self.response_distribution(event)

    def RecvClassicPacketHandler(self, node: QNode, event: Event):
        self.handle_response(event)

    # def new_distribution(self):
    #     # insert the next send event
    #     t = self._simulator.tc + Time(sec=1 / self.send_rate)
    #     event = func_to_event(t, self.new_distribution, by=self)
    #     self._simulator.add_event(event)
    #     log.debug(f"{self.own}: start new request")
    #
    #     # generate new entanglement
    #     epr = self.generate_qubit(self.own, self.dst, None)
    #     log.debug(f"{self.own}: generate epr {epr.name}")
    #
    #     self.state[epr.transmit_id] = Transmit(
    #         id=epr.transmit_id,
    #         src=self.own,
    #         dst=self.dst,
    #         second_epr_name=epr.name)
    #
    #     log.debug(f"{self.own}: generate transmit {self.state[epr.transmit_id]}")
    #     if not self.memory.write(epr):
    #         self.memory.read(epr)
    #         self.state[epr.transmit_id] = None
    #     self.send_count += 1
    #     self.request_distribution(epr.transmit_id)

    def new_distribution(self):
        # 在仿真器中插入下一个发送事件，以便在一定的时间间隔后再次触发纠缠态分发。
        # 生成新的纠缠态，并将其存储为传输对象的一部分。传输对象包含纠缠态的相关信息，如传输ID、源节点、目标节点和第二个EPR对的名称。
        # 更新状态，记录新的传输对象。
        # 将生成的纠缠态写入内存，并检查是否写入成功。
        # 如果写入失败，则进行读取操作，以确保纠缠态可用。
        # 增加发送计数。
        # 通过调用request_distribution()
        # 方法，请求对纠缠态的分发。
        # 插入下一个发送事件
        t = self._simulator.tc + Time(sec=1 / self.send_rate)
        event = func_to_event(t, self.new_distribution, by=self)
        self._simulator.add_event(event)
        log.debug(f"{self.own}: start new request")

        # 生成新的纠缠态
        epr = self.generate_qubit(self.own, self.dst, None)
        log.debug(f"{self.own}: generate epr {epr.name}")

        # 更新状态，存储传输对象
        self.state[epr.transmit_id] = Transmit(
            id=epr.transmit_id,
            src=self.own,
            dst=self.dst,
            second_epr_name=epr.name)

        log.debug(f"{self.own}: generate transmit {self.state[epr.transmit_id]}")

        # 将纠缠态写入内存
        if not self.memory.write(epr):
            # 如果写入失败，则进行读取操作
            self.memory.read(epr)
            self.state[epr.transmit_id] = None

        # 增加发送计数
        self.send_count += 1

        # 请求纠缠态的分发
        self.request_distribution(epr.transmit_id)

    def request_distribution(self, transmit_id: str):
        # 从状态中获取传输对象
        transmit = self.state.get(transmit_id)
        if transmit is None:
            return

        # 获取第二个EPR对应的名称，并从内存中获取EPR
        epr_name = transmit.second_epr_name
        epr = self.memory.get(epr_name)
        #如果前继链路没有资源就终止
        if epr is None:
            return

        # 获取传输目标节点
        dst = transmit.dst

        # 获取下一跳节点
        route_result = self.net.query_route(self.own, dst)
        try:
            next_hop: QNode = route_result[0][1]
        except IndexError:
            raise Exception("Route error")

        # 获取量子通道
        qchannel: QuantumChannel = self.own.get_qchannel(next_hop)
        if qchannel is None:
            raise Exception("No such quantum channel")

        # 发送纠缠态
        log.debug(f"{self.own}: send epr {epr.name} to {next_hop}")
        qchannel.send(epr, next_hop)

    def response_distribution(self, packet: RecvQubitPacket):
        qchannel: QuantumChannel = packet.qchannel
        from_node: QNode = qchannel.node_list[0] \
            if qchannel.node_list[1] == self.own else qchannel.node_list[1]

        cchannel: ClassicChannel = self.own.get_cchannel(from_node)
        if cchannel is None:
            raise Exception("No such classic channel")

        # receive the first epr
        epr: WernerStateEntanglement = packet.qubit
        log.debug(f"{self.own}: recv epr {epr.name} from {from_node}")

        # generate the second epr
        next_epr = self.generate_qubit(
            src=epr.src, dst=epr.dst, transmit_id=epr.transmit_id)
        log.debug(f"{self.own}: generate epr {next_epr.name}")
        self.state[epr.transmit_id] = Transmit(
            id=epr.transmit_id,
            src=epr.src,
            dst=epr.dst,
            first_epr_name=epr.name,
            second_epr_name=next_epr.name)
        log.debug(
            f"{self.own}: generate transmit {self.state[epr.transmit_id]}")

        log.debug(f"{self.own}: store {epr.name} and {next_epr.name}")
        ret1 = self.memory.write(epr)
        ret2 = self.memory.write(next_epr)
        if not ret1 or not ret2:
            log.debug(f"{self.own}: store fail, destory {epr} and {next_epr}")
            # if failed (memory is full), destory all entanglements
            self.memory.read(epr)
            self.memory.read(next_epr)
            classic_packet = ClassicPacket(
                msg={"cmd": "revoke", "transmit_id": epr.transmit_id}, src=self.own, dest=from_node)
            cchannel.send(classic_packet, next_hop=from_node)
            log.debug(f"{self.own}: send {classic_packet.msg} to {from_node}")
            return

        classic_packet = ClassicPacket(
            msg={"cmd": "swap", "transmit_id": epr.transmit_id}, src=self.own, dest=from_node)
        cchannel.send(classic_packet, next_hop=from_node)
        log.debug(
            f"{self.own}: send {classic_packet.msg} from {self.own} to {from_node}")


    def handle_response(self, packet: RecvClassicPacket):
        # 从接收到的数据包中获取消息内容和通信信道。
        # 根据通信信道确定数据包的发送方节点。
        # 根据命令类型执行相应的操作：
        # 如果命令是
        # "swap"，则执行纠缠交换操作，并向相关节点发送下一步命令。
        # 如果命令是
        # "next"，则根据传输对象的目标节点确定下一步操作：
        # 如果当前节点是目标节点，则表示传输已成功完成，将结果纠缠态添加到成功列表中，并通知源节点传输成功。
        # 否则，发送新的请求到下一跳节点。
        # 如果命令是
        # "succ"，表示源节点通知传输成功，更新状态并增加成功计数。
        # 如果命令是
        # "revoke"，表示源节点通知撤销传输，清除相关纠缠态和状态，并向源节点发送撤销命令
        msg = packet.packet.get() # 从接收到的数据包中获取消息内容
        cchannel = packet.cchannel # 获取通信信道

        from_node: QNode = cchannel.node_list[0] \
            if cchannel.node_list[1] == self.own else cchannel.node_list[1]

        log.debug(f"{self.own}: recv {msg} from {from_node}")

        cmd = msg["cmd"]  # 提取消息中的命令类型
        transmit_id = msg["transmit_id"]  # 提取消息中的传输 ID
        transmit = self.state.get(transmit_id)  # 根据传输 ID 从状态中获取传输对象

        if cmd == "swap":
            if self.own != transmit.src:
                # perfrom entanglement swapping
                first_epr: WernerStateEntanglement = self.memory.read(
                    transmit.first_epr_name) # 从内存中读取第一个纠缠态
                second_epr: WernerStateEntanglement = self.memory.read(
                    transmit.second_epr_name) # 从内存中读取第二个纠缠态
                # 执行纠缠交换操作，生成新的纠缠态
                new_epr = first_epr.swapping(second_epr, name=uuid.uuid4().hex)
                log.debug(
                    f"{self.own}:perform swap use {first_epr} and {second_epr}")
                log.debug(f"{self.own}:perform swap generate {new_epr}")

                src: QNode = transmit.src
                app: EntanglementDistributionApp = src.get_apps(
                    EntanglementDistributionApp)[0]# 获取源节点上的纠缠分发应用
                # 设置纠缠分发应用的第二个纠缠态
                app.set_second_epr(new_epr, transmit_id=transmit_id)

                app: EntanglementDistributionApp = from_node.get_apps(
                    EntanglementDistributionApp)[0]
                # 设置纠缠分发应用的第二个纠缠态
                app.set_first_epr(new_epr, transmit_id=transmit_id)

            classic_packet = ClassicPacket(
                msg={"cmd": "next", "transmit_id": transmit_id}, src=self.own, dest=from_node)
            cchannel.send(classic_packet, next_hop=from_node)
            log.debug(f"{self.own}: send {classic_packet.msg} to {from_node}")
        elif cmd == "next":
            # finish or request to the next hop
            if self.own == transmit.dst:
                result_epr = self.memory.read(transmit.first_epr_name)  # 从内存中读取纠缠态的结果
                self.memory.read(transmit.second_epr_name)  # 读取第二个纠缠态（未使用）
                self.success.append(result_epr)  # 将结果纠缠态添加到成功列表中
                # 下面的代码块是通知源节点传输已成功完成
                self.state[transmit_id] = None
                self.success_count += 1
                log.debug(f"{self.own}: successful distribute {result_epr}")
                #创建一个经典数据包，用于发送下一个命令到来源节点
                classic_packet = ClassicPacket(
                    # 创建一个经典数据包，用于通知源节点传输成功
                    msg={"cmd": "succ", "transmit_id": transmit_id},
                    src=self.own, dest=transmit.src)
                # 获取与源节点之间的通信信道
                cchannel = self.own.get_cchannel(transmit.src)
                if cchannel is not None:
                    log.debug(
                        f"{self.own}: send {classic_packet} to {from_node}")
                    cchannel.send(classic_packet, next_hop=transmit.src)
            else:
                log.debug(f"{self.own}: begin new request {transmit_id}")
                self.request_distribution(transmit_id)
        elif cmd == "succ":
            # the source notice that entanglement distribution is succeed.
            result_epr = self.memory.read(transmit.second_epr_name)
            log.debug(f"{self.own}: recv success distribution {result_epr}")
            self.state[transmit_id] = None
            self.success_count += 1
        elif cmd == "revoke":
            # clean memory
            log.debug(
                f"{self.own}: clean memory {transmit.first_epr_name}\
                    and {transmit.second_epr_name}")
            self.memory.read(transmit.first_epr_name)
            self.memory.read(transmit.second_epr_name)
            self.state[transmit_id] = None
            if self.own != transmit.src:
                classic_packet = ClassicPacket(
                    msg={"cmd": "revoke", "transmit_id": transmit_id},
                    src=self.own, dest=transmit.src)
                cchannel = self.own.get_cchannel(transmit.src)
                # 创建一个经典数据包，用于通知源节点撤销传输
                cchannel = self.own.get_cchannel(transmit.src)  # 获取与源节点之间的通信信道
                if cchannel is not None:
                    log.debug(
                        f"{self.own}: send {classic_packet} to {from_node}")  # 记录日志，表示发送了数据包给源节点
                    cchannel.send(classic_packet, next_hop=transmit.src)  # 通过通信信道将数据包发送到源节点


    def generate_qubit(self, src: QNode, dst: QNode,
                       transmit_id: Optional[str] = None) -> QuantumModel:
        epr = WernerStateEntanglement(
            fidelity=self.init_fidelity, name=uuid.uuid4().hex)
        epr.src = src
        epr.dst = dst
        epr.transmit_id = transmit_id if transmit_id is not None else uuid.uuid4().hex
        return epr

    def set_first_epr(self, epr: QuantumModel, transmit_id: str):
        transmit = self.state.get(transmit_id, None)
        if transmit is None or transmit.first_epr_name is None:
            return
        self.memory.read(transmit.first_epr_name)
        self.memory.write(epr)
        transmit.first_epr_name = epr.name

    def set_second_epr(self, epr: QuantumModel, transmit_id: str):
        transmit = self.state.get(transmit_id, None)
        if transmit is None or transmit.second_epr_name is None:
            return
        self.memory.read(transmit.second_epr_name)
        self.memory.write(epr)
        transmit.second_epr_name = epr.name
