

from typing import Any, List, Optional, Union

from ..entity import Entity
from ..node.node import QNode
from models.delay.constdelay import ConstantDelayModel
from models.delay.delay import DelayModel
from simulator.simulator import Simulator
from simulator.ts import Time
from simulator.event import Event
from models.core.backend import QuantumModel
from utils import log as log
from utils.rnd import get_rand


class QuantumChannel(Entity):
    """
    QuantumChannel is the channel for transmitting qubit
    """
    def __init__(self, name: str = None, node_list: List[QNode] = [],
                 bandwidth: int = 0, delay: Union[float, DelayModel] = 0, drop_rate: float = 0,
                 max_buffer_size: int = 0, length: float = 0, decoherence_rate: Optional[float] = 0,
                 transfer_error_model_args: dict = {}):
        """
        Args:
            name (str): the name of this channel
            node_list (List[QNode]): a list of QNodes that it connects to
            bandwidth (int): the qubit per second on this channel. 0 represents unlimited
            delay (float): the time delay for transmitting a packet, or a ``DelayModel``
            drop_rate (float): the drop rate
            max_buffer_size (int): the max buffer size.
                If it is full, the next coming packet will be dropped. 0 represents unlimited.

            length (float): the length of this channel
            decoherence_rate: the decoherence rate that will pass to the transfer_error_model
            transfer_error_model_args (dict): the parameters that pass to the transfer_error_model
        """
        super().__init__(name=name)
        self.node_list = node_list.copy()
        self.bandwidth = bandwidth
        self.delay_model = delay if isinstance(delay, DelayModel) else ConstantDelayModel(delay=delay)
        self.drop_rate = drop_rate
        self.max_buffer_size = max_buffer_size
        self.length = length
        self.decoherence_rate = decoherence_rate
        self.transfer_error_model_args = transfer_error_model_args

        self.entanglement_num = 0
        self.entanglement_index_list = {}
        self.is_available: bool = True
        self.is_available_pre: bool = True

        self.p = 1  # 纠缠交换成功率
        self.c = 0  # 链路容量：暂指纠缠的数量
        self.c_qleap = 0  # 链路容量：暂指纠缠的数量
        self.c_qleap_without_qnicp = 0  # 链路容量：暂指纠缠的数量
        self.c_qpath = 0  # 链路容量：暂指纠缠的数量
        self.c_qpath_without_qnicp = 0
        self.c_qpass_without_qnicp = 0
        self.c_qcast_without_qnicp = 0
        # 链路的量子内存数组
        self.mem_list = {}
        self.mem_capacity = 0
        self.mem_unused_qleap = 0
        self.mem_unused_qpath = 0
        self.f = 0  # 纠缠的保真度
        self.isconnected = True
        self.ftable = []

    def mem_usable(self):
        mem_usable = self.mem_capacity
        if self.mem_list != {}:
            for key, value in self.mem_list.items():
                mem_usable -= len(value)
        return mem_usable

    def update_ent_idx_l(self):
        n1, n2 = self.node_list
        index1: List[int] = []
        index2: List[int] = []
        try:
            for i in range(self.entanglement_num):
                # 用_search方法得到的是索引，如果改用get方法就是直接获取到qubit
                index1.append(n1.memories[0]._search(f'{self.name}_{str(i + 1)}'))
                index2.append(n2.memories[0]._search(f'{self.name}_{str(i + 1)}'))
            self.entanglement_index_list[n1.name] = index1.copy()
            self.entanglement_index_list[n2.name] = index2.copy()
        except:
            return 'error'
        return 'update finish'

    def install(self, simulator: Simulator) -> None:
        '''
        ``install`` is called before ``simulator`` runs to initialize or set initial events

        Args:
            simulator (Simulator): the simulator
        '''
        if not self._is_installed:
            self._simulator = simulator
            self._next_send_time = self._simulator.ts
            self._is_installed = True

    # def send(self, qubit: QuantumModel, next_hop: QNode):
    #     """
    #     Send a qubit to the next_hop
    #
    #     Args:
    #         qubit (QuantumModel): the transmitting qubit
    #         next_hop (QNode): the next hop QNode
    #     Raises:
    #         NextHopNotConnectionException: the next_hop is not connected to this channel
    #     """
    #
    #     if next_hop not in self.node_list:
    #         raise NextHopNotConnectionException
    #
    #     if self.bandwidth != 0:
    #
    #         if self._next_send_time <= self._simulator.current_time:
    #             send_time = self._simulator.current_time
    #         else:
    #             send_time = self._next_send_time
    #
    #         if self.max_buffer_size != 0 and send_time > self._simulator.current_time\
    #            + self._simulator.time(sec=self.max_buffer_size / self.bandwidth):
    #             # buffer is overflow
    #             log.debug(f"qchannel {self}: drop qubit {qubit} due to overflow")
    #             return
    #
    #         self._next_send_time = send_time + self._simulator.time(sec=1 / self.bandwidth)
    #     else:
    #         send_time = self._simulator.current_time
    #
    #     # random drop
    #     if get_rand() < self.drop_rate:
    #         log.debug(f"qchannel {self}: drop qubit {qubit} due to drop rate")
    #         return
    #
    #     #  add delay
    #     recv_time = send_time + self._simulator.time(sec=self.delay_model.calculate())
    #
    #     # operation on the qubit
    #     qubit.transfer_error_model(self.length, self.decoherence_rate, **self.transfer_error_model_args)
    #     send_event = RecvQubitPacket(recv_time, name=None, by=self, qchannel=self,
    #                                  qubit=qubit, dest=next_hop)
    #     self._simulator.add_event(send_event)
    # 将量子比特通过量子通道发送给下一跳节点。
    # 进行带宽、缓冲区和丢弃率等检查，确保发送过程符合通道的限制条件。
    # 根据延迟模型计算发送时间，考虑传输延迟的影响。
    # 对量子比特应用传输错误模型，模拟传输过程中的噪声和失真。
    # 创建接收事件，并设置接收时间、发送方、量子通道、量子比特和目标节点等信息。
    # 将接收事件添加到仿真器中，以便接收方节点可以在合适的时间接收到传输的量子比特。
    def send(self, qubit: QuantumModel, next_hop: QNode):
        """
        将量子比特发送到下一跳节点

        Args:
            qubit (QuantumModel): 要传输的量子比特
            next_hop (QNode): 下一跳节点
        Raises:
            NextHopNotConnectionException: 下一跳节点未连接到该通道
        """

        if next_hop not in self.node_list:
            raise NextHopNotConnectionException

        # 检查带宽是否为0
        if self.bandwidth != 0:

            # 计算发送时间
            if self._next_send_time <= self._simulator.current_time:
                send_time = self._simulator.current_time
            else:
                send_time = self._next_send_time

            # 检查缓冲区是否溢出
            if self.max_buffer_size != 0 and send_time > self._simulator.current_time \
                    + self._simulator.time(sec=self.max_buffer_size / self.bandwidth):
                # 缓冲区溢出
                log.debug(f"qchannel {self}: drop qubit {qubit} due to overflow")
                return

            # 更新下一次发送时间
            self._next_send_time = send_time + self._simulator.time(sec=1 / self.bandwidth)
        else:
            send_time = self._simulator.current_time

        # 随机丢弃，模拟实际量子通信中的丢失现象
        if get_rand() < self.drop_rate:
            log.debug(f"qchannel {self}: drop qubit {qubit} due to drop rate")
            return

        # 添加延迟
        recv_time = send_time + self._simulator.time(sec=self.delay_model.calculate())

        # 对量子比特进行操作
        qubit.transfer_error_model(self.length, self.decoherence_rate, **self.transfer_error_model_args)

        # 创建接收事件并添加到仿真器
        send_event = RecvQubitPacket(recv_time, name=None, by=self, qchannel=self,
                                     qubit=qubit, dest=next_hop)
        self._simulator.add_event(send_event)

    def __repr__(self) -> str:
        if self.name is not None:
            return "<qchannel "+self.name+">"
        return super().__repr__()


class NextHopNotConnectionException(Exception):
    pass


class RecvQubitPacket(Event):
    """
    The event for a QNode to receive a classic packet
    """
    def __init__(self, t: Optional[Time] = None, qchannel: QuantumChannel = None,
                 qubit: QuantumModel = None, dest: QNode = None, name: Optional[str] = None, by: Optional[Any] = None):
        super().__init__(t=t, name=name, by=by)
        self.qchannel = qchannel
        self.qubit = qubit
        self.dest = dest

    def invoke(self) -> None:
        self.dest.handle(self)
