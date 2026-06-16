

from typing import Any, Optional, Union
from ..node.node import QNode
from models.core.backend import QuantumModel
from simulator.event import Event
from simulator.ts import Time


class MemoryReadRequestEvent(Event):
    """
    ``MemoryReadRequestEvent`` is the event that request a memory read
    """
    def __init__(self, memory, key: Union[QuantumModel, str],
                 t: Optional[Time] = None, name: Optional[str] = None, by: Optional[Any] = None):
        super().__init__(t=t, name=name, by=by)
        self.memory = memory
        self.key = key

    def invoke(self) -> None:
        self.memory.handle(self)


class MemoryReadResponseEvent(Event):
    """
    ``MemoryReadResponseEvent`` is the event that returns the memory read result
    """
    def __init__(self, node: QNode, result: Optional[QuantumModel] = None,
                 request: MemoryReadRequestEvent = None, t: Optional[Time] = None, name: Optional[str] = None,
                 by: Optional[Any] = None):
        super().__init__(t=t, name=name, by=by)
        self.node = node
        self.result = result
        self.request = request

    def invoke(self) -> None:
        self.node.handle(self)


class MemoryWriteRequestEvent(Event):
    """
    ``MemoryWriteRequestEvent`` is the event that request a memory write
    """
    def __init__(self, memory, qubit: QuantumModel,
                 t: Optional[Time] = None, name: Optional[str] = None, by: Optional[Any] = None):
        super().__init__(t=t, name=name, by=by)
        self.memory = memory
        self.qubit = qubit

    def invoke(self) -> None:
        self.memory.handle(self)


class MemoryWriteResponseEvent(Event):
    """
    ``MemoryWriteResponseEvent`` is the event that returns the memory write result
    """
    def __init__(self, node: QNode, result: Optional[QuantumModel] = None,
                 request: MemoryReadRequestEvent = None, t: Optional[Time] = None, name: Optional[str] = None,
                 by: Optional[Any] = None):
        super().__init__(t=t, name=name, by=by)
        self.node = node
        self.result = result
        self.request = request

    def invoke(self) -> None:
        self.node.handle(self)
