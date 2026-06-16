
from typing import Callable, List, Optional, Tuple

from simulator import Simulator
from simulator import Event


class Application(object):
    """
    Application can be deployed on the quantum nodes.
    """
    # __init__(self): 初始化Application类的实例。
    # 它设置了_simulator、_node和_dispatch_dict属性。
    def __init__(self):
        self._simulator = None
        self._node = None
        self._dispatch_dict: List[Tuple[List, List, Callable]] = []

    # install: 为部署该应用程序的QNode安装初始事件。
    # 它将simulator和node分配给相应的属性。
    def install(self, node, simulator: Simulator):
        """
        install initial events for this QNode

        Args:
            node (QNode): the node that will handle this event
            simulator (Simulator): the simulator
        """
        self._simulator = simulator
        self._node = node

    #处理节点上的事件。它遍历_dispatch_dict，根据事件类型和生成事件的实体调用相应的处理函数。
    # 如果事件应该被后续应用程序跳过，则返回True；否则返回False或None。
    def handle(self, node, event: Event) -> Optional[bool]:
        """
        process the event on the node.
        Args:
            node (QNode): the node that will handle this event
            event (Event): the event
        Return:
            skip (bool, None): if skip is True, further applications will not handle this event
        """
        return self._dispatch(node, event)
    #用于将事件分派给相应的处理函数。它根据_dispatch_dict中指定的条件检查事件类型和生成事件的实体，
    #并调用相应的处理函数。如果处理函数返回True，则表示后续应用程序应跳过该事件。
    def _dispatch(self, node, event: Event) -> Optional[bool]:
        """
                process the event on the node.

                Args:
                    eventTypeList：event_type
                    byList: the entity or application list that causes this event
                    handler the eventTypeList handler
                    node (QNode): the node that will handle this event
                    event (Event): the event

                Return:
                    skip (bool, None): if skip is True, further applications will not handle this event
                """
        for elem in self._dispatch_dict:
            eventTypeList = elem[0]
            byList = elem[1]
            handler = elem[2]
            flag_et = False
            flag_by = False
            if len(eventTypeList) > 0:
                for et in eventTypeList:
                    if isinstance(event, et):
                        flag_et = True
            else:
                flag_et = True

            if len(byList) == 0 or event.by in byList:
                flag_by = True

            if flag_et and flag_by:
                skip = handler(node, event)
                if skip is True:
                    return skip
        return False

    # 将处理函数添加到分派器中。
    # 它接受一个处理函数、一个要匹配的事件类型列表和一个生成事件的实体列表。
    # 它将处理函数和相应的事件匹配条件追加到_dispatch_dict中。
    def add_handler(self, handler, EventTypeList: List = [], ByList: List = []):
        """
        Add a handler function to the dispather.

        Args:
            handler: The handler to process the event.
                It is an object method whose function signature is the same to ``handle`` function.
            EventTypeList: a list of Event Class Type. An empty list meaning to match all events.
            ByList: a list of Entities, QNodes or Applications, that generates this event.
                An empty list meaning to match all entities.
        """
        elem = (EventTypeList, ByList, handler)
        self._dispatch_dict.append(elem)

    def get_node(self):
        """zxx
        get the node that runs this application

        Returns:
            the quantum node
        """
        return self._node

    def get_simulator(self):
        """
        get the simulator

        Returns:
            the simulator
        """
        return self._simulator
