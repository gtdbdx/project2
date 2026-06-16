
import time
from typing import Optional
from .ts import Time, default_accuracy
from .event import Event
from .pool import DefaultEventPool
from utils import log as log
import simulator.ts as ts

default_start_second = 0.0
default_end_second = 60.0


class Simulator(object):
    """
    The discrete-event driven simulator core
    """

    def __init__(self, start_second: float = default_start_second,
                 end_second: float = default_end_second,
                 accuracy: int = default_accuracy):
        """
        Args:
            start_second (float): the start second of the simulation
            end_second (float): the end second of the simulation
            accuracy (int): the number of time slots per second
        """
        self.accuracy = accuracy
        ts.default_accuracy = accuracy
        print("simulator")
        self.ts: Time = self.time(sec=start_second)
        self.te: Time = self.time(sec=end_second)
        self.time_spend: float = 0

        self.event_pool = DefaultEventPool(self.ts, self.te)
        self.status = {}
        self.total_events = 0

        self.watch_event = {}

    @property#装饰器模式，将tc方法修饰为属性
    def current_time(self) -> Time:
        '''
        Get the current time of the simulation

        Returns:
            (Time) the current time
        '''
        return self.event_pool.current_time

    @property#装饰器模式，将tc方法修饰为属性
    def tc(self) -> Time:
        """
        The alias of `current_time`
        """
        return self.current_time

    def time(self, time_slot: Optional[int] = None, sec: Optional[float] = None) -> Time:
        """
        Produce a ``Time`` using ``time_slot`` or ``sec``

        Args:
            time_slot (Optional[int]): the time slot
            sec (Optional[float]): the second
        Returns:
            the produced ``Time`` object
        """
        if time_slot is not None:
            return Time(time_slot=time_slot, accuracy=self.accuracy)
        return Time(sec=sec, accuracy=self.accuracy)

    def add_event(self, event: Event) -> None:
        '''
        Add an ``event`` into simulator event pool.
        :param event: the inserting event
        '''
        if self.event_pool.add_event(event):
            self.total_events += 1

    # def run(self) -> None:
    #     '''
    #     Run the simulate
    #     '''
    #     log.debug("simulation started.")
    #
    #     trs = time.time()
    #     event = self.event_pool.next_event()
    #     while event is not None:
    #         if not event.is_canceled:
    #             event.invoke()
    #             monitor_list = self.watch_event.get(event.__class__, [])
    #             for m in monitor_list:
    #                 m.handle(event)
    #         event = self.event_pool.next_event()
    #
    #     tre = time.time()
    #     self.time_spend = tre - trs
    #     log.debug("simulation finished.")
    #
    #     if tre - trs == 0:
    #         log.debug(f"runtime {tre - trs}, {self.total_events} events,\
    #             sim_time {self.te.sec - self.ts.sec}, xINF")
    #     else:
    #         log.debug(f"runtime {tre - trs}, {self.total_events} events,\
    #             sim_time {self.te.sec - self.ts.sec}, x{(self.te.sec - self.ts.sec)/(tre-trs)}")
    # 开始仿真并记录起始时间。
    # 循环获取下一个事件，直到没有更多事件。
    # 如果事件没有被取消，则执行事件操作。
    # 处理事件监视器，将事件传递给相关的监视器进行处理。
    # 获取下一个事件，重复步骤3 - 4。
    # 记录结束时间，并计算仿真运行时间。
    # 输出日志，包括运行时间、事件数量和仿真时间。
    # 仿真结束。
    def run(self) -> None:
        '''
        Run the simulation
        '''
        log.debug("simulation started.")

        # 记录开始时间
        trs = time.time()

        # 获取下一个事件
        event = self.event_pool.next_event()
        while event is not None:
            if not event.is_canceled:
                # 执行事件
                event.invoke()

                # 处理事件监视器
                monitor_list = self.watch_event.get(event.__class__, [])
                for m in monitor_list:
                    m.handle(event)

            # 获取下一个事件
            event = self.event_pool.next_event()

        # 记录结束时间
        tre = time.time()
        self.time_spend = tre - trs
        log.debug("simulation finished.")

        # 计算运行时间和事件数量，并输出日志
        if tre - trs == 0:
            log.debug(f"runtime {tre - trs}, {self.total_events} events,\
                sim_time {self.te.sec - self.ts.sec}, xINF")
        else:
            log.debug(f"runtime {tre - trs}, {self.total_events} events,\
                sim_time {self.te.sec - self.ts.sec}, x{(self.te.sec - self.ts.sec) / (tre - trs)}")