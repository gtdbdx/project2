

import logging
import sys

logger = logging.getLogger("qns")
"""
The default ``logger`` used by SimQN
"""

logger.setLevel(logging.INFO)
handle = logging.StreamHandler(sys.stdout)
logger.addHandler(handle)


def install(s):
    """
    Install the logger to the simulator

    Args:
        s (Simulator): the simulator
    """
    logger._simulator = s

#Debug（调试）：用于输出详细的调试信息，通常用于开发和故障排除阶段。
#Info（信息）：用于输出一般的信息消息，用于跟踪应用程序的运行情况。
#Warning（警告）：用于输出警告消息，表示潜在的问题或异常情况，但不会导致应用程序中断。
#Error（错误）：用于输出错误消息，表示已发生错误但不会导致应用程序终止。
#Critical（严重）：用于输出严重错误消息，表示应用程序遇到了无法继续执行的严重问题。
def debug(msg, *args):
    # Check if the logger object has the "_simulator" attribute
    if hasattr(logger, "_simulator"):
        # If the "_simulator" attribute exists, add the simulator timestamp prefix to the debug message
        logger.debug(f"[{logger._simulator.tc}] " + msg, *args)
    else:
        # If the "_simulator" attribute doesn't exist, log the debug message as it is
        logger.debug(msg, *args)


def info(msg, *args):
    if hasattr(logger, "_simulator"):
        logger.info(f"[{logger._simulator.tc}] " + msg, *args)
    else:
        logger.info(msg, *args)


def error(msg, *args):
    if hasattr(logger, "_simulator"):
        logger.error(f"[{logger._simulator.tc}] " + msg, *args)
    else:
        logger.error(msg, *args)


def warn(msg, *args):
    if hasattr(logger, "_simulator"):
        logger.warn(f"[{logger._simulator.tc}] " + msg, *args)
    else:
        logger.warn(msg, *args)


def critical(msg, *args):
    if hasattr(logger, "_simulator"):
        logger.critical(f"[{logger._simulator.tc}] " + msg, *args)
    else:
        logger.critical(msg, *args)


def monitor(*args, sep: str = ",", with_time: bool = False):
    attrs = list(args)
    if with_time:
        attrs.insert(0, logger._simulator.tc)
    attrs_s = [str(a) for a in attrs]
    msg = sep.join(attrs_s)
    logger.info(msg)
