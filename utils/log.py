"""
实现一个日志类，支持多线程环境下的日志记录，保存日志文件到指定路径，并且可以设置日志级别和格式。
日志级别包括：
    DEBUG、INFO、WARNING、ERROR、CRITICAL。
日志格式默认为：
    %(asctime)s - %(levelname)s: %(message)s
注意：
    1.为什么不用print，而要用logging记录日志？
        - print只能输出到控制台，不能持久化存储，不方便调试和维护;
        - logging可以输出日志到文件，支持不同的日志级别，方便调试和维护;
    2.直接复制粘贴代码，这是一个很常用的日志类，可以直接使用，几乎不需要修改。
    3.日志级别由低到高分别是：

        DEBUG: 最详细信息，程序在自言自语。
        INFO: 正常运行信息，程序正常汇报工作。
        WARNING: 警告信息，有风险还能运行，程序警告可能有问题。
        ERROR: 错误信息，程序出错、无法正常运行。
        CRITICAL: 严重错误信息，程序彻底挂了、完全无法运行。

    4.不同阶段如何设置日志级别, 系统只记录不低于当前级别的日志:
        开发测试阶段: DEBUG / INFO 方便排查问题
        正式上线阶段: INFO / WARNING 防止日志文件过大

"""


# -*- coding: utf-8 -*-
import logging
import os
import pandas as pd
import datetime

class Logger(object):
    # 日志级别（五个级别）关系映射
    level_relations = {
        'debug': logging.DEBUG,
        'info': logging.INFO,
        'warning': logging.WARNING,
        'error': logging.ERROR,
        'crit': logging.CRITICAL
    }
    # 设置日志级别为info（不设置时 默认级别为'warning'）
    def __init__(self, root_path, log_name, level='info', fmt='%(asctime)s - %(levelname)s: %(message)s'):
        # 指定日志保存的路径
        self.root_path = root_path

        # 初始logger名称和格式
        self.log_name = log_name

        # 初始格式
        self.fmt = fmt

        # 先声明一个 Logger 对象
        self.logger = logging.getLogger(log_name)

        # 设置日志级别
        self.logger.setLevel(self.level_relations.get(level))

    def get_logger(self):
        # 指定对应的 Handler 为 FileHandler 对象， 这个可适用于多线程情况
        path = os.path.join(self.root_path, 'log')                 # 在用户指定路径root_path后加‘/log’
        os.makedirs(path, exist_ok=True)
        file_name = os.path.join(path, self.log_name + '.log')     # 在用户指定文件名log_name后加‘.log’
        rotate_handler = logging.FileHandler(file_name, encoding="utf-8", mode="a")

        # Handler 对象 rotate_handler 的输出格式(年月日时分秒)
        formatter = logging.Formatter(self.fmt)
        rotate_handler.setFormatter(formatter)

        # 将rotate_handler添加到Logger
        self.logger.addHandler(rotate_handler)

        return self.logger

if __name__ == '__main__':
    new_name = 'train_' + pd.to_datetime(datetime.datetime.now()).strftime('%Y%m%d%H%M%S')
    logger = Logger('../', new_name).get_logger()

