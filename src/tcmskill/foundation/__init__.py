"""底座（v8）：全训练集医案检索 + 按覆盖症状数排序的候选药表 + 不强制引用的开方，核查放到事后评分。

放在子包里，不改动 knowledge*.py 等既有模块：既有训练 / 冷冻评测会校验这些文件的哈希，
改动它们会让旧运行目录无法续跑或评测。
"""
from .policy import FOUNDATION_RX_SYSTEM, FoundationPolicy, install_mock_handler
from .retrieval import FoundationRetriever, render_cases, render_table
from .signal import measure_run, signal_report

__all__ = ["FOUNDATION_RX_SYSTEM", "FoundationPolicy", "FoundationRetriever", "install_mock_handler",
           "measure_run", "render_cases", "render_table", "signal_report"]
