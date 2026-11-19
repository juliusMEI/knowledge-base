"""检索质量评估包。

只做两件事：生成评估集（黄金集或从结构派生的 silver 集）、跑分并落库。
分块/检索逻辑不在这里，避免"为了评估改生产代码"。
"""
from __future__ import annotations

__all__ = ["bench"]
