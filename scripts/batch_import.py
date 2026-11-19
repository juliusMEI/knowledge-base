#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量导入多个 JSON 文件到知识库
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import *
from build_knowledge_base import KnowledgeBase


def batch_import(json_files: list):
    """
    批量导入多个 JSON 文件

    Args:
        json_files: JSON 文件路径列表
    """
    kb = KnowledgeBase(auto_load=True)

    all_new_chunks = []

    for file_path in json_files:
        print(f"读取: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if 'chunks' in data:
            chunks = data['chunks']
        elif isinstance(data, list):
            chunks = data
        else:
            chunks = [data]

        # 标记来源
        for chunk in chunks:
            chunk['source'] = Path(file_path).stem

        all_new_chunks.extend(chunks)
        print(f"  - 添加 {len(chunks)} 个文本块")

    if all_new_chunks:
        added = kb.add_notes(all_new_chunks, auto_rebuild=True)
        print(f"\n总计导入 {added} 个新文本块")
        print(f"当前知识库总规模: {len(kb.chunks)} 个文本块")
    else:
        print("没有新数据需要导入")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='批量导入 JSON 文件')
    parser.add_argument('files', nargs='+', help='JSON 文件路径列表')

    args = parser.parse_args()
    batch_import(args.files)