#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
增量添加新笔记脚本
功能：向已有知识库中添加新的笔记块
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import *
from build_knowledge_base import KnowledgeBase


def add_new_notes_from_json(new_json_path: Path):
    """
    从新的 JSON 文件添加笔记

    Args:
        new_json_path: 新笔记的 JSON 文件路径
    """
    # 加载已有知识库
    print("加载已有知识库...")
    kb = KnowledgeBase(auto_load=True)

    # 加载新笔记
    print(f"加载新笔记: {new_json_path}")
    with open(new_json_path, 'r', encoding='utf-8') as f:
        new_data = json.load(f)

    if 'chunks' in new_data:
        new_chunks = new_data['chunks']
    elif isinstance(new_data, list):
        new_chunks = new_data
    else:
        new_chunks = [new_data]

    # 添加新笔记
    added = kb.add_notes(new_chunks, auto_rebuild=True)

    print(f"\n完成！新增 {added} 个文本块")
    print(f"当前知识库总规模: {len(kb.chunks)} 个文本块")


def add_single_chunk(text: str, topic: str = "", keywords: list = None):
    """
    添加单个文本块

    Args:
        text: 文本内容
        topic: 主题
        keywords: 关键词列表
    """
    kb = KnowledgeBase(auto_load=True)

    new_chunk = {
        "chunk_content": text,
        "semantic_info": {
            "semantic_topic": topic,
            "core_concept": text[:100] if len(text) > 100 else text,
            "keywords": keywords or []
        },
        "qa_pairs": []
    }

    added = kb.add_notes([new_chunk], auto_rebuild=True)
    print(f"已添加，当前知识库共 {len(kb.chunks)} 个文本块")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='增量添加新笔记')
    parser.add_argument('--file', type=str, help='新笔记 JSON 文件路径')
    parser.add_argument('--text', type=str, help='直接添加文本')
    parser.add_argument('--topic', type=str, default='', help='文本主题')

    args = parser.parse_args()

    if args.file:
        add_new_notes_from_json(Path(args.file))
    elif args.text:
        add_single_chunk(args.text, args.topic)
    else:
        print("请指定 --file 或 --text 参数")
        print("示例:")
        print("  python add_notes.py --file new_notes.json")
        print("  python add_notes.py --text '这里是新笔记内容' --topic '新主题'")


if __name__ == "__main__":
    main()