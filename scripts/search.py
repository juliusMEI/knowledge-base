#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速搜索脚本
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from build_knowledge_base import KnowledgeBase


def main():
    import argparse

    parser = argparse.ArgumentParser(description='知识库搜索')
    parser.add_argument('query', type=str, help='搜索关键词')
    parser.add_argument('-k', '--top', type=int, default=5, help='返回结果数量')
    parser.add_argument('-v', '--verbose', action='store_true', help='显示详细信息')

    args = parser.parse_args()

    # 加载知识库
    kb = KnowledgeBase(auto_load=True)

    # 搜索
    results = kb.search(args.query, k=args.top)

    print(f"\n搜索: {args.query}")
    print(f"找到 {len(results)} 个相关结果\n")
    print("=" * 60)

    for i, r in enumerate(results):
        print(f"\n[{i + 1}] 相似度: {r['similarity']:.4f}")

        if args.verbose and r.get('metadata'):
            meta = r['metadata']
            if meta.get('semantic_topic'):
                print(f"主题: {meta['semantic_topic']}")
            if meta.get('keywords'):
                print(f"关键词: {', '.join(meta['keywords'])}")

        print("-" * 40)
        print(r['text'])

        if args.verbose and r.get('qa_pairs'):
            print("\n相关问答:")
            for qa in r['qa_pairs'][:2]:
                print(f"  Q: {qa.get('question', '')}")
                print(f"  A: {qa.get('answer', '')[:200]}...")

        print()


if __name__ == "__main__":
    main()