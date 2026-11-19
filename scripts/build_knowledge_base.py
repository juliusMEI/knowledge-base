#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识库构建脚本
功能：从 JSON 文件构建 FAISS 向量索引，支持增量更新
"""

import os
import sys
import json
import pickle
import hashlib
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

from config import *


class KnowledgeBase:
    """可扩展的知识库类"""

    def __init__(self, auto_load: bool = True):
        """
        初始化知识库

        Args:
            auto_load: 是否自动加载已存在的索引
        """
        self.model = None
        self.index = None
        self.chunks = []  # 向量化的文本（用于检索）
        self.original_chunks = []  # 原始文本块
        self.metadatas = []  # 元数据
        self.qa_pairs = []  # QA 对
        self.doc_versions = {}  # 文档版本追踪

        # 加载模型
        self._load_model()

        # 自动加载已有索引
        if auto_load and FAISS_INDEX_PATH.exists() and METADATA_PATH.exists():
            self.load()

    def _load_model(self):
        """加载向量模型"""
        print(f"正在加载向量模型: {EMBEDDING_MODEL}...")

        # 设置缓存目录
        os.environ['HF_HOME'] = str(MODEL_DIR)

        self.model = SentenceTransformer(EMBEDDING_MODEL)

        if USE_GPU:
            self.model = self.model.to('cuda')
            print("已启用 GPU 加速")

        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"模型加载完成，向量维度: {self.dimension}")

    def _compute_doc_version(self, json_path: Path) -> str:
        """计算文档版本（基于文件内容哈希）"""
        with open(json_path, 'rb') as f:
            content = f.read()
        return hashlib.md5(content).hexdigest()

    def load_from_json(
            self,
            json_path: Path = JSON_PATH,
            rebuild: bool = False
    ) -> Dict[str, Any]:
        """
        从 JSON 文件加载知识库数据

        Args:
            json_path: JSON 文件路径
            rebuild: 是否强制重建（忽略已有版本）

        Returns:
            知识库数据
        """
        print(f"\n正在加载 JSON 文件: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 检查是否需要更新
        current_version = self._compute_doc_version(json_path)

        if not rebuild and VERSION_FILE.exists():
            with open(VERSION_FILE, 'r') as f:
                saved_version = f.read().strip()
            if saved_version == current_version and FAISS_INDEX_PATH.exists():
                print("文档未发生变化，跳过重建，直接加载已有索引")
                self.load()
                return data

        # 解析 chunks
        if 'chunks' in data:
            chunks = data['chunks']
        elif isinstance(data, list):
            chunks = data
        else:
            chunks = [data]

        print(f"发现 {len(chunks)} 个文本块")

        # 清空现有数据
        self.chunks = []
        self.original_chunks = []
        self.metadatas = []
        self.qa_pairs = []

        # 提取数据
        for chunk in chunks:
            # 获取原文
            original = chunk.get('chunk_content', chunk.get('text', str(chunk)))
            self.original_chunks.append(original)

            # 获取语义信息
            semantic_info = chunk.get('semantic_info', {})

            # 构建增强文本（用于向量化，提高检索准确率）
            enhanced_parts = []
            if semantic_info.get('semantic_topic'):
                enhanced_parts.append(f"【主题】{semantic_info['semantic_topic']}")
            if semantic_info.get('core_concept'):
                enhanced_parts.append(f"【核心】{semantic_info['core_concept']}")
            if semantic_info.get('keywords'):
                enhanced_parts.append(f"【关键词】{', '.join(semantic_info['keywords'])}")
            enhanced_parts.append(f"【原文】{original}")

            enhanced_text = '\n'.join(enhanced_parts)
            self.chunks.append(enhanced_text)

            # 存储元数据
            self.metadatas.append({
                'chunk_id': chunk.get('chunk_id', len(self.metadatas) + 1),
                'original_content': original,
                'semantic_topic': semantic_info.get('semantic_topic', ''),
                'core_concept': semantic_info.get('core_concept', ''),
                'keywords': semantic_info.get('keywords', []),
                'source': chunk.get('source', ''),
                'page_num': chunk.get('page_num')
            })

            # 存储 QA 对
            self.qa_pairs.append(chunk.get('qa_pairs', []))

        # 保存版本信息
        with open(VERSION_FILE, 'w') as f:
            f.write(current_version)

        print(f"数据加载完成，共 {len(self.chunks)} 个文本块")
        return data

    def build_index(self, batch_size: int = BATCH_SIZE):
        """
        构建 FAISS 向量索引
        """
        if not self.chunks:
            raise ValueError("没有可用的文本块，请先调用 load_from_json()")

        print(f"\n正在向量化 {len(self.chunks)} 个文本块...")

        # 批量编码
        all_embeddings = []
        for i in range(0, len(self.chunks), batch_size):
            batch = self.chunks[i:i + batch_size]
            embeddings = self.model.encode(batch, show_progress_bar=True)
            all_embeddings.append(embeddings)

        # 合并向量
        chunk_embeddings = np.vstack(all_embeddings).astype('float32')
        print(f"向量矩阵形状: {chunk_embeddings.shape}")

        # 创建 FAISS 索引
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(chunk_embeddings)
        print(f"索引构建完成，共 {self.index.ntotal} 个向量")

        # 保存索引
        self.save()

    def save(self):
        """保存索引和元数据"""
        if self.index is None:
            print("索引未构建，跳过保存")
            return

        # 保存 FAISS 索引
        faiss.write_index(self.index, str(FAISS_INDEX_PATH))
        print(f"索引已保存: {FAISS_INDEX_PATH}")

        # 保存元数据
        metadata = {
            'chunks': self.chunks,
            'original_chunks': self.original_chunks,
            'metadatas': self.metadatas,
            'qa_pairs': self.qa_pairs,
            'dimension': self.dimension,
            'version': self._get_version(),
            'created_at': datetime.now().isoformat(),
            'total_chunks': len(self.chunks)
        }

        with open(METADATA_PATH, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"元数据已保存: {METADATA_PATH}")

    def load(self):
        """加载已有索引"""
        if not FAISS_INDEX_PATH.exists():
            print(f"索引文件不存在: {FAISS_INDEX_PATH}")
            return False

        # 加载 FAISS 索引
        self.index = faiss.read_index(str(FAISS_INDEX_PATH))

        # 加载元数据
        with open(METADATA_PATH, 'rb') as f:
            metadata = pickle.load(f)

        self.chunks = metadata['chunks']
        self.original_chunks = metadata.get('original_chunks', [])
        self.metadatas = metadata['metadatas']
        self.qa_pairs = metadata.get('qa_pairs', [])
        self.dimension = metadata.get('dimension', self.dimension)

        print(f"索引加载完成，共 {len(self.chunks)} 个文本块")
        return True

    def _get_version(self) -> str:
        """获取当前版本"""
        if VERSION_FILE.exists():
            with open(VERSION_FILE, 'r') as f:
                return f.read().strip()
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def search(
            self,
            query: str,
            k: int = DEFAULT_K,
            threshold: float = SIMILARITY_THRESHOLD,
            return_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        检索最相关的文本块

        Args:
            query: 查询文本
            k: 返回结果数量
            threshold: 相似度阈值
            return_metadata: 是否返回元数据

        Returns:
            检索结果列表
        """
        if self.index is None:
            raise ValueError("索引未构建，请先调用 build_index()")

        # 向量化查询
        query_embedding = self.model.encode([query]).astype('float32')

        # 检索（多取一些，用于过滤）
        search_k = min(k * 2, len(self.chunks))
        distances, indices = self.index.search(query_embedding, search_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1 or idx >= len(self.chunks):
                continue

            similarity = float(distances[0][i])
            if similarity < threshold:
                continue

            result = {
                'rank': len(results) + 1,
                'similarity': similarity,
                'chunk_id': idx,
                'text': self.original_chunks[idx] if idx < len(self.original_chunks) else self.chunks[idx]
            }

            if return_metadata and idx < len(self.metadatas):
                result['metadata'] = self.metadatas[idx]
                if idx < len(self.qa_pairs):
                    result['qa_pairs'] = self.qa_pairs[idx]

            results.append(result)

            if len(results) >= k:
                break

        return results

    def add_notes(
            self,
            new_chunks: List[Dict[str, Any]],
            auto_rebuild: bool = True
    ) -> int:
        """
        增量添加新的笔记块

        Args:
            new_chunks: 新添加的 chunk 列表，格式与 JSON 中的 chunk 一致
            auto_rebuild: 是否自动重建索引

        Returns:
            添加的数量
        """
        if not new_chunks:
            return 0

        print(f"\n正在添加 {len(new_chunks)} 个新文本块...")

        new_vectors = []
        new_chunks_text = []
        new_original = []
        new_metadatas = []
        new_qa_pairs = []

        for chunk in new_chunks:
            # 获取原文
            original = chunk.get('chunk_content', chunk.get('text', str(chunk)))
            new_original.append(original)

            # 语义信息
            semantic_info = chunk.get('semantic_info', {})

            # 构建增强文本
            enhanced_parts = []
            if semantic_info.get('semantic_topic'):
                enhanced_parts.append(f"【主题】{semantic_info['semantic_topic']}")
            if semantic_info.get('core_concept'):
                enhanced_parts.append(f"【核心】{semantic_info['core_concept']}")
            if semantic_info.get('keywords'):
                enhanced_parts.append(f"【关键词】{', '.join(semantic_info['keywords'])}")
            enhanced_parts.append(f"【原文】{original}")

            enhanced_text = '\n'.join(enhanced_parts)
            new_chunks_text.append(enhanced_text)

            # 向量化
            vector = self.model.encode([enhanced_text]).astype('float32')
            new_vectors.append(vector[0])

            # 元数据
            new_metadatas.append({
                'chunk_id': len(self.metadatas) + len(new_metadatas) + 1,
                'original_content': original,
                'semantic_topic': semantic_info.get('semantic_topic', ''),
                'core_concept': semantic_info.get('core_concept', ''),
                'keywords': semantic_info.get('keywords', []),
                'source': chunk.get('source', 'new_added'),
                'added_at': datetime.now().isoformat()
            })

            new_qa_pairs.append(chunk.get('qa_pairs', []))

        # 添加到内存
        self.chunks.extend(new_chunks_text)
        self.original_chunks.extend(new_original)
        self.metadatas.extend(new_metadatas)
        self.qa_pairs.extend(new_qa_pairs)

        # 重建索引
        if auto_rebuild and self.index is not None:
            # 获取所有向量
            all_embeddings = self.model.encode(self.chunks, show_progress_bar=True).astype('float32')
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(all_embeddings)
            print(f"索引已重建，共 {self.index.ntotal} 个向量")

        # 保存
        self.save()

        print(f"成功添加 {len(new_chunks)} 个新文本块")
        return len(new_chunks)

    def get_info(self) -> Dict[str, Any]:
        """获取知识库信息"""
        return {
            'total_chunks': len(self.chunks),
            'total_original_chunks': len(self.original_chunks),
            'total_qa_pairs': sum(len(qa) for qa in self.qa_pairs),
            'dimension': self.dimension,
            'index_size': self.index.ntotal if self.index else 0,
            'version': self._get_version()
        }


class KnowledgeBaseQA:
    """知识库问答接口"""

    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def ask(
            self,
            question: str,
            k: int = DEFAULT_K,
            include_qa: bool = False
    ) -> Dict[str, Any]:
        """
        提问

        Args:
            question: 用户问题
            k: 检索结果数量
            include_qa: 是否包含预生成的 QA 对

        Returns:
            问答结果
        """
        results = self.kb.search(question, k=k)

        # 构建上下文
        context_parts = []
        for i, r in enumerate(results):
            context_parts.append(f"[{i + 1}] (相似度: {r['similarity']:.4f})")
            context_parts.append(r['text'])
            context_parts.append("")

        return {
            'question': question,
            'retrieved_chunks': results,
            'context': '\n'.join(context_parts),
            'has_qa': include_qa and any(r.get('qa_pairs') for r in results)
        }

    def interactive(self):
        """交互式问答"""
        print("\n" + "=" * 60)
        print("知识库问答系统")
        print(f"知识库规模: {self.kb.get_info()['total_chunks']} 个文本块")
        print("输入 'q' 退出, 'info' 查看详情, 'search' 自定义检索")
        print("=" * 60)

        while True:
            query = input("\n问题: ").strip()

            if query.lower() == 'q':
                print("再见！")
                break

            if query.lower() == 'info':
                info = self.kb.get_info()
                print(f"\n知识库信息:")
                for k, v in info.items():
                    print(f"  {k}: {v}")
                continue

            if query.lower() == 'search':
                print("\n请输入搜索关键词: ", end='')
                keyword = input().strip()
                if keyword:
                    results = self.kb.search(keyword, k=10)
                    print(f"\n找到 {len(results)} 个相关结果:")
                    for r in results[:10]:
                        print(f"\n[相似度: {r['similarity']:.4f}]")
                        print(f"{r['text'][:300]}...")
                continue

            if not query:
                continue

            # 正常问答
            result = self.ask(query)

            print(f"\n找到 {len(result['retrieved_chunks'])} 个相关片段:\n")
            for i, chunk in enumerate(result['retrieved_chunks']):
                print(f"--- 相关片段 {i + 1} (相似度: {chunk['similarity']:.4f}) ---")
                print(chunk['text'])
                if chunk.get('qa_pairs'):
                    print("\n相关问答:")
                    for qa in chunk['qa_pairs'][:2]:
                        print(f"  Q: {qa.get('question', '')}")
                        print(f"  A: {qa.get('answer', '')[:200]}...")
                print()


def build_from_json():
    """从 JSON 构建知识库（主入口）"""
    kb = KnowledgeBase(auto_load=False)

    # 加载数据
    kb.load_from_json(JSON_PATH)

    # 构建索引
    kb.build_index()

    # 保存
    kb.save()

    print("\n" + "=" * 60)
    print("知识库构建完成！")
    print(f"文本块数量: {len(kb.chunks)}")
    print(f"索引文件: {FAISS_INDEX_PATH}")
    print(f"元数据文件: {METADATA_PATH}")
    print("=" * 60)

    return kb


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='知识库管理工具')
    parser.add_argument('--rebuild', action='store_true', help='强制重建索引')
    parser.add_argument('--info', action='store_true', help='显示知识库信息')
    parser.add_argument('--search', type=str, help='搜索关键词')
    parser.add_argument('--interactive', action='store_true', help='交互式问答')

    args = parser.parse_args()

    # 检查是否存在索引
    if FAISS_INDEX_PATH.exists() and METADATA_PATH.exists() and not args.rebuild:
        kb = KnowledgeBase(auto_load=True)
    else:
        kb = build_from_json()

    if args.info:
        info = kb.get_info()
        print("\n知识库信息:")
        for k, v in info.items():
            print(f"  {k}: {v}")

    elif args.search:
        results = kb.search(args.search, k=10)
        print(f"\n搜索 \"{args.search}\" 结果:")
        for r in results:
            print(f"\n[相似度: {r['similarity']:.4f}]")
            print(r['text'][:500])
            if len(r['text']) > 500:
                print("...")

    elif args.interactive:
        qa = KnowledgeBaseQA(kb)
        qa.interactive()

    else:
        qa = KnowledgeBaseQA(kb)
        qa.interactive()


if __name__ == "__main__":
    main()