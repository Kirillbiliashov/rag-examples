import argparse
import asyncio
from typing import Any, Dict, List, Tuple, cast

import fitz
import numpy as np
from llama_index.core.bridge.pydantic import Field
from llama_index.core.embeddings.multi_modal_base import MultiModalEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.vector_stores import (
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryResult,
)
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


class CustomVectorStore(BasePydanticVectorStore):
    """Simple custom Vector Store.

    Stores documents in a simple in-memory dict.

    """

    stores_text: bool = True
    node_dict: Dict[str, BaseNode] = Field(default_factory=dict)

    @property
    def client(self) -> Any:
        """Get client."""
        return None

    def get(self, text_id: str) -> List[float]:
        """Get embedding."""
        return self.node_dict[text_id]

    def add(
        self,
        nodes: List[BaseNode],
    ) -> List[str]:
        """Add nodes to index."""
        for node in nodes:
            self.node_dict[node.node_id] = node

    def delete(self, node_id: str, **delete_kwargs: Any) -> None:
        """
        Delete nodes using with node_id.

        Args:
            node_id: str

        """
        del self.node_dict[node_id]

    def query(
        self,
        query: VectorStoreQuery,
        **kwargs: Any,
    ) -> VectorStoreQueryResult:
        """Get nodes for response."""
        # 1. First filter by metadata
        nodes = self.node_dict.values()
        if query.filters is not None:
            nodes = self.__filter_nodes(nodes, query.filters)
        if len(nodes) == 0:
            result_nodes = []
            similarities = []
            node_ids = []
        else:
            # 2. Then perform semantic search
            similarities, node_ids = self.__dense_search(query, nodes)
            result_nodes = [self.node_dict[node_id] for node_id in node_ids]
        return VectorStoreQueryResult(
            nodes=result_nodes, similarities=similarities, ids=node_ids
        )

    def persist(self, persist_path, fs=None) -> None:
        """Persist the SimpleVectorStore to a directory.

        NOTE: we are not implementing this for now.

        """
        pass


    def __dense_search(self, query: VectorStoreQuery, nodes: List[BaseNode]):
        """Dense search."""
        query_embedding = cast(List[float], query.query_embedding)
        doc_embeddings = [n.embedding for n in nodes]
        doc_ids = [n.node_id for n in nodes]
        return self.__get_top_k_embeddings(
            query_embedding,
            doc_embeddings,
            doc_ids,
            similarity_top_k=query.similarity_top_k,
        )


    def __get_top_k_embeddings(
        self,
        query_embedding: List[float],
        doc_embeddings: List[List[float]],
        doc_ids: List[str],
        similarity_top_k: int = 5,
    ) -> Tuple[List[float], List]:
        """Get top nodes by similarity to the query."""
        # dimensions: D
        qembed_np = np.array(query_embedding)
        # dimensions: N x D
        dembed_np = np.array(doc_embeddings)
        # dimensions: N
        dproduct_arr = np.dot(dembed_np, qembed_np)
        # dimensions: N
        norm_arr = np.linalg.norm(qembed_np) * np.linalg.norm(
            dembed_np, axis=1, keepdims=False
        )
        # dimensions: N
        cos_sim_arr = dproduct_arr / norm_arr

        # now we have the N cosine similarities for each document
        # sort by top k cosine similarity, and return ids
        tups = [(cos_sim_arr[i], doc_ids[i]) for i in range(len(doc_ids))]
        sorted_tups = sorted(tups, key=lambda t: t[0], reverse=True)

        sorted_tups = sorted_tups[:similarity_top_k]

        result_similarities = [s for s, _ in sorted_tups]
        result_ids = [n for _, n in sorted_tups]
        return result_similarities, result_ids


    def __filter_nodes(self, nodes: List[BaseNode], filters: MetadataFilters):
        filtered_nodes = []
        for node in nodes:
            matches = True
            for f in filters.filters:
                if f.key not in node.metadata:
                    matches = False
                    continue
                if f.value != node.metadata[f.key]:
                    matches = False
                    continue
            if matches:
                filtered_nodes.append(node)
        return filtered_nodes


class CustomVectorStorePipeline:
    """Parse documents into nodes and query them via a CustomVectorStore."""

    def __init__(
        self,
        vector_store: CustomVectorStore,
        embed_model: MultiModalEmbedding,
        chunk_size: int = 1024,
    ) -> None:
        self.vector_store = vector_store
        self.embed_model = embed_model
        self.text_parser = SentenceSplitter(
            chunk_size=chunk_size,
            # separator=" ",
        )

    def ingest(self, file_path: str) -> None:
        nodes = self._parse_doc_into_nodes(file_path)
        self.vector_store.add(nodes)

    def _parse_doc_into_nodes(self, file_path: str) -> List[TextNode]:
        doc = fitz.open(file_path)

        text_chunks = []
        # maintain relationship with source doc index, to help inject doc metadata in (3)
        doc_idxs = []
        for doc_idx, page in enumerate(doc):
            page_text = page.get_text("text")
            cur_text_chunks = self.text_parser.split_text(page_text)
            text_chunks.extend(cur_text_chunks)
            doc_idxs.extend([doc_idx] * len(cur_text_chunks))

        nodes = []
        for idx, text_chunk in enumerate(text_chunks):
            node = TextNode(
                text=text_chunk,
            )
            src_doc_idx = doc_idxs[idx]
            src_page = doc[src_doc_idx]
            nodes.append(node)

        for node in nodes:
            node_embedding = self.embed_model.get_text_embedding(
                node.get_content(metadata_mode="all")
            )
            node.embedding = node_embedding

        return nodes

    def query(
        self, query_str: str, similarity_top_k: int = 2
    ) -> VectorStoreQueryResult:
        query_embedding = self.embed_model.get_query_embedding(query_str)
        query_obj = VectorStoreQuery(
            query_embedding=query_embedding, similarity_top_k=similarity_top_k
        )
        return self.vector_store.query(query_obj)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a PDF into a custom in-memory vector store and query it."
    )
    parser.add_argument(
        "--file-path", required=True, help="Path to the PDF file to ingest."
    )
    parser.add_argument(
        "--query", required=True, help="Query string to run against the index."
    )
    return parser.parse_args()


async def main():
    args = _parse_args()

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    vector_store = CustomVectorStore()
    pipeline = CustomVectorStorePipeline(
        vector_store=vector_store,
        embed_model=embed_model,
    )

    pipeline.ingest(args.file_path)

    query_result = pipeline.query(args.query)
    for similarity, node in zip(query_result.similarities, query_result.nodes):
        print(
            "\n----------------\n"
            f"[Node ID {node.node_id}] Similarity: {similarity}\n\n"
            f"{node.get_content(metadata_mode='all')}"
            "\n----------------\n\n"
        )


# index = VectorStoreIndex.from_vector_store(vector_store)
# query_engine = index.as_query_engine()
# response = query_engine.query(query_str)
# print(f"query response: {str(response)}")


asyncio.run(main())
