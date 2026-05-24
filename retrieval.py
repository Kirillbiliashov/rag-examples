from dotenv import load_dotenv

load_dotenv()
import argparse
import asyncio
import os
from typing import Any, List, Optional

from pinecone import Pinecone, ServerlessSpec
from llama_index.vector_stores.pinecone import PineconeVectorStore

from llama_index.readers.file import PyMuPDFReader

from llama_index.core import QueryBundle, StorageContext, VectorStoreIndex
from llama_index.core.embeddings.multi_modal_base import MultiModalEmbedding
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import VectorStoreQuery
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama


class PineconeRetriever(BaseRetriever):
    """Retriever over a pinecone vector store."""

    def __init__(
        self,
        vector_store: PineconeVectorStore,
        embed_model: Any,
        query_mode: str = "default",
        similarity_top_k: int = 2,
    ) -> None:
        """Init params."""
        self._vector_store = vector_store
        self._embed_model = embed_model
        self._query_mode = query_mode
        self._similarity_top_k = similarity_top_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """Retrieve."""
        if query_bundle.embedding is None:
            query_embedding = self._embed_model.get_query_embedding(
                query_bundle.query_str
            )
        else:
            query_embedding = query_bundle.embedding

        vector_store_query = VectorStoreQuery(
            query_embedding=query_embedding,
            similarity_top_k=self._similarity_top_k,
            mode=self._query_mode,
        )
        query_result = self._vector_store.query(vector_store_query)

        nodes_with_scores = []
        for index, node in enumerate(query_result.nodes):
            score: Optional[float] = None
            if query_result.similarities is not None:
                score = query_result.similarities[index]
            nodes_with_scores.append(NodeWithScore(node=node, score=score))

        return nodes_with_scores


class PineconeRetrievalPipeline:
    """Index documents into Pinecone and run retrieval against them."""
    
    INDEX_NAME = "llamaindex-rag-fs"
    EMBEDDING_DIMENSION = 384

    def __init__(
        self,
        vector_store: PineconeVectorStore,
        retriever: PineconeRetriever,
        embed_model: MultiModalEmbedding,
        llm: LLM,
    ) -> None:
        self.vector_store = vector_store
        self.retriever = retriever
        self.embed_model = embed_model
        self.llm = llm
        
    @classmethod
    def _initialize_pinecone_index(cls, pc: Pinecone, delete_existing: bool = True):
        if not delete_existing:
            pinecone_index = pc.Index(cls.INDEX_NAME)
            return pinecone_index
            
        pc.delete_index(cls.INDEX_NAME)
            
        if cls.INDEX_NAME not in pc.list_indexes().names():
            pc.create_index(
                cls.INDEX_NAME,
                dimension=cls.EMBEDDING_DIMENSION,
                metric="euclidean",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            
        pinecone_index = pc.Index(cls.INDEX_NAME)
        
        return pinecone_index
        

    @classmethod
    def from_pinecone(
        cls,
        pc: Pinecone,
        embed_model: MultiModalEmbedding,
        llm: LLM,
        similarity_top_k: int = 2,
        query_mode: str = "default",
    ) -> "PineconeRetrievalPipeline":
        # wipe and recreate the index so every run starts from a clean slate
        pinecone_index = cls._initialize_pinecone_index(pc, delete_existing=True)
        vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
        retriever = PineconeRetriever(
            vector_store,
            embed_model,
            query_mode=query_mode,
            similarity_top_k=similarity_top_k,
        )
        return cls(
            vector_store=vector_store,
            retriever=retriever,
            embed_model=embed_model,
            llm=llm,
        )

    def ingest(self, file_path: str, chunk_size: int = 1024) -> None:
        """Load a PDF, split it into nodes, embed them, and write to Pinecone."""
        loader = PyMuPDFReader()
        documents = loader.load(file_path=file_path)
        splitter = SentenceSplitter(chunk_size=chunk_size)
        nodes = splitter.get_nodes_from_documents(documents)
        for node in nodes:
            node.embedding = self.embed_model.get_text_embedding(
                node.get_content(metadata_mode="all")
            )
        self.vector_store.add(nodes)

    def query_with_engine(self, query_str: str) -> str:
        query_engine = RetrieverQueryEngine.from_args(self.retriever, llm=self.llm)
        response = query_engine.query(query_str)
        return str(response)

    def retrieve_nodes(
        self, query_str: str
    ) -> List[NodeWithScore]:
        retrieved_nodes = self.retriever.retrieve(query_str)
        return retrieved_nodes


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a PDF into Pinecone and retrieve against it."
    )
    parser.add_argument(
        "--file-path", required=True, help="Path to the PDF file to ingest."
    )
    parser.add_argument(
        "--query", required=True, help="Query string to retrieve against."
    )
    return parser.parse_args()


async def main():
    args = _parse_args()

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    llm = Ollama(
        model="phi3",
        request_timeout=300.0,
        temperature=0.1,
        context_window=1099,
        verbose=True,
    )

    pipeline = PineconeRetrievalPipeline.from_pinecone(
        pc=pc,
        embed_model=embed_model,
        llm=llm,
    )
    pipeline.ingest(args.file_path)

    nodes = pipeline.retrieve_nodes(args.query)
    for n in nodes:
        print(f"similarity score: {n.score}")
        print(f"node text: {n.get_content()}")
        print("-" * 40)


asyncio.run(main())
