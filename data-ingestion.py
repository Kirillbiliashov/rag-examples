import argparse
import asyncio
import os
from typing import List

from dotenv import load_dotenv

load_dotenv()

import fitz
from pinecone import Pinecone, ServerlessSpec
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.embeddings.multi_modal_base import MultiModalEmbedding
from llama_index.core.llms import LLM
from llama_index.llms.ollama import Ollama

class PDFIngestionPipeline:
    """Ingest a PDF into a vector store and query it."""

    INDEX_NAME = "llamaindex-rag-fs"
    EMBEDDING_DIMENSION = 384

    def __init__(
        self,
        vector_store: PineconeVectorStore,
        embed_model: MultiModalEmbedding,
        llm: LLM,
        chunk_size: int = 1024,
    ) -> None:
        self.vector_store = vector_store
        self.embed_model = embed_model
        self.llm = llm
        self.text_parser = SentenceSplitter(chunk_size=chunk_size)

    @classmethod
    def from_pinecone(
        cls,
        pc: Pinecone,
        embed_model: MultiModalEmbedding,
        llm: LLM,
        chunk_size: int = 1024,
        delete_existing: bool = True,
    ) -> "PDFIngestionPipeline":
        pinecone_index = cls._initialize_pinecone_index(pc, delete_existing)
        vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
        return cls(
            vector_store=vector_store,
            embed_model=embed_model,
            llm=llm,
            chunk_size=chunk_size,
        )

    @classmethod
    def _initialize_pinecone_index(cls, pc: Pinecone, delete_existing: bool):
        if not delete_existing:
            return pc.Index(cls.INDEX_NAME)

        pc.delete_index(cls.INDEX_NAME)

        if cls.INDEX_NAME not in pc.list_indexes().names():
            pc.create_index(
                cls.INDEX_NAME,
                dimension=cls.EMBEDDING_DIMENSION,
                metric="euclidean",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

        return pc.Index(cls.INDEX_NAME)

    def _load_nodes(self, file_path: str) -> List[TextNode]:
        doc = fitz.open(file_path)
        nodes: List[TextNode] = []
        for page in doc:
            page_text = page.get_text("text")
            for chunk in self.text_parser.split_text(page_text):
                nodes.append(TextNode(text=chunk))
        return nodes

    def _embed_nodes(self, nodes: List[TextNode]) -> None:
        for node in nodes:
            node.embedding = self.embed_model.get_text_embedding(
                node.get_content(metadata_mode="all")
            )

    def ingest(self, file_path: str) -> VectorStoreIndex:
        nodes = self._load_nodes(file_path)
        self._embed_nodes(nodes)
        self.vector_store.add(nodes)
        return VectorStoreIndex.from_vector_store(self.vector_store, embed_model=self.embed_model)

    def query(self, index: VectorStoreIndex, query_str: str) -> str:
        return str(index.as_query_engine(llm=self.llm).query(query_str))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest a PDF into Pinecone and run a query against it."
    )
    parser.add_argument(
        "--file-path", required=True, help="Path to the PDF file to ingest."
    )
    parser.add_argument(
        "--query", required=True, help="Query string to run against the index."
    )
    return parser.parse_args()


async def main_async() -> None:
    args = _parse_args()

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    llm = Ollama(model="phi3", request_timeout=300.0, temperature=0.1, context_window=2048, verbose=True,)
    pipeline = PDFIngestionPipeline.from_pinecone(
        pc=pc,
        embed_model=embed_model,
        llm=llm,
    )
    index = pipeline.ingest(args.file_path)
    print(pipeline.query(index, args.query))


asyncio.run(main_async())
