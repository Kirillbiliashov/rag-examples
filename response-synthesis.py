import argparse
import asyncio
import os
from abc import ABC, abstractmethod
from typing import List

import nest_asyncio

nest_asyncio.apply()

from dotenv import load_dotenv

load_dotenv()

from pinecone import Pinecone, ServerlessSpec

from llama_index.core import PromptTemplate, StorageContext, VectorStoreIndex
from llama_index.core.embeddings.multi_modal_base import MultiModalEmbedding
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.readers.file import PyMuPDFReader
from llama_index.vector_stores.pinecone import PineconeVectorStore


QA_PROMPT = PromptTemplate(
    """\
    Context information is below.
    ---------------------
    {context_str}
    ---------------------
    Given the context information and not prior knowledge, answer the query.
    Query: {query_str}
    Answer: \
    """
)

REFINE_PROMPT = PromptTemplate(
    """\
The original query is as follows: {query_str}
We have provided an existing answer: {existing_answer}
We have the opportunity to refine the existing answer \
(only if needed) with some more context below.
------------
{context_str}
------------
Given the new context, refine the original answer to better answer the query. \
If the context isn't useful, return the original answer.
Refined Answer: \
"""
)


class QueryEngine(ABC):
    """Abstract interface for response synthesis strategies."""

    def __init__(self, retriever: BaseRetriever, llm: LLM) -> None:
        self.retriever = retriever
        self.llm = llm

    @abstractmethod
    def query(self, query_str: str, qa_prompt: PromptTemplate) -> str:
        """Retrieve relevant nodes for the query and synthesize a string response."""
        ...


class StuffQueryEngine(QueryEngine):
    """Concatenate all retrieved context into a single QA prompt."""

    def query(self, query_str: str, qa_prompt: PromptTemplate) -> str:
        retrieved_nodes: List[NodeWithScore] = self.retriever.retrieve(query_str)
        context_str = "\n\n".join([r.get_content() for r in retrieved_nodes])
        fmt_qa_prompt = qa_prompt.format(
            context_str=context_str, query_str=query_str
        )
        return str(self.llm.complete(fmt_qa_prompt))


class CreateRefineQueryEngine(QueryEngine):
    """Create-and-refine: first node uses the QA prompt, subsequent nodes refine."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: LLM,
        refine_prompt: PromptTemplate = REFINE_PROMPT,
    ) -> None:
        super().__init__(retriever, llm)
        self.refine_prompt = refine_prompt

    def query(self, query_str: str, qa_prompt: PromptTemplate) -> str:
        retrieved_nodes: List[NodeWithScore] = self.retriever.retrieve(query_str)
        cur_response = None
        for idx, node in enumerate(retrieved_nodes):
            print(f"[Node {idx}]")
            context_str = node.get_content()
            if idx == 0:
                fmt_prompt = qa_prompt.format(
                    context_str=context_str, query_str=query_str
                )
            else:
                fmt_prompt = self.refine_prompt.format(
                    context_str=context_str,
                    query_str=query_str,
                    existing_answer=str(cur_response),
                )
            cur_response = self.llm.complete(fmt_prompt)
        return str(cur_response)


class TreeSummarizeQueryEngine(QueryEngine):
    """Hierarchical summarization: combine num_children responses per level until one remains."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: LLM,
        num_children: int = 10,
    ) -> None:
        super().__init__(retriever, llm)
        self.num_children = num_children

    def query(self, query_str: str, qa_prompt: PromptTemplate) -> str:
        return asyncio.run(self._aquery(query_str, qa_prompt))

    async def _aquery(self, query_str: str, qa_prompt: PromptTemplate) -> str:
        retrieved_nodes = await self.retriever.aretrieve(query_str)
        print(f"nodes length: {len(retrieved_nodes)}")
        fmt_prompts = []
        for node in retrieved_nodes:
            context_str = node.get_content()
            fmt_qa_prompt = qa_prompt.format(
                context_str=context_str, query_str=query_str
            )
            fmt_prompts.append(fmt_qa_prompt)

        tasks = [self.llm.acomplete(p) for p in fmt_prompts]
        node_responses = await asyncio.gather(*tasks)

        return await self._acombine_results(
            [str(r) for r in node_responses], query_str, qa_prompt
        )

    async def _acombine_results(
        self,
        texts: List[str],
        query_str: str,
        qa_prompt: PromptTemplate,
    ) -> str:
        fmt_prompts = []
        for idx in range(0, len(texts), self.num_children):
            print(f"combining responses")
            text_batch = texts[idx : idx + self.num_children]
            context_str = "\n\n".join([t for t in text_batch])
            fmt_qa_prompt = qa_prompt.format(
                context_str=context_str, query_str=query_str
            )
            fmt_prompts.append(fmt_qa_prompt)

        tasks = [self.llm.acomplete(p) for p in fmt_prompts]
        combined_responses = await asyncio.gather(*tasks)
        new_texts = [str(r) for r in combined_responses]

        if len(new_texts) == 1:
            return new_texts[0]
        return await self._acombine_results(new_texts, query_str, qa_prompt)


class ResponseSynthesisPipeline:
    """Index a PDF into Pinecone and build query engines over it."""

    INDEX_NAME = "llamaindex-rag-fs"
    EMBEDDING_DIMENSION = 384

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: LLM,
        refine_prompt: PromptTemplate = REFINE_PROMPT,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.refine_prompt = refine_prompt

    @classmethod
    def _initialize_pinecone_index(cls, pc: Pinecone, delete_existing: bool = False):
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

    @classmethod
    def from_pinecone(
        cls,
        pc: Pinecone,
        embed_model: MultiModalEmbedding,
        llm: LLM,
        file_path: str,
        chunk_size: int = 1024,
        similarity_top_k: int = 6,
    ) -> "ResponseSynthesisPipeline":
        pinecone_index = cls._initialize_pinecone_index(pc, delete_existing=False)
        vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
        splitter = SentenceSplitter(chunk_size=chunk_size)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        loader = PyMuPDFReader()
        documents = loader.load(file_path=file_path)

        index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            storage_context=storage_context,
            embed_model=embed_model,
        )

        retriever = index.as_retriever(similarity_top_k=similarity_top_k)
        return cls(retriever=retriever, llm=llm)

    def stuff_engine(self) -> StuffQueryEngine:
        return StuffQueryEngine(self.retriever, self.llm)

    def create_refine_engine(self) -> CreateRefineQueryEngine:
        return CreateRefineQueryEngine(self.retriever, self.llm, self.refine_prompt)

    def tree_summarize_engine(self, num_children: int = 10) -> TreeSummarizeQueryEngine:
        return TreeSummarizeQueryEngine(
            self.retriever, self.llm, num_children=num_children
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index a PDF into Pinecone and synthesize a response."
    )
    parser.add_argument(
        "--file-path", required=True, help="Path to the PDF file to ingest."
    )
    parser.add_argument(
        "--query", required=True, help="Query string to run against the index."
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    llm = Ollama(
        model="phi3",
        request_timeout=300.0,
        temperature=0.1,
        context_window=1024,
        verbose=True,
    )

    pipeline = ResponseSynthesisPipeline.from_pinecone(
        pc=pc,
        embed_model=embed_model,
        llm=llm,
        file_path=args.file_path,
        similarity_top_k=3 #the bigger the value, the more nodes returned, more summarization steps needed
    )

    engine = pipeline.tree_summarize_engine()
    response = engine.query(args.query, QA_PROMPT)
    print(f"final response: {response}")


main()
