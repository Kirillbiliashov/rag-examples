import argparse
import asyncio
from typing import Dict, List, Tuple

from llama_index.core import (
    PromptTemplate,
    QueryBundle,
    Settings,
    VectorStoreIndex,
)
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.readers.file import PyMuPDFReader
from llama_index.retrievers.bm25 import BM25Retriever
from tqdm.asyncio import tqdm


QUERY_GEN_PROMPT = PromptTemplate(
    "You are a helpful assistant that generates multiple search queries based on a "
    "single input query. Generate {num_queries} search queries, one on each line, "
    "related to the following input query:\n"
    "Query: {query}\n"
    "Queries:\n"
)


class FusionRetriever(BaseRetriever):
    """Ensemble retriever that fuses multiple retrievers via reciprocal rank fusion."""

    RECIPROCAL_RANK_K = 60.0  # controls the impact of outlier rankings

    def __init__(
        self,
        llm: LLM,
        retrievers: List[BaseRetriever],
        similarity_top_k: int = 2,
        num_queries: int = 4,
    ) -> None:
        self._llm = llm
        self._retrievers = retrievers
        self._similarity_top_k = similarity_top_k
        self._num_queries = num_queries
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        queries = self._generate_queries(query_bundle.query_str)
        results = asyncio.run(self._run_queries(queries))
        return self._fuse_results(results)

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        queries = self._generate_queries(query_bundle.query_str)
        results = await self._run_queries(queries)
        return self._fuse_results(results)

    def _generate_queries(self, query_str: str) -> List[str]:
        fmt_prompt = QUERY_GEN_PROMPT.format(
            num_queries=self._num_queries - 1, query=query_str
        )
        response = self._llm.complete(fmt_prompt)
        return response.text.split("\n")

    async def _run_queries(
        self, queries: List[str]
    ) -> Dict[Tuple[str, int], List[NodeWithScore]]:
        tasks = []
        for query in queries:
            for retriever in self._retrievers:
                tasks.append(retriever.aretrieve(query))

        task_results = await tqdm.gather(*tasks)

        results_dict = {}
        for i, (query, query_result) in enumerate(zip(queries, task_results)):
            results_dict[(query, i)] = query_result
        return results_dict

    def _fuse_results(
        self, results_dict: Dict[Tuple[str, int], List[NodeWithScore]]
    ) -> List[NodeWithScore]:
        fused_scores: Dict[str, float] = {}
        text_to_node: Dict[str, NodeWithScore] = {}

        for nodes_with_scores in results_dict.values():
            for rank, node_with_score in enumerate(
                sorted(
                    nodes_with_scores, key=lambda x: x.score or 0.0, reverse=True
                )
            ):
                text = node_with_score.node.get_content()
                text_to_node[text] = node_with_score
                if text not in fused_scores:
                    fused_scores[text] = 0.0
                fused_scores[text] += 1.0 / (rank + self.RECIPROCAL_RANK_K)

        reranked_results = dict(
            sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        )

        reranked_nodes: List[NodeWithScore] = []
        for text, score in reranked_results.items():
            reranked_nodes.append(text_to_node[text])
            reranked_nodes[-1].score = score

        return reranked_nodes[: self._similarity_top_k]


class FusionRetrievalPipeline:
    """Index a PDF and run fusion retrieval (vector + BM25) over it."""

    def __init__(self, query_engine: RetrieverQueryEngine) -> None:
        self.query_engine = query_engine

    @classmethod
    def from_pdf(
        cls,
        file_path: str,
        llm: LLM,
        chunk_size: int = 1024,
        similarity_top_k: int = 2,
        num_queries: int = 4,
    ) -> "FusionRetrievalPipeline":
        loader = PyMuPDFReader()
        documents = loader.load(file_path=file_path)

        splitter = SentenceSplitter(chunk_size=chunk_size)
        vector_index = VectorStoreIndex.from_documents(
            documents, transformations=[splitter]
        )

        vector_retriever = vector_index.as_retriever(
            similarity_top_k=similarity_top_k
        )
        bm25_retriever = BM25Retriever.from_defaults(
            docstore=vector_index.docstore, similarity_top_k=similarity_top_k
        )

        fusion_retriever = FusionRetriever(
            llm=llm,
            retrievers=[vector_retriever, bm25_retriever],
            similarity_top_k=similarity_top_k,
            num_queries=num_queries,
        )

        return cls(query_engine=RetrieverQueryEngine(fusion_retriever))

    async def aquery(self, query_str: str) -> str:
        response = await self.query_engine.aquery(query_str)
        return str(response)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index a PDF and run fusion retrieval (vector + BM25) against it."
    )
    parser.add_argument(
        "--file-path", required=True, help="Path to the source PDF file."
    )
    parser.add_argument(
        "--query", required=True, help="Query string to run."
    )
    return parser.parse_args()


async def main():
    args = _parse_args()

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    llm = Ollama(
        model="phi3",
        request_timeout=300.0,
        temperature=0.1,
        context_window=1099,
        verbose=True,
    )

    Settings.embed_model = embed_model
    Settings.llm = llm

    pipeline = FusionRetrievalPipeline.from_pdf(
        file_path=args.file_path,
        llm=llm,
    )

    response = await pipeline.aquery(args.query)
    print(response)


asyncio.run(main())
