import argparse
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from llama_index.core import ChatPromptTemplate, PromptTemplate, Settings, VectorStoreIndex
from llama_index.core.embeddings.multi_modal_base import MultiModalEmbedding
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.response_synthesizers import Refine
from llama_index.core.schema import BaseNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.readers.file import PyMuPDFReader


QA_PROMPT = PromptTemplate(
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query.\n"
    "Query: {query_str}\n"
    "Answer: "
)


QUESTION_GEN_USER_TMPL = (
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "generate the relevant questions. "
)

QUESTION_GEN_SYS_TMPL = """\
You are a Teacher/ Professor. Your task is to setup \
{num_questions_per_chunk} questions for an upcoming \
quiz/examination. The questions should be diverse in nature \
across the document. Restrict the questions to the \
context information provided.\
"""

QUESTION_GEN_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(role=MessageRole.SYSTEM, content=QUESTION_GEN_SYS_TMPL),
        ChatMessage(role=MessageRole.USER, content=QUESTION_GEN_USER_TMPL),
    ]
)


CORRECTNESS_SYS_TMPL = """
You are an expert evaluation system for a question answering chatbot.

You are given the following information:
- a user query,
- a reference answer, and
- a generated answer.

Your job is to judge the relevance and correctness of the generated answer.
Output a single score that represents a holistic evaluation.
You must return your response in a line with only the score number, avoiding 'score: ' prefix.
Do not return answers in any other format.
On a separate line provide your reasoning for the score as well.

Follow these guidelines for scoring:
- Your score has to be between 1 and 5, where 1 is the worst and 5 is the best.
- If the generated answer is not relevant to the user query, \
you should give a score of 1.
- If the generated answer is relevant but contains mistakes, \
you should give a score between 2 and 3.
- If the generated answer is relevant and fully correct, \
you should give a score between 4 and 5.
"""

CORRECTNESS_USER_TMPL = """
## User Query
{query}

## Reference Answer
{reference_answer}

## Generated Answer
{generated_answer}
"""

CORRECTNESS_EVAL_TEMPLATE = ChatPromptTemplate(
    message_templates=[
        ChatMessage(role=MessageRole.SYSTEM, content=CORRECTNESS_SYS_TMPL),
        ChatMessage(role=MessageRole.USER, content=CORRECTNESS_USER_TMPL),
    ]
)


FAITHFULNESS_EVAL_TEMPLATE = PromptTemplate(
    "Please tell if a given piece of information "
    "is supported by the context.\n"
    "You need to answer with either YES or NO.\n"
    "Answer YES if any of the context supports the information, even "
    "if most of the context is unrelated. "
    "Some examples are provided below. \n\n"
    "Information: Apple pie is generally double-crusted.\n"
    "Context: An apple pie is a fruit pie in which the principal filling "
    "ingredient is apples. \n"
    "Apple pie is often served with whipped cream, ice cream "
    "('apple pie à la mode'), custard or cheddar cheese.\n"
    "It is generally double-crusted, with pastry both above "
    "and below the filling; the upper crust may be solid or "
    "latticed (woven of crosswise strips).\n"
    "Answer: YES\n"
    "Information: Apple pies tastes bad.\n"
    "Context: An apple pie is a fruit pie in which the principal filling "
    "ingredient is apples. \n"
    "Apple pie is often served with whipped cream, ice cream "
    "('apple pie à la mode'), custard or cheddar cheese.\n"
    "It is generally double-crusted, with pastry both above "
    "and below the filling; the upper crust may be solid or "
    "latticed (woven of crosswise strips).\n"
    "Answer: NO\n"
    "Information: {query_str}\n"
    "Context: {context_str}\n"
    "Answer: "
)

FAITHFULNESS_REFINE_TEMPLATE = PromptTemplate(
    "We want to understand if the following information is present "
    "in the context information: {query_str}\n"
    "We have provided an existing YES/NO answer: {existing_answer}\n"
    "We have the opportunity to refine the existing answer "
    "(only if needed) with some more context below.\n"
    "------------\n"
    "{context_msg}\n"
    "------------\n"
    "If the existing answer was already YES, still answer YES. "
    "If the information is present in the new context, answer YES. "
    "Otherwise answer NO.\n"
)


@dataclass
class EvalSample:
    """Inputs available to an Evaluator for a single generated answer."""

    query_str: str
    generated_answer: str
    reference_answer: Optional[str] = None
    contexts: Optional[List[str]] = None


@dataclass
class EvalResult:
    passing: bool
    reason: str
    score: Optional[float] = None


class Evaluator(ABC):
    """Abstract base class for evaluating a generated answer."""

    NAME: str

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    @abstractmethod
    def evaluate(self, sample: EvalSample) -> EvalResult:
        ...


class CorrectnessEvaluator(Evaluator):
    """Score correctness against a reference answer using an LLM-as-judge."""

    NAME = "correctness"

    def __init__(self, llm: LLM, threshold: float = 4.0) -> None:
        super().__init__(llm)
        self.threshold = threshold

    def evaluate(self, sample: EvalSample) -> EvalResult:
        fmt_messages = CORRECTNESS_EVAL_TEMPLATE.format_messages(
            query=sample.query_str,
            reference_answer=sample.reference_answer,
            generated_answer=sample.generated_answer,
        )
        chat_response = self.llm.chat(fmt_messages)
        raw_output = chat_response.message.content
        print(f"raw output: {raw_output}")
        score_str, reasoning_str = raw_output.split("\n", 1)
        score = float(score_str)
        reasoning = reasoning_str.lstrip("\n")
        return EvalResult(
            passing=score >= self.threshold,
            reason=reasoning,
            score=score,
        )


class FaithfulnessEvaluator(Evaluator):
    """Check whether the generated answer is supported by the retrieved contexts."""

    NAME = "faithfulness"

    def evaluate(self, sample: EvalSample) -> EvalResult:
        refine = Refine(
            llm=self.llm,
            text_qa_template=FAITHFULNESS_EVAL_TEMPLATE,
            refine_template=FAITHFULNESS_REFINE_TEMPLATE,
        )
        response_obj = refine.get_response(sample.generated_answer, sample.contexts)
        response_txt = str(response_obj)
        passing = "yes" in response_txt.lower()
        return EvalResult(passing=passing, reason=response_txt)


class EvaluationPipeline:
    """Build a query engine over a PDF, generate QA pairs, and run evaluators."""

    def __init__(
        self,
        query_engine,
        nodes: List[BaseNode],
        llm: LLM,
    ) -> None:
        self.query_engine = query_engine
        self.nodes = nodes
        self.llm = llm

    @classmethod
    def from_pdf(
        cls,
        file_path: str,
        llm: LLM,
        embed_model: MultiModalEmbedding,
        chunk_size: int = 1024,
    ) -> "EvaluationPipeline":
        loader = PyMuPDFReader()
        print(f"file path: {file_path}")
        document = loader.load(file_path=Path(file_path))
        node_parser = SentenceSplitter(chunk_size=chunk_size)
        nodes = node_parser.get_nodes_from_documents(document)
        nodes = [n for n in nodes if n.get_content(metadata_mode="all").strip()]
        for node in nodes:
            node.embedding = embed_model.get_text_embedding(
                node.get_content(metadata_mode="all")
            )
        index = VectorStoreIndex(nodes, embed_model=embed_model)
        query_engine = index.as_query_engine(llm=llm)
        return cls(query_engine=query_engine, nodes=nodes, llm=llm)

    def generate_qa_pairs(
        self,
        num_questions_per_chunk: int = 10,
        max_nodes: Optional[int] = None,
    ) -> List[Tuple[str, str]]:
        nodes = self.nodes if max_nodes is None else self.nodes[:max_nodes]
        print(f"nodes length: {len(nodes)}")
        qa_pairs = []
        for idx, node in enumerate(nodes):
            print(f"Node {idx}/{len(nodes)}")
            context_str = node.get_content(metadata_mode="all")
            fmt_messages = QUESTION_GEN_TEMPLATE.format_messages(
                num_questions_per_chunk=num_questions_per_chunk,
                context_str=context_str,
            )
            chat_response = self.llm.chat(fmt_messages)
            raw_output = chat_response.message.content
            result_list = str(raw_output).strip().split("\n")
            cleaned_questions = [
                re.sub(r"^\d+[\).\s]", "", question).strip()
                for question in result_list
            ]
            answers = self._generate_answers_for_questions(cleaned_questions, context_str)
            qa_pairs.extend(list(zip(cleaned_questions, answers)))
        return qa_pairs

    def _generate_answers_for_questions(
        self, questions: List[str], context: str
    ) -> List[str]:
        answers = []
        for question in questions:
            fmt_qa_prompt = QA_PROMPT.format(
                context_str=context, query_str=question
            )
            response_obj = self.llm.complete(fmt_qa_prompt)
            answers.append(str(response_obj))
        return answers

    def run_evals(
        self,
        qa_pairs: List[Tuple[str, str]],
        evaluators: List[Evaluator],
    ) -> pd.DataFrame:
        results_list = []
        for question, reference_answer in qa_pairs:
            response = self.query_engine.query(question)
            generated_answer = str(response)
            contexts = [n.get_content() for n in response.source_nodes]
            sample = EvalSample(
                query_str=question,
                generated_answer=generated_answer,
                reference_answer=reference_answer,
                contexts=contexts,
            )
            row = {}
            for evaluator in evaluators:
                result = evaluator.evaluate(sample)
                row[evaluator.NAME] = result.passing
            results_list.append(row)
        return pd.DataFrame(results_list)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate QA pairs from a PDF and evaluate a RAG query engine."
    )
    parser.add_argument(
        "--file-path", required=True, help="Path to the source PDF file."
    )
    parser.add_argument(
        "--num-questions-per-chunk",
        type=int,
        default=5,
        help="Number of questions to generate per node.",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=1,
        help="Limit how many nodes to use for QA generation (0 = no limit).",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    llm = Ollama(
        model="phi3",
        request_timeout=300.0,
        temperature=0.1,
        context_window=1024,
        verbose=True,
    )

    Settings.embed_model = embed_model
    Settings.llm = llm

    pipeline = EvaluationPipeline.from_pdf(
        file_path=args.file_path,
        llm=llm,
        embed_model=embed_model,
    )

    qa_pairs = pipeline.generate_qa_pairs(
        num_questions_per_chunk=args.num_questions_per_chunk,
        max_nodes=args.max_nodes if args.max_nodes > 0 else None,
    )
    print(f"qa pairs: {qa_pairs}")

    evaluators: List[Evaluator] = [
        CorrectnessEvaluator(llm=llm, threshold=4.0),
        FaithfulnessEvaluator(llm=llm),
    ]

    results_df = pipeline.run_evals(qa_pairs, evaluators)
    print(results_df)


main()
