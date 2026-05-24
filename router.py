import argparse
import json
from typing import List

from pydantic import Field
from llama_index.core import (
    PromptTemplate,
    Settings,
    SummaryIndex,
    VectorStoreIndex,
)
from llama_index.core.bridge.pydantic import BaseModel
from llama_index.core.embeddings.multi_modal_base import MultiModalEmbedding
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import BaseQueryEngine, CustomQueryEngine
from llama_index.core.response_synthesizers import TreeSummarize
from llama_index.core.types import BaseOutputParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.readers.file import PyMuPDFReader


ROUTER_PROMPT = PromptTemplate(
    "Some choices are given below. It is provided in a numbered list (1 to"
    " {num_choices}), where each item in the list corresponds to a"
    " summary.\n---------------------\n{context_list}\n---------------------\nUsing"
    " only the choices above and not prior knowledge, return the top choices"
    " (no more than {max_outputs}, but only select what is needed) that are"
    " most relevant to the question: '{query_str}'\n"
)


FORMAT_STR = """The output should be formatted as a JSON instance that conforms to
the JSON schema below.

Here is the output schema:
{
  "type": "array",
  "items": {
    "type": "object",
    "properties": {
      "choice": {
        "type": "integer"
      },
      "reason": {
        "type": "string"
      }
    },
    "required": [
      "choice",
      "reason"
    ],
    "additionalProperties": false
  }
}
"""


class Answer(BaseModel):
    choice: int
    reason: str


class Answers(BaseModel):
    answers: List[Answer]


class RouterOutputParser(BaseOutputParser):
    def parse(self, output: str) -> List[Answer]:
        """Parse string."""
        json_output = self._marshal_output_to_json(output)
        print(f"json output: {json_output}")
        json_dicts = json.loads(json_output)
        return [Answer.model_validate(json_dict) for json_dict in json_dicts]

    def format(self, prompt_template: str) -> str:
        return prompt_template + "\n\n" + self._escape_curly_braces(FORMAT_STR)

    @staticmethod
    def _escape_curly_braces(input_string: str) -> str:
        # Replace '{' with '{{' and '}' with '}}' to escape curly braces
        return input_string.replace("{", "{{").replace("}", "}}")

    @staticmethod
    def _marshal_output_to_json(output: str) -> str:
        output = output.strip()
        left = output.find("[")
        right = output.find("]")
        return output[left : right + 1]


class RouterQueryEngine(CustomQueryEngine):
    """Use our Pydantic program to perform routing."""

    query_engines: List[BaseQueryEngine]
    choice_descriptions: List[str]
    llm: LLM
    router_prompt: PromptTemplate
    verbose: bool = False
    output_parser: RouterOutputParser = Field(default_factory=RouterOutputParser)
    summarizer: TreeSummarize = Field(default_factory=TreeSummarize)

    @classmethod
    def from_pdf(
        cls,
        file_path: str,
        llm: LLM,
        choice_descriptions: List[str],
        router_prompt: PromptTemplate = ROUTER_PROMPT,
        chunk_size: int = 1024,
        verbose: bool = False,
    ) -> "RouterQueryEngine":
        loader = PyMuPDFReader()
        documents = loader.load(file_path=file_path)

        splitter = SentenceSplitter(chunk_size=chunk_size)
        vector_index = VectorStoreIndex.from_documents(
            documents, transformations=[splitter]
        )
        summary_index = SummaryIndex.from_documents(
            documents, transformations=[splitter]
        )

        return cls(
            query_engines=[
                vector_index.as_query_engine(),
                summary_index.as_query_engine(),
            ],
            choice_descriptions=choice_descriptions,
            llm=llm,
            router_prompt=router_prompt,
            verbose=verbose,
        )

    def custom_query(self, query_str: str):
        """Route via structured_predict and execute the chosen engines."""
        choices_str = self._get_choice_str(self.choice_descriptions)
        output: Answers = self.llm.structured_predict(
            Answers,
            self.router_prompt,
            num_choices=len(self.choice_descriptions),
            max_outputs=len(self.choice_descriptions),
            context_list=choices_str,
            query_str=query_str,
        )

        if self.verbose:
            print("Selected choice(s):")
            for answer in output.answers:
                print(f"Choice: {answer.choice}, Reason: {answer.reason}")

        responses = []
        for answer in output.answers:
            choice_idx = answer.choice - 1
            query_engine = self.query_engines[choice_idx]
            responses.append(query_engine.query(query_str))

        if len(responses) == 1:
            return responses[0]
        response_strs = [str(r) for r in responses]
        return self.summarizer.get_response(query_str, response_strs)

    def route_query(self, query_str: str) -> List[Answer]:
        """Alternative routing: prompt the LLM with FORMAT_STR and parse the JSON ourselves."""
        choices_str = self._get_choice_str(self.choice_descriptions)
        fmt_base_prompt = self.router_prompt.format(
            num_choices=len(self.choice_descriptions),
            max_outputs=len(self.choice_descriptions),
            context_list=choices_str,
            query_str=query_str,
        )
        fmt_json_prompt = self.output_parser.format(fmt_base_prompt)
        raw_output = self.llm.complete(fmt_json_prompt)
        return self.output_parser.parse(str(raw_output))

    @staticmethod
    def _get_choice_str(choices: List[str]) -> str:
        return "\n\n".join([f"{idx + 1}. {c}" for idx, c in enumerate(choices)])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Route a query between vector and summary indices over a PDF."
    )
    parser.add_argument(
        "--file-path", required=True, help="Path to the source PDF file."
    )
    parser.add_argument(
        "--query", required=True, help="Query string to route."
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")
    llm = Ollama(
        model="phi3",
        request_timeout=300.0,
        temperature=0.1,
        context_window=1099,
        verbose=True,
    )

    Settings.llm = llm
    Settings.embed_model = embed_model

    choices = [
        "Useful for answering questions about specific sections of the paper",
        "Useful for questions that ask for a summary of the whole paper",
    ]

    router_query_engine = RouterQueryEngine.from_pdf(
        file_path=args.file_path,
        llm=llm,
        choice_descriptions=choices,
        verbose=True,
    )

    response = router_query_engine.query(args.query)
    print(f"response: {response}")


main()
