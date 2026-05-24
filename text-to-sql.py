import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from llama_index.core import (
    PromptTemplate,
    Settings,
    SQLDatabase,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.bridge.pydantic import BaseModel, Field
from llama_index.core.llms import LLM, ChatMessage, ChatResponse
from llama_index.core.objects import (
    ObjectIndex,
    ObjectRetriever,
    SQLTableNodeMapping,
    SQLTableSchema,
)
from llama_index.core.prompts import ChatPromptTemplate
from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_TO_SQL_PROMPT
from llama_index.core.retrievers import SQLRetriever
from llama_index.core.schema import TextNode
from llama_index.core.workflow import (
    Context,
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    text,
)


TABLE_SUMMARY_PROMPT_STR = """\
Give me a summary of the table with the following JSON format.

- The table name must be unique to the table and describe it while being concise.
- Do NOT output a generic table name (e.g. table, my_table).

Do NOT make the table name one of the following: {exclude_table_name_list}

Table:
{table_str}

Summary: """

TABLE_SUMMARY_PROMPT = ChatPromptTemplate(
    message_templates=[ChatMessage.from_str(TABLE_SUMMARY_PROMPT_STR, role="user")]
)


RESPONSE_SYNTHESIS_PROMPT = PromptTemplate(
    "Given an input question, synthesize a response from the query results.\n"
    "Query: {query_str}\n"
    "SQL: {sql_query}\n"
    "SQL Response: {context_str}\n"
    "Response: "
)


class TableInfo(BaseModel):
    """Information regarding a structured table."""

    table_name: str = Field(
        ..., description="table name (must be underscores and NO spaces)"
    )
    table_summary: str = Field(
        ..., description="short, concise summary/caption of the table"
    )


class CSVTableLoader:
    """Discover CSVs, generate per-table summaries via the LLM, and load them into a SQL DB."""

    def __init__(
        self,
        llm: LLM,
        engine,
        tableinfo_dir: str = "WikiTableQuestions_TableInfo",
    ) -> None:
        self.llm = llm
        self.engine = engine
        self.tableinfo_dir = tableinfo_dir
        self.metadata_obj = MetaData()

    def load(self) -> List[TableInfo]:
        """Read all CSVs, materialize them as SQL tables, return the per-table summaries."""
        os.makedirs(self.tableinfo_dir, exist_ok=True)
        dfs = self._read_csvs()
        table_infos = self._build_table_infos(dfs)
        for df, info in zip(dfs, table_infos):
            print(f"Creating table: {info.table_name}")
            self._create_table_from_dataframe(df, info.table_name)
        return table_infos

    def _read_csvs(self) -> List[pd.DataFrame]:
        data_dir = Path("./WikiTableQuestions/csv/200-csv")
        csv_files = sorted([f for f in data_dir.glob("*.csv")])
        dfs = []
        for csv_file in csv_files:
            print(f"processing file: {csv_file}")
            try:
                dfs.append(pd.read_csv(csv_file))
            except Exception as e:
                print(f"Error parsing {csv_file}: {str(e)}")
        return dfs

    def _build_table_infos(self, dfs: List[pd.DataFrame]) -> List[TableInfo]:
        table_names: set = set()
        table_infos: List[TableInfo] = []
        for idx, df in enumerate(dfs):
            print(f"table idx: {idx}")
            cached = self._get_cached_table_info(idx)
            if cached is not None:
                table_infos.append(cached)
                table_names.add(cached.table_name)
                continue

            info = self._generate_table_info(df, table_names)
            self._persist_table_info(idx, info)
            table_names.add(info.table_name)
            table_infos.append(info)
        return table_infos

    def _generate_table_info(
        self, df: pd.DataFrame, exclude_names: set
    ) -> TableInfo:
        while True:
            df_str = df.head(10).to_csv()
            info: TableInfo = self.llm.structured_predict(
                TableInfo,
                TABLE_SUMMARY_PROMPT,
                table_str=df_str,
                exclude_table_name_list=str(list(exclude_names)),
            )
            print(f"Processed table: {info.table_name}")
            if info.table_name not in exclude_names:
                return info
            print(f"Table name {info.table_name} already exists, trying again.")

    def _get_cached_table_info(self, idx: int) -> Optional[TableInfo]:
        results_list = list(Path(self.tableinfo_dir).glob(f"{idx}_*"))
        if len(results_list) == 0:
            return None
        if len(results_list) == 1:
            return TableInfo.parse_file(results_list[0])
        raise ValueError(f"More than one file matching index: {results_list}")

    def _persist_table_info(self, idx: int, info: TableInfo) -> None:
        out_file = f"{self.tableinfo_dir}/{idx}_{info.table_name}.json"
        json.dump(info.dict(), open(out_file, "w"))

    def _create_table_from_dataframe(
        self, df: pd.DataFrame, table_name: str
    ) -> None:
        sanitized_columns = {col: self._sanitize_column_name(col) for col in df.columns}
        df = df.rename(columns=sanitized_columns)

        columns = [
            Column(col, String if dtype == "object" else Integer)
            for col, dtype in zip(df.columns, df.dtypes)
        ]
        table = Table(table_name, self.metadata_obj, *columns)
        self.metadata_obj.create_all(self.engine)

        with self.engine.connect() as conn:
            for _, row in df.iterrows():
                insert_stmt = table.insert().values(**row.to_dict())
                conn.execute(insert_stmt)
            conn.commit()

    @staticmethod
    def _sanitize_column_name(col_name: str) -> str:
        return re.sub(r"\W+", "_", col_name)


class TableContextBuilder:
    """Build table context strings (with optional per-table row retrieval)."""

    def __init__(
        self,
        sql_database: SQLDatabase,
        vector_index_dict: Optional[Dict[str, VectorStoreIndex]] = None,
    ) -> None:
        self.sql_database = sql_database
        self.vector_index_dict = vector_index_dict or {}

    def get_table_context_str(self, table_schema_objs: List[SQLTableSchema]) -> str:
        context_strs = []
        for obj in table_schema_objs:
            table_info = self.sql_database.get_single_table_info(obj.table_name)
            if obj.context_str:
                table_info += " The table description is: " + obj.context_str
            context_strs.append(table_info)
        return "\n\n".join(context_strs)

    def get_table_context_and_rows_str(
        self,
        query_str: str,
        table_schema_objs: List[SQLTableSchema],
        verbose: bool = False,
    ) -> str:
        context_strs = []
        for obj in table_schema_objs:
            table_info = self.sql_database.get_single_table_info(obj.table_name)
            if obj.context_str:
                table_info += " The table description is: " + obj.context_str

            vector_retriever = self.vector_index_dict[obj.table_name].as_retriever(
                similarity_top_k=2
            )
            relevant_nodes = vector_retriever.retrieve(query_str)
            if len(relevant_nodes) > 0:
                table_info += (
                    "\nHere are some relevant example rows (values in the same order"
                    " as columns above)\n"
                )
                for node in relevant_nodes:
                    table_info += str(node.get_content()) + "\n"

            if verbose:
                print(f"> Table Info: {table_info}")

            context_strs.append(table_info)
        return "\n\n".join(context_strs)


def parse_response_to_sql(chat_response: ChatResponse) -> str:
    """Parse response to SQL."""
    response = chat_response.message.content
    sql_query_start = response.find("SQLQuery:")
    if sql_query_start != -1:
        response = response[sql_query_start:]
        if response.startswith("SQLQuery:"):
            response = response[len("SQLQuery:") :]
    sql_result_start = response.find("SQLResult:")
    if sql_result_start != -1:
        response = response[:sql_result_start]
    return response.strip().strip("```").strip()


class TableRetrieveEvent(Event):
    """Result of running table retrieval."""

    table_context_str: str
    query: str


class TextToSQLEvent(Event):
    """Text-to-SQL event."""

    sql: str
    query: str


class TextToSQLWorkflow1(Workflow):
    """Text-to-SQL Workflow that does query-time table retrieval."""

    def __init__(
        self,
        obj_retriever: ObjectRetriever,
        text2sql_prompt: PromptTemplate,
        sql_retriever,
        response_synthesis_prompt: PromptTemplate,
        llm: LLM,
        context_builder: TableContextBuilder,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.obj_retriever = obj_retriever
        self.text2sql_prompt = text2sql_prompt
        self.sql_retriever = sql_retriever
        self.response_synthesis_prompt = response_synthesis_prompt
        self.llm = llm
        self.context_builder = context_builder

    @step
    def retrieve_tables(
        self, ctx: Context, ev: StartEvent
    ) -> TableRetrieveEvent:
        """Retrieve tables."""
        print(f"retrieve_tables. query: {ev.query}")
        table_schema_objs = self.obj_retriever.retrieve(ev.query)
        table_context_str = self.context_builder.get_table_context_str(table_schema_objs)
        return TableRetrieveEvent(
            table_context_str=table_context_str, query=ev.query
        )

    @step
    def generate_sql(
        self, ctx: Context, ev: TableRetrieveEvent
    ) -> TextToSQLEvent:
        """Generate SQL statement."""
        print(f"generate_sql. table context str: {ev.table_context_str}")
        fmt_messages = self.text2sql_prompt.format_messages(
            query_str=ev.query, schema=ev.table_context_str
        )
        chat_response = self.llm.chat(fmt_messages)
        sql = parse_response_to_sql(chat_response)
        return TextToSQLEvent(sql=sql, query=ev.query)

    @step
    def generate_response(self, ctx: Context, ev: TextToSQLEvent) -> StopEvent:
        """Run SQL retrieval and generate response."""
        print(f"generate_response. sql: {ev.sql}")
        retrieved_rows = self.sql_retriever.retrieve(ev.sql)
        print(f"generate_response. retrieved rows: {retrieved_rows}")
        fmt_messages = self.response_synthesis_prompt.format_messages(
            sql_query=ev.sql,
            context_str=str(retrieved_rows),
            query_str=ev.query,
        )
        chat_response = self.llm.chat(fmt_messages)
        return StopEvent(result=chat_response)


class TextToSQLWorkflow2(TextToSQLWorkflow1):
    """Text-to-SQL Workflow that does query-time row AND table retrieval."""

    @step
    def retrieve_tables(
        self, ctx: Context, ev: StartEvent
    ) -> TableRetrieveEvent:
        """Retrieve tables."""
        table_schema_objs = self.obj_retriever.retrieve(ev.query)
        table_context_str = self.context_builder.get_table_context_and_rows_str(
            ev.query, table_schema_objs, verbose=self._verbose
        )
        return TableRetrieveEvent(
            table_context_str=table_context_str, query=ev.query
        )


class TextToSQLPipeline:
    """Top-level orchestrator: CSV → SQL DB → object retriever + workflow → query."""

    def __init__(
        self,
        workflow: TextToSQLWorkflow1,
    ) -> None:
        self.workflow = workflow

    @classmethod
    def from_csv_dir(
        cls,
        llm: LLM,
        db_url: str = "sqlite:///wiki_table_questions.db",
        tableinfo_dir: str = "WikiTableQuestions_TableInfo",
        table_index_dir: str = "table_index_dir",
        similarity_top_k: int = 3,
        verbose: bool = True,
    ) -> "TextToSQLPipeline":
        engine = create_engine(db_url)
        loader = CSVTableLoader(llm=llm, engine=engine, tableinfo_dir=tableinfo_dir
        )
        table_infos = loader.load()

        sql_database = SQLDatabase(engine)
        obj_retriever = cls._build_object_retriever(
            sql_database, table_infos, similarity_top_k
        )
        vector_index_dict = cls._index_all_tables(sql_database, table_index_dir)
        context_builder = TableContextBuilder(sql_database, vector_index_dict)

        text2sql_prompt = DEFAULT_TEXT_TO_SQL_PROMPT.partial_format(
            dialect=engine.dialect.name
        )

        workflow = TextToSQLWorkflow2(
            obj_retriever=obj_retriever,
            text2sql_prompt=text2sql_prompt,
            sql_retriever=SQLRetriever(sql_database),
            response_synthesis_prompt=RESPONSE_SYNTHESIS_PROMPT,
            llm=llm,
            context_builder=context_builder,
            verbose=verbose,
        )
        return cls(workflow=workflow)

    @staticmethod
    def _build_object_retriever(
        sql_database: SQLDatabase,
        table_infos: List[TableInfo],
        similarity_top_k: int,
    ) -> ObjectRetriever:
        table_node_mapping = SQLTableNodeMapping(sql_database)
        table_schema_objs = [
            SQLTableSchema(table_name=t.table_name, context_str=t.table_summary)
            for t in table_infos
        ]
        obj_index = ObjectIndex.from_objects(
            table_schema_objs, table_node_mapping, VectorStoreIndex
        )
        return obj_index.as_retriever(similarity_top_k=similarity_top_k)

    @staticmethod
    def _index_all_tables(
        sql_database: SQLDatabase, table_index_dir: str
    ) -> Dict[str, VectorStoreIndex]:
        """Index rows of each table into its own vector store, persisted on disk."""
        if not Path(table_index_dir).exists():
            os.makedirs(table_index_dir)

        vector_index_dict: Dict[str, VectorStoreIndex] = {}
        engine = sql_database.engine
        for table_name in sql_database.get_usable_table_names():
            print(f"Indexing rows in table: {table_name}")
            persist_dir = f"{table_index_dir}/{table_name}"
            if not os.path.exists(persist_dir):
                with engine.connect() as conn:
                    cursor = conn.execute(text(f'SELECT * FROM "{table_name}"'))
                    rows = cursor.fetchall()
                    row_tups = [tuple(row) for row in rows]

                nodes = [TextNode(text=str(t)) for t in row_tups]
                index = VectorStoreIndex(nodes)
                index.set_index_id("vector_index")
                index.storage_context.persist(persist_dir)
            else:
                storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
                index = load_index_from_storage(storage_context, index_id="vector_index")
            vector_index_dict[table_name] = index

        return vector_index_dict

    async def query(self, query_str: str):
        return await self.workflow.run(query=query_str)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run text-to-SQL over a directory of CSV files."
    )
    parser.add_argument(
        "--query", required=True, help="Natural-language query to run."
    )
    parser.add_argument(
        "--db-url",
        default="sqlite:///wiki_table_questions.db",
        help="SQLAlchemy URL for the target database.",
    )
    parser.add_argument(
        "--tableinfo-dir",
        default="WikiTableQuestions_TableInfo",
        help="Directory used to cache per-table summaries.",
    )
    parser.add_argument(
        "--table-index-dir",
        default="table_index_dir",
        help="Directory used to persist per-table row vector indices.",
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

    Settings.llm = llm
    Settings.embed_model = embed_model

    pipeline = TextToSQLPipeline.from_csv_dir(
        llm=llm,
        db_url=args.db_url,
        tableinfo_dir=args.tableinfo_dir,
        table_index_dir=args.table_index_dir,
    )

    response = await pipeline.query(args.query)
    print(str(response))


asyncio.run(main())
