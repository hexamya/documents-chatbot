import os
from typing import List

import langchain
from langchain.chat_models import init_chat_model
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langchain_core.documents import Document
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.retrievers import MultiQueryRetriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from core.retrieval import initialize_retriever
from utils.config import OPENAI_API_KEY
from functools import partial
import logging


logging.basicConfig(level=logging.ERROR)


os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.7, max_tokens=4096)
zero_llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.0)


class GraphState(MessagesState):
    """Custom state for the graph, including artifacts."""
    artifacts: List[Document]

class StepBackOutputParser(StrOutputParser):
    """Parses the LLM output to extract the step-back question string."""

    def parse(self, text: str) -> str:
        """Parses the input text and returns the cleaned step-back question."""
        parsed_query = text.strip()        
        return parsed_query
    

def compile_graph(project_id: str):
    """Generate a graph for the chatbot."""

    graph_builder = StateGraph(GraphState)

    @tool(response_format="content_and_artifact")
    def retrieve(query: str) -> tuple[str, list]:
        """Retrieve information related to a query."""
        
        base_retriever = initialize_retriever(project_id)
        base_retriever.search_kwargs = {"k": 10}

        multi_query_retriever = MultiQueryRetriever.from_llm(
            retriever=base_retriever,
            llm=zero_llm
        )
        compressor = LLMChainExtractor.from_llm(llm)

        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever
        )
        multi_query_compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=multi_query_retriever
        )

        compressed_docs = multi_query_compression_retriever.invoke(query)

        step_back_prompt = PromptTemplate(
            input_variables=["query"],
            template=("You are an expert at world knowledge. "
                "Your task is to step back and paraphrase a question "
                "to a more generic step-back question, which is easier to answer.\n"
                "Here is the question:\n"
                "{query}\n"
                "---\n"
                "Perform step-back reasoning and formulate the generic step-back question."
            )
        )
        step_back_chain = step_back_prompt | llm | StepBackOutputParser()
        step_back_query = step_back_chain.invoke({"query": query})
        step_back_compressed_docs = compression_retriever.invoke(step_back_query)

        retrieved_docs = compressed_docs + step_back_compressed_docs

        content = f"Found {len(retrieved_docs)} relevant document sections."

        return content, retrieved_docs


    def query_or_respond(state: GraphState):
        """Generate tool call for retrieval or respond."""
        llm_with_tools = llm.bind_tools([retrieve], tool_choice="any")
        response = llm_with_tools.invoke(state["messages"])

        return {"messages": [response]}


    tools = ToolNode([retrieve])


    def generate(state: GraphState):
        """Generate answer."""

        recent_tool_messages = []

        for message in reversed(state["messages"]):
            if message.type == "tool":
                recent_tool_messages.append(message)
            else:
                break
        
        retrieved_docs = [doc for tool in recent_tool_messages[::-1] for doc in tool.artifact]

        final_docs = {}
        for doc in retrieved_docs:
            if (metadata_str := str(doc.metadata)) not in final_docs:
                final_docs[metadata_str] = doc
            else:
                final_docs[metadata_str].page_content += "\n" + doc.page_content
        final_docs = list(final_docs.values())

        lines = []
        for i, doc in enumerate(final_docs):
            lines.append(f"Source ID: {i+1}\nSource Content: {doc.page_content}")
        docs_content = "\n\n".join(lines)

        system_message_content = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If the provided context is empty or does not contain the necessary information "
            "to answer the question, state that you could not find the relevant information "
            "in the retrieved documents and cannot answer. "
            "Explicitly cite the sources that support your answer in the format [1], [2], etc., "
            "using only the 'Source ID' number in square brackets. "
            "Provide detailed, in-depth responses with complete explanations. "
            "Do not summarize or abbreviate information unnecessarily.\n"
            "Format your response using Markdown with:\n"
            "- Headings (# for main headings, ## for subheadings)\n"
            "- **Bold** for emphasis\n"
            "- *Italics* for definitions or special terms\n"
            "- Bullet points and numbered lists where appropriate\n"
            "- Code blocks with ```language syntax highlighting\n"
            "- Tables for structured data\n\n"
            "Retrieved Context:\n"
            f"{docs_content if docs_content else 'No relevant context was retrieved.'}"
        )

        logging.error(f"System message content: {system_message_content}")

        conversation_messages = [
            message
            for message in state["messages"]
            if message.type in ("human", "system")
            or (message.type == "ai" and not message.tool_calls)
        ]

        prompt = [SystemMessage(system_message_content)] + conversation_messages

        response = llm.invoke(prompt)

        return {"messages": [response], "artifacts": final_docs}


    graph_builder.add_node(query_or_respond)
    graph_builder.add_node(tools)
    graph_builder.add_node(generate)

    graph_builder.set_entry_point("query_or_respond")
    graph_builder.add_conditional_edges(
        "query_or_respond",
        tools_condition,
        {END: END, "tools": "tools"},
    )
    graph_builder.add_edge("tools", "generate")
    graph_builder.add_edge("generate", END)

    graph = graph_builder.compile()

    return graph