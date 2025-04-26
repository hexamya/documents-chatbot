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

from core.retrieval import initialize_retriever
from utils.config import OPENAI_API_KEY
from functools import partial
import logging


langchain.debug = True


os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.7, max_tokens=4096)
zero_llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.0)


def compile_graph(project_id: str):
    """Generate a graph for the chatbot."""

    graph_builder = StateGraph(MessagesState)

    @tool(response_format="content_and_artifact")
    def retrieve(query: str) -> List[Document]:
        """Retrieve information related to a query."""
        
        vectorstore_retriever = initialize_retriever(project_id)
        vectorstore_retriever.search_kwargs = {"k": 10}

        base_retriever = MultiQueryRetriever.from_llm(
            retriever=vectorstore_retriever, llm=zero_llm
        )

        compressor = LLMChainExtractor.from_llm(llm)

        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever
        )

        compressed_docs = compression_retriever.invoke(query)

        return compressed_docs

    def query_or_respond(state: MessagesState):
        """Generate tool call for retrieval or respond."""
        llm_with_tools = llm.bind_tools([retrieve])
        response = llm_with_tools.invoke(state["messages"])

        return {"messages": [response]}


    tools = ToolNode([retrieve])


    def generate(state: MessagesState):
        """Generate answer."""

        recent_tool_messages = []
        logging.error(f"State messages: {state['messages']}")
        for message in reversed(state["messages"]):
            if message.type == "tool":
                recent_tool_messages.append(message)
            else:
                break
        tool_messages = recent_tool_messages[::-1]

        docs_content = "\n\n".join(doc.content for doc in tool_messages)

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

        conversation_messages = [
            message
            for message in state["messages"]
            if message.type in ("human", "system")
            or (message.type == "ai" and not message.tool_calls)
        ]

        prompt = [SystemMessage(system_message_content)] + conversation_messages

        response = llm.invoke(prompt)

        return {"messages": [response]}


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



a = " قراردادهای مدیریت مصرف انرژی شرکت توانیر با مصرف‌کننان در ایران\n> Context:\n>>>\nدارد. \nبرای مقابله با چنین رویکردی، نیاز است که سیاستگذاران انرژی از ابزارهای متنوعی برای مدیریت تقاضا  \nبهره بگیرند. یکی از مرترین این ابزارها، انعقاد قراردادهای مدیریت مصرف با مشترکان بزرگ و متوسط است.  \nتجربه موفق سالهای  ۸۹۳۱  و  ۹۹۳۱  نشان میدهد که با امضای نزدیک به  ۰۰۳  هزار ارداد میان شرکت  \nتوانیر و مصرفکنندگان، میتوان مصرف برق در ساعات اوج را کنترل کرد. در این مدل، مشترکان متعهد  \nمیشوند که در ساعات پیک مصرف، بخشی از بار خود  کاهش دهند یا به ساعات دیگر منتقل کنند. در مقابل،  \nمشوقهایی مانند تخفیف در صورتحساب، عدم جریمه یا حتی پاداش مالی برای آنها در نظر گرفته میشود. \nعلاوه بر قردادهای مدیریت مصرف، ارائه تخفیفهای قیمتی نیز یکی دیگر از روشهای تشویقکننده برای  \nکاهش مصرف در ساعات اوج است. اگر مصرفکنندگان بدانند که با کاهش مصرف در ساعاتشخص، هزینه"