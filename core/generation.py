import os

from utils.config import OPENAI_API_KEY
from langchain.chat_models import init_chat_model
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langchain.chains import create_citation_fuzzy_match_runnable
from core.embeddings import initialize_vector_store, initialize_embeddings

import logging


os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
llm = init_chat_model("gpt-4o", model_provider="openai")


def compile_graph(project_id: str):
    """Generate a graph for the chatbot."""

    graph_builder = StateGraph(MessagesState)


    @tool(response_format="content_and_artifact")
    def retrieve(query: str):
        """Retrieve information related to a query."""
        
        logging.error(f"Retrieving information for query: {query}")
        vector_store = initialize_vector_store(project_id)
        embeddings = initialize_embeddings()
        embedding = embeddings.embed_query(query)

        retrieved_docs = vector_store.similarity_search_by_vector(embedding, k=5)

        final_retrieved_docs = []
        for doc in retrieved_docs:
            ids = vector_store.get(where={"file_id": doc.metadata["file_id"]})["ids"]

            current_pos = ids.index(doc.id)
            start_idx = max(0, current_pos - 10)
            end_idx = min(len(ids), current_pos + 10)

            context_ids = ids[start_idx:end_idx]

            new_docs = vector_store.get_by_ids(context_ids)
            for new_doc in new_docs:
                if new_doc not in final_retrieved_docs:
                    final_retrieved_docs.append(new_doc)

        continues_retrieved_docs = {}
        for doc in final_retrieved_docs:
            if (metadata_str := str(doc.metadata)) not in continues_retrieved_docs:
                continues_retrieved_docs[metadata_str] = doc
            else:
                continues_retrieved_docs[metadata_str].page_content += "\n\n" + doc.page_content
        
        final_retrieved_docs = list(continues_retrieved_docs.values())

        lines = []
        for i, doc in enumerate(final_retrieved_docs):
            lines.append(f"Source ID: {i+1}")
            lines.append(f"Article Snippet: {doc.page_content}")

        serialized = "\n\n".join(lines)

        logging.error(f"Retrieved {len(final_retrieved_docs)} documents")

        return serialized, final_retrieved_docs


    def query_or_respond(state: MessagesState):
        """Generate tool call for retrieval or respond."""
        llm_with_tools = llm.bind_tools([retrieve])
        response = llm_with_tools.invoke(state["messages"])

        return {"messages": [response]}


    tools = ToolNode([retrieve])


    def generate(state: MessagesState):
        """Generate answer."""

        recent_tool_messages = []
        for message in reversed(state["messages"]):
            if message.type == "tool":
                recent_tool_messages.append(message)
            else:
                break
        tool_messages = recent_tool_messages[::-1]

        docs_content = "\n\n".join(doc.content for doc in tool_messages)

        system_message_content = (
            "Use the retrieved context from the provided texts to answer questions thoroughly and comprehensively. "
            "Explicitly cite the sources that support your answer in the format [1], [2], etc., "
            "using only the 'Source ID' number in square brackets. If the answer is not found in the "
            "documents, state that you don't know. Provide detailed, in-depth responses with complete explanations. "
            "Elaborate on key concepts, include relevant details from the sources, and ensure your answers are "
            "informative and helpful. Do not summarize or abbreviate information unnecessarily.\n\n"
            f"{docs_content}"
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