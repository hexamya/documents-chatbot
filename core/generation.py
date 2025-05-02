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
from utils.database import db

from typing import List
import logging
import os
from pydantic import BaseModel, Field


logging.basicConfig(level=logging.ERROR)


os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.7, max_tokens=4096)
zero_llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.0)


class GraphState(MessagesState):
    """Custom state for the graph, including artifacts."""
    artifacts: List[Document]
    

def compile_graph(project_id: str):
    """Generate a graph for the chatbot."""

    graph_builder = StateGraph(GraphState)

    @tool(response_format="content_and_artifact")
    def retrieve(query: str) -> tuple[str, list]:
        """Retrieve information related to a query."""
        
        classification_prompt_template = (
            "Classify the following query as 'GENERAL' or 'SPECIFIC'.\n"
            "'GENERAL' queries ask about the overall document set, such as the number of files, "
            "file names, page counts, requests to classify files, or ask for a summary of the "
            "entire document set or a specific document.\n"
            "'SPECIFIC' queries ask about detailed information contained within the documents.\n\n"
            "Here are some examples:\n"
            "Query: How many documents are there?\n"
            "Classification: GENERAL\n\n"
            "Query: What are the names of the files?\n"
            "Classification: GENERAL\n\n"
            "Query: Summarize the document named 'Reinforcement Learning'.\n"
            "Classification: GENERAL\n\n"
            "Query: What is this book about, and what are its central themes?'.\n"
            "Classification: GENERAL\n\n"
            "Query: Can you classify the articles based on their content?\n"
            "Classification: GENERAL\n\n"
            "Query: What is the definition of 'risk management' according to the provided texts?\n"
            "Classification: SPECIFIC\n\n"
            "Query: According to the financial report, what was the net profit in Q3?\n"
            "Classification: SPECIFIC\n\n"
            "Query: What specific safety protocols are required for employees when handling hazardous materials?\n"
            "Classification: SPECIFIC\n\n"
            "Query: What are the most common arguments supporting human impact on climate change, and how are they justified?\n"
            "Classification: SPECIFIC\n\n"
            "Query: How is artificial intelligence expected to affect employment trends in both high-skill and low-skill sectors?\n"
            "Classification: SPECIFIC\n\n"
            "---\n"
            "Now, classify the following query:\n"
            "Query: {query}\n"
            "Classification:"
        )
        classification_prompt = PromptTemplate(
            input_variables=["query"],
            template=classification_prompt_template
        )

        class ClassificationOutput(BaseModel):
            classification: str = Field(description="The classification of the query, must be either 'GENERAL' or 'SPECIFIC'")

        structured_llm = llm.with_structured_output(ClassificationOutput)
        classification_chain = classification_prompt | structured_llm
        query_type = classification_chain.invoke({"query": query}).classification

        if query_type == "GENERAL":
            files = list(db.files.find({"project_id": project_id, "deleted": {"$exists": False}}))
            retrieved_docs = [
                Document(
                    page_content=(
                        f"File Name: {file['name']}\n"
                        f"File Pages: {file['pages']}\n"
                        f"File Summary: {file['context']}"
                    ),
                    metadata={
                        "project_id": project_id,
                        "file_id": file["_id"].binary.hex(),
                    }
                ) for file in files
            ]

        elif query_type == "SPECIFIC":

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
            step_back_chain = step_back_prompt | llm | StrOutputParser()
            step_back_query = step_back_chain.invoke({"query": query})
            step_back_compressed_docs = compression_retriever.invoke(step_back_query)

            retrieved_docs = compressed_docs + step_back_compressed_docs

        return query_type, retrieved_docs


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
            elif doc.page_content not in final_docs[metadata_str].page_content:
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