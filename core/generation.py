from textwrap import dedent

from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI

from src.utils.config import OPENAI_API_KEY


def query_llm(retriever, query, messages=None, context=None):
    if context:
        contextualized_query = dedent(f"""
        Context about the documents:
        <context>
        {context}
        </context>

        Based on the above context and the retrieved information, please answer the following question:
        {query}
        """).strip()
    else:
        contextualized_query = query

    if messages is None: 
        messages = []

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=ChatOpenAI(model="gpt-4o-mini", openai_api_key=OPENAI_API_KEY),
        retriever=retriever,
        return_source_documents=True,
    )

    result = qa_chain({
        'question': contextualized_query,
        'chat_history': messages
    })
    
    answer = result['answer']

    return answer