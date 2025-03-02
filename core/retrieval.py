from langchain_community.vectorstores import Chroma


def retriever(vectordb: Chroma):
 
    retriever = vectordb.as_retriever(
        search_kwargs={'k': 7}
    )

    return retriever