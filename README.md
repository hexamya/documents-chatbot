# Your Documents ChatBot

This project is a Streamlit-based chatbot that allows users to upload documents and interact with them using OpenAI's language model.

## Features
- Upload PDF documents
- Summarize documents
- Chat with the documents using a conversational AI

## Setup
1. Clone the repository.
2. Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```
3. Create a `.env` file with your OpenAI API key and MongoDB URI:
    ```
    OPENAI_API_KEY=your_openai_api_key
    MONGODB_URI=your_mongodb_uri
    ```
4. Run the Streamlit app:
    ```bash
    streamlit run app.py
    ```

## Usage
1. Log in with your Project ID and password.
2. Upload your PDF documents.
3. Interact with the chatbot to get summaries and ask questions about your documents.

## Dependencies
- Streamlit
- OpenAI
- PyMongo
- LangChain