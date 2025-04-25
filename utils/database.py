import os
import pymongo
from dotenv import load_dotenv

load_dotenv()
MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_NAME = "chatbot_rag"

client = pymongo.MongoClient(MONGODB_URI)
db = client.chatbot_rag