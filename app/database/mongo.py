from motor.motor_asyncio import AsyncIOMotorClient
from bson.objectid import ObjectId

client = None
db = None

def connect_to_mongo():
    global client, db
    client = AsyncIOMotorClient("mongodb://localhost:27017")
    db = client["filedb"]
    print("Connected to MongoDB")

def close_mongo_connection():
    global client
    if client:
        client.close()
        print("MongoDB connection closed")

def get_db():
    global db
    if db is None:
        raise Exception("MongoDB not connected! Call connect_to_mongo() first.")
    return db
