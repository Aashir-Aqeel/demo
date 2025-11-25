from datetime import datetime
from app.database.mongo import get_db  

class FileRepository:
    def __init__(self):
        self.db = get_db()  # gets the already connected AsyncIOMotorDatabase
        self.files_collection = self.db["files"]
        self.index_logs_collection = self.db["index_logs"]

    # Save uploaded file info
    async def save_file_log(self, file_data: dict):
        file_data["created_at"] = datetime.utcnow()
        result = await self.files_collection.insert_one(file_data)
        return str(result.inserted_id)

    # Save indexing info for file chunks
    async def save_index_log(self, log_data: dict):
        log_data["created_at"] = datetime.utcnow()
        result = await self.index_logs_collection.insert_one(log_data)
        return str(result.inserted_id)

    # Fetch all indexing logs for a file
    async def get_index_logs(self, file_id: str):
        cursor = self.index_logs_collection.find({"file_id": file_id})
        return [doc async for doc in cursor]
