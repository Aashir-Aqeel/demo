from fastapi import FastAPI
from app.routers.file_router import router as file_router
from app.database.mongo import connect_to_mongo, close_mongo_connection
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

@app.on_event("startup")
async def startup_event():
    connect_to_mongo()  

@app.on_event("shutdown")
async def shutdown_event():
    close_mongo_connection()  

app.include_router(file_router, prefix="/files")
