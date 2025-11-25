from fastapi import APIRouter, UploadFile, File, Query
from app.controllers.file_controller import FileController

router = APIRouter()
controller = FileController()

# Route: Extract file metadata
@router.post("/info")
async def get_file_info(file: UploadFile = File(...)):
    """
    Extract metadata from an uploaded file and save it in MongoDB.
    """
    return await controller.get_file_info(file)

# Route: Index file content into Pinecone
@router.post("/index")
async def index_file(file: UploadFile = File(...)):
    """
    Read uploaded file, chunk it, generate embeddings, upsert to Pinecone,
    and log indexing info in MongoDB.
    """
    return await controller.index_file(file)


# Route: Search for similar content in a file-specific namespace
@router.get("/search")
async def similarity_search(
    query: str = Query(..., description="Search query"),
    namespace: str = Query(..., description="Namespace (usually file name)"),
):
    """
    Search for similar text chunks in Pinecone for the given namespace.
    Uses default internal settings for top_k, score threshold, and combined chunks.
    """
    return await controller.similarity_search(query=query, namespace=namespace)
