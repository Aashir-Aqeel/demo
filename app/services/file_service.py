from app.utils.file_utils import extract_file_metadata, read_file_content
from app.repositories.file_repo import FileRepository
from app.database.pinecone_db import PineconeDB
from app.services.chunker import chunk_text
from fastapi import UploadFile
from datetime import datetime
from typing import Dict
from openai import OpenAI

client = OpenAI()


class FileService:
    def __init__(self):
        self.repo = FileRepository()
        self.vector_db = PineconeDB()

    async def extract_file_info(self, file: UploadFile):
        metadata = extract_file_metadata(file)
        saved = await self.repo.save_file_log(metadata)
        return saved

    async def index_file(self, file: UploadFile, namespace: str = None):
        """
        Index multiple files inside the SAME namespace.
        If namespace not provided → use file name.
        """
        text = await read_file_content(file)
        chunks = chunk_text(text)

        if not namespace:
            namespace = file.filename.replace(" ", "_")

        # Prepare metadata-rich chunks for Pinecone
        enriched_chunks = [
            {
                "text": chunk,
                "source_file": file.filename,
                "file_type": file.content_type,
                "chunk_index": i,
            }
            for i, chunk in enumerate(chunks)
        ]

        ids = await self.vector_db.upsert_chunks(enriched_chunks, namespace)

        await self.repo.save_index_log(
            {
                "file_name": file.filename,
                "namespace": namespace,
                "total_chunks": len(chunks),
                "indexed_at": datetime.utcnow(),
                "chunk_ids": ids,
            }
        )

        return {
            "message": "File indexed successfully",
            "chunks_indexed": len(chunks),
            "namespace": namespace,
        }

    async def generate_answer(self, query: str, context: str):
        """
        Generate LLM answer + token usage.
        """
        prompt = f"""
You are an AI assistant. Use ONLY the context below to answer the question.

CONTEXT:
{context}

QUESTION:
{query}

If the context does NOT contain enough info, reply exactly:
"Sorry, the document does not contain enough information to answer this."
"""

        response = client.responses.create(
            model="gpt-4.1-mini",
            input=prompt,
        )

        answer = response.output_text

        usage = response.usage
        token_data = {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        }

        return answer, token_data

    async def search_similarity(
        self,
        query: str,
        namespace: str,
        top_k: int = 5,
        score_threshold: float = 0.2,
        combine_top_n: int = 3,
    ) -> Dict:
        # 1. Get raw search results
        result = await self.vector_db.search(query, namespace, top_k=top_k)

        # 2. Filter matches
        filtered_matches = [
            match for match in result["matches"] if match["score"] >= score_threshold
        ]

        # 3. Take top chunks
        top_chunks = filtered_matches[:combine_top_n]

        # 4. Combine text for LLM
        combined_text = "\n".join(
            match["metadata"].get("text", "") for match in top_chunks
        )

        # 5. Build context message
        context_prompt = f"""
You are an expert summarizer. Use ONLY the following content to answer the user query.

CONTENT:
{combined_text}

USER QUERY:
{query}

TASK:
Provide ONE short, clear, accurate answer. Do NOT add anything extra.
"""

        # 6. Call LLM
        llm_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You answer only based on provided chunks."},
                {"role": "user", "content": context_prompt},
            ]
        )

        answer = llm_response.choices[0].message.content
        usage = llm_response.usage

        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
        total_tokens = usage.total_tokens

        # 7. Confidence score (avg similarity)
        confidence = round(
            sum(m["score"] for m in top_chunks) / max(len(top_chunks), 1), 3
        )

        # 8. Build sources
        sources = [
            {
                "chunk_id": m["id"],
                "score": m["score"],
                "source_file": m["metadata"].get("source_file", ""),
                "chunk_index": m["metadata"].get("chunk_index", None)
            }
            for m in top_chunks
        ]

        # 9. Return ONLY clean useful fields
        return {
            "answer": answer,
            "confidence_score": confidence,
            "tokens": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            },
            "sources": sources  # remove if not needed
        }

