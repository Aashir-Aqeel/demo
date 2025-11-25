import os
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from typing import List, Dict
from asyncio import to_thread

# Initialize OpenAI client
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


class PineconeDB:
    def __init__(self):
        pinecone_api_key = os.environ.get("PINECONE_API_KEY")
        pinecone_region = "us-east-1"

        # Pinecone client
        self.pc = Pinecone(api_key=pinecone_api_key)

        self.index_name = "demo"

        # Create index if it doesn't exist
        if self.index_name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,  # for text-embedding-3-small
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=pinecone_region),
            )

        # Connect to index
        self.index = self.pc.Index(self.index_name)

    # ------------------------------
    # EMBEDDINGS
    # ------------------------------
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings from OpenAI.
        """
        response = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [e.embedding for e in response.data]

    # ------------------------------
    # UPSERT CHUNKS
    # ------------------------------
    async def upsert_chunks(
        self, enriched_chunks: List[Dict], namespace: str
    ) -> List[str]:
        """
        enriched_chunks = [
            {
                "text": "...",
                "source_file": "abc.pdf",
                "file_type": "application/pdf",
                "chunk_index": 0
            }
        ]
        """
        texts = [c["text"] for c in enriched_chunks]
        embeddings = await self.embed(texts)

        vectors = []
        for i, emb in enumerate(embeddings):
            meta = enriched_chunks[i]
            vectors.append(
                {
                    "id": f"chunk-{meta['chunk_index']}-{meta['source_file']}",
                    "values": emb,
                    "metadata": {
                        "text": meta["text"],
                        "source_file": meta["source_file"],
                        "file_type": meta["file_type"],
                        "chunk_index": meta["chunk_index"],
                    },
                }
            )

        await to_thread(self.index.upsert, vectors=vectors, namespace=namespace)

        return [v["id"] for v in vectors]

    # ------------------------------
    # SEARCH
    # ------------------------------
    async def search(
        self,
        query: str,
        namespace: str,
        top_k: int = 5,
        score_threshold: float = 0.2,
    ) -> Dict:
        """
        Returns structured, RAG-friendly result:
        - match scores
        - metadata
        """
        # 1. Generate embedding
        query_emb = (await self.embed([query]))[0]

        # 2. Query Pinecone
        result = await to_thread(
            self.index.query,
            vector=query_emb,
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
        )

        # 3. Filter matches
        filtered_matches = [
            match for match in result.matches if match.score >= score_threshold
        ]

        # 4. Clean output
        matches = [
            {
                "id": match.id,
                "score": match.score,
                "metadata": {
                    "text": match.metadata.get("text", ""),
                    "source_file": match.metadata.get("source_file", ""),
                    "file_type": match.metadata.get("file_type", ""),
                    "chunk_index": match.metadata.get("chunk_index", None),
                },
            }
            for match in filtered_matches
        ]

        return {
            "query": query,
            "namespace": namespace,
            "top_k_requested": top_k,
            "top_k_returned": len(matches),
            "matches": matches,
        }
