import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from query_processor import QueryProcessor
import json


class EnhancedRetriever:
    def __init__(
        self, index_path="wbs_faiss.index", chunks_path="wbs_enhanced_chunks.pkl"
    ):
        print("🔄 Loading enhanced FAISS index dan chunks...")

        # Load FAISS index
        self.index = faiss.read_index(index_path)

        # Load enhanced chunks
        with open(chunks_path, "rb") as f:
            self.chunks_data = pickle.load(f)

        # Load model dan query processor
        self.model = SentenceTransformer("intfloat/e5-small-v2")
        self.query_processor = QueryProcessor()

        # Load cross-encoder untuk reranking
        print("🔄 Loading cross-encoder for reranking...")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        print(
            f"✅ Loaded {self.index.ntotal} embeddings dan {len(self.chunks_data)} enhanced chunks"
        )

    def filter_chunks_by_concepts(self, chunks_indices, required_concepts):
        filtered_indices = []

        for idx in chunks_indices:
            if idx >= len(self.chunks_data):
                continue

            chunk_data = self.chunks_data[idx]
            chunk_concepts = chunk_data.get("concepts", [])

            # Check if any required concept exists in chunk concepts
            for req_concept in required_concepts:
                for chunk_concept in chunk_concepts:
                    if req_concept.lower() in chunk_concept.lower():
                        filtered_indices.append(idx)
                        break
                if idx in filtered_indices:
                    break

        return filtered_indices

    def extract_query_intent(self, processed_query):
        entities = processed_query.get("entities", [])
        translated_query = processed_query.get("translated", "").lower()
        project_concepts = processed_query.get("project_concepts", [])

        # Extract organizations, methodologies, frameworks
        organizations = [ent["text"] for ent in entities if ent.get("label") == "ORG"]

        # Extract potential concepts dari query
        concept_keywords = [
            "wbs",
            "planning",
            "management",
            "methodology",
            "framework",
            "risk",
            "resource",
        ]
        potential_concepts = []

        for keyword in concept_keywords:
            if keyword in translated_query:
                potential_concepts.append(keyword)

        # Add detected project concepts
        for pc in project_concepts:
            potential_concepts.append(pc["concept"])

        return {
            "organizations": organizations,
            "concepts": list(set(potential_concepts)),  # Remove duplicates
            "project_concepts": project_concepts,
            "full_query": translated_query,
        }

    def rerank_results(self, results, query, top_k=None):
        if not results:
            return results

        print(f"🔄 Reranking {len(results)} chunks...")

        # Prepare query-chunk pairs untuk cross-encoder
        query_chunk_pairs = []
        for result in results:
            query_chunk_pairs.append([query, result["text"]])

        # Get reranking scores dari cross-encoder
        rerank_scores = self.reranker.predict(query_chunk_pairs)

        # Update results dengan rerank scores
        for i, result in enumerate(results):
            result["rerank_score"] = float(rerank_scores[i])
            # Combine original similarity dengan rerank score (weighted average)
            result["combined_score"] = (
                result["similarity_score"] * 0.4 + result["rerank_score"] * 0.6
            )

        # Sort berdasarkan combined score
        reranked_results = sorted(
            results, key=lambda x: x["combined_score"], reverse=True
        )

        # Update ranking numbers
        for i, result in enumerate(reranked_results):
            result["rank"] = i + 1

        # Return top_k jika diminta
        if top_k:
            reranked_results = reranked_results[:top_k]

        print(
            f"✅ Reranking complete. Top result score: {reranked_results[0]['combined_score']:.4f}"
        )
        return reranked_results

    def enhanced_retrieve(self, question, top_k=5, use_filtering=True):
        print(f"🔍 Enhanced retrieval untuk: '{question}'")

        # Step 1: Preprocess query
        processed_query = self.query_processor.preprocess_query(question)

        # Step 2: Extract intent
        intent = self.extract_query_intent(processed_query)
        print(f"🎯 Intent detected: {intent}")

        # Step 3: Semantic search
        query_embedding = self.model.encode(
            [processed_query["translated"]], convert_to_numpy=True
        )
        distances, indices = self.index.search(
            query_embedding, top_k * 2
        )  # Get more untuk filtering

        # Step 4: Filter berdasarkan concepts jika ada
        final_indices = indices[0]
        if use_filtering and intent["concepts"]:
            filtered_indices = self.filter_chunks_by_concepts(
                indices[0], intent["concepts"]
            )
            if filtered_indices:
                final_indices = filtered_indices[:top_k]
            else:
                print(
                    "⚠️ No chunks match concept filter, using semantic similarity only"
                )
                final_indices = indices[0][:top_k]
        else:
            final_indices = indices[0][:top_k]

        # Step 5: Prepare results dengan metadata
        results = []
        for i, idx in enumerate(final_indices):
            chunk_data = self.chunks_data[idx]

            result = {
                "rank": i + 1,
                "text": chunk_data["text"],
                "section_heading": chunk_data.get("section_heading", "Unknown"),
                "concepts": chunk_data.get("concepts", []),
                "similarity_score": float(
                    distances[0][np.where(indices[0] == idx)[0][0]]
                ),
                "metadata": chunk_data.get("metadata", {}),
            }
            results.append(result)

        # Step 6: Reranking untuk akurasi lebih tinggi
        print(f"\n🎯 Applying cross-encoder reranking...")
        reranked_results = self.rerank_results(
            results, processed_query["translated"], top_k=top_k
        )

        # Step 7: Display results
        print(f"\n📊 Enhanced retrieval results (after reranking):")
        for result in reranked_results:
            print(
                f"   Rank {result['rank']}: Combined Score={result['combined_score']:.4f}"
            )
            print(
                f"     Similarity: {result['similarity_score']:.4f} | Rerank: {result['rerank_score']:.4f}"
            )
            print(f"   Section: {result['section_heading']}")
            print(f"   Concepts: {result['concepts']}")
            print(f"   Preview: {result['text'][:100]}...")
            print("-" * 50)

        return reranked_results


if __name__ == "__main__":
    retriever = EnhancedRetriever()

    while True:
        question = input("\n❓ Masukkan pertanyaan (atau 'quit' untuk keluar): ")
        if question.lower() == "quit":
            break

        results = retriever.enhanced_retrieve(question, top_k=3)

        print("\n📚 Top results:")
        print("=" * 60)

        for result in results:
            print(f"\n[Rank {result['rank']} - {result['section_heading']}]")
            print(
                f"Concepts: {', '.join(result['concepts']) if result['concepts'] else 'None detected'}"
            )
            print("-" * 30)
            print(result["text"])
