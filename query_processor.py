import re
import json
import os
from deep_translator import GoogleTranslator
import spacy
import nltk
from nltk.corpus import stopwords


class QueryProcessor:

    # Initialize query processor dengan tools yang diperlukan
    def __init__(self, config_dir=None):
        self.translator = GoogleTranslator(source="auto", target="en")

        # Set config directory (default ke direktori saat ini)
        self.config_dir = config_dir or os.path.dirname(os.path.abspath(__file__))

        # Download NLTK stopwords jika belum ada
        try:
            stopwords_path = nltk.data.find('corpora/stopwords')
            print(f"\n✅ Stopwords found at: {stopwords_path}")
            
        except LookupError:
            print("Downloading NLTK stopwords...")
            nltk.download("stopwords")

        # Load English stopwords dari NLTK
        self.stop_words = set(stopwords.words("english"))

        # Load spacy model untuk preprocessing (versi en_core_web_md)
        try:
            self.nlp = spacy.load("en_core_web_md")
        except OSError:
            print("Spacy model tidak ditemukan")
            self.nlp = None

        # Load configurations dari JSON files
        self.project_concepts = self._load_project_concepts()
        self.entity_labels, self.similarity_threshold = self._load_query_config()

    def _load_project_concepts(self):
        try:
            concepts_file = os.path.join(self.config_dir, "project_concepts.json")
            with open(concepts_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading project concepts: {e}")
            return {}

    def _load_query_config(self):
        try:
            config_file = os.path.join(self.config_dir, "query_config.json")
            with open(config_file, "r", encoding="utf-8") as f:
                config = json.load(f)
                return (
                    config.get("entity_labels", []),
                    config.get("semantic_similarity_threshold", 0.7),
                )
        except Exception as e:
            print(f"Error loading query config: {e}")
            return [], 0.7

    # Membersihkan query dari kata-kata yang tidak diperlukan
    def clean_query(self, query):
        # Hapus karakter khusus dan normalize whitespace
        query = re.sub(r"[^\w\s]", " ", query)
        query = " ".join(query.split())

        words = query.lower().split()
        filtered_words = [word for word in words if word not in self.stop_words]

        return " ".join(filtered_words)

    def translate_to_english(self, query):
        try:
            # Deteksi bahasa dan translate jika bukan Inggris
            translated = self.translator.translate(query)
            print(f"🔄 Query ditranslate: '{query}' → '{translated}'")
            return translated
        except Exception as e:
            print(f"⚠️ Translation error: {e}")
            return query

    # Ekstrak entitas penting dari query untuk konteks manajemen proyek
    def extract_entities(self, query):
        if not self.nlp:
            return []

        doc = self.nlp(query)
        entities = []

        for ent in doc.ents:
            # Focus pada entitas yang relevan untuk project management
            if ent.label_ in self.entity_labels:
                entities.append({"text": ent.text, "label": ent.label_})

        return entities

    # Ekstrak konsep manajemen proyek dari query menggunakan semantic matching
    def extract_project_concepts(self, query):
        query_lower = query.lower()
        detected_concepts = []

        # Exact phrase matching dari project_concepts.json
        for category, concepts in self.project_concepts.items():
            for concept in concepts:
                if concept in query_lower:
                    detected_concepts.append(
                        {
                            "concept": concept,
                            "category": category,
                            "match_type": "exact",
                            "confidence": 1.0,
                        }
                    )

        # Semantic matching menggunakan spaCy
        if self.nlp:
            semantic_matches = self._extract_semantic_concepts(query)
            detected_concepts.extend(semantic_matches)

        # Remove duplicates while preserving order
        seen = set()
        unique_concepts = []
        for concept in detected_concepts:
            key = (concept["concept"], concept["category"])
            if key not in seen:
                seen.add(key)
                unique_concepts.append(concept)

        return unique_concepts

    def _extract_semantic_concepts(self, query):
        if not self.nlp:
            return []

        doc = self.nlp(query)
        semantic_concepts = []

        # Compare query tokens with ALL concepts in project_concepts using semantic similarity
        for category, concepts in self.project_concepts.items():
            for concept in concepts:
                concept_doc = self.nlp(concept)

                # Check similarity
                for token in doc:
                    if (
                        token.has_vector
                        and concept_doc.has_vector
                        and not token.is_stop
                    ):
                        similarity = token.similarity(concept_doc)

                        if similarity >= self.similarity_threshold:
                            semantic_concepts.append(
                                {
                                    "concept": token.text,
                                    "category": category,
                                    "match_type": "semantic",
                                    "confidence": round(similarity, 3),
                                    "matched_concept": concept,
                                }
                            )

                if len(concept.split()) > 1:
                    similarity = doc.similarity(concept_doc)
                    if similarity >= self.similarity_threshold:
                        semantic_concepts.append(
                            {
                                "concept": concept,
                                "category": category,
                                "match_type": "semantic_phrase",
                                "confidence": round(similarity, 3),
                                "matched_concept": concept,
                            }
                        )

        return semantic_concepts

    def add_custom_concepts(self, category, concepts):
        if category not in self.project_concepts:
            self.project_concepts[category] = []

        if isinstance(concepts, str):
            concepts = [concepts]

        self.project_concepts[category].extend(concepts)
        print(f"Added {len(concepts)} concepts to '{category}' category")

    def update_similarity_threshold(self, threshold):
        if 0.0 <= threshold <= 1.0:
            self.similarity_threshold = threshold
            print(f"✅ Updated similarity threshold to {threshold}")
        else:
            print("⚠️ Threshold must be between 0.0 and 1.0")

    def get_top_concepts(self, concepts, top_n=3):
        sorted_concepts = sorted(
            concepts, key=lambda x: x.get("confidence", 0), reverse=True
        )
        return sorted_concepts[:top_n]

    def get_concepts_by_category(self, concepts):
        category_concepts = {}
        for concept in concepts:
            category = concept["category"]
            if category not in category_concepts:
                category_concepts[category] = []
            category_concepts[category].append(concept)

        # Sort each category by confidence
        for category in category_concepts:
            category_concepts[category] = sorted(
                category_concepts[category],
                key=lambda x: x.get("confidence", 0),
                reverse=True,
            )

        return category_concepts
    
    #! Pipeline lengkap untuk preprocessing query
    def preprocess_query(self, raw_query):
        print(f"🔍 Processing query: '{raw_query}'")

        # Step 2: Translate to English
        translated = self.translate_to_english(raw_query)
        
        # Step 1: Clean query
        cleaned = self.clean_query(translated)
        print(f"🧹 Cleaned: '{cleaned}'")

        # Step 3: Extract entities
        entities = self.extract_entities(translated)
        if entities:
            print(f"🏷️ Entities found: {entities}")

        # Step 4: Extract project concepts
        project_concepts = self.extract_project_concepts(translated)
        if project_concepts:
            print(f"🎯 Project concepts detected: {len(project_concepts)} total")

            # Show top concepts
            top_concepts = self.get_top_concepts(project_concepts, top_n=5)
            print(f"🏆 Top concepts:")
            for concept in top_concepts:
                print(
                    f"   - {concept['concept']} ({concept['category']}) - {concept['confidence']} confidence"
                )

            # Show by category
            categorized = self.get_concepts_by_category(project_concepts)
            print(f"📊 By category: {list(categorized.keys())}")

        return {
            "original": raw_query,
            "cleaned": cleaned,
            "translated": translated,
            "entities": entities,
            "project_concepts": project_concepts,
            "top_concepts": self.get_top_concepts(project_concepts, top_n=3),
            "categorized_concepts": self.get_concepts_by_category(project_concepts),
        }
