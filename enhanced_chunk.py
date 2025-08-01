import re
import pickle
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    import spacy
    from spacy.lang.en import English

    SPACY_AVAILABLE = True
    print("✅ SpaCy available - Enhanced chunking enabled")
except ImportError:
    SPACY_AVAILABLE = False
    print("⚠️ SpaCy not available - Using basic chunking")


class SemanticChunker:
    def __init__(self):
        self.nlp = None
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_md")
                print("🧠 Loaded SpaCy full model (en_core_web_md)")
            except OSError:
                try:
                    self.nlp = English()
                    self.nlp.add_pipe("sentencizer")
                    print("🧠 Loaded SpaCy basic model (sentencizer)")
                except Exception as e:
                    print(f"⚠️ SpaCy initialization failed: {e}")
                    self.nlp = None

        self.has_spacy = self.nlp is not None

    def detect_document_structure(self, text):
        structure = []
        lines = text.split("\n")

        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            # Deteksi heading berdasarkan pattern
            if re.match(r"^#{1,6}\s+", line):  # Markdown heading
                level = len(re.match(r"^#+", line).group())
                structure.append(
                    {"type": "heading", "level": level, "text": line, "line_num": i}
                )
            elif re.match(r"^\d+\.", line):  # Numbered list
                structure.append({"type": "numbered_item", "text": line, "line_num": i})
            elif line.isupper() and len(line) > 10:  # ALL CAPS might be heading
                structure.append({"type": "section_title", "text": line, "line_num": i})
            else:
                structure.append({"type": "paragraph", "text": line, "line_num": i})

        return structure

    def extract_concepts_enhanced(self, chunk_text):
        concepts = []

        # 1. Start dengan regex patterns (existing method)
        regex_concepts = self.extract_concepts_simple(chunk_text)
        concepts.extend(regex_concepts)

        # 2. Tambah SpaCy-based extraction jika tersedia
        if self.has_spacy:
            spacy_concepts = self._extract_spacy_concepts(chunk_text)
            concepts.extend(spacy_concepts)

        # 3. Remove duplicates dan normalize
        unique_concepts = list(
            set([concept.lower().strip() for concept in concepts if concept.strip()])
        )

        return unique_concepts

    def _extract_spacy_concepts(self, text):
        concepts = []
        doc = self.nlp(text)

        # A. Named entities yang relevan untuk PM
        pm_entity_types = ["ORG", "PRODUCT", "EVENT", "WORK_OF_ART", "PERSON"]
        for ent in doc.ents:
            if ent.label_ in pm_entity_types:
                concepts.append(ent.text)

        # B. Noun chunks yang mengandung PM keywords
        pm_keywords = [
            "project",
            "management",
            "planning",
            "schedule",
            "wbs",
            "task",
            "milestone",
            "deliverable",
            "scope",
            "resource",
            "budget",
        ]

        for chunk in doc.noun_chunks:
            chunk_lower = chunk.text.lower()
            if any(keyword in chunk_lower for keyword in pm_keywords):
                concepts.append(chunk.text)

        # C. Keywords berdasarkan POS tags
        for token in doc:
            if (
                token.pos_ in ["NOUN", "PROPN"]
                and not token.is_stop
                and not token.is_punct
                and len(token.text) > 3
            ):
                # Filter untuk PM-related terms
                if any(pm_word in token.text.lower() for pm_word in pm_keywords):
                    concepts.append(token.lemma_)

        return concepts

    def _smart_sentence_split(self, text):
        if self.has_spacy:
            doc = self.nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents]
            return sentences
        else:
            # Fallback ke simple splitting
            sentences = re.split(r"[.!?]+", text)
            return [s.strip() for s in sentences if s.strip()]

    def _detect_section_heading_enhanced(self, text):
        text = text.strip()

        # Original patterns
        heading_patterns = [
            r"^#{1,6}\s+",  # Markdown
            r"^\d+\.\s+",  # Numbered
            r"^\d+\.\d+\s+",  # Numbered sub-sections
            r"^[A-Z\s]{5,}$",  # ALL CAPS
        ]

        for pattern in heading_patterns:
            if re.match(pattern, text):
                return text

        # SpaCy-enhanced detection
        if self.has_spacy and len(text) < 100:  # Headings biasanya pendek
            doc = self.nlp(text)

            # Check if mostly proper nouns or capitalized
            proper_noun_ratio = sum(1 for token in doc if token.pos_ == "PROPN") / len(
                doc
            )

            # Common heading words
            heading_words = [
                "introduction",
                "methodology",
                "process",
                "steps",
                "conclusion",
                "overview",
                "definition",
                "example",
            ]

            if proper_noun_ratio > 0.3 or any(
                hw in text.lower() for hw in heading_words
            ):
                return text

        return None

    def extract_concepts_simple(self, chunk_text):
        # Project management keywords dan konsep WBS
        concept_patterns = [
            r"work\s+breakdown\s+structure\w*",
            r"wbs\w*",
            r"project\s+management\w*",
            r"project\s+planning\w*",
            r"scope\s+management\w*",
            r"milestone\w*",
            r"deliverable\w*",
            r"stakeholder\w*",
            r"risk\s+management\w*",
            r"schedule\w*",
            r"resource\w*",
            r"budget\w*",
            r"quality\s+assurance\w*",
            r"communication\s+plan\w*",
            r"decomposition\w*",
            r"hierarchy\w*",
            r"task\s+breakdown\w*",
            r"project\s+lifecycle\w*",
            r"methodology\w*",
            r"framework\w*",
            r"agile\w*",
            r"waterfall\w*",
            r"gantt\s+chart\w*",
            r"critical\s+path\w*",
            r"cost\s+estimation\w*",
        ]

        concepts = []
        text_lower = chunk_text.lower()

        for pattern in concept_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            concepts.extend(matches)

        # Remove duplicates dan return unique concepts
        return list(set([concept.strip() for concept in concepts if concept.strip()]))
        # Project management keywords dan konsep WBS
        concept_patterns = [
            r"work\s+breakdown\s+structure\w*",
            r"wbs\w*",
            r"project\s+management\w*",
            r"project\s+planning\w*",
            r"scope\s+management\w*",
            r"milestone\w*",
            r"deliverable\w*",
            r"stakeholder\w*",
            r"risk\s+management\w*",
            r"schedule\w*",
            r"resource\w*",
            r"budget\w*",
            r"quality\s+assurance\w*",
            r"communication\s+plan\w*",
            r"decomposition\w*",
            r"hierarchy\w*",
            r"task\s+breakdown\w*",
            r"project\s+lifecycle\w*",
            r"methodology\w*",
            r"framework\w*",
            r"agile\w*",
            r"waterfall\w*",
            r"gantt\s+chart\w*",
            r"critical\s+path\w*",
            r"cost\s+estimation\w*",
        ]

        concepts = []
        text_lower = chunk_text.lower()

        for pattern in concept_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            concepts.extend(matches)

        # Remove duplicates dan return unique concepts
        return list(set([concept.strip() for concept in concepts if concept.strip()]))

    def semantic_chunk(self, text, chunk_size=500, chunk_overlap=100):
        if self.has_spacy:
            print("🧠 Melakukan enhanced semantic chunking dengan SpaCy...")
        else:
            print("🧠 Melakukan semantic chunking (basic mode)...")

        # Deteksi struktur dokumen dengan enhancement
        structure = self.detect_document_structure(text)

        # Group berdasarkan section dengan enhanced heading detection
        sections = []
        current_section = []
        current_heading = None

        for item in structure:
            if item["type"] in ["heading", "section_title"]:
                if current_section:
                    sections.append(
                        {
                            "heading": current_heading,
                            "content": "\n".join([s["text"] for s in current_section]),
                        }
                    )
                current_heading = item["text"]
                current_section = []
            else:
                current_section.append(item)

        # Add last section
        if current_section:
            sections.append(
                {
                    "heading": current_heading,
                    "content": "\n".join([s["text"] for s in current_section]),
                }
            )

        # Enhanced chunking per section
        enhanced_chunks = []

        # Use SpaCy-aware splitting jika tersedia
        if self.has_spacy:
            enhanced_chunks = self._spacy_aware_chunking(
                sections, chunk_size, chunk_overlap
            )
        else:
            enhanced_chunks = self._traditional_chunking(
                sections, chunk_size, chunk_overlap
            )

        return enhanced_chunks

    def _spacy_aware_chunking(self, sections, chunk_size, chunk_overlap):
        enhanced_chunks = []

        for section in sections:
            # Smart sentence splitting
            sentences = self._smart_sentence_split(section["content"])

            # Group sentences into chunks berdasarkan semantic similarity
            current_chunk_sentences = []
            current_chunk_size = 0

            for sentence in sentences:
                sentence_size = len(sentence)

                # Check if adding sentence exceeds chunk size
                if (
                    current_chunk_size + sentence_size > chunk_size
                    and current_chunk_sentences
                ):
                    # Finalize current chunk
                    chunk_text = " ".join(current_chunk_sentences)
                    enhanced_chunk = self._create_enhanced_chunk(
                        chunk_text, section["heading"]
                    )
                    enhanced_chunks.append(enhanced_chunk)

                    # Start new chunk dengan overlap
                    overlap_sentences = (
                        current_chunk_sentences[-1:] if chunk_overlap > 0 else []
                    )
                    current_chunk_sentences = overlap_sentences + [sentence]
                    current_chunk_size = sum(len(s) for s in current_chunk_sentences)
                else:
                    current_chunk_sentences.append(sentence)
                    current_chunk_size += sentence_size

            # Add final chunk
            if current_chunk_sentences:
                chunk_text = " ".join(current_chunk_sentences)
                enhanced_chunk = self._create_enhanced_chunk(
                    chunk_text, section["heading"]
                )
                enhanced_chunks.append(enhanced_chunk)

        return enhanced_chunks

    def _traditional_chunking(self, sections, chunk_size, chunk_overlap):
        enhanced_chunks = []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )

        for section in sections:
            section_chunks = splitter.split_text(section["content"])

            for chunk in section_chunks:
                enhanced_chunk = self._create_enhanced_chunk(chunk, section["heading"])
                enhanced_chunks.append(enhanced_chunk)

        return enhanced_chunks

    def _create_enhanced_chunk(self, chunk_text, section_heading):
        # Use enhanced concept extraction
        concepts = self.extract_concepts_enhanced(chunk_text)

        # Calculate additional metadata
        metadata = {
            "chunk_type": "spacy_enhanced" if self.has_spacy else "semantic",
            "has_concepts": len(concepts) > 0,
            "concept_count": len(concepts),
            "char_count": len(chunk_text),
            "word_count": len(chunk_text.split()),
        }

        # Add SpaCy-specific metadata jika tersedia
        if self.has_spacy:
            doc = self.nlp(chunk_text)
            metadata.update(
                {
                    "sentence_count": len(list(doc.sents)),
                    "entity_count": len(doc.ents),
                    "has_entities": len(doc.ents) > 0,
                }
            )

        enhanced_chunk = {
            "text": chunk_text,
            "section_heading": (
                section_heading if section_heading else "Unknown Section"
            ),
            "concepts": concepts,
            "metadata": metadata,
        }

        return enhanced_chunk


def create_enhanced_chunks():
    print("🚀 Memulai Enhanced Chunking Process...")

    # LANGKAH 1: Load raw text
    try:
        with open("wbs_text.txt", "r", encoding="utf-8") as f:
            raw_text = f.read()
        print(f"📄 Berhasil load text: {len(raw_text)} karakter")
    except FileNotFoundError:
        print("❌ File wbs_text.txt tidak ditemukan!")
        print("💡 Pastikan file wbs_text.txt ada di folder yang sama")
        return
    except Exception as e:
        print(f"❌ Error membaca file: {e}")
        return

    # LANGKAH 2: Initialize semantic chunker
    chunker = SemanticChunker()

    # LANGKAH 3: Semantic chunking
    try:
        enhanced_chunks = chunker.semantic_chunk(raw_text)
        print(f"✅ Berhasil membuat {len(enhanced_chunks)} enhanced chunks")
    except Exception as e:
        print(f"❌ Error dalam chunking: {e}")
        return

    # LANGKAH 4: Simpan enhanced chunks
    try:
        with open("wbs_enhanced_chunks.pkl", "wb") as f:
            pickle.dump(enhanced_chunks, f)
        print("💾 Enhanced chunks tersimpan di: wbs_enhanced_chunks.pkl")
    except Exception as e:
        print(f"❌ Error menyimpan chunks: {e}")
        return

    # LANGKAH 5: Tampilkan preview
    print("\n📊 Preview Enhanced Chunks:")
    print("=" * 60)

    for i, chunk in enumerate(enhanced_chunks[:3]):  # Show first 3 chunks
        print(f"\n[Enhanced Chunk {i+1}]")
        print(f"Section: {chunk['section_heading']}")
        print(f"Concepts: {chunk['concepts']}")
        print(f"Has Concepts: {chunk['metadata']['has_concepts']}")
        print("-" * 30)
        print(f"Text: {chunk['text'][:200]}...")
        print("=" * 60)

    print(f"\n🎯 Total chunks: {len(enhanced_chunks)}")
    print("✅ Enhanced chunking selesai!")
    print("🚀 Sekarang bisa jalankan enhanced_retrieval.py")


# MAIN PROGRAM - bagian ini yang akan dijalankan
if __name__ == "__main__":
    print("=" * 70)
    print("🚀 ENHANCED CHUNKING - SEMANTIC CHUNKING YANG LEBIH PINTAR")
    print("=" * 70)

    create_enhanced_chunks()

    print("\n" + "=" * 70)
    print("✅ Program selesai!")
    print("=" * 70)
