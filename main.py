import os
import pickle
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

class DocumentQABot:
    def __init__(self):
        self.data_dir = "data"
        self.db_dir = "db"
        self.index_file = os.path.join(self.db_dir, "index.pkl")
        self.vectorizer = None
        self.matrix = None
        self.chunks = []
        self.metadatas = []
        # Model names change over time; make it configurable to avoid hard failures.
        self.model = (
            os.getenv("GOOGLE_MODEL")
            or os.getenv("GEMINI_MODEL")
            or "gemini-flash-latest"
        )

    @staticmethod
    def _content_to_text(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    texts.append(part)
                    continue
                if isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text")
                    if isinstance(text, str):
                        texts.append(text)
            return "\n".join(t for t in texts if t).strip()
        return str(content)

    def ingest_documents(self):
        """Requirement 4.1 & 4.2: Ingestion and Chunking with Overlap"""
        print("\n--- Phase 1: Ingesting & Chunking Documents ---")
        if not os.path.exists(self.db_dir):
            os.makedirs(self.db_dir)

        # Requirement 4.2: Recursive Character Splitting [cite: 34, 35, 36]
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""]
        )

        all_chunks = []
        all_metadatas = []

        if not os.path.exists(self.data_dir):
            print(f"Error: {self.data_dir} folder not found.")
            return

        for filename in os.listdir(self.data_dir):
            if filename.endswith(".pdf"):
                print(f"Processing: {filename}...")
                path = os.path.join(self.data_dir, filename)
                reader = PdfReader(path)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text:
                        page_chunks = splitter.split_text(text)
                        for chunk in page_chunks:
                            all_chunks.append(chunk)
                            # Requirement 37: Store chunk metadata [cite: 37]
                            all_metadatas.append({"source": filename, "page": i + 1})

        # Requirement 4.3 & 4.4: Embedding and Vector Storage [cite: 39, 42]
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.matrix = self.vectorizer.fit_transform(all_chunks)
        self.chunks = all_chunks
        self.metadatas = all_metadatas

        # Requirement 43: Persist to disk [cite: 43]
        with open(self.index_file, "wb") as f:
            pickle.dump({
                "vectorizer": self.vectorizer,
                "matrix": self.matrix,
                "chunks": self.chunks,
                "metadatas": self.metadatas
            }, f)
        print(f"--- Ingestion Complete: {len(all_chunks)} chunks stored! ---\n")

    def load_index(self):
        if self.vectorizer is not None:
            return
        if not os.path.exists(self.index_file):
            self.ingest_documents()
        else:
            with open(self.index_file, "rb") as f:
                data = pickle.load(f)
                self.vectorizer = data["vectorizer"]
                self.matrix = data["matrix"]
                self.chunks = data["chunks"]
                self.metadatas = data["metadatas"]

    def ask(self, query):
        """Requirement 4.5 & 4.6: Retrieval and Answer Generation [cite: 45, 49]"""
        self.load_index()
        
        # Requirement 46: Similarity Search [cite: 46]
        query_vector = self.vectorizer.transform([query]) # type: ignore
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        
        # Requirement 47: Retrieve top-k [cite: 47]
        top_k = 3 
        top_indices = scores.argsort()[-top_k:][::-1]
        
        context_parts = []
        citations = []
        for i in top_indices:
            context_parts.append(self.chunks[i])
            source_info = f"{self.metadatas[i]['source']} (Page {self.metadatas[i]['page']})"
            citations.append(source_info)
        
        context = "\n\n---\n\n".join(context_parts)

        # Requirement 50 & 51: Use LLM for grounded answer [cite: 50, 51]
        llm = ChatGoogleGenerativeAI(model=self.model)
        
        # Requirement 53: No training data usage if not in context [cite: 53]
        prompt = f"""
        Answer the question using ONLY the context provided below. 
        If the answer is not in the context, say you don't know. 
        Do NOT include citations or sources in your answer.

        Context:
        {context}

        Question: {query}
        
        Answer instructions: Provide a concise answer.
        """
        
        response = llm.invoke(prompt)
        source_text = "\n\nSOURCES:\n" + "\n".join(set(citations))
        answer_text = self._content_to_text(response.content)
        return f"{answer_text}{source_text}"

if __name__ == "__main__":
    bot = DocumentQABot()
    print("--- 4.7 RAG Bot Active ---")
    while True:
        user_query = input("\nQuestion (or 'exit'): ")
        if user_query.lower() == 'exit': break
        
        try:
            answer = bot.ask(user_query)
            print(f"\n{answer}")
        except Exception as e:
            print(f"Error: {e}")
