Basic Document Q&A Bot (RAG Pipeline)
A functional Retrieval-Augmented Generation (RAG) pipeline built to answer natural language questions based on a local collection of documents.

Tech Stack

Language: Python 3.11+ 

Orchestration: LangChain 

LLM: Google Gemini 1.5 Flash 

Vector Store: TF-IDF with Cosine Similarity (Scikit-learn) 

Document Processing: PyPDF2 / pypdf 

Architecture Overview
The system follows a standard RAG pipeline architecture:Ingestion:
 1.Loads PDF documents from the /data directory.Chunking: Splits documents into manageable text segments.2.2.2.2.Indexing: Converts text chunks into a searchable vector format and persists them to disk.
 3.Retrieval: Performs a similarity search on the user query to find relevant chunks.
 4.Generation: Passes retrieved context to Gemini to generate a grounded answer with citations.

  Technical Decisions
  Chunking Strategy:
   I chose Recursive Character Splitting.
   Reasoning: This strategy maintains semantic integrity by splitting at natural boundaries like paragraphs and sentences. I implemented a chunk size of 1000 with a 100-character overlap to ensure no context is lost between adjacent chunks.
   Vector Database: I implemented a Pickle-based persistence system.Reasoning: For a basic document bot, this allows for high-speed local retrieval and ensures the system does not need to re-index documents on every run.
   Groundedness: The LLM prompt is strictly engineered to answer only from the provided context, preventing hallucinations and ensuring accuracy.

Setup Instructions
Clone the Repository:

Bash
git clone <your-repo-url>
cd ai_intern_rag
Install Dependencies:

Bash
pip install -r requirements.txt
Environment Variables:
Create a .env file in the root directory and add your Google API Key:

Plaintext
GOOGLE_API_KEY=your_actual_key_here
Run the Bot:

Bash
python main.py

Example Queries
1."What are the core principles of the Artemis Accords?"
2."How is AI used in space scheduling?" 
3."Summarize the objectives for the Moon exploration."