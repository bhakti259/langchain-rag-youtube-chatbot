# YouTube RAG Chatbot using LangChain

A Retrieval-Augmented Generation (RAG) application that fetches YouTube video transcripts and uses LangChain with OpenAI to create an intelligent chatbot that can answer questions about video content.

## Features

- **Document Loading**: Automatically fetches YouTube video transcripts via youtube-transcript-api
- **Text Splitting**: Chunks transcript into manageable pieces with configurable overlap
- **Embedding Generation**: Uses OpenAI's text-embedding-3-small model for vector representations
- **Vector Storage**: Stores embeddings in FAISS vector database for efficient similarity search
- **Semantic Retrieval**: Retrieves top-k most relevant chunks based on query similarity
- **Prompt Engineering**: Creates context-aware prompts combining questions with retrieved content
- **LLM Generation**: Generates accurate answers using GPT-3.5-turbo based on retrieved context
- **Metadata Tracking**: Maintains source and chunk index information for retrieved content

## RAG Pipeline

The application implements a complete RAG pipeline:

**INDEXING:**
1. **INDEXING 1a: Document loading** - Fetch YouTube transcript
2. **INDEXING 1b: Text splitting** - Split into chunks (size: 1000, overlap: 200)
3. **INDEXING 1c: Embedding generation** - Create vector embeddings using OpenAI text-embedding-3-small
4. **INDEXING 1d: Storing in vector store** - Store in FAISS with metadata

**RETRIEVAL & GENERATION:**
5. **STEP 2: Create retriever** - Set up similarity search retriever (top 4 results)
6. **STEP 3: Augmentation** - Create prompt template and combine question with retrieved context
7. **STEP 4: Generation** - Generate answer using GPT-3.5-turbo with the augmented prompt

## Prerequisites

- Python 3.12 or higher
- OpenAI API key with available credits
- Internet connection for fetching YouTube transcripts

## Installation

1. Clone the repository:
```bash
git clone https://github.com/bhakti259/langchain-rag-youtube-chatbot.git
cd langchain-rag-youtube-chatbot
```

2. Install required packages:
```bash
pip install youtube-transcript-api langchain-community langchain-openai faiss-cpu tiktoken python-dotenv langchain langchain-text-splitters
```

3. Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_openai_api_key_here
```

Replace `your_openai_api_key_here` with your actual OpenAI API key.

## Usage

Run the application:
```bash
python main.py
```

The application will:
1. Fetch the transcript from the specified YouTube video
2. Split the text into chunks with Document objects
3. Generate embeddings using OpenAI text-embedding-3-small
4. Store embeddings in FAISS vector database
5. Create a similarity search retriever
6. Test with query: "what is deepmind"
7. Display the top 4 most relevant document chunks
8. Generate a prompt combining the question with retrieved context
9. Use GPT-3.5-turbo to generate a concise answer based on the context

**To use a different video:** Change the `video_id` variable in `main.py` (line 22)

**To ask different questions:** Change the `query` variable in `main.py` (line 107)

## Project Structure

```
langchain-rag-youtube-chatbot/
├── main.py              # Main application file
├── .env                 # Environment variables (API keys)
├── pyproject.toml       # Project configuration
└── README.md           # This file
```

## Dependencies

- **youtube-transcript-api**: Fetches YouTube video transcripts
- **langchain**: Framework for building LLM applications
- **langchain-community**: Community integrations for LangChain
- **langchain-openai**: OpenAI integration for LangChain
- **langchain-text-splitters**: Text splitting utilities
- **langchain-core**: Core LangChain components (Document class)
- **faiss-cpu**: Vector database for similarity search
- **tiktoken**: Token counting for OpenAI models
- **python-dotenv**: Environment variable management

## Configuration

### Video Selection
Edit the `video_id` variable in `main.py` to fetch transcripts from different YouTube videos. Use only the video ID (the part after `?v=` in the YouTube URL).

Example:
```python
video_id = "Gfr50f6ZBvo"  # From https://youtube.com/watch?v=Gfr50f6ZBvo
```

### Text Splitting Parameters
Adjust chunk size and overlap in the `RecursiveCharacterTextSplitter`:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Characters per chunk
    chunk_overlap=200     # Overlap between chunks
)
```

### Retriever Settings
Modify retriever behavior:
```python
retriever = vectorstore.as_retriever(
    search_type="similarity",  # Search algorithm
    search_kwargs={"k": 4}     # Number of results to return
)
```

## Output Example

```
Hello from youtube-chatbot-using-langchain!
Transcript fetched successfully.
Transcript length: 133836 characters

Text split into 168 chunks
First chunk preview: the following is a conversation with...

Created 168 Document objects with metadata

Embedding model initialized (text-embedding-3-small)

Vector store created with 168 documents

Retriever created (similarity search, top 4 chunks)

Prompt template created

Query: 'what is deepmind'
Retrieved 4 relevant documents:
Document 1: ...
Document 2: ...

Context created by concatenating 4 documents
Context length: 3847 characters

Final prompt generated:
==================================================
You are an assistant for question-answering tasks...
==================================================

LLM initialized (gpt-3.5-turbo)

Generated Answer:
--------------------------------------------------
DeepMind is a British AI research lab founded in 2010...
--------------------------------------------------
```
```

## Configuration

Edit the `video_id` variable in `main.py` to fetch transcripts from different YouTube videos. Use only the video ID (the part after `?v=` in the YouTube URL).

Example:
```python
video_id = "Gfr50f6ZBvo"  # From https://youtube.com/watch?v=Gfr50f6ZBvo
```

## Future Enhancements

### 1. **Interactive Chat Interface**
- Add Streamlit or Gradio UI for user-friendly interaction
- Enable multi-turn conversations with conversation memory
- Display source citations with timestamps

### 2. **Multi-Video Support**
- Process multiple YouTube videos simultaneously
- Create a unified knowledge base across video collections
- Add video playlist support

### 3. **Advanced Retrieval**
- Implement hybrid search (semantic + keyword)
- Add re-ranking for better result quality
- Use MMR (Maximal Marginal Relevance) for diverse results
- Experiment with different embedding models

### 4. **Performance Optimization**
- Cache embeddings to avoid re-processing
- Implement batch processing for large transcripts
- Add persistent vector store (save/load FAISS index)
- Use streaming responses for better UX

### 5. **Enhanced Features**
- Multi-language support for transcripts
- Audio-based search using speech embeddings
- Generate video summaries and key points
- Add chat history and follow-up question handling
- Implement fact-checking with source verification

### 6. **Model Improvements**
- Switch to GPT-4 or Claude for better responses
- Fine-tune prompts for specific domains
- Add temperature control for creativity vs accuracy
- Experiment with local LLMs (Ollama, LLaMA)

### 7. **Production Ready**
- Add comprehensive error handling
- Implement logging and monitoring
- Add unit tests and integration tests
- Create API endpoints with FastAPI
- Add rate limiting and authentication

### 8. **Analytics & Insights**
- Track most asked questions
- Analyze retrieval quality metrics
- Monitor token usage and costs
- Generate usage reports

### 9. **Evaluation & Monitoring**
- **RAGAS (RAG Assessment)**
  - Implement faithfulness scoring (answer accuracy vs context)
  - Measure answer relevancy (how well answer addresses question)
  - Evaluate context relevancy (quality of retrieved chunks)
  - Track context precision and recall metrics
  - Generate automated evaluation reports
  - Create test datasets for continuous evaluation

- **LangSmith Integration**
  - Enable tracing for full pipeline visibility
  - Monitor chain execution performance
  - Track LLM calls and token usage
  - Debug retrieval quality in production
  - A/B test different prompts and configurations
  - Set up alerts for errors and anomalies
  - Analyze user feedback and ratings
  - Create dashboards for system health

## License

MIT

## Notes

- Make sure your `.env` file is listed in `.gitignore` to keep your API keys secure
- The application uses the latest LangChain modular package structure (v1.1.0)
- Transcripts are only available for videos that have captions enabled
