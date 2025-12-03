# YouTube RAG Chatbot using LangChain

A Retrieval-Augmented Generation (RAG) application that fetches YouTube video transcripts and uses LangChain with OpenAI to create an intelligent chatbot that can answer questions about video content.

## Features

- **Document Loading**: Automatically fetches YouTube video transcripts via youtube-transcript-api
- **Text Splitting**: Chunks transcript into manageable pieces with configurable overlap
- **Embedding Generation**: Uses OpenAI's text-embedding-3-small model for vector representations
- **Vector Storage**: Stores embeddings in FAISS vector database for efficient similarity search
- **Semantic Retrieval**: Retrieves top-k most relevant chunks based on query similarity
- **Metadata Tracking**: Maintains source and chunk index information for retrieved content

## RAG Pipeline

The application implements a complete RAG indexing pipeline:

1. **INDEXING 1a: Document loading** - Fetch YouTube transcript
2. **INDEXING 1b: Text splitting** - Split into chunks (size: 1000, overlap: 200)
3. **INDEXING 1c: Embedding generation** - Create vector embeddings using OpenAI
4. **INDEXING 1d: Storing in vector store** - Store in FAISS with metadata
5. **STEP 2: Create retriever** - Set up similarity search retriever (top 4 results)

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
2. Split the text into chunks
3. Generate embeddings and store in FAISS vector database
4. Test the retriever with a sample query: "what is deepmind"
5. Display the top 4 most relevant document chunks

**To use a different video:** Change the `video_id` variable in `main.py` (line 21)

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

Query: 'what is deepmind'
Retrieved 4 relevant documents:
Document 1: ...
```

## Configuration

Edit the `video_id` variable in `main.py` to fetch transcripts from different YouTube videos. Use only the video ID (the part after `?v=` in the YouTube URL).

Example:
```python
video_id = "Gfr50f6ZBvo"  # From https://youtube.com/watch?v=Gfr50f6ZBvo
```

## License

MIT

## Notes

- Make sure your `.env` file is listed in `.gitignore` to keep your API keys secure
- The application uses the latest LangChain modular package structure (v1.1.0)
- Transcripts are only available for videos that have captions enabled
