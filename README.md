# YouTube Chatbot using LangChain

A Python application that fetches YouTube video transcripts and uses LangChain with OpenAI to create an intelligent chatbot that can answer questions about video content.

## Features

- Fetches YouTube video transcripts automatically
- Uses LangChain for text processing and embeddings
- Integrates with OpenAI's GPT models for intelligent responses
- Vector storage with FAISS for efficient similarity search
- Environment-based configuration for API keys

## Prerequisites

- Python 3.12 or higher
- OpenAI API key
- Internet connection for fetching YouTube transcripts

## Installation

1. Clone the repository:
```bash
cd Youtube-chatbot-using-langchain
```

2. Install required packages:
```bash
pip install youtube-transcript-api langchain-community langchain-openai faiss-cpu tiktoken python-dotenv langchain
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

By default, the application fetches the transcript for the video ID specified in `main.py`. You can change the `video_id` variable to use a different YouTube video.

## Project Structure

```
Youtube-chatbot-using-langchain/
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
- **faiss-cpu**: Vector database for similarity search
- **tiktoken**: Token counting for OpenAI models
- **python-dotenv**: Environment variable management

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
