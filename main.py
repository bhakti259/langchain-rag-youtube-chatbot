import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

# Load environment variables from .env file
load_dotenv()

# Set OpenAI API key from environment
openai_api_key = os.getenv("OPENAI_API_KEY")

def main():
    print("Hello from youtube-chatbot-using-langchain!")

    video_id = "Gfr50f6ZBvo" # only the ID, not full URL
    try:
        # Fetch the transcript for the given YouTube video ID
        transcript = YouTubeTranscriptApi().fetch(video_id)
        
        # Combine the transcript data into a single string
        full_transcript = " ".join([snippet.text for snippet in transcript.snippets])
        print("Transcript fetched successfully.")
        print(full_transcript[:200] + "...")  # Print first 200 characters
    except TranscriptsDisabled:
        print("Transcripts are disabled for this video.")
        return
    except Exception as e:
        print(f"Error fetching transcript: {e}")
        return
      


if __name__ == "__main__":
    main()
