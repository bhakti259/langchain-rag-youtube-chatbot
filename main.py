import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# Load environment variables from .env file
load_dotenv()

# Set OpenAI API key from environment
openai_api_key = os.getenv("OPENAI_API_KEY")

def main():
    print("Hello from youtube-chatbot-using-langchain!")

    # ========================================
    # INDEXING 1a: Document loading
    # ========================================
    video_id = "Gfr50f6ZBvo" # only the ID, not full URL
    try:
        # Fetch the transcript for the given YouTube video ID
        transcript = YouTubeTranscriptApi().fetch(video_id)
        
        # Combine the transcript data into a single string
        full_transcript = " ".join([snippet.text for snippet in transcript.snippets])
        print("Transcript fetched successfully.")
        print(f"Transcript length: {len(full_transcript)} characters\n")
        
    except TranscriptsDisabled:
        print("Transcripts are disabled for this video.")
        return
    except Exception as e:
        print(f"Error fetching transcript: {e}")
        return
    
    # ========================================
    # INDEXING 1b: Text splitting
    # ========================================
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    chunks = text_splitter.split_text(full_transcript)
    print(f"Text split into {len(chunks)} chunks")
    print(f"First chunk preview: {chunks[0][:200]}...\n") # Print first 200 characters of the first chunk
    
    # Create Document objects with metadata
    documents = [
        Document(
            page_content=chunk,
            metadata={"source": f"youtube:{video_id}", "chunk_index": i}
        )
        for i, chunk in enumerate(chunks)
    ]
    print(f"Created {len(documents)} Document objects with metadata\n")
    
    # ========================================
    # INDEXING 1c: Embedding generation
    # ========================================
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=openai_api_key
    )
    print("Embedding model initialized (text-embedding-3-small)\n")
    
    # ========================================
    # INDEXING 1d: Storing in vector store
    # ========================================
    vectorstore = FAISS.from_documents(documents, embeddings)
    print(f"Vector store created with {len(documents)} documents\n")
    
    # ========================================
    # STEP 2: Create retriever
    # ========================================
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    print("Retriever created (similarity search, top 4 chunks)\n")
    
    # Test retriever with a query
    query = "what is deepmind"
    relevant_docs = retriever.invoke(query)
    print(f"Query: '{query}'")
    print(f"Retrieved {len(relevant_docs)} relevant documents:\n")
    for i, doc in enumerate(relevant_docs, 1):
        print(f"Document {i}:")
        print(f"Content: {doc.page_content[:200]}...")
        print(f"Metadata: {doc.metadata}\n")
      


if __name__ == "__main__":
    main()
