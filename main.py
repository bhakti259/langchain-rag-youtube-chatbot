import os
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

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
    
    # =============================================================
    # STEP 3: AUGMENTATION - Prompt creation (Question + Context)
    # ===============================================
    prompt_template = """You are an assistant for question-answering tasks. 
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise.

Question: {question}

Context: {context}

Answer:"""
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["question", "context"]
    )
    print("Prompt template created\n")
    
    # Test retriever with a query
    query = "what is deepmind"
    relevant_docs = retriever.invoke(query)
    print(f"Query: '{query}'")
    print(f"Retrieved {len(relevant_docs)} relevant documents:\n")
    for i, doc in enumerate(relevant_docs, 1):
        print(f"Document {i}:")
        print(f"Content: {doc.page_content[:200]}...")
        print(f"Metadata: {doc.metadata}\n")
    
    # Concatenate page_content from all relevant documents as we can nit send 4 different docs to LLM
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    print(f"Context created by concatenating {len(relevant_docs)} documents")
    print(f"Context length: {len(context)} characters\n")
    
    # Invoke the prompt with context and question
    final_prompt = prompt.invoke({"question": query, "context": context})
    print("Final prompt generated:")
    print("="*50)
    print(final_prompt.text)
    print("="*50)
    
    # ========================================
    # STEP 4: Generation
    # ========================================
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0,
        openai_api_key=openai_api_key
    )
    print("\nLLM initialized (gpt-3.5-turbo)\n")
    
    response = llm.invoke(final_prompt.text)
    print("Generated Answer:")
    print("-"*50)
    print(response.content)
    print("-"*50)
    
    # ========================================
    # STEP 5: Building a chain
    # ========================================
    # Create a parallel chain that retrieves context and passes through the question
    parallel_chain = RunnableParallel(
        context=retriever | (lambda docs: "\n\n".join([doc.page_content for doc in docs])),
        question=RunnablePassthrough()
    )
    print("\nParallel chain created (context retrieval + question passthrough)\n")
    
    # Test the chain
    test_query = "what is demis"
    chain_result = parallel_chain.invoke(test_query)
    print(f"Chain Test Query: '{test_query}'")
    print(f"Chain Output:")
    print(f"  - Question: {chain_result['question']}")
    print(f"  - Context length: {len(chain_result['context'])} characters\n")
    
    # Create string output parser
    output_parser = StrOutputParser()
    print("String output parser created\n")
    
    # Final chain: parallel retrieval -> prompt -> LLM -> output parser
    main_chain = parallel_chain | prompt | llm | output_parser
    main_chain.invoke("Can you summarize the video?")
  
      


if __name__ == "__main__":
    main()
