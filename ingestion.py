import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
load_dotenv()

if __name__ == '__main__':
    print("Ingesting...")
    print(os.environ['PINECONE_API_KEY'])
    ssl_cert_file = os.environ.get('SSL_CERT_FILE')
    if ssl_cert_file and not Path(ssl_cert_file).exists():
        os.environ.pop('SSL_CERT_FILE', None)
    file_path = Path(__file__).with_name('mediumblog1.txt')
    loader = TextLoader(str(file_path))
    document=loader.load()
    print('splitting...........')
    text_splitter=CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts=text_splitter.split_documents(document)
    print(f"created{len(texts)}chunks")
    embeddings = GoogleGenerativeAIEmbeddings(
        model=os.environ.get("GOOGLE_EMBEDDING_MODEL", "models/gemini-embedding-001"),
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        output_dimensionality=int(os.environ.get("GOOGLE_EMBEDDING_DIM", "1024")),
    )
    print('ingesting')
    PineconeVectorStore.from_documents(texts,embeddings,index_name=os.environ.get('INDEX_NAME'))
    print('finish')