import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()


#function to load a pdf file
def read_doc(directory):
   file_loader= PyPDFLoader(directory)
   documents = file_loader.load();
   return documents
docs=read_doc("budget_speech.pdf")


#function to split the document into smaller chunks
def text_splitter(docs, chunk_size=800, chunk_overlap=50):
   splitted_text=RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
   split_doc = splitted_text.split_documents(docs)
   return split_doc
splitted_docs=text_splitter(docs=docs)

#convert chunks into vectors through embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

#vector Search Db in pinecone
from pinecone import Pinecone

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
texts = [doc.page_content for doc in splitted_docs]
# To get the unique host for an index, 
vectors = embeddings.embed_documents(texts)
index = pc.Index(host="https://vectordb-vmirgzj.svc.aped-4627-b74a.pinecone.io")
pinecone_vectors = [
    {
        "id": f"chunk-{i}",
        "values": vector,
        "metadata": {
            "text": texts[i]
        }
    }
   
    for i, vector in enumerate(vectors)
]

index.upsert(
    namespace= "__default__",
    vectors=pinecone_vectors
)

#Cosine Similarity search retrieve result respect to vector Db
from langchain_core.documents import Document
def retrieve_results(query, k=2):
   query_vector = embeddings.embed_query(query)
   matching_results = index.query(
    namespace="__default__", 
    vector = query_vector,
    top_k = k,
    include_metadata=True
)

   return matching_results

from langchain_classic.chains.question_answering import load_qa_chain
from langchain_openai import ChatOpenAI
api_key= os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model="gpt-4.1-mini", api_key=api_key)
chain = load_qa_chain(
    llm=llm,
    chain_type="stuff"
)

def retrieve_doc(doc_search):
   documents = []
   for match in doc_search['matches']:
       documents.append(Document(page_content=match['metadata']['text'],
                                 metadata= {"score": match['score'], "id" : match['id']}))
   return documents


def retrieve_answer(query):
   doc_search = retrieve_results(query)
   documents= retrieve_doc(doc_search)
   response = chain.invoke({
      "input_documents": documents,
        "question": query})
   return response['output_text']

our_query = "How is the agriculture doing?"
answer = retrieve_answer(our_query)
print("Answer:", answer)

