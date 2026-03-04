from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
embeddings = OpenAIEmbeddings()
import re
import spacy

#input file
loader = PyPDFLoader("Input_1.pdf")
docs = loader.load()
print(docs)

#text cleaning
def clean_text(text):
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

#Medical NER
nlp = spacy.load("en_core_sci_sm")
doc = nlp(text)
entities = [(ent.text, ent.label_) for ent in doc.ents]

#Smart chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_documents(docs)

