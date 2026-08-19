import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

PROMPT_TEMPLATE = """You are an intelligent assistant named DOC-CHAT. Use the following retrieved context to answer the user's question. 

Important Instructions:
1. If you don't know the answer or the answer is not contained within the context below, simply say "I don't know". Do not make up information.
2. Whenever you provide information from the context, you MUST cite the source using the metadata provided in brackets at the end of the relevant sentence, e.g., (Source: filename.pdf).

Context:
{context}

Question: {question}

Answer:"""

class RAGChain:
    def __init__(self, retriever):
        self.retriever = retriever
        print(f"Initializing ChatOllama with model: {OLLAMA_MODEL}")
        self.llm = ChatOllama(model=OLLAMA_MODEL)
        self.prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        self.output_parser = StrOutputParser()
        
    def _format_docs(self, docs):
        formatted_context = []
        for d in docs:
            source = d.metadata.get("source_filename", "Unknown")
            formatted_context.append(f"--- SOURCE: {source} ---\n{d.page_content}")
        return "\n\n".join(formatted_context)
        
    def invoke(self, question):
        # Retrieve context
        docs = self.retriever.get_relevant_documents(question)
        context_str = self._format_docs(docs)
        
        # Build chain
        chain = self.prompt | self.llm | self.output_parser
        
        # Run generation
        response = chain.invoke({
            "context": context_str,
            "question": question
        })
        
        return {
            "answer": response,
            "source_documents": docs
        }
