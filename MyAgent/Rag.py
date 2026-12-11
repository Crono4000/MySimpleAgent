from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Rag:
    def __init__(self, model: str, base_url: str, api_key: str | None = None) -> None:
        self.embeddings: OllamaEmbeddings = OllamaEmbeddings(model=model, base_url=base_url,
                                                             num_ctx=2048,
                                                             client_kwargs={"headers": {"Authorization": f"Bearer {api_key}"}})

        self.vectorstore: Chroma = Chroma(
            collection_name="knowledge",
            embedding_function=self.embeddings,
            persist_directory="database"
        )

        self.splitter: RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    def add_texts(self, texts: list[str]) -> None:
        self.vectorstore.add_documents([
            Document(page_content=text) for text in texts
        ])

    def add_messages(self, messages: list[BaseMessage]) -> None:
        self.vectorstore.add_documents([
            Document(page_content=message.content,
                     metadata={"type": message.type}) for message in messages
        ])

    def search_texts(self, query: str) -> list[Document]:
        return self.vectorstore.similarity_search(
            query=query,
            k=5
        )

    def reset(self) -> None:
        self.vectorstore.reset_collection()

    def store_question(self, human: HumanMessage, ai: AIMessage) -> None:
        memory: str = f"User: {human.text}\nAssistant: {ai.text}"
        self.add_texts([memory])

    def absorb_document(self, file: str) -> None:
        with open(file, "r", encoding="UTF-8") as file:
            text: str = file.read()

        documents: list[Document] = self.splitter.create_documents([text])
        self.vectorstore.add_documents(documents)
