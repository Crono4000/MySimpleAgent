from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path


class Rag:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        storage_dir: str = "./agent_data"
    ) -> None:
        self.embeddings: OllamaEmbeddings = OllamaEmbeddings(model=model, base_url=base_url,
                                                             num_ctx=2048,
                                                             client_kwargs={"headers": {"Authorization": f"Bearer {api_key}"}})

        self.vectorstore: Chroma = Chroma(
            collection_name="knowledge",
            embedding_function=self.embeddings,
            persist_directory=str(
                Path(storage_dir) / "knowledge"
            )
        )

        self.memory_store: Chroma = Chroma(
            collection_name="memory",
            embedding_function=self.embeddings,
            persist_directory=str(
                Path(storage_dir) / "knowledge"
            )
        )

        self.splitter: RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    def search_texts(self, query: str) -> list[Document]:
        return self.vectorstore.similarity_search(
            query=query,
            k=5
        )

    def add_memories(self, memories: list[str]) -> None:
        if memories:
            self.memory_store.add_documents([
                Document(page_content=memory)
                for memory in memories
            ])

    def search_memories(self, query: str) -> list[Document]:
        return self.memory_store.similarity_search(
            query=query,
            k=5
        )

    def reset_memories(self) -> None:
        self.memory_store.reset_collection()

    def replace_documents(self, documents: list[dict[str, str]]) -> int:

        chunks: list[Document] = []

        for document in documents:
            result = self.splitter.create_documents(
                texts=[document["text"]],
                metadatas=[{
                    "source": document["source"]
                }]
            )

            chunks.extend(result)

        self.vectorstore.reset_collection()

        if chunks:
            self.vectorstore.add_documents(chunks)

        return len(documents)
