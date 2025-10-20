import os
import uuid
from itertools import islice
from typing import List, Dict, Any, Generator
import requests
from tqdm import tqdm
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
from dotenv import load_dotenv

load_dotenv()

PYTHON_FAQ_TEXT = """
问题：Python 中列表和元组的区别是什么？
回答：列表是可变的，意味着它们的元素可以被改变，而元组是不可变的。列表使用方括号 `[]`，元组使用圆括号 `()`。

问题：什么是 Python 装饰器？
回答：装饰器是 Python 中的一种设计模式，允许用户在不修改现有对象结构的情况下向其添加新功能。它们通常用于日志记录、计时和访问控制。

问题：Python 的全局解释器锁（GIL）是如何工作的？
回答：GIL 是一个互斥锁，用于保护对 Python 对象的访问，防止多个线程同时执行 Python 字节码。这意味着即使在多核处理器上，也只有一个线程可以同时执行 Python 代码。

问题：Python 中 `==` 和 `is` 的区别是什么？
回答：`==` 检查值是否相等（两个对象的内容是否相同？），而 `is` 检查身份（两个变量是否指向内存中的同一个对象？）。

问题：解释列表推导式及其好处。
回答：列表推导式提供了一种简洁的方式来创建列表。它们通常比使用传统的 `for` 循环和 `.append()` 调用更易读且更快。

问题：函数定义中的 `*args` 和 `**kwargs` 是什么？
回答：`*args` 允许你向函数传递可变数量的非关键字参数，这些参数以元组形式接收。`**kwargs` 允许你传递可变数量的关键字参数，以字典形式接收。

问题：什么是 Python 的魔术方法（例如 `__init__`、`__str__`）？
回答：魔术方法，或称双下划线方法，是你可以定义的特殊方法，用于为你的类添加"魔法"。它们由 Python 为内置操作调用，例如 `__init__` 用于对象创建，`__add__` 用于 `+` 运算符。

问题：Python 中的错误处理是如何工作的？
回答：Python 使用 `try...except` 块来处理异常。可能引发错误的代码放在 `try` 块中，处理异常的代码放在 `except` 块中。

问题：`if __name__ == "__main__":` 块的用途是什么？
回答：这个块确保其中的代码只在脚本被直接执行时运行，而不是在被导入为另一个脚本的模块时运行。

问题：Python 中的生成器是什么？
回答：生成器是创建迭代器的一种简单方式。它们是使用 `yield` 关键字一次返回一个值序列的函数，为大型数据集节省内存。
"""

# === Xinference Embedding Client ===
class XinferenceEmbedding:
    def __init__(self):
        self.api_base = os.getenv("EMBEDDING_API_BASE")
        self.model = os.getenv("EMBEDDING_MODEL")
        self.api_key = os.getenv("EMBEDDING_API_KEY")
        if not all([self.api_base, self.model, self.api_key]):
            raise ValueError("Missing Xinference embedding configuration in .env")

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.api_base}{endpoint}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        return response.json()

    def get_text_embedding(self, text: str) -> List[float]:
        result = self._post(
            "/embeddings",
            {"model": self.model, "input": text}
        )
        return result["data"][0]["embedding"]

    def get_text_embedding_batch(self, texts: List[str]) -> List[List[float]]:
        result = self._post(
            "/embeddings",
            {"model": self.model, "input": texts}
        )
        return [d["embedding"] for d in result["data"]]

    def get_query_embedding(self, query: str) -> List[float]:
        return self.get_text_embedding(query)


# === Utility ===
def batch_generator(data: List[Any], batch_size: int):
    for i in range(0, len(data), batch_size):
        yield data[i : i + batch_size]


# === FAQEngine ===
class FAQEngine:
    def __init__(self, milvus_host: str, milvus_port: str, collection_name: str,
                 milvus_user: str = None, milvus_password: str = None):
        print("Initializing Xinference embedding model...")
        self.embed_model = XinferenceEmbedding()
        self.vector_dim = len(self.embed_model.get_text_embedding("test"))
        print(f"Embedding dimension: {self.vector_dim}")

        # Connect to Milvus
        connect_params = {
            "alias": "default",
            "host": milvus_host,
            "port": milvus_port
        }
        if milvus_user and milvus_password:
            connect_params["user"] = milvus_user
            connect_params["password"] = milvus_password

        connections.connect(**connect_params)
        self.collection_name = collection_name
        self.collection = None
        print("Connected to Milvus.")

    @staticmethod
    def parse_faq(text: str) -> List[str]:
        return [qa.replace("\n", " ").strip() for qa in text.strip().split("\n\n")]

    def setup_collection(self, faq_text: str, batch_size: int = 64):
        faq_contexts = self.parse_faq(faq_text)

        # Check if collection exists
        if utility.has_collection(self.collection_name):
            print(f"Collection '{self.collection_name}' already exists.")
            self.collection = Collection(self.collection_name)
            self.collection.load()
        else:
            print(f"Creating collection '{self.collection_name}'...")

            # Define schema
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
                FieldSchema(name="context", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.vector_dim)
            ]
            schema = CollectionSchema(fields=fields, description="Python FAQ collection")

            # Create collection
            self.collection = Collection(name=self.collection_name, schema=schema)

            # Create index for vector field
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "IP",  # Inner Product (similar to DOT product)
                "params": {"nlist": 128}
            }
            self.collection.create_index(field_name="vector", index_params=index_params)
            print(f"Collection '{self.collection_name}' created with index.")

        print(f"Ingesting {len(faq_contexts)} documents...")
        for batch in tqdm(batch_generator(faq_contexts, batch_size)):
            embeddings = self.embed_model.get_text_embedding_batch(batch)

            # Prepare data for Milvus
            ids = [str(uuid.uuid4()) for _ in batch]
            contexts = batch
            vectors = embeddings

            # Insert data
            self.collection.insert([ids, contexts, vectors])

        print("Data ingestion complete.")

        # Flush to ensure data is written
        self.collection.flush()

        # Load collection into memory for searching
        self.collection.load()
        print("Collection ready.")

    def answer_question(self, query: str, top_k: int = 3) -> str:
        query_embedding = self.embed_model.get_query_embedding(query)

        # Define search parameters
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 10}
        }

        # Perform search
        search_result = self.collection.search(
            data=[query_embedding],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            output_fields=["context"]
        )

        # Check if results are found
        if not search_result or not search_result[0]:
            return "我在知识库中找不到相关答案。"

        # Filter by score threshold (0.5 for inner product similarity)
        hits = search_result[0]
        relevant_contexts = [
            hit.entity.get("context")
            for hit in hits
            if hit.score >= 0.5
        ]

        if not relevant_contexts:
            return "我在知识库中找不到相关答案。"

        return "\n\n---\n\n".join(relevant_contexts)
