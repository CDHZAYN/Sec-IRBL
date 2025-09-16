from dataclasses import dataclass, asdict

from util import util
import os
import numpy as np
from pymilvus import MilvusClient, DataType, Function, FunctionType, AnnSearchRequest, WeightedRanker
from pymilvus import connections, db
from util.preprocess import preprocess

@dataclass
class InsertItem:
    issue_id: str
    hunk_idx: int
    text: str
    parsed_text: str
    dense: np.ndarray

class Milvus:
    def __init__(self, name, encoder, emb_type):
        self.parsed_corpus_dir = os.path.join(util.data_dir, 'parsed_corpus')
        self.name = name
        self.encoder = encoder
        self.dim = self.encoder.llm_embedding_dim * 2
        self.emb_type = emb_type

        # self.db_path = os.path.join(self.parsed_corpus_dir, f'milvus.db')
        # self.db = MilvusClient(self.db_path)
        self.db = MilvusClient(uri=f"http://{util.args.milvus_address}:19530")

        if self.db.has_collection(collection_name=self.name):
            self.db.drop_collection(collection_name=self.name)
        schema = MilvusClient.create_schema(auto_id=True)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="issue_id", datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name="hunk_idx", datatype=DataType.INT64)
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=60535)
        schema.add_field(field_name="parsed_text", datatype=DataType.VARCHAR, enable_analyzer=True, max_length=60535)
        schema.add_field(field_name="sparse", datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="dense", datatype=DataType.FLOAT_VECTOR, dim=self.dim)
        bm25_function = Function(
            name="text_bm25_emb",
            input_field_names=["parsed_text"],
            output_field_names=["sparse"],
            function_type=FunctionType.BM25,
        )
        schema.add_function(bm25_function)

        index_params = self.db.prepare_index_params()
        index_params.add_index(
            field_name="dense",
            index_type="FLAT",
            metric_type="COSINE",
        )
        index_params.add_index(
            field_name="sparse",
            index_type="AUTOINDEX",
            metric_type="BM25"
        )

        self.db.create_collection(collection_name=self.name, schema=schema, index_params=index_params)

    def emb(self, text) -> np.ndarray:
        emb = self.encoder.embed(text, truncate=False, output_cls_cat_avg=True)
        return emb

    def insert(self, issue_id, hunk_idx, text):
        parsed_text = preprocess(text)
        emb = self.emb(text)
        insert_item = InsertItem(issue_id, hunk_idx, text, parsed_text, emb)
        self.db.insert(
            collection_name=self.name,
            data=asdict(insert_item),
        )

    def retrieve(self, text, top_k) -> (list[int], list[int]):
        parsed_text = preprocess(text)
        emb = self.emb(text)

        search_param_1 = {
            "data": [emb],
            "anns_field": "dense",
            "limit": top_k,
            "param": {},
        }
        request_dense = AnnSearchRequest(**search_param_1)

        search_param_2 = {
            "data": [parsed_text],
            "anns_field": "sparse",
            "limit": top_k,
            "param": {},
        }
        request_sparse = AnnSearchRequest(**search_param_2)

        reqs = [request_dense, request_sparse]
        weight = [1, 0] # fully dense by default
        if self.emb_type == 'dense':
            weight = [1, 0]
        if self.emb_type == 'sparse':
            weight = [0, 1]
        if self.emb_type == 'hybrid':
            weight = [0.5, 0.5]
        ranker = WeightedRanker(weight[0], weight[1])
        res = self.db.hybrid_search(
            collection_name=self.name,
            reqs=reqs,
            ranker=ranker,
            limit=top_k,
            output_fields=["issue_id", "hunk_idx", "text"],
        )

        res = res[0]
        distance_list = [item['distance'] for item in res]
        entity_list = [item['entity'] for item in res]
        return distance_list, entity_list
