import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from .base import BaseQuery

class TFIDFQuery(BaseQuery):
    def __init__(self, corpus):
        super().__init__(corpus)

    def query(self, report_tokens, file_tokens_dict):
        similarities = {}
        vectorizer = TfidfVectorizer()
        file_vecs_list = vectorizer.fit_transform([' '.join(item) for item in file_tokens_dict.values()])
        report_vec = vectorizer.transform([' '.join(report_tokens)])[0]
        file_vecs_dict = dict(zip(file_tokens_dict.keys(), file_vecs_list))
        for file, file_vec in file_vecs_dict.items():
            similarity = np.dot(report_vec.toarray()[0], file_vec.toarray()[0]).item()
            similarities[file] = similarity

        # 根据相似度对Java文件进行排序
        sorted_files = dict(sorted(similarities.items(), key=lambda x: x[1], reverse=True))
        # rank = dict(zip([item[0] for item in sorted_files], range(1, len(sorted_files) + 1)))
        return sorted_files
