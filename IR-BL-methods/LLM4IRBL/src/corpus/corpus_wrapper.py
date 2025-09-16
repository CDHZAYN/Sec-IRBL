from attr import dataclass
from util import util
from .database.milvus import Milvus

from .corpus import Corpus

@dataclass
class RetrievedItem:
    report_content: str
    filepath: str
    hunk_content: str
    is_fixed: bool
    distance: float

class CorpusWrapper(Corpus):
    def __init__(self, encoder, emb_type='dense', emb_entity='code', add_fixed_examples=False):
        """
        :param encoder:
        :param emb_type: either "dense", "sparse" or "hybrid"
        :param emb_entity: either "code", "report" or "pair"
        :param add_fixed_examples: whether to recognize fixed hunk as negative code content.
        """
        super().__init__()

        self.emb_entity = emb_entity
        self.database = Milvus(util.args.project, encoder, emb_type)

        for issue_id, issue_item in self.issue_info_dict.items():
            if issue_item.dataset_split_type == 'test':
                continue
            report = issue_item.report_content
            # Store report emb
            if self.emb_entity == 'report':
                query = util.user_content_template.format(report, '', '')
                self.database.insert(issue_id, -1, query)
                continue
            for hunk_idx, hunk_item in enumerate(issue_item.hunk_list):
                if not add_fixed_examples and hunk_item.is_fixed:
                    continue
                code = hunk_item.hunk_content
                if self.emb_entity == 'code':
                    query = util.user_content_template.format('', hunk_item.filepath, code)
                    self.database.insert(issue_id, hunk_idx, query)
                elif self.emb_entity == 'pair':
                    query = util.user_content_template.format(report, hunk_item.filepath, code)
                    self.database.insert(issue_id, hunk_idx, query)

    def get_similar_pair_by_report(self, report, top_k) -> list[RetrievedItem]:
        """
        :param report:
        :param top_k:
        :return: list[(report_content, filepath, hunk_content, is_fixed)]
        """
        query = util.user_content_template.format(report, '', '')
        distance_list, result_list = self.database.retrieve(query, top_k)
        pair_result_list = []
        for distance, result_item in zip(distance_list, result_list):
            issue_id = result_item['issue_id']
            report_content = result_item['text']
            for hunk_item in self.issue_info_dict[issue_id].hunk_list:
                pair_result_list.append(RetrievedItem
                    (report_content, hunk_item.filepath, hunk_item.hunk_content, hunk_item.is_fixed, distance))
        return pair_result_list[:top_k]

    def get_similar_pair_by_code(self, filepath, code, top_k) -> list[RetrievedItem]:
        query = util.user_content_template.format('', filepath, code)
        distance_list, result_list = self.database.retrieve(query, top_k)
        pair_result_list = []
        for distance, result_item in zip(distance_list, result_list):
            issue_id = result_item['issue_id']
            hunk_idx = result_item['hunk_idx']
            filepath = self.issue_info_dict[issue_id].hunk_list[hunk_idx].filepath
            report_content = self.issue_info_dict[issue_id].report_content
            hunk_content = result_item['text']
            is_fixed = self.issue_info_dict[issue_id].hunk_list[hunk_idx].is_fixed
            pair_result_list.append(RetrievedItem(report_content, filepath, hunk_content, is_fixed, distance))
        return pair_result_list[:top_k]

    def get_similar_pair_by_pair(self, report, filepath, code, top_k) -> list[RetrievedItem]:
        query = util.user_content_template.format(report, filepath, code)
        distance_list, result_list = self.database.retrieve(query, top_k)
        pair_result_list = []
        for distance, result_item in zip(distance_list, result_list):
            issue_id = result_item['issue_id']
            hunk_idx = result_item['hunk_idx']
            filepath = self.issue_info_dict[issue_id].hunk_list[hunk_idx].filepath
            report_content = self.issue_info_dict[issue_id].report_content
            hunk_content = self.issue_info_dict[issue_id].hunk_list[hunk_idx].hunk_content
            is_fixed = self.issue_info_dict[issue_id].hunk_list[hunk_idx].is_fixed
            pair_result_list.append(RetrievedItem(report_content, filepath, hunk_content, is_fixed, distance))
        return pair_result_list[:top_k]

    def get_similar_pair(self, text_dict, top_k=16) -> list[RetrievedItem]:
        report = text_dict['report']
        filepath = text_dict['filepath']
        code = text_dict['code']
        if self.emb_entity == 'report':
            return self.get_similar_pair_by_report(report, top_k)
        elif self.emb_entity == 'code':
            return self.get_similar_pair_by_code(filepath, code, top_k)
        elif self.emb_entity == 'pair':
            return self.get_similar_pair_by_pair(report, filepath, code, top_k)
