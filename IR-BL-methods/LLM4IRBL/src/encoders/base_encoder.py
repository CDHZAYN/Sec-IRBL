from transformers import AutoTokenizer, AutoModel
import torch


class BaseEncoder:

    def __init__(self, llm_path_or_name, model_name='BERT'):
        self.model_name = model_name
        self.model = AutoModel.from_pretrained(llm_path_or_name, device_map='auto')
        self.model = self.model.eval()
        self.llm_embedding_dim = self.model.config.hidden_size
        self.tokenizer = AutoTokenizer.from_pretrained(llm_path_or_name)
        self.cls_token_id = self.tokenizer.cls_token_id
        self.sep_token_id = self.tokenizer.sep_token_id
        if self.cls_token_id is None or self.sep_token_id is None:
            raise NotImplementedError('No CLS or SEP token found in the tokenizer!')

    def embed(self, text, truncate=False, output_cls_cat_avg=False) -> torch.Tensor:
        input_ids = self.tokenizer(text, truncation=False, return_tensors='pt').input_ids[0]
        max_position_embeddings = self.model.config.max_position_embeddings - 2
        if self.model_name == 'CodeBERT':
            max_position_embeddings -= 2
        input_ids_split_list = torch.split(input_ids, max_position_embeddings - 2, dim=0)
        input_ids_split_list = [torch.cat((torch.tensor([self.cls_token_id]), sublist,
                                           torch.tensor([self.sep_token_id])))
                                for sublist in input_ids_split_list]
        output = []
        with torch.no_grad():
            for sublist in input_ids_split_list:
                sub_emb = \
                self.model(sublist.unsqueeze(0), attention_mask=torch.ones(1, sublist.shape[-1])).last_hidden_state[0]
                output.append(sub_emb)
                if truncate:
                    break
        if output_cls_cat_avg:
            output = torch.cat([torch.cat((item[0], torch.mean(item[1:-1], dim=0))).unsqueeze(0) for item in output],
                               dim=0)
            output = torch.mean(output, dim=0)
            return output
        else:
            output = torch.cat(output, dim=0)
            return output
