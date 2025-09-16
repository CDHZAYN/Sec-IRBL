import math
import re

from tqdm import tqdm
from modelscope import snapshot_download
import javalang
import torch
import random
import traceback

from util import util
from util.unparse import unparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import namedtuple


class ReasoningDecoder:

    def __init__(self, llm_path_or_name: str, model_name='Qwen3'):
        if llm_path_or_name.startswith('/'):
            model_id = llm_path_or_name
        else:
            model_id = snapshot_download(llm_path_or_name, revision='master')
        self.model_name = model_name

        # if util.has_simple_rank() is not None and util.args.fusion_type == 'separate':
        #     print('Skipping loading decoder weights for separate strategy and existing rank list.')
        #     return
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map='auto')
        self.context_length = 128000
        yes_pattern = re.compile(r'^[^a-zA-Z0-9]*(yes|Yes|YES)[^a-zA-Z0-9]*$')
        self.yes_token_to_id_dict = {token: idx for token, idx in dict(self.tokenizer.get_vocab()).items() if
                                     yes_pattern.match(token)}
        self.Yes_token_id = self.yes_token_to_id_dict.get('Yes', None)
        if self.Yes_token_id is None:
            self.Yes_token_id = list(self.yes_token_to_id_dict.values())[0]
        print('yes tokens: ', self.yes_token_to_id_dict, '"Yes" token:', self.Yes_token_id)

        self.model.eval()
        torch.cuda.manual_seed(util.args.seed)
        torch.manual_seed(util.args.seed)

    def parse_output(self, model_output):
        """
        The behavior of model.generate() is inconsistent with the description in Transformers Docs.
        In practice, the shape of output.sequences is (1, input_token_length_after_applying_template +
         max_new_tokens), so we have to remove input from the output XD.
        :param model_output:
        :return:
        """
        model_output = model_output.sequences[0].detach().to("cpu")
        model_output = self.tokenizer.decode(model_output)
        model_output = model_output.split('ssistant')[-1].strip()
        return model_output

    def chat(self, messages, max_new_tokens=1024, temperature=0):
        try:
            input_ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                           return_tensors="pt", enable_thinking=False).cuda()
        except TypeError as e:
            print(traceback.format_exc())
            print('exception occurred when tokenizing following sequence:')
            util.print_prompt(messages)
            return '', None

        attention_mask = torch.ones(input_ids.shape).cuda()
        try:
            with torch.no_grad():
                if temperature == 0:
                    # For greedy search (do_sample=False), scores == logits.
                    output = self.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                                 return_dict_in_generate=True, output_logits=True,
                                                 max_new_tokens=max_new_tokens,
                                                 do_sample=False, temperature=None, top_k=None, top_p=None,
                                                 pad_token_id=self.tokenizer.eos_token_id, use_cache=False)
                else:
                    output = self.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                                 return_dict_in_generate=True, output_logits=True,
                                                 max_new_tokens=max_new_tokens, temperature=temperature,
                                                 pad_token_id=self.tokenizer.eos_token_id, use_cache=False)

        except torch.cuda.OutOfMemoryError as e:
            print(traceback.format_exc())
            print('exception occurred! input id shape is', input_ids.shape)
            # util.print_prompt(messages)
            return '', None
        return self.parse_output(output), output

    def binary_classify(self, messages):

        def aggregate_yes_prob(logit):
            logit = torch.softmax(logit, dim=-1)
            yes_prob_list = [logit[value] for value in self.yes_token_to_id_dict.values()]
            yes_prob_sum = sum(yes_prob_list)
            Yes_prob = logit[self.Yes_token_id]
            return Yes_prob, yes_prob_sum

        output_str, output = self.chat(messages, max_new_tokens=1)
        if output is None:
            return 0, 0
        classify_token_logit = output.logits[0][0].contiguous()
        Yes_prob, yes_prob_sum = aggregate_yes_prob(classify_token_logit)
        return Yes_prob.item(), yes_prob_sum.item()
