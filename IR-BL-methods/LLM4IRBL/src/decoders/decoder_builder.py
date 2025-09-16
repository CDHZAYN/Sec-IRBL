from .base_decoder import BaseDecoder
from .reasoning_decoder import ReasoningDecoder
from util.util import args


class DecoderBuilder:

    def __init__(self, model_name: str):
        model_name_to_model_path_dict = args.decoder_name_to_path_dict

        if model_name not in model_name_to_model_path_dict.keys():
            raise ValueError(f'Invalid model name: {model_name}')

        self.model_name = model_name
        self.model_path = model_name_to_model_path_dict[model_name]
        # self.has_reasoning = has_reasoning

    def build(self):
        if self.model_name == 'Qwen3':
            decoder = ReasoningDecoder(self.model_path, self.model_name)
        else:
            decoder = BaseDecoder(self.model_path, self.model_name)

        return decoder