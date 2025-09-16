import numpy as np
from .base_encoder import BaseEncoder
from .UniXcoder import UniXcoder
from util.util import args


class EncoderBuilder:

    def __init__(self, model_name='BERT'):
        model_name_to_model_path_dict = args.encoder_name_to_path_dict

        if model_name not in model_name_to_model_path_dict.keys():
            raise ValueError(f'Invalid model name: {model_name}')

        self.model_name = model_name
        self.model_path = model_name_to_model_path_dict[model_name]

    def build(self):
        if self.model_name == 'UniXcoder':
            encoder = UniXcoder(self.model_path, self.model_name)
        else:
            encoder = BaseEncoder(self.model_path, self.model_name)
        return encoder
