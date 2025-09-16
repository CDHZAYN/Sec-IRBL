import traceback
from tqdm import tqdm

from encoders import EncoderBuilder
from decoders import DecoderBuilder
from util import util
from corpus import CorpusWrapper
from corpus import Corpus
from invokers import *
from evaluate import evaluate
from filters import PrefilterLoader


def main():
    """
    (* represents the default choice)
    - Objective:
        - ICL demonstrations → only positive:
            - similar report
            - similar code
            - *whole example
    - Embedding:
        - *BERT
        - CodeBERT
        - UnixCoder
        - LLM-Embedder
    - Retrieval:
        - dense
        - BM25
        - *Hybrid Search
    - Fusion:
        - *examples + query → response (Original)
        - (examples → response) + (query → response) (kNN-Prompt)
        - (example + query)…(example + query)→response (REPLUG)
    """

    if util.args.is_rag:
        print('loading encoder-only model...')
        encoder = EncoderBuilder(util.args.encoder_name).build()
        print('loading corpus...')
        corpus = CorpusWrapper(encoder, emb_type=util.args.emb_type, emb_entity=util.args.emb_entity, add_fixed_examples=True)
    else:
        corpus = Corpus()

    print('loading decoder-only model...')
    decoder = DecoderBuilder(util.args.decoder_name).build()

    # prefilter = PrefilterLoader(corpus)
    prefilter = None

    if util.args.is_rag:
        invoker = RAGInvoker(corpus, decoder, util.args.n_shot,
                             emb_entity=util.args.emb_entity,
                             fusion_type=util.args.fusion_type,
                             system_prompt_idx=util.args.system_prompt_idx
                             )
    else:
        invoker = SimpleInvoker(corpus, decoder, system_prompt_idx=util.args.system_prompt_idx)

    test_data_list = corpus.get_issue_item_list('test')
    for item in tqdm(test_data_list):
        if prefilter:
            invoker.invoke(item, prefilter)
        else:
            invoker.invoke(item)
    invoker.save()

    evaluate()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        util.send_email(util.args.email_address, 'ERROR!!!', traceback.format_exc())
