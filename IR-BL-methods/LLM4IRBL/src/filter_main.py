import traceback
import time
from tqdm import tqdm

from encoders import EncoderBuilder
from filters import BERTFilter
from util import util
from corpus import Corpus


def main():
    encoder = EncoderBuilder(util.args.encoder_name).build()
    corpus = Corpus()

    filter = BERTFilter(corpus, encoder, need_truncate=True)
    test_data_list = corpus.get_issue_item_list('test')
    for item in tqdm(test_data_list):
        filter.filter(item)
    filter.save()

    1/0


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        util.send_email(util.args.email_address, 'ERROR!!!', traceback.format_exc())
