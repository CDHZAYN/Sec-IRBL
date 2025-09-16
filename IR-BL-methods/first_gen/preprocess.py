import logging
import multiprocessing
from tqdm import tqdm
import git
import re
import inflection
from nltk.stem import PorterStemmer
import sys

stop_words = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 'yourself',
              'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself', 'it', 'its', 'itself',
              'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', 'these',
              'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do',
              'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while',
              'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before',
              'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
              'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each',
              'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
              'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now', 'd', 'll', 'm', 'o', 're', 've',
              'y', 'ain', 'aren', 'couldn', 'didn', 'doesn', 'hadn', 'hasn', 'haven', 'isn', 'ma', 'mightn', 'mustn',
              'needn', 'shan', 'shouldn', 'wasn', 'weren', 'won', 'wouldn', 'b', 'c', 'e', 'f', 'g', 'h', 'j', 'k', 'l',
              'n', 'p', 'q', 'u', 'v', 'w', 'x', 'z', 'us', 'always', 'already', 'would', 'however', 'perhaps', 'done',
              'cannot', 'can', 'sure', 'without', 'hi', 'could', 'doesn', 'must', 'able', 'much', 'everyone', 'anyone',
              'whatever', 'anyhow', 'yet', 'hence'}

# Java language keywords
java_keywords = {'abstract', 'assert', 'boolean', 'break', 'byte', 'case', 'catch', 'char', 'class', 'const',
                 'continue', 'default', 'do', 'double', 'else', 'enum', 'extends', 'false', 'final', 'finally', 'float',
                 'for', 'goto', 'if', 'implements', 'import', 'instanceof', 'int', 'interface', 'long', 'native', 'new',
                 'null', 'package', 'private', 'protected', 'public', 'return', 'short', 'static', 'strictfp', 'super',
                 'switch', 'synchronized', 'this', 'throw', 'throws', 'transient', 'true', 'try', 'void', 'volatile',
                 'while'}

filter_words_set = stop_words.union(java_keywords)

stemmer = PorterStemmer()

NUM_CPU = min(8, multiprocessing.cpu_count() - 1)


def preprocess_code_with_multiprocess(items):
    """idx for multiprocessing"""
    code, idx = items
    # code = remove_import_and_package(code)
    tokens, camel_word_split_record = _preprocess(code)
    return tokens, camel_word_split_record, idx


def remove_import_and_package(code):
    code_lines = code.split('\n')
    package_line_num = 0
    last_import_line_num = 0
    for i, line in enumerate(code_lines):
        if line.startswith('import '):
            last_import_line_num = i
        elif line.startswith('package '):
            package_line_num = i
        elif last_import_line_num != 0 and line:
            break
    new_start_line_num = max(last_import_line_num + 1, package_line_num + 1)
    code = '\n'.join(code_lines[new_start_line_num:])
    return code


def preprocess_code_main(code_contents):
    camel_word_record = {}
    code_tokens = []
    code_contents = list(zip(code_contents, range(len(code_contents))))
    logging.info(f'multiprocessing: NUM_CPU = {NUM_CPU}')

    with multiprocessing.Pool(NUM_CPU) as p:
        # results = list(tqdm(
        #     p.imap(preprocess_code_with_multiprocess, code_contents),
        #     total=len(code_contents),
        #     ncols=80,
        #     desc='preprocessing code',
        #     file=sys.stdout,
        #     leave=False
        # ))
        results = list(p.imap(preprocess_code_with_multiprocess, code_contents))
    results = list(sorted(results, key=lambda x: x[2]))

    for each_tokens, each_record, _ in results:
        code_tokens.append(each_tokens)
        camel_word_record.update(each_record)
    return code_tokens


def preprocess_report_main(report_text):
    tokens, camel_info = _preprocess(report_text)
    return tokens


def tokenize(sent):
    """
    将除了字母以外的字符全部替换为空格，然后按空格split
    """
    filter_sent = re.sub('[^a-zA-Z]', ' ', sent)
    tokens = filter_sent.split()
    return tokens


def split_camelcase(tokens, retain_camelcase=True):
    """
    按标点split
    :param tokens: [str]
    :param retain_camelcase: if True, the corpus will retain camel words after splitting them.
    :return: return_tokens: 所有的split好的token（如果retain_camelcase == True，则token中也会有原来的驼峰变量
    camel_word_split_record: 一个dict，key为未split的token，value为split好的list
    """

    def split_by_punc(token):
        """
        按标点split
        """
        new_tokens = []
        punctuation = r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""
        split_toks = re.split(fr'[{punctuation}]+', token)
        if len(split_toks) > 1:
            return_tokens.remove(token)
            for st in split_toks:
                if not st:  # st may be '', e.g. tok = '*' then split_toks = ['', '']
                    continue
                return_tokens.append(st)
                new_tokens.append(st)
        return new_tokens

    def split_by_camel(token):
        """
        先使用inflection将驼峰变量替换为下划线风格变量，然后split
        """
        camel_split = inflection.underscore(token).split('_')
        if len(camel_split) > 1:
            if any([len(cs) > 2 for cs in camel_split]):
                return_tokens.extend(camel_split)
                camel_word_split_record[token] = camel_split
                if not retain_camelcase:
                    return_tokens.remove(token)

    camel_word_split_record = {}  # record camel words and their generation e.g. CheckBuff: [check, buff]
    # return_tokens = tokens[:]
    return_tokens = []
    for tok in tokens:
        return_tokens.append(tok)
        if not bool(re.search(r'[a-zA-Z]', tok)):
            continue
        new_tokens = split_by_punc(tok)
        new_tokens = new_tokens if new_tokens else [tok]
        for nt in new_tokens:
            split_by_camel(nt)
    return return_tokens, camel_word_split_record


def normalize(tokens):
    """
    转换为全小写，并使用波特词干化
    """
    normalized_tokens = [tok.lower() for tok in tokens]
    normalized_tokens = [stemmer.stem(tok) for tok in normalized_tokens]
    return normalized_tokens


def filter_words(tokens):
    """
    去除单个字母和保存的stop words 和 java keywords
    """
    tokens = [tok for tok in tokens if tok not in filter_words_set and len(tok) > 1]
    return tokens


def _record_camel_word_split(camel_word_split_record):
    """
    再处理一道split_camelcase结果dict的value和key，然后使用波特词干化
    """
    processed_camel_word_split_record = {}
    for camel_word, split_camel in camel_word_split_record.items():
        camel_word = normalize([camel_word])
        camel_word = filter_words(camel_word)
        camel_word = [stemmer.stem(token) for token in camel_word]


        split_camel = normalize(split_camel)
        split_camel = filter_words(split_camel)
        split_camel = [stemmer.stem(token) for token in split_camel]
        if camel_word and split_camel:
            processed_camel_word_split_record[camel_word[0]] = split_camel
    return processed_camel_word_split_record


def _preprocess(sentence, record_camel_word_split=True):
    tokens = tokenize(sentence)
    split_tokens, camel_word_split_record = split_camelcase(tokens)
    normalized_tokens = normalize(split_tokens)
    filter_tokens = filter_words(normalized_tokens)
    processed_camel_word_split_record = {}
    if record_camel_word_split:
        processed_camel_word_split_record = _record_camel_word_split(camel_word_split_record)

    return filter_tokens, processed_camel_word_split_record


def filter_add_or_rename_code_paths(code_dir, commit_hash, modified_code_paths):
    """
    在所有modified_code_paths中，剔除指定版本相较上一版本属于新增文件的文件路径，并将重命名文件的路径修改为更名前的路径。
    """
    repo = git.Repo(code_dir)
    diff_info = repo.git.diff("--name-status", commit_hash, commit_hash + '~1', "--", "*.java")  # 可能为空
    if len(diff_info) == 0:
        return
    for each_file_info in diff_info.split('\n'):
        info = each_file_info.split('\t')
        action = info[0]
        if action == 'A':
            newly_add_code_path = info[1]
            for modified_path in modified_code_paths:
                if modified_path == newly_add_code_path:
                    modified_code_paths.remove(modified_path)
                    break
        elif action[0] == 'R':
            origin_code_path = info[1]
            rename_code_path = info[2]
            for modified_path in modified_code_paths:
                if modified_path == rename_code_path:
                    modified_code_paths.remove(modified_path)
                    # modified_code_paths.append(origin_code_path)
    return modified_code_paths
