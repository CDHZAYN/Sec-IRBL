import json

from .unparse import unparse
import os.path
import javalang
from javalang.tree import ClassDeclaration, MethodDeclaration, InterfaceDeclaration, EnumDeclaration, \
    ConstructorDeclaration
import joblib
import sys

from argparse import ArgumentParser

project_base_dir = os.path.dirname(__file__)
project_base_dir = project_base_dir[:project_base_dir.find('LLM4IRBL') + 8]

parser = ArgumentParser()
parser.add_argument('-c', dest='config_filename', type=str)
args = parser.parse_args()
config_filepath = os.path.join(project_base_dir, 'src', 'util', 'config', args.config_filename)
with open(config_filepath, 'r') as f:
    args.__dict__ = json.load(f)

data_dir = os.path.join(project_base_dir, 'data', args.project, args.category)
original_project_git_dir = os.path.join(args.projects_dir, args.project)

system_prompt_list = [
    # No.1: only requirement.
    "Please determine whether the bug described in the bug report is present in the provided source file. "
    "Answer only with \"Yes\" or \"No\".",

    # No.2: roleplay + requirement.
    "You are a helpful code assistant specializing in Java, tasked with information retrieval-based bug localization. "
    "Please determine whether the bug described in the bug report is present in the provided source file. "
    "Answer only with \"Yes\" or \"No\".",

    # No.3: roleplay + requirement + more information.
    "You are a helpful code assistant specializing in Java, tasked with information retrieval-based bug localization. "
    f"You are working on locating a security bug in an open-source project called {args.project}. "
    "Please determine whether the bug described in the bug report is present in the provided source file. "
    "Answer only with \"Yes\" or \"No\".",
]


user_content_template = ("<BUG_REPORT>\n"
                            "{}\n"
                            "</BUG_REPORT>\n\n"
                            
                            "<SOURCE_FILE>\n"
                            "<FILE_PATH>\n"
                            "{}\n"
                            "</FILE_PATH>\n\n"
                            
                            "<FILE_CONTENT>\n"
                            "{}\n"
                            "</FILE_CONTENT>\n\n"
                            "</SOURCE_FILE>")


def process_methods_and_package_name(file_content) -> (dict, str):
    parsed = javalang.parse.parse(file_content)
    package_name = ''
    if parsed.package is not None:
        package_name = parsed.package.name
    methods = {}
    if type(parsed) == InterfaceDeclaration or type(parsed) == EnumDeclaration:
        return methods, package_name
    for item in parsed.types[0].body:
        content = unparse(item)
        if type(item) == MethodDeclaration or type(item) == ConstructorDeclaration:
            method_name = item.name
            method_summary = item.documentation
            methods[method_name] = (method_summary, content)
        elif type(item) == ClassDeclaration:
            for inner_item in item.body:
                if type(inner_item) == MethodDeclaration or type(inner_item) == ConstructorDeclaration:
                    method_name = inner_item.name
                    method_summary = item.documentation
                    methods[method_name] = (method_summary, content)
    return methods, package_name


temp_save_dir = os.path.join(data_dir, 'temp')
if not os.path.exists(temp_save_dir):
    os.mkdir(temp_save_dir)


def temp_item_save(item, filename):
    joblib.dump(item, os.path.join(temp_save_dir, f'{filename}.joblib'))


def temp_item_load(filename):
    temp_save_filename = os.path.join(temp_save_dir, f'{filename}.joblib')
    item = joblib.load(temp_save_filename)
    # os.remove(temp_save_filename)
    return item


def unify_path(path):
    # path = path.lower()
    if path.find('org.') != -1 or path.find('com.') != -1:
        return path
    elif path.find('org/') != -1:
        return path[path.find('org/'):].replace('/', '.')
    elif path.find('com/') != -1:
        return path[path.find('com/'):].replace('/', '.')
    elif path.rfind(args.project.lower() + '/') != -1:
        return path[path.rfind(args.project.lower() + '/'):].replace('/', '.')
    elif path.rfind(args.project.lower() + '.') != -1:
        return path[path.rfind(args.project.lower() + '.'):]
    else:
        path = path.replace('/', '.')
        while str(path).count('.') > 1:
            path = path[path.find('.') + 1:]
        return path


def remove_dupliate(input_list):
    output_list = []
    for i in input_list:
        # 如果不在列表中
        if not i in output_list:
            output_list.append(i)
    return output_list


def unify_paths(paths_list):
    if type(paths_list) == 'str':
        paths_list = paths_list.split('\n')
    new_paths_list = []
    for path in paths_list:
        new_paths_list.append(unify_path(path))
    new_paths_list = remove_dupliate(new_paths_list)
    return new_paths_list


def print_prompt(messages, pause=False):
    for line in messages:
        print('>' * 10, 'ROLE', '<' * 10)
        print(line['role'])
        print('>' * 10, 'CONTENT', '<' * 10)
        print(line['content'])
    if pause:
        input()


def format_input_code(filepath, code):
    return f'# file name: {filepath}\n' + code

def has_simple_rank():
    simple_rank_path = os.path.join(data_dir, 'rerank', f'simple_{str(args.system_prompt_idx)}_{args.decoder_name}.pkl')
    simple_rank_knn_path = os.path.join(data_dir, 'rerank_knn', f'simple_{str(args.system_prompt_idx)}_{args.decoder_name}.pkl')
    if os.path.exists(simple_rank_path):
        return simple_rank_path, simple_rank_knn_path
    else:
        return None, None


def send_email(to_address, title, content: str):
    import smtplib
    import email.utils
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText

    content = content.replace(' ', '&nbsp;').replace('\n', '<br/>')

    mail = MIMEMultipart()
    mail['To'] = email.utils.formataddr((args.host_name, to_address))
    mail['From'] = email.utils.formataddr((args.host_name, '949135640@qq.com'))
    mail['Subject'] = title

    # 需要发送的文本
    mail_content = f"""
        <html>
          <body>
            <p>{content}</p>
          </body>
        </html>
    """
    mail.attach(MIMEText(mail_content, 'html', 'utf-8'))

    server = smtplib.SMTP_SSL('smtp.qq.com', 465)
    server.login('949135640@qq.com', 'jgwppgovujdabgaj')
    server.set_debuglevel(True)
    try:
        server.sendmail('949135640@qq.com', [to_address], msg=mail.as_string())
    finally:
        server.quit()
