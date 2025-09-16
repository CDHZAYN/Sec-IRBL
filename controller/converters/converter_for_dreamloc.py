import csv
import json
import sys
import xml.etree.ElementTree as ET
import pandas as pd
import git
import re
import time
import datetime

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def init(project, category, train_and_validate_value, test_value):
    info_list = []

    with open(f'../original_data/{category}/report-commit-map_{project}.csv', 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)  # 创建一个CSV读取器
        cnt = 0
        for row in reader:
            if ((row['dataset_split_type'] == 'train' or row['dataset_split_type'] == 'validate') and
                (row['type'] == train_and_validate_value or train_and_validate_value == 'All')) or \
                    (row['dataset_split_type'] == 'test' and (row['type'] == test_value or test_value == 'All')):
                # issue_id = row['issue_id'].split('-')[1]
                issue_id = row['issue_id']
                summary = row['summary']
                description = row['description']
                report_time = row['issue_open_time']
                report_timestamp = row['issue_open_timestamp']
                status = 'Resolved'
                commit = row['earliest_commit']
                commit_timestamp = row['earliest_commit_timestamp']
                split = row['dataset_split_type']

                # MODIFIED 2025.5.13: change files to MD_EC_files
                files = '\n'.join(
                    # [item.split('@')[1] for item in row['files'].split('\n') if str(item).startswith(commit)]
                    set([item.split('@')[1] for item in row['MD_EC_files'].split('\n')])
                )
                if len(files) != 0:
                    cnt += 1
                    info_list.append(
                        {'id': str(cnt), 'bug_id': issue_id, 'summary': summary, 'description': description,
                         'report_time': report_time, 'report_timestamp': report_timestamp, 'status': status,
                         'commit': commit, 'commit_timestamp': commit_timestamp, 'files': files, 'split': split})

    return info_list


def csv_to_xml(project, info_list, xml_file):
    """
    根据提取出的对应信息，生成dream_loc指定格式的report xml文件
    dream_loc默认一个commit hash只能对应一个bug report，否则会报错
    对于commit，只保存尽可能最旧的一次的hash和时间
    （尽可能的意思是，如果时间上最旧的一次commit不提交.java文件，则顺位找较新的一次commit hash；并且需要与已经找到对应的commit不产生冲突）
    """
    # 创建根节点
    root = ET.Element('pma_xml_export', version="1.0")
    root.set("xmlns:ns0", "http://www.phpmyadmin.net/some_doc_url/")
    structure_schemas = ET.SubElement(root, 'ns0:structure_schemas')
    database = ET.SubElement(structure_schemas, 'ns0:database', charset="latin1", collation="latin1_swedish_ci",
                             name=project)
    table = ET.SubElement(database, 'ns0:table', name=project)
    table_text = f"""CREATE TABLE `{project}` (
                  `id` int(11) NOT NULL AUTO_INCREMENT,
                  `bug_id` int(11) NOT NULL,
                  `summary` tinytext CHARACTER SET utf8 NOT NULL,
                  `description` text CHARACTER SET utf8 NOT NULL,
                  `report_time` datetime NOT NULL,
                  `report_timestamp` float NOT NULL,
                  `status` varchar(50) CHARACTER SET utf8 NOT NULL,
                  `commit` varchar(50) CHARACTER SET utf8 NOT NULL,
                  `commit_timestamp` float NOT NULL,
                  `files` mediumtext CHARACTER SET utf8 NOT NULL,
                  PRIMARY KEY (`id`)
                ) ENGINE=MyISAM DEFAULT CHARSET=latin1;"""
    table.text = table_text
    database = ET.SubElement(root, 'database', name=project)

    for info in info_list:
        table = ET.SubElement(database, 'table', name=project)
        id_id = ET.SubElement(table, 'column', name='id')
        id_id.text = info['id']
        bug_id = ET.SubElement(table, 'column', name='bug_id')
        bug_id.text = info['bug_id']
        summary = ET.SubElement(table, 'column', name='summary')
        summary.text = info['summary']
        description = ET.SubElement(table, 'column', name='description')
        description.text = info['description']
        report_time = ET.SubElement(table, 'column', name='report_time')
        report_time.text = info['report_time']
        report_timestamp = ET.SubElement(table, 'column', name='report_timestamp')
        report_timestamp.text = info['report_timestamp']
        status = ET.SubElement(table, 'column', name='status')
        status.text = 'resolved'

        commit = ET.SubElement(table, 'column', name='commit')
        commit.text = info['commit']
        commit_timestamp = ET.SubElement(table, 'column', name='commit_timestamp')
        commit_timestamp.text = info['commit_timestamp']
        files = ET.SubElement(table, 'column', name='files')
        files.text = info['files']

    # 创建XML树
    tree = ET.ElementTree(root)

    # 写入XML文件
    tree.write(str(xml_file), encoding='utf-8')


def output_dataset_split_json(info_list, json_path):
    split_dict = {}
    for info in info_list:
        split_dict[info['bug_id']] = info['split']
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(split_dict, f)


def main(project, category, train_and_validate_value, test_value):
    # 将CSV文件转换为XML文件
    info_list = init(project, category, train_and_validate_value, test_value)
    csv_to_xml(project, info_list, f'../data_for_methods_temp/report-dreamloc.xml')
    output_dataset_split_json(info_list, f'../data_for_methods_temp/split_dreamloc.json')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3].replace('@', ' '), sys.argv[4].replace('@', ' '))
