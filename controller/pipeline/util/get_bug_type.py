import csv
import sys

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def get_bug_type(original_data_path):
    bug_type_set = set()
    with open(original_data_path, 'r', encoding='utf-8') as f:
        rows = csv.DictReader(f)
        for row in rows:
            bug_type_set.add(row['type'])
    # values_set.add('All')
    print(' '.join(list(bug_type_set)))


if __name__ == '__main__':
    get_bug_type(sys.argv[1])