import csv
import sys

csv.field_size_limit(int(sys.maxsize / 1000000000000))


def count_report(original_data_path):
    counter = 0
    with open(original_data_path, 'r', encoding='utf-8') as f:
        rows = csv.DictReader(f)
        for _ in rows:
            counter += 1
    print(counter)


if __name__ == '__main__':
    count_report(sys.argv[1])