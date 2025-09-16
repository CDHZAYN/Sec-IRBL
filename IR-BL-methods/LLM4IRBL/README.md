# LLM for IRBL

## Preliminaries

We recommend to conduct the following settings (concurrently):

1. Download all the required packages using:

```shell
pip install -r requirements.txt
```

2. Download all the required models using (models used may be found at  `src/util/config/config.json`): 

```shell
huggingface-cli download Qwen/Qwen2.5-7B-Instruct [--local-dir /path/to/your/local/dir]
```

3. Download needed github repositories in the format of:
```shell
git clone https://github.com/apache/ambari.git
```

4. Modify or add your settings in `src/util/config`.

## Run

You may run this project by:
```shell
cd src
python main.py -c config.json
```