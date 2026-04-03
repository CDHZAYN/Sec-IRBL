# Sec-IRBL

This is the repository of data and code for the paper "Exploring Large Language Models for Security Bug Localization: An Empirical Study".

## Data

Original input data is under controller/original_data/security.

Other data, including ranked lists, can be accessed via https://figshare.com/s/ba5c69a5f26c18548c5f.

## Code

To run TF-IDF / BM25 / BugLocator / BLIA / DreamLoc, you should alter settings in controller/pipeline/config.sh and controller/pipeline/evaluate.sh, then run: 

```
cd controller/pipeline/methods
./first.sh # for TF-IDF and BM25
./second.sh # for BugLocator and BLIA
./dream_loc.sh # for DreamLoc

# once they are done, run:
cd controller/pipeline
./evaluate.sh
```

You should also create conda environments referring to [Bench4BL](https://github.com/exatoa/Bench4BL) (for BugLocator and BLIA) and [DreamLoc](https://github.com/qibinhang/dream_loc) (and change your conda env path and names in controller/pipeline/methods/*.sh).

To run SWE-based methods, you you should copy input csv files as following:

```
cd IR-BL-methods/..
mkdir -p IR-BL-methods/SWE-based/data/inputs
cp controller/original_data/security/report-commit-map_ambari.csv IR-BL-methods/SWE-based/data/inputs/ambari.csv
# and repeat for other three projects
```

and create an env that satisfy the requirements of Agentless or AutoCodeRover.

---

The following experiments need to download dependencies as following:

```
cd IR-BL-methods/LLM4IRBL
pip install -r requirements.txt 
```

And copy input csv files as following:

```
cd IR-BL-methods/..
mkdir -p IR-BL-methods/LLM4IRBL/data/ambari/security
cp controller/original_data/security/report-commit-map_ambari.csv IR-BL-methods/LLM4IRBL/data/ambari/security/input.csv
# and repeat for other three projects
```

To use embedding LLMs, you should alter settings in IR-BL-methods/LLM4IRBL/src/util/config/config.json, and run:

```
cd IR-BL-methods/LLM4IRBL/src
python filter_main.py -c config.json
```

To use generative LLM based locators, you should alter settings in IR-BL-methods/LLM4IRBL/src/util/config/config.json, and run:

```
cd IR-BL-methods/LLM4IRBL/src
python main.py -c config.json
```

Please change the email address in IR-BL-methods/LLM4IRBL/src/util/config/config.json.
