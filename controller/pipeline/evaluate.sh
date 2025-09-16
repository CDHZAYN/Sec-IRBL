#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
source ./config.sh

#projects=(ambari camel derby wicket)
projects=(ambari)
category=security

rank_dir="${controller_dir}/ranks"
#methods="TF-IDF BM25 BugLocator BLIA dream_loc FBL-BERT"
methods="dream_loc"

only_test=1

for project in ${projects[@]};
do

  cd "${rank_dir}/scripts"
  conda activate base

  python gather_ranks.py "${methods}" "${rank_dir}/${project}/${category}"
  python evaluate.py "${methods}" "${project}" "${category}"

done