#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
source config.sh

projects=(cassandra hbase)
methods=(FBL-BERT)
category=odc

for project in ${projects[@]};
do

#  values_temp=$(python ${controller_dir}/pipeline/util/get_category_value.py ${original_data_dir}/report-commit-map_${project}.csv)
#  values=($values_temp)
  values=("Algorithm" "Checking" "Function" "Interface")

  cd "${ranks_dir}/scripts"
  conda activate base

  #cp "../${project}/${category}/FBL-BERT/FBL-BERT_All.pkl" "../${project}/${category}"
  #cp "../${project}/${category}/dream_loc/dream_loc_All.pkl" "../${project}/${category}"
#  cp "../${project}/${category}/BugLocator/BugLocator_All.pkl" "../${project}/${category}"
#  cp "../${project}/${category}/BLIA/BLIA_All.pkl" "../${project}/${category}"
  python gather_not_all_ranks.py "${ranks_dir}/${project}/${category}"
  python evaluate_all_model_ranks.py "${project}" "${methods[*]}" "${category}" "${values[*]}"

done