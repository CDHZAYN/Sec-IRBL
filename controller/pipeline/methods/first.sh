#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
source ../config.sh


for project in ${projects[@]};
do

  ../util/dir_prepare.sh ${project} ${category}

  rm ${first_gen_dir}/corpus
  ln -ns ${projects_dir}/${project} ${first_gen_dir}/corpus

  cd "${data_temp_dir}"
  mkdir -p corpus_for_first
  rm -rf corpus_for_first/*

  cd ${converter_dir}
  conda activate base
  python converter_for_first_generation.py ${project} ${original_data_dir} ${data_temp_dir} ${projects_dir}
  cd ${data_temp_dir}
  cp data_for_first_generation.csv ${first_gen_dir}/input

  cd ${first_gen_dir}
  mkdir time
  for method_name in ${first_gen_methods[@]};
  do
    echo *** now processing ${project} by ${method_name} ***
    python main.py ${method_name}
    cp outputs/${method_name}_time.json time/${method_name}_${project}_time.json
    cp outputs/${method_name}_NotAll.pkl ${ranks_dir}/${project}/${category}/${method_name}_NotAll.pkl
    cp outputs/${method_name}_All.pkl ${ranks_dir}/${project}/${category}/${method_name}_All.pkl
  done

done
