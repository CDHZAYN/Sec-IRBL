#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
source ../config.sh

for project in ${projects[@]};
do

  values_temp=$(python ${controller_dir}/pipeline/util/get_bug_type.py ${original_data_dir}/report-commit-map_${project}.csv)
  values=($values_temp)
  ${controller_dir}/pipeline/util/dir_prepare.sh ${project} ${category}
  ln -ns ${projects_dir}/${project} ${dreamloc_dir}/data/source_code/

  for value in ${values[@]};
  do

    cd ${data_temp_dir}
    rm report-dreamloc.xml
    rm split_dreamloc.json

#    conda activate base
    cd ${converter_dir}
    python converter_for_dreamloc.py ${project} ${category} ${value} ${value}
    cd ${data_temp_dir}
    rm ${dreamloc_dir}/data/reports/${project}_sorted.pkl
    cp report-dreamloc.xml ${dreamloc_dir}/data/reports/${project}.xml
    cp split_dreamloc.json ${dreamloc_dir}/src/split.json

#    conda activate base
    cd ${dreamloc_dir}
    cd data/source_code/${project}
    cd ../../../src
    echo ${project} ${controller_dir}/original_data/${category}/report-commit-map_${project}.csv ${ranks_dir}/${project}/${category}/dream_loc/dream_loc_${value}.pkl > rank_info
    python pipeline.py ${project}
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python dream_loc.py --project ${project} --rmm_dense_dim 100 --irff_dense_dim 20 --fusion_dense_dim 100 --k_max_pool 3 --lr 0.001
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python dream_loc.py --project ${project} --rmm_dense_dim 100 --irff_dense_dim 20 --fusion_dense_dim 100 --k_max_pool 3 --lr 0.001 --just_test
#    model_name=rmm_100_irff_20_fusion_100_batchsize_64_lr_0.001_kpool_3
#    cp ${dreamloc_dir}/data/${project}/models/${model_name}.pth ${model_dir}/${project}/${category}/${model_name}_${value}.pth

  done
done

## retest
#
#for project in ${projects[@]};
#do
#
#  values_temp=$(python ${controller_dir}/pipeline/util/get_category_value.py ${original_data_dir}/report-commit-map_${project}.csv)
#  values=($values_temp)
##  ${controller_dir}/pipeline/util/dir_prepare.sh ${project} ${category}
##  ln -s ${projects_dir}/${project} ${dreamloc_dir}/data/source_code/
#
#  for value in ${values[@]};
#  do
#
#    cd ${data_temp_dir}
#    rm report-dreamloc.xml
#    rm split_dreamloc.json
#
#    conda activate base
#    cd ${converter_dir}
#    python converter_for_dreamloc.py ${project} ${category} All ${value}
#    cd ${data_temp_dir}
#    rm ${dreamloc_dir}/data/reports/${project}_sorted.pkl
#    cp report-dreamloc.xml ${dreamloc_dir}/data/reports/${project}.xml
#    cp split_dreamloc.json ${dreamloc_dir}/src/split.json
#
#    conda activate base
#    cd ${dreamloc_dir}
#    cd data/source_code/${project}
#    cd ../../../src
#    echo ${project} ${controller_dir}/original_data/${category}/report-commit-map_${project}.csv ${ranks_dir}/${project}/${category}/dream_loc/dream_loc_${value}_by_All_model.pkl > rank_info
#    python pipeline.py ${project}
#    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python dream_loc.py --project ${project} --rmm_dense_dim 100 --irff_dense_dim 20 --fusion_dense_dim 100 --k_max_pool 3 --lr 0.001
#    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python dream_loc.py --project ${project} --rmm_dense_dim 100 --irff_dense_dim 20 --fusion_dense_dim 100 --k_max_pool 3 --lr 0.001 --just_test
#
#  done
#done
