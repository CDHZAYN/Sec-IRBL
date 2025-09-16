#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh
source ../config.sh

for project in ${projects[@]};
do

  project_upper=${project^^}
  bug_types_temp=$(python ${pipeline_dir}/util/get_bug_type.py ${original_data_dir}/report-commit-map_${project}.csv)
  bug_types=(${bug_types_temp})

  ${controller_dir}/pipeline/util/dir_prepare.sh ${project} ${category}
  mkdir ${bench4bl_dir}/data/Apache/${project_upper}
  ln -ns ${projects_dir}/${project} ${bench4bl_dir}/data/Apache/${project_upper}/gitrepo
  rm -rf ${bench4bl_dir}/results_temp/*
  rm -rf ${bench4bl_dir}/expresults/*
  mkdir -p ${bench4bl_dir}/results_temp/BugLocator
  mkdir -p ${bench4bl_dir}/results_temp/BLIA


  for bug_type in ${bug_types[@]};
  do
    cd ${data_temp_dir}
    rm -rf data_for_second
    mkdir data_for_second
    mkdir data_for_second/bugrepo
    mkdir data_for_second/bugrepo/bugs
    mkdir data_for_second/bugrepo/repository
    mkdir data_for_second/bugrepo/repository_merge
    cd ${pipeline_dir}

    report_num=$(python ${pipeline_dir}/util/count_report.py ${original_data_dir}/report-commit-map_${project}.csv)
    BugLocator_time=()
    BLIA_time=()

    for (( i=1; i<=$report_num; i++ ))
    do

      cd ${converter_dir}
      conda activate base

#      # MODIFIED 2025.05.03: record time for only test samples.
      is_test_sample=$(python converter_for_second_generation.py ${project} ${category} ${bug_type} ${bug_type} ${projects_dir} ${i})
#      if [[ $is_test_sample -eq 0 ]]; then
#        echo "not reaching a test sample, skipping this iteration."
#        continue
#      fi

      cd ${data_temp_dir}
      rm -rf ${bench4bl_dir}/data/Apache/${project_upper}/bugrepo
      rm -rf ${bench4bl_dir}/data/Apache/${project_upper}/sources
      rm ${bench4bl_dir}/data/Apache/${project_upper}/versions.txt
    #  rm ${bench4bl_dir}/data/Apache/${project_upper}/answers.txt
    #  rm ${bench4bl_dir}/data/Apache/${project_upper}/answers_merge.txt
      rm ${bench4bl_dir}/data/Apache/${project_upper}/bugs.txt
      cd ${data_temp_dir}
      cp -r data_for_second/* ${bench4bl_dir}/data/Apache/${project_upper}

      cd ${bench4bl_dir}/data/Apache/${project_upper}/gitrepo
      conda activate py2
      cd ${bench4bl_dir}/scripts
      echo ${project_upper} > project_selected
  #    python launcher_GitInflator.py
  #    python launcher_repoMaker.py
  #    python launcher_DupRepo.py
  #    python Counting.py

#      # MODOFIED 2025.05.03: record time
      start_time=$(date +%s%3N)
      python launcher_Tool.py -w BugLocator -g Apache -p ${project_upper} -t BugLocator
      end_time=$(date +%s%3N)
      BugLocator_time+=($((end_time - start_time)))

      start_time=$(date +%s%3N)
      python launcher_Tool.py -w BLIA -g Apache -p ${project_upper} -t BLIA
      end_time=$(date +%s%3N)
      BLIA_time+=($((end_time - start_time)))

      cp ${bench4bl_dir}/expresults/BugLocator/Apache/${project_upper}/BugLocator_${project_upper}_all/recommended/${i}.txt ${bench4bl_dir}/results_temp/BugLocator/${i}.txt
      cp ${bench4bl_dir}/expresults/BLIA/Apache/${project_upper}/BLIA_${project_upper}_all/recommended/${i}.txt ${bench4bl_dir}/results_temp/BLIA/${i}.txt
      cd ${bench4bl_dir}
      rm -rf expresults/*
    done

    conda activate base
    cd ${ranks_dir}/scripts/save_rank
    python second_generation.py ${project} ${category} ${bug_type} ${bench4bl_dir}
    cd ${bench4bl_dir}

#    # MODIFIED 2025.05.03: record time
    mkdir -p ${bench4bl_dir}/time
    echo "${BugLocator_time[@]}" > ${bench4bl_dir}/time/BugLocator_${project}.txt
    echo "${BLIA_time[@]}" > ${bench4bl_dir}/time/BLIA_${project}.txt
    python ${pipeline_dir}/util/parse_time_for_second.py ${bench4bl_dir}/time ${original_data_dir}/report-commit-map_${project}.csv ${project}
    rm -rf results_temp
  done
done
