#!/bin/bash

project="$1"
category="$2"

rank_dir="/home/gejiachen/controller/ranks"
cd "${rank_dir}"
mkdir "${project}"
mkdir "${project}/${category}"
mkdir "${project}/${category}/FBL-BERT"
mkdir "${project}/${category}/dream_loc"
mkdir "${project}/${category}/BugLocator"
mkdir "${project}/${category}/BLIA"

metrics_dir="/home/gejiachen/controller/metrics"
cd "${metrics_dir}"
mkdir "${project}"
mkdir "${project}/${category}"

#model_dir="/home/gejiachen/controller/model"
#cd "${model_dir}"
#mkdir "${project}"
#mkdir "${project}/${category}"


