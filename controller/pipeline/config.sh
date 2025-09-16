#!/bin/bash

#projects=(cassandra groovy log4j2 zookeeper derby drools flink hbase hibernate hive
# infinispan lucene teiid)
#projects=(ambari camel derby wicket)
projects=(ambari)

category=security

controller_dir=path/to/controller
original_data_dir=${controller_dir}/original_data/${category}
converter_dir=${controller_dir}/converters
data_temp_dir=${controller_dir}/data_for_methods_temp
ranks_dir=${controller_dir}/ranks
model_dir=${controller_dir}/model
pipeline_dir=${controller_dir}/pipeline

methods_base_dir=path/to/IRBL-methods
projects_dir=${methods_base_dir}/projects

first_gen_dir=${methods_base_dir}/first_gen
first_gen_methods=(TF-IDF BM25)
#first_gen_methods=(BM25)

bench4bl_dir=${methods_base_dir}/Bench4BL

dreamloc_dir=${methods_base_dir}/dream_loc
fbl_dir=${methods_base_dir}/FBL-BERT