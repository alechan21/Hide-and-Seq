# Hide and Seq: CSE 6242 Final Project, Group 138

Find the interactive visualization here: https://22bbd148-0dc8-47ff-bfb5-14f0f1401a6e.plotly.app/

Link to github repository: https://github.gatech.edu/svenkata49/cse6242-dva-project.git

## Description
This application visualizes cancer genetic data through an interactive decision tree and a 3D plot displaying the relationship between various genetic markers and cancer types. Practical descriptions of these genetic markers are also included.

## Installation
To run all source files for data processing and model building (filenames src/01... to src/05...), you will need these 3 files in the data/raw directory:
1. data.csv 
2. labels.csv (**this is already in the directory**)
3. unc.edu_PANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv

Files 1 and 2 can be downloaded here: https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq
File 3 can be downloaded here: https://www.synapse.org/Synapse:syn4311114

Alternatively, all 3 of these files can be found in this ShareDrive folder, accessible through a Georgia Tech .edu account: [Link to SharePoint directory](https://gtvault.sharepoint.com/:f:/s/DVAFall2025ProjectGroup/IgAXz7vZA0_rQqZhsi0I9tHJAZVngAVIEtSfsA9w3A7Ff-w?e=LcwuAW&xsdata=MDV8MDJ8fDEzYzg3ZjQ2OGEzMDRjMjczYmYyMDhkZTI5M2Q3ZDgxfDQ4MjE5OGJiYWU3YjRiMjU4YjdhNmQ3ZjMyZmFhMDgzfDB8MHw2Mzg5OTM1NDEyMDg1NjgzMTZ8VW5rbm93bnxWR1ZoYlhOVFpXTjFjbWwwZVZObGNuWnBZMlY4ZXlKRFFTSTZJbFJsWVcxelgwRlVVRk5sY25acFkyVmZVMUJQVEU5R0lpd2lWaUk2SWpBdU1DNHdNREF3SWl3aVVDSTZJbGRwYmpNeUlpd2lRVTRpT2lKUGRHaGxjaUlzSWxkVUlqb3hNWDA9fDF8TDJOb1lYUnpMekU1T2paaE56bGxNMkk1TmpFNU16Um1aRGc0WldKbU1HRXlORE5pTWpSak9ESTFRSFJvY21WaFpDNTJNaTl0WlhOellXZGxjeTh4TnpZek56VTNNekU1T1RZMnw0MmM5MGYzMDY4Yjk0Yjc5ZTkyNzA4ZGUyOTNkN2Q4MHw0YTYwMGEwYTMxODk0YWY3ODM5NDMzYTRmZjJiNjQyMA%3D%3D&sdata=bGd5VkJpTEsyemNqSFJxNUxHT0xwWGtHVTVuSEJsemtNa2NsSFVJYVNhaz0%3D&ovuser=482198bb-ae7b-4b25-8b7a-6d7f32faa083%2Cidesai9%40gatech.edu) 

A requirements.txt with the required packages and versions is included in the repository (run ```pip install -r requirements.txt```). Alternatively, you may install and run the python package [uv](https://docs.astral.sh/uv/getting-started/installation/#homebrew) (**recommended**, ```pip install uv```). 

## Usage
The application can be run out of box, by running ```python src/app.py``` out of the base directory of this repository. To run all src code, please run the files **in the following order, out of the base cse6242-dva-project directory**:

1. ```python src/01_etl_create_parquet_files.py``` OR ```uv run src/01_etl_create_parquet_files.py```
2. ```python src/02_etl_create_extract_gene_names.py``` OR ```uv run src/02_etl_create_extract_gene_names.py```
3. ```python src/03_eda_OPTIONAL.py``` OR ```uv run src/03_eda_OPTIONAL.py```
4. ```python src/04_create_and_save_models.py``` OR ```uv run src/04_create_and_save_models.py```
5. ```python src/05_create_treemap_data_structure.py``` OR ```uv run src/05_create_treemap_data_structure.py```
6. ```python src/app.py``` OR ```uv run src/app.py```

app.py will default to run on port 8050; if you already have something using this port, you will need to remove 

## Authors and Data
This project was authored by FA '25 CSE 6242 Team 138: Ishani Desai, Alec Han, Kristen McCole, Shanker Venkatachalam, Joseph Rhyne. The data was sourced from [The Cancer Genome Atlas (TCGA)](https://www.synapse.org/Synapse:syn2812961), a research program from the National Cancer Institute dedicated to generating publicly available data to better understand cancer, and the [UC Irvine Machine Learning Repository](https://archive.ics.uci.edu/)

## Exploratory Data Analysis

Further EDA can be found in the src/03_eda_OPTIONAL.py file.

The data consists of 5 cancer types, here is the class distribution: ![class_distribution](https://github.gatech.edu/user-attachments/assets/d3594216-643f-4897-bb82-a1f53b40bb40)


Using a Random Forest model, we identified the top-10 most important features when classifying cancer types:
![feature_importance_top_10](https://github.gatech.edu/user-attachments/assets/ba332c6e-1654-4880-9a82-77667437e906)
