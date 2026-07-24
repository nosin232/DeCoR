## DeCoR: Decoupled Channel Routing Network for Workload Forecasting in Cloud Data Centers
This repository contains a PyTorch implementation of the paper “DeCoR: Decoupled Channel Routing Network for Workload Forecasting in Cloud Data Centers”

## Usage

### Install Dependencies
- Install Python 3.10.16 and PyTorch 2.6.0 (choose the CUDA build matching your system).
- Then install the remaining Python packages:

```bash
python -m venv .venv
source .venv/bin/activate 
pip install -r requirements.txt
# Install PyTorch 2.6.0 matching your CUDA (example: cu124)
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

### Prepare the Dataset

- Download the ByteDance Workload Data from [ByteDance](https://huggingface.co/datasets/ByteDance/CloudTimeSeriesData). Then place the dataset under `./dataset`.

- Obtain the Materna and Google workload datasets from [Materna](https://www.kaggle.com/datasets/kpiyush04/maternaworkloadtraces) and [Google](https://github.com/google/cluster-data/blob/master/ClusterData2019.md), respectively. Then process and place the dataset under `./dataset`.

### Train and Evaluate the Model
- Use the scripts in the `./script` folder to train and evaluate DTOFormer. For example:

```bash
# For ByteDance
bash ./script/bytedance/iaaS.sh
bash ./script/bytedance/faaS.sh
bash ./script/bytedance/paaS.sh
bash ./script/bytedance/rds.sh
# For Materna
bash ./script/materna/materna_1.sh
bash ./script/materna/materna_2.sh
bash ./script/materna/materna_3.sh
```


## Contacts
If you have any questions or would like to use the code, please contact: `nimahbub@khu.ac.kr`

## Acknowledgement
We appreciate the following GitHub repositories for their valuable codebases:

- [https://github.com/thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)




