# (IoT-J'26) DeCoR: Decoupled Channel Routing Network for Workload Forecasting in Cloud Data Centers

Welcome to the official repository of *Decoupled Channel Routing Network for Workload Forecasting in Cloud Data Centers*. This codebase accompanies our work on multivariate workload forecasting in cloud data centers, published in the **IEEE Internet of Things Journal (IoT-J)**.

## Updates

🚩 **News** (2026.10.07): The final version is available on IEEE Xplore: [https://ieeexplore.ieee.org/abstract/document/11720337](https://ieeexplore.ieee.org/abstract/document/11720337)

🚩 **News** (2026.10.01): **DeCoR** has been officially accepted by the **IEEE Internet of Things Journal (IoT-J)**.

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
- Use the scripts in the `./script` folder to train and evaluate DeCoR. For example:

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

---

## Citation
If you find our work useful in your research, please consider giving a star ⭐ and citation 📚:

```bibtex
@article{mahbub2026decor,
  title={DeCoR: Decoupled Channel Routing Network for Workload Forecasting in Cloud Data Centers},
  author={Mahbub, Nosin Ibna and Sinthia, Afsana Kabir and Huh, Eui-Nam and Hai, Tran Hoang and Jeong, Ki Moon},
  journal={IEEE Internet of Things Journal},
  year={2026},
  publisher={IEEE}
}
```

---


## Acknowledgement
We appreciate the following GitHub repositories for their valuable codebases:

- [https://github.com/thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)
