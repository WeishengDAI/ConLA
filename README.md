# ConLA

## Getting Started 

```bash
conda create -n conla python=3.10 -y
conda activate conla
pip install -r requirements.txt 
mkdir conla_ckpt && cd conla_ckpt
```
Next, download the model checkpoint(https://huggingface.co/DaiWeisheng/ConLA/tree/main) from Huggingface repository. Download, files under conla_ckpt directory.

## Fine-tuning ConLA 
For fine-tuning ConLA on real world trajectories, you have to first preprocess the dataset to discretize the action space. We assume that there is a json file (`--input_path`) where the json file has the following row format:
```json
  {
    "id": "data/finetune_data/episode_0/step_0",
    "image": "data/finetune_data/episode_0/step_0.jpg",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\nWhat action should the robot take to `pick up the milk and put it in the sink`"
      },
      {
        "from": "gpt",
        "raw_actions": [
          0.0004934221506118809,
          -0.00011252239346504211,
          -0.001941084861755371,
          0.013634951062806884,
          0.013678191591275368,
          -0.004913635449167675,
          0.0
        ],
        "states": {
          "eef_pos": [
            0.24725835025310516,
            -0.022094586864113808,
            0.9283081889152527
          ],
          "eef_euler": [
            3.1202197128587876,
            -0.7113159765223936,
            -0.10937155062330725
          ],
          "gripper_state": 0.0
        }
      }
    ]
  }
```
where `finetune_data` contains the images of fine-tuning trajectories.

Run the following commands to preprocess the fine-tuning dataset and fine-tune ConLA.
```bash
python data/finetune_preprocess.py --input_path "/path_to_json_file" --output_filename "data/real_finetune.jsonl" --csv_filename "data/real_finetune.csv"
./scripts/finetune_real.sh
```
We ran the experiments with 4 80GB-A100 GPUs. To change the number of GPUs being used, change the second index of `--mesh_dim` in the script to the number of GPUs.

For fine-tuning on SIMPLER rollout trajectories (100 trajecories), run the following command:
```bash
./scripts/finetune_simpler.sh
```

After finetuning, to deploy the model, run the following command:
```bash
python -m latent_pretraining.deploy --load_checkpoint "params::/path_to_the_finetuned_ckpt" --action_scale_file "data/real_finetune.csv"
```
where `load_checkpoint` includes the path to the finet-uned checkpoint and `action_scale_file` includes the path to the csv file constructed during data preprocessing of fine-tuning dataset.
 
## Latent Action Quantization 
```bash
conda create -n laq python=3.10 -y
conda activate laq
cd laq
pip install -e .
```
## Prepare the dataset
Download the Something-Something V2 dataset from https://www.qualcomm.com/developer/software/something-something-v-2-dataset/downloads
Place it under `data/something_somethingV2/frames/all_data/`
```text
data/something_somethingV2/frames/all_data/
├── 1/
│   ├── framexxxxx.jpg
│   ├── ...
├── 2/
└── ...
```
## Data Preprocessing
Generate the category IDs for Something-Something V2, then train the Latent Action Quantization module.
```
python data/labels/id2laebl.py
accelerate launch laq/train_sthv2_dual_headV2.py
```
Note that the current data loader code is based on something-something v2 dataset structure where the directory consists of multiple trajectories and each trajectory contain multiple images. To train on custom dataset, either change the data structure or modify the existing data loading code. 

After training, you can use the trained quantization model as an inverse dynamics model to obtain latent actions for training data. 

```bash
python laq/inf_something_sequence.py
```
Add arguments based on the training arguements. For the `input_file` argument, it should be a jsonl file which contains `id`, `image`, `instruction` keys as the metadata and `vision` which is the output of the vqgan model consisting of 256 discrete image tokens as the otuput.


## Latent-Pretraining 
We provide the code to do latent pretraining from pretrained LWM checkpoint. First, download the [LWM-Chat-1M-Jax](https://huggingface.co/LargeWorldModel/LWM-Chat-1M-Jax) model under `LWM-Chat-1M-Jax` directory. Run the following command for latent pretraining:
```bash
./scripts/latent_pretrain_sth.sh
```

## SIMPLER
As a reproducible simulation, we release the setup that we tested with. First, install packages required for our latent-pretraining and [SIMPLER](https://github.com/simpler-env/SimplerEnv) following the installation guide. 

The inference script is provided in `SimplerEnv/scripts/conla_bridge.sh`.

## Acknowledgement 
The codebase is based on [LAPA](https://github.com/LatentActionPretraining/LAPA) repository. For the SIMPLER evaluation code, we referred to the [SIMPLER](https://github.com/simpler-env/SimplerEnv) repository.
