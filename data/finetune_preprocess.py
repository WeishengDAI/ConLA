"""Convert raw fine-tuning trajectories into discretized ConLA training data.

This script reads a single JSON file that stores trajectory steps in the
conversation-style format used by the project, quantizes the continuous action
dimensions into bins, and emits:

1. a JSONL file that can be consumed by latent_pretraining.train
2. a CSV file containing the bin boundaries for later de-normalization
"""

import json
import pandas as pd
import argparse
import json


def assign_bin(data_point, bins):
    """Map a scalar value into the corresponding quantization bin index."""
    for i in range(len(bins) - 1):
        if bins[i] <= data_point < bins[i + 1]:
            return i
    if data_point >= bins[len(bins)-1]:
        return len(bins) - 2
    if data_point <= bins[0]:
        return 0
    return None  # For data points outside the bin range

def main(args):
    """Load raw trajectories, discretize actions, and write trainable outputs."""
    input_jsonl = []
    output_jsonl = [] 

    # The source file is a JSON list rather than line-delimited JSONL.
    with open(args.input_path, 'r') as infile:
        input_jsonl = json.load(infile)

    # Split each 7D action into separate axes so that each axis can get its own
    # quantization bins.
    pos_x_list, pos_y_list, pos_z_list = [], [], []
    rot_x_list, rot_y_list, rot_z_list = [], [], []
    gripper_list = []

    for instance in input_jsonl:
        action = instance['conversations'][1]['raw_actions']
        action = [float(action[i]) for i in range(len(action))]
        pos_x_list.append(action[0])
        pos_y_list.append(action[1])
        pos_z_list.append(action[2])
        rot_x_list.append(action[3])
        rot_y_list.append(action[4])
        rot_z_list.append(action[5])
        gripper_list.append(action[6])

    total_list = [pos_x_list, pos_y_list, pos_z_list, rot_x_list, rot_y_list, rot_z_list, gripper_list]
    total_bin = []

    for index, individual_list in enumerate(total_list):
        # Use quantile-based bins so that token usage is roughly balanced.
        action_series = pd.Series(individual_list)
        discretized_data, bins = pd.qcut(action_series, args.discretize_bins, labels=False, retbins=True, duplicates='drop')
        total_bin.append(bins)
        print(f"bin {index}:", bins)

    for index, instance in enumerate(input_jsonl):
        # Copy fields we still need after removing the original conversation
        # object.
        action = instance['conversations'][1]['raw_actions']
        input_jsonl[index]['raw_actions'] = action
        input_jsonl[index]['id'] = instance['id']
        input_jsonl[index]['image'] = instance['image']

        # Quantize the first 6 continuous action dimensions, while keeping the
        # gripper channel as a binary / discrete value.
        action = [float(action[i]) for i in range(len(action))]
        action_list = [assign_bin(action[i], total_bin[i]) for i in range(6)]
        action_list.append(int(action[6]))
        input_jsonl[index]['action'] = action_list 
        input_jsonl[index]['fields'] = '[instruction],[vision],action'

        # Rebuild the instruction into the text prompt format expected by the
        # language-model training pipeline.
        instruction = instance['conversations'][0]['value'].replace('<image>\n', "")
        input_jsonl[index]['instruction'] = f"<s> You are a helpful assistant. USER: {instruction} ASSISTANT:"

        # The training JSONL no longer needs the original chat-style source.
        del input_jsonl[index]['conversations']
        
        output_jsonl.append(input_jsonl[index])

    # The gripper channel is always treated as a 2-way discrete variable.
    total_bin[-1] = [-0.5,0.5,1.5]

    # Save the tokenized training set in JSONL format.
    with open(args.output_filename, 'w') as outfile:
        for step in output_jsonl:
            outfile.write(json.dumps(step) + '\n')

    # Save the quantization table so that inference / deployment can map token
    # ids back to representative action values.
    df = pd.DataFrame(total_bin)
    df.to_csv(args.csv_filename, index=False)




if __name__ == "__main__":
    # The CLI is intentionally minimal because this script is mainly used as a
    # one-shot data conversion step before fine-tuning.
    parser = argparse.ArgumentParser(description="Process JSON data and save processed actions and bins.")
    parser.add_argument('--input_path', type=str, required=True, help='Path to the input JSON file.')
    parser.add_argument('--output_filename', type=str, required=True, help='Path to save the output JSONL file prefix.')
    parser.add_argument('--csv_filename', type=str, required=True, help='Path to save the bins as a CSV file.')
    parser.add_argument('--discretize_bins', type=int, default=256, help='Number of bins to discretize the actions.')
    args = parser.parse_args()
    main(args)
