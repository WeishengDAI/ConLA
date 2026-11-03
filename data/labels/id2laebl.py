"""Build an id -> action-class lookup table for Something-Something V2.

The raw label files store human-readable templates. ConLA training code needs a
compact numeric label per video id, so this helper script joins the template
text against labels.json and writes the final mapping to id2label.json.
"""

import json
import os

# labels.json maps template text to integer class ids.
with open('labels.json', 'r') as f:
    label_map_raw = json.load(f)
label_map = {k.strip(): int(v) for k, v in label_map_raw.items()}

# Merge all official splits so that every video id can be resolved later.
data_files = [
    'train.json',
    'validation.json',
    'test_with_labels.json'
]

total_id2label = {}

for file in data_files:
    with open(file, 'r') as f:
        data = json.load(f)
        matched = 0
        for item in data:
            sample_id = item["id"]
            template = item["template"]

            # The dataset stores placeholders with brackets. The label map uses
            # the cleaned template string instead.
            cleaned_template = template.replace('[', '').replace(']', '').strip()

            if cleaned_template in label_map:
                label_index = label_map[cleaned_template]
                total_id2label[sample_id] = label_index
                matched += 1
            else:
                print(f"[⚠️ WARNING] Template not matched: '{cleaned_template}' in {file}")
        print(f"✅ Processed {file}, matched {matched} samples.")


# Persist the global mapping for LAQ training.
output_filename = 'id2label.json'
with open(output_filename, 'w') as f_out:
    json.dump(total_id2label, f_out, indent=2)
print(f"✅ Generated {output_filename}, total matched {len(total_id2label)} samples.")
