
import json
import sys
import os

def check_vocab(json_path, vocab_path):
    print(f"[Check] Config: {json_path}")
    print(f"[Check] Vocab:  {vocab_path}")
    
    if not os.path.exists(json_path):
        print(f"[Error] Config file not found: {json_path}")
        return False
    if not os.path.exists(vocab_path):
        print(f"[Error] Vocab file not found: {vocab_path}")
        return False
        
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    with open(vocab_path, 'r') as f:
        # Read vocab lines, strip whitespace, convert to lower case
        vocab = set(line.strip().lower() for line in f if line.strip())
        
    all_valid = True
    for obj_id, info in data.items():
        # Check Source
        source = info.get('source', '').lower()
        if not source:
            print(f"[Error] ID {obj_id}: source is empty")
            all_valid = False
        elif source not in vocab:
            print(f"[Error] ID {obj_id}: source '{source}' NOT found in vocab!")
            all_valid = False
            
        # Check Target (if present)
        target = info.get('target', '').lower()
        if target:
            if target not in vocab:
                print(f"[Error] ID {obj_id}: target '{target}' NOT found in vocab!")
                all_valid = False
        
    return all_valid

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python tools/check_vocab.py <json_path> <vocab_path>")
        sys.exit(1)
        
    success = check_vocab(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)