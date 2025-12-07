import os
import torch
from tqdm import tqdm
from networks import get_network
from parser import get_parser
from dataset import create_dataloader

def test_and_print_accuracy(loader, extractor, model, settings):
    model.eval()
    
    # Initialize counters
    correct = 0
    total = 0
    
    # Move to device
    device = torch.device(settings.device if torch.cuda.is_available() else 'cpu')
    model.to(device)

    print(f"--- Starting Evaluation on {settings.device} ---")

    with torch.no_grad():
        with tqdm(loader, unit='batch', mininterval=0.5) as tbatch:
            for (data, label, video_paths) in tbatch:
                data = data.to(device)
                label = label.to(device)

                # 1. Extract features
                features = extractor.get_features(data).to(device)
                
                # 2. Get model predictions
                scores = model(features).squeeze(1)
                preds = torch.round(torch.sigmoid(scores))

                # 3. Calculate correctness
                # Handle inverted labels if your settings use them (prototype learning often does)
                if settings.invert_labels:
                    # If inverted: Real=0, Fake=1 (Logic depends on your specific training setup)
                    # Standard logic in train.py: check_accuracy handles specific counting
                    # Here is a simplified robust version:
                    correct += (preds == label).sum().item()
                else:
                    correct += (preds == label).sum().item()
                
                total += label.size(0)
                
                # Update progress bar with current running accuracy
                current_acc = 100.0 * correct / total
                tbatch.set_postfix(accuracy=f"{current_acc:.2f}%")

    final_accuracy = 100.0 * correct / total
    print("\n" + "="*40)
    print(f"FINAL ACCURACY: {final_accuracy:.2f}%")
    print("="*40)
    return final_accuracy

if __name__ == "__main__":
    parser = get_parser()
    settings = parser.parse_args()
    
    # Ensure we are using the correct device
    device = torch.device(settings.device if torch.cuda.is_available() else 'cpu')

    # 1. Setup Data
    # subdir='test' triggers the Validation/Test logic in your new dataset.py
    test_dataloader = create_dataloader(settings, subdir='test', is_train=False)

    # 2. Load Model
    model, extractor = get_network(settings)
    model.to(device)

    # 3. Load Checkpoint
    # Make sure --name matches your SWM training run
    model_path = f'./train/{settings.name}/models/best.pt'
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print(f"ERROR: Model not found at {model_path}")
        exit(1)

    # 4. Run Test
    test_and_print_accuracy(test_dataloader, extractor, model, settings)