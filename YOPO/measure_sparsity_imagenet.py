import os
import torch
import argparse
import subprocess
import shutil
import copy

from pruning.yopo_utils import *
from utils.helpers import *
from utils.logger import Logger

import torchvision.models as models
from collections import OrderedDict

# Get model names from torchvision
model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

def main():
    """
    Main function to prune a pre-trained ImageNet model and fine-tune it using imgnet_trainer.
    """
    parser = argparse.ArgumentParser(description='ImageNet Pruning and Fine-tuning Orchestrator')
    # --- Arguments for Data and Model ---
    parser.add_argument('data', metavar='DIR', help='path to ImageNet dataset')
    parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet18', choices=model_names,
                        help='model architecture: ' + ' | '.join(model_names) + ' (default: resnet18)')
    parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
    
    # --- Arguments for Pruning ---
    parser.add_argument('--sparsity-levels', nargs='+', type=float, default=[30, 50, 70],
                        help='A list of sparsity percentages to target (e.g., 30 50 70)')
    parser.add_argument('--threshold-type', type=str, default='mad', choices=['std', 'mad'],
                        help='Thresholding type for pruning')
    parser.add_argument('--n-components', type=int, default=7, help='N components for NFM score')
    parser.add_argument('--nfm-max-iter', type=int, default=200, help='Max iterations for NFM score')
    parser.add_argument("--use-global", action="store_true", help="Enable the global sparsity flag (default: False)")
                        
    # --- Arguments for Fine-tuning (to be passed to imgnet_trainer) ---
    parser.add_argument('--ft-epochs', type=int, default=15, help='Number of epochs for fine-tuning')
    parser.add_argument('--ft-lr', type=float, default=0.001, help='Learning rate for fine-tuning')
    parser.add_argument('--ft-batch-size', type=int, default=256, help='Batch size for fine-tuning')
    parser.add_argument('--ft-workers', type=int, default=4, help='Number of workers for fine-tuning dataloader')

    # --- Other Arguments ---
    parser.add_argument('--exp-dir-base', type=str, default='experiments',
                        help='Base directory to save experiment results')
    parser.add_argument('--seed', default=42, type=int, help='seed for initializing training.')
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    opt_std_factor = 1.0 # init val
    threshold_type = args.threshold_type
    nfm_max_iter = args.nfm_max_iter
    n_components = args.n_components

    # --- Main Experiment Loop ---
    for sparsity_goal in args.sparsity_levels:
        print(f"\n{'='*20} Running Experiment: Sparsity={sparsity_goal}% {'='*20}")

        # --- 3. Setup Experiment Directory and Logger ---
        if args.use_global:
            exp_dir = os.path.join(args.exp_dir_base, f"{args.arch}_imagenet", 
                                   f"threshold_{threshold_type}_global_sparsity_{sparsity_goal}")
        else:
            exp_dir = os.path.join(args.exp_dir_base, f"{args.arch}_imagenet",
                                   f"threshold_{threshold_type}_sparsity_{sparsity_goal}")
        
        os.makedirs(exp_dir, exist_ok=True)
        logger = Logger(exp_dir, filename="log_pruning.txt")
        logger.start()

        # --- 4. Prepare and Prune the Model ---
        print(f"=> Preparing model for pruning at {sparsity_goal}% sparsity...")
        # Load model to start fresh for each experiment
        model = models.__dict__[args.arch](pretrained=False)

        print("=> Computing weight importance scores...")
        score_cache = compute_score(model, exp_dir, n_components=n_components, nfm_max_iter=nfm_max_iter)
        # or load saved score
        # nmf_score_path = f'{exp_dir}/score_img.pkl'        
        # score_cache = load_score(nmf_score_path) # Load saved score
        print("=> Score computation finished.")


        # Convert to masked model for pruning
        last_layer = get_last_linear_layer(model)
        print(f"   Last linear layer of {args.arch} identified as: {last_layer}")
        model = convert_to_masked(model, last_layer)
        # torch.cuda.set_device(args.gpu)
        model = model.to(device)

        # Find the optimal standard deviation factor for the target sparsity
        print(f"=> Finding optimal std_factor for {sparsity_goal}% sparsity...")
        if args.use_global:
            opt_std_factor = find_optimal_std_factor_global(model, score_cache, sparsity_goal, threshold_type, 
            std_factor_range=(opt_std_factor, 6.0))
        else:
            opt_std_factor = find_optimal_std_factor(model, score_cache, sparsity_goal, threshold_type)
            
        if opt_std_factor is None:
            print(f"   Could not find optimal std_factor for {sparsity_goal}%. Skipping.")
            logger.stop()
            continue
        
        print(f"   Optimal std_factor found: {opt_std_factor:.4f}")
        if args.use_global:        
            apply_nmf_masks_global(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor)
            # apply_nmf_masks_global_constrained(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor)
        else:
            apply_nmf_masks(model, score_cache, threshold_type=threshold_type, std_factor=opt_std_factor) 
        
        
        print("\n=> Initial pruning statistics (before fine-tuning):")
        count_zeros_in_model(model)

        # print_pruning_statistics(model)
        # print_layer_pruning_statistics(model)

        # --- 5. Save Pruned Model to a Temporary Checkpoint to Pass to imgnet_trainer ---
        temp_checkpoint_path = 'pruned_for_finetune.pth.tar'
        print(f"=> Saving pruned model to temporary checkpoint: '{temp_checkpoint_path}'")
        # imgnet_trainer expects a dictionary with specific keys. We create a compatible one.
        torch.save({
            'epoch': 0,
            'arch': args.arch,
            'state_dict': model.state_dict(),
            'best_acc1': 0.0, # Start with 0 accuracy
            'optimizer': None, # No optimizer state to save yet
            'scheduler': None, # No scheduler state yet
        }, temp_checkpoint_path)

        # --- 6. Launch mask_imgnet_trainer.py for Fine-Tuning ---
        print("\n=> Launching mask_imgnet_trainer.py for fine-tuning...")
        command = [
            'python', 'imgnet_trainer.py',
            args.data,
            # '--gpu', str(args.gpu),
            '-a', args.arch,
            '-b', str(args.ft_batch_size),
            '-j', str(args.ft_workers),
            '--epochs', str(args.ft_epochs),
            '--lr', str(args.ft_lr),
            '--resume', temp_checkpoint_path # CRITICAL: This loads our pruned model
        ]
        
        print(f"   Executing command: {' '.join(command)}")
        
        try:
            # This will run the command and wait for it to complete.
            # Output from imgnet_trainer.py will be printed to your console.
            subprocess.run(command, check=True)
            print("=> Fine-tuning process completed successfully.")

            # --- 7. Handle Results: Move and Rename the Best Model ---
            # imgnet_trainer saves the best model as 'model_best.pth.tar' in the current directory.
            best_model_source = 'model_best.pth.tar'
            if os.path.exists(best_model_source):
                final_model_name = f"{args.arch}_s{sparsity_goal}_best.pth.tar"
                final_model_path = os.path.join(exp_dir, final_model_name)
                shutil.move(best_model_source, final_model_path)
                print(f"=> Best fine-tuned model moved to: {final_model_path}")

                # --- 8. Log Final Statistics ---
                print("\n=> Final Pruning Statistics (after fine-tuning):")
                # We need to load the final model to check its final sparsity
                final_model = models.__dict__[args.arch](pretrained=False) # Create a clean structure
                final_model = convert_to_masked(final_model, get_last_linear_layer(final_model))
                                
                checkpoint = torch.load(final_model_path, map_location=device)
                state_dict = checkpoint['state_dict']

                if next(iter(state_dict)).startswith('module.'):
                    print("   Checkpoint is from a DataParallel model. Removing 'module.' prefix.")
                    new_state_dict = OrderedDict()
                    for k, v in state_dict.items():
                        name = k.replace('module.', '', 1) # remove `module.` prefix
                        new_state_dict[name] = v
                    state_dict = new_state_dict # use the new state_dict for loading

                final_model.load_state_dict(state_dict)
                final_model.to(device)

                print_pruning_statistics(final_model)
                print_layer_pruning_statistics(final_model)

            else:
                print(f"   WARNING: 'model_best.pth.tar' not found after fine-tuning.")

        except subprocess.CalledProcessError as e:
            print(f"   ERROR: Fine-tuning process failed with exit code {e.returncode}.")
        finally:
            # --- 9. Cleanup ---
            print("=> Cleaning up temporary files...")
            if os.path.exists(temp_checkpoint_path):
                os.remove(temp_checkpoint_path)
            # imgnet_trainer also creates a regular checkpoint, remove it too
            if os.path.exists('checkpoint.pth.tar'):
                os.remove('checkpoint.pth.tar')
            logger.stop()

        print(f"--- Experiment Finished: Sparsity={sparsity_goal}% ---")

if __name__ == '__main__':
    main()