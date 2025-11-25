"""
SmolLM2-360M Confidence-Aware Routing System
All-in-one script: prepare data, train, evaluate, tune threshold
"""

import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description='SmolLM2-360M Confidence System')
    parser.add_argument('action', choices=['prepare', 'train', 'tune', 'evaluate', 'test', 'all'],
                       help='Action to perform')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--threshold', type=float, default=0.396, help='Confidence threshold')
    
    args = parser.parse_args()
    
    if args.action == 'prepare' or args.action == 'all':
        print("\n" + "="*80)
        print("STEP 1: PREPARING DATA")
        print("="*80)
        from prepare_data import main as prepare_main
        prepare_main()
    
    if args.action == 'train' or args.action == 'all':
        print("\n" + "="*80)
        print("STEP 2: TRAINING MODEL")
        print("="*80)
        from train import main as train_main
        train_main()
    
    if args.action == 'tune' or args.action == 'all':
        print("\n" + "="*80)
        print("STEP 3: TUNING THRESHOLD")
        print("="*80)
        from tune_threshold import main as tune_main
        tune_main()
    
    if args.action == 'evaluate' or args.action == 'all':
        print("\n" + "="*80)
        print("STEP 4: EVALUATING MODEL")
        print("="*80)
        from evaluate import main as evaluate_main
        evaluate_main()
    
    if args.action == 'test':
        print("\n" + "="*80)
        print("TESTING MODEL")
        print("="*80)
        from test import main as test_main
        test_main()
    
    print("\n" + "="*80)
    print("COMPLETED!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
