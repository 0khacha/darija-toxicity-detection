"""Interactive Toxicity Detection Pipeline for Darija/Arabizi text."""

import os
import sys
import argparse

# --- Project Path Setup ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from src.predict import DarijaPredictor
except ImportError as e:
    sys.exit(f"Error importing modules: {e}")

def main():
    """Run interactive toxicity detection pipeline."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Interactive Darija/Arabizi Toxicity Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python test_pipeline.py
  python test_pipeline.py --model 0khacha/darija-toxicity-classifier
        '''
    )
    parser.add_argument(
        '--model',
        type=str,
        default='0khacha/darija-toxicity-classifier',
        help='Hugging Face model ID (default: 0khacha/darija-toxicity-classifier)'
    )
    args = parser.parse_args()
    
    # Display header
    print("\n" + "="*70)
    print("DARIJA TOXICITY DETECTION - INTERACTIVE MODE")
    print("="*70)
    
    # Load model
    print(f"\n📥 Loading model from Hugging Face Hub: {args.model}")
    
    try:
        predictor = DarijaPredictor(model_name=args.model)
    except Exception as e:
        sys.exit(
            f"\n Failed to load model from Hugging Face.\n"
            f"Check your internet connection and verify the model exists.\n"
            f"Error: {e}"
        )

    # Display instructions
    print("\nModel loaded successfully!")
    print("\n" + "="*70)
    print("INSTRUCTIONS")
    print("="*70)
    print("- Type any Darija/Arabizi text to check for toxicity")
    print("- Type 'exit', 'quit', or 'q' to quit")
    print("- Press Ctrl+C to exit")
    print("="*70)

    # Interactive loop
    while True:
        try:
            print("-"*70)
            user_input = input("\n Enter text: ")
            
            # Check for exit commands
            if user_input.lower() in ['exit', 'q', 'quit']:
                print("\n👋 Goodbye!\n")
                break
            
            # Skip empty inputs
            if not user_input.strip():
                continue

            # Get prediction
            label, probs = predictor.predict_toxicity(user_input)
            
            # Format output
            confidence = probs.get(label, 0.0) * 100
            
            
            print(f"\n- Prediction: {label} ({confidence:.1f}% confidence)")
            print(f"- Probabilities: Safe={probs['Safe']:.4f}, Toxic={probs['Toxic']:.4f}")
            print("-"*70)

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break
        except Exception as e:
            print(f"\nError processing text: {e}")

if __name__ == '__main__':
    main()