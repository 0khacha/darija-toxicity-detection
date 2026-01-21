"""
Darija Toxicity Detection - Demo Script

This script demonstrates the toxicity detection model with various example texts.
It loads the pre-trained model from Hugging Face and runs predictions on sample inputs.
"""

import sys
import os


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict import DarijaPredictor


def main():
    """Run demonstration of toxicity detection."""
    
    print("="*70)
    print("DARIJA TOXICITY DETECTION - DEMONSTRATION")
    print("="*70)
    
    # Initialize predictor (loads from Hugging Face)
    print("\n📥 Loading model from Hugging Face Hub...")
    hf_model_name = "0khacha/darija-toxicity-classifier"
    
    try:
        predictor = DarijaPredictor(model_name=hf_model_name)
    except Exception as e:
        print(f"\n❌ Failed to load model from Hugging Face.")
        print(f"Error: {e}")
        print("\nPlease check your internet connection and try again.")
        sys.exit(1)
    
    print("\n" + "="*70)
    print("RUNNING PREDICTIONS ON EXAMPLE TEXTS")
    print("="*70 + "\n")
    
    # Example texts covering various cases
    example_texts = [
        # Safe examples
        ("3tini chwiya d zebda", "Safe - Asking for butter"),
        ("bghit nakol", "Safe - Want to eat"),
        ("huwa zamil f lkhdma", "Safe - Colleague at work"),
        ("sir t9ra", "Safe - Go study"),
        ("tbarkallah 3lik", "Safe - Bless you"),
        ("llah i3tek sa7a", "Safe - May God give you health"),
        
        # Ambiguous/Context-dependent
        ("hadchi m9awddddd", "Ambiguous - Could be positive or negative"),
        ("layn3al chitan", "Religious expression - Curse Satan"),
        
        # Toxic examples
        ("weld l7ram", "Toxic - Insult"),
        ("lah y3tek dl", "Toxic - Insulting prayer"),
    ]
    
    safe_count = 0
    toxic_count = 0
    
    for text, description in example_texts:
        label, probs = predictor.predict_toxicity(text)
        confidence = probs[label] * 100
        
        # Format output
        icon = "✅" if label == "Safe" else "⚠️"
        print(f"{icon} Text: '{text}'")
        print(f"   Description: {description}")
        print(f"   Prediction: {label} ({confidence:.1f}% confidence)")
        print(f"   Probabilities: Safe={probs['Safe']:.4f}, Toxic={probs['Toxic']:.4f}")
        print("-" * 70)
        
        if label == "Safe":
            safe_count += 1
        else:
            toxic_count += 1
    
    # Summary
    print("\n" + "="*70)
    print(f"SUMMARY: {safe_count} Safe, {toxic_count} Toxic (Total: {len(example_texts)})")
    print("="*70)
    
    print("\n💡 Try the interactive mode with: python test_pipeline.py")



if __name__ == '__main__':
    main()