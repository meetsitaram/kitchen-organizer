#!/usr/bin/env python3
"""
Example usage of the Grocery Classifier
"""

from grocery_classifier import GroceryClassifier

def main():
    # Initialize the classifier
    classifier = GroceryClassifier()
    
    # Example 1: Classify a single image
    print("Example 1: Single Image Classification")
    print("-" * 50)
    
    image_path = "sample_image.jpg"  # Replace with your image path
    
    try:
        predictions = classifier.classify(image_path, top_k=3)
        print(f"\nClassification results for {image_path}:")
        for category, confidence in predictions:
            print(f"  {category}: {confidence:.2f}%")
    except FileNotFoundError:
        print(f"Note: {image_path} not found. Please provide a valid image path.")
    
    print("\n" + "=" * 50 + "\n")
    
    # Example 2: Classify multiple images
    print("Example 2: Batch Classification")
    print("-" * 50)
    
    image_paths = [
        "image1.jpg",
        "image2.jpg", 
        "image3.jpg"
    ]
    
    results = classifier.classify_batch(image_paths)
    
    print("\nBatch classification results:")
    for image_path, predictions in results.items():
        print(f"\n{image_path}:")
        if isinstance(predictions, str):
            print(f"  {predictions}")
        else:
            for category, confidence in predictions:
                print(f"  {category}: {confidence:.2f}%")
    
    print("\n" + "=" * 50 + "\n")
    
    # Example 3: Using the classifier with custom categories
    print("Example 3: Classifier Info")
    print("-" * 50)
    print(f"Number of categories: {classifier.num_classes}")
    print(f"Categories: {', '.join(classifier.categories)}")
    print(f"Device: {classifier.device}")
    
    # Example 4: Save and load model (for training purposes)
    print("\n" + "=" * 50 + "\n")
    print("Example 4: Model Persistence")
    print("-" * 50)
    print("To save a trained model:")
    print("  classifier.save_model('trained_grocery_model.pth')")
    print("\nTo load a trained model:")
    print("  classifier = GroceryClassifier(model_path='trained_grocery_model.pth')")


if __name__ == '__main__':
    main()

