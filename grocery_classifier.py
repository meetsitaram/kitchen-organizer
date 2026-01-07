#!/usr/bin/env python3
"""
Grocery Item Image Classifier

This script classifies specific grocery items (e.g., strawberry, carrot, etc.)
from input images using a pre-trained deep learning model.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import argparse
import json
import os
from pathlib import Path
import re


class GroceryClassifier:
    """Image classifier for specific grocery items using ImageNet and OCR"""
    
    def __init__(self, model_path=None, use_imagenet=True, enable_ocr=True, custom_labels=None, labels_file=None):
        """
        Initialize the classifier
        
        Args:
            model_path: Path to saved model weights (optional)
            use_imagenet: Use pre-trained ImageNet for specific item recognition (default: True)
            enable_ocr: Enable OCR for reading text labels (default: True)
            custom_labels: List of custom item labels to match against (optional)
            labels_file: Path to JSON file containing custom labels (optional)
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_imagenet = use_imagenet
        self.enable_ocr = enable_ocr
        self.custom_labels = None
        
        # Load custom labels
        if labels_file:
            self.custom_labels = self._load_labels_from_file(labels_file)
        elif custom_labels:
            self.custom_labels = custom_labels
        else:
            # Try to load labels.txt from current directory by default
            default_labels = "labels.txt"
            if os.path.exists(default_labels):
                self.custom_labels = self._load_labels_from_file(default_labels)
                if self.custom_labels:
                    print(f"Auto-loaded {default_labels}")
        
        if self.custom_labels:
            print(f"Using {len(self.custom_labels)} custom labels")
            # Build lowercase mapping for faster lookup
            self.custom_labels_lower = {label.lower(): label for label in self.custom_labels}
        
        # Initialize OCR reader
        self.ocr_reader = None
        if enable_ocr:
            try:
                import easyocr
                print("Initializing OCR reader...")
                self.ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
                print("OCR reader initialized")
            except ImportError:
                print("Warning: easyocr not installed. OCR disabled. Install with: pip install easyocr")
                self.enable_ocr = False
            except Exception as e:
                print(f"Warning: Could not initialize OCR: {e}")
                self.enable_ocr = False
        
        # Grocery item keyword database (fallback if no custom labels)
        self.grocery_keywords = self._build_grocery_database()
        
        # Load ImageNet class labels
        if use_imagenet:
            self.imagenet_labels = self._load_imagenet_labels()
            self.num_classes = 1000
        else:
            self.num_classes = 4
            self.categories = [
                'vegetables',
                'fruits', 
                'spices',
                'condiments'
            ]
        
        # Image preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Load pre-trained ResNet50 model (better for fine-grained classification)
        if use_imagenet:
            # Use full pre-trained model for ImageNet classification
            self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        else:
            # Custom model for broad categories
            self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            num_features = self.model.fc.in_features
            self.model.fc = nn.Linear(num_features, self.num_classes)
            
            # Load saved weights if provided
            if model_path and os.path.exists(model_path):
                self.load_model(model_path)
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def _load_imagenet_labels(self):
        """Load ImageNet class labels"""
        # ImageNet class labels (subset of common grocery items)
        # Full list available at: https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
        labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
        
        try:
            import urllib.request
            with urllib.request.urlopen(labels_url) as f:
                labels = [line.decode('utf-8').strip() for line in f.readlines()]
            return labels
        except:
            # Fallback to a subset of common grocery items if download fails
            return self._get_fallback_labels()
    
    def _get_fallback_labels(self):
        """Fallback labels if internet is not available"""
        # This is a minimal subset - full ImageNet has 1000 classes
        return [f"class_{i}" for i in range(1000)]
    
    def _load_labels_from_file(self, labels_file):
        """Load custom labels from a JSON or text file"""
        try:
            if labels_file.endswith('.json'):
                with open(labels_file, 'r') as f:
                    data = json.load(f)
                    # Support both list format and dict format
                    if isinstance(data, list):
                        return data
                    elif isinstance(data, dict):
                        # If dict, use values as labels
                        return list(data.values()) if 'labels' not in data else data['labels']
            else:
                # Plain text file, one label per line
                with open(labels_file, 'r') as f:
                    return [line.strip() for line in f if line.strip()]
        except Exception as e:
            print(f"Warning: Could not load labels from {labels_file}: {e}")
            return None
    
    def _build_grocery_database(self):
        """Build a database of grocery item keywords and their categories"""
        return {
            # Vegetables
            'vegetables': {
                'tomato', 'potato', 'onion', 'garlic', 'carrot', 'celery', 'lettuce',
                'cabbage', 'broccoli', 'cauliflower', 'pepper', 'bell pepper', 'cucumber',
                'zucchini', 'eggplant', 'spinach', 'kale', 'radish', 'beet', 'turnip',
                'squash', 'pumpkin', 'corn', 'peas', 'green beans', 'asparagus', 'mushroom',
                'artichoke', 'leek', 'shallot', 'scallion', 'chive'
            },
            # Fruits
            'fruits': {
                'apple', 'banana', 'orange', 'lemon', 'lime', 'grapefruit', 'strawberry',
                'blueberry', 'raspberry', 'blackberry', 'grape', 'cherry', 'peach', 'pear',
                'plum', 'apricot', 'mango', 'pineapple', 'watermelon', 'melon', 'cantaloupe',
                'kiwi', 'papaya', 'avocado', 'coconut', 'fig', 'date', 'pomegranate',
                'cranberry', 'tangerine', 'clementine', 'mandarin'
            },
            # Spices
            'spices': {
                'pepper', 'salt', 'cinnamon', 'nutmeg', 'ginger', 'turmeric', 'cumin',
                'coriander', 'cardamom', 'clove', 'paprika', 'cayenne', 'chili', 'curry',
                'oregano', 'basil', 'thyme', 'rosemary', 'sage', 'parsley', 'dill',
                'mint', 'bay leaf', 'fennel', 'anise', 'star anise', 'vanilla', 'saffron',
                'mustard seed', 'celery seed', 'poppy seed', 'sesame seed', 'caraway',
                'allspice', 'marjoram', 'tarragon', 'chervil', 'savory'
            },
            # Condiments
            'condiments': {
                'ketchup', 'mustard', 'mayonnaise', 'mayo', 'relish', 'pickle', 'sauce',
                'soy sauce', 'teriyaki', 'worcestershire', 'hot sauce', 'salsa', 'pesto',
                'vinegar', 'oil', 'olive oil', 'vegetable oil', 'honey', 'syrup',
                'maple syrup', 'jam', 'jelly', 'marmalade', 'butter', 'margarine',
                'ranch', 'caesar', 'italian', 'bbq', 'barbecue', 'sriracha', 'tabasco',
                'aioli', 'tartar', 'cocktail sauce', 'gravy', 'chutney'
            }
        }
    
    def _preprocess_image_for_ocr(self, image_path):
        """Preprocess image with multiple strategies to improve OCR accuracy"""
        try:
            import cv2
            import numpy as np
            
            # Read image
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            preprocessed_images = []
            
            # Strategy 1: CLAHE + Adaptive threshold
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)
            denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
            thresh1 = cv2.adaptiveThreshold(
                denoised, 255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            path1 = "/tmp/ocr_prep1.jpg"
            cv2.imwrite(path1, thresh1)
            preprocessed_images.append(path1)
            
            # Strategy 2: Inverted threshold (for dark text on light background)
            thresh2 = cv2.adaptiveThreshold(
                denoised, 255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            path2 = "/tmp/ocr_prep2.jpg"
            cv2.imwrite(path2, thresh2)
            preprocessed_images.append(path2)
            
            # Strategy 3: Simple contrast enhancement
            alpha = 1.5  # Contrast control
            beta = 30    # Brightness control
            enhanced2 = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
            path3 = "/tmp/ocr_prep3.jpg"
            cv2.imwrite(path3, enhanced2)
            preprocessed_images.append(path3)
            
            # Strategy 4: Otsu's thresholding
            _, thresh4 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            path4 = "/tmp/ocr_prep4.jpg"
            cv2.imwrite(path4, thresh4)
            preprocessed_images.append(path4)
            
            return preprocessed_images
        except Exception as e:
            print(f"  Preprocessing failed: {e}, using original image only")
            return []
    
    def extract_text_from_image(self, image_path, show_all_detections=False):
        """
        Extract text from image using OCR with multiple preprocessing strategies
        
        Args:
            image_path: Path to the image file
            show_all_detections: Show all OCR detections including low confidence ones
            
        Returns:
            List of detected text strings
        """
        if not self.enable_ocr or self.ocr_reader is None:
            return []
        
        try:
            all_results = []
            
            # Try OCR on original image with optimized parameters
            result_orig = self.ocr_reader.readtext(
                image_path, 
                paragraph=False,
                detail=1,
                contrast_ths=0.1,
                adjust_contrast=0.5,
                text_threshold=0.4,
                low_text=0.2,
                width_ths=0.5,  # Reduced width threshold to catch more text
                height_ths=0.3  # Reduced height threshold
            )
            all_results.extend(result_orig)
            
            # Try OCR on multiple preprocessed versions
            preprocessed_paths = self._preprocess_image_for_ocr(image_path)
            for prep_path in preprocessed_paths:
                try:
                    result_prep = self.ocr_reader.readtext(
                        prep_path,
                        paragraph=False,
                        detail=1,
                        text_threshold=0.3,
                        low_text=0.2
                    )
                    all_results.extend(result_prep)
                except Exception as e:
                    if show_all_detections:
                        print(f"  Error processing {prep_path}: {e}")
            
            if show_all_detections:
                print(f"  All OCR detections ({len(all_results)} total):")
            
            # Collect all text, removing duplicates
            texts = []
            seen_texts = set()
            
            for bbox, text, conf in all_results:
                text_clean = text.strip()
                text_lower = text_clean.lower()
                
                # Skip very short or empty strings
                if len(text_clean) < 2:
                    continue
                
                if show_all_detections and text_lower not in seen_texts:
                    print(f"    '{text_clean}' (conf: {conf:.2f})")
                
                seen_texts.add(text_lower)
                
                # Accept text with lower confidence threshold
                if conf > 0.05 and text_clean:
                    texts.append(text_lower)
                    # Also add individual words from multi-word strings
                    if ' ' in text_clean:
                        words = text_clean.lower().split()
                        texts.extend([w for w in words if len(w) > 2])
            
            return texts
        except Exception as e:
            print(f"  OCR error: {e}")
            return []
    
    def _levenshtein_distance(self, s1, s2):
        """Calculate Levenshtein distance between two strings"""
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                # Cost of insertions, deletions, or substitutions
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def _fuzzy_match(self, text, keyword, max_distance=2, debug=False):
        """Fuzzy matching using Levenshtein distance for OCR errors"""
        text = text.lower()
        keyword = keyword.lower()
        
        # Exact match
        if keyword in text:
            return True
        
        # Check each word in text against keyword
        # Require minimum length for fuzzy matching to avoid false positives
        min_length = max(5, len(keyword) - 1)  # At least 5 chars or keyword length - 1
        
        if len(keyword) >= min_length:
            for word in text.split():
                # Skip very short words to avoid false matches (e.g., "best" -> "bell")
                if len(word) < 5:
                    continue
                
                # Calculate edit distance
                distance = self._levenshtein_distance(word, keyword)
                
                # For short words (5-6 chars), be more strict
                if len(keyword) <= 6:
                    max_allowed_distance = 1
                else:
                    max_allowed_distance = max_distance
                
                # Accept if distance is small and word length is reasonable
                if distance <= max_allowed_distance and abs(len(word) - len(keyword)) <= 2:
                    if debug:
                        print(f"    Match: '{word}' -> '{keyword}' (distance: {distance})")
                    return True
        
        return False
    
    def classify_from_text(self, texts, debug=False):
        """
        Classify grocery item based on extracted text
        
        Args:
            texts: List of text strings extracted from image
            debug: Print debug information
            
        Returns:
            List of (item_name, category, confidence) tuples or (item_name, confidence) for custom labels
        """
        if not texts:
            return []
        
        # Combine all text
        full_text = ' '.join(texts).lower()
        
        results = []
        matched_items = set()
        
        # Use custom labels if provided
        if self.custom_labels:
            for label in self.custom_labels:
                matched = False
                confidence = 95.0
                match_count = 0
                label_words = label.lower().split()
                
                # Check for exact phrase match
                pattern = r'\b' + re.escape(label.lower()) + r'\b'
                if re.search(pattern, full_text, re.IGNORECASE):
                    matched = True
                    confidence = 95.0
                    match_count = len(label_words)
                else:
                    # For multi-word labels, check if we can match all words (even with OCR errors)
                    matched_words = 0
                    for label_word in label_words:
                        # Check each word with exact or fuzzy matching
                        word_pattern = r'\b' + re.escape(label_word) + r'\b'
                        if re.search(word_pattern, full_text, re.IGNORECASE):
                            matched_words += 1
                        elif self._fuzzy_match(full_text, label_word, max_distance=2):
                            matched_words += 1
                            
                            if debug:
                                for text_word in full_text.split():
                                    dist = self._levenshtein_distance(text_word, label_word)
                                    if dist <= 2 and abs(len(text_word) - len(label_word)) <= 2:
                                        print(f"    Fuzzy match: '{text_word}' -> '{label_word}' (part of '{label}', dist={dist})")
                    
                    # Match if we found all words in the label
                    if matched_words == len(label_words):
                        matched = True
                        confidence = 90.0  # Slightly lower for word-by-word matches
                        match_count = matched_words
                    # Partial match (at least one word and label has multiple words)
                    elif matched_words > 0 and len(label_words) > 1:
                        matched = True
                        confidence = 70.0 + (matched_words / len(label_words)) * 15  # 70-85% based on match ratio
                        match_count = matched_words
                
                if matched and label not in matched_items:
                    results.append((label, "custom", confidence))
                    matched_items.add(label)
        else:
            # Use default grocery keywords database
            for category, keywords in self.grocery_keywords.items():
                for keyword in keywords:
                    matched = False
                    confidence = 95.0
                    
                    # Check for exact match
                    pattern = r'\b' + re.escape(keyword) + r'\b'
                    if re.search(pattern, full_text, re.IGNORECASE):
                        matched = True
                        confidence = 95.0
                    # Check for fuzzy match (OCR errors)
                    elif self._fuzzy_match(full_text, keyword, max_distance=2):
                        matched = True
                        confidence = 85.0
                        
                        if debug:
                            for word in full_text.split():
                                dist = self._levenshtein_distance(word, keyword)
                                if dist <= 2 and abs(len(word) - len(keyword)) <= 2:
                                    print(f"    Fuzzy match: '{word}' -> '{keyword}' (dist={dist}, {category})")
                    
                    if matched:
                        item_name = keyword.title()
                        if item_name not in matched_items:
                            results.append((item_name, category, confidence))
                            matched_items.add(item_name)
        
        # Sort by confidence, then alphabetically for stability
        results.sort(key=lambda x: (-x[2], x[0]))
        
        return results
    
    def load_model(self, model_path):
        """Load model weights from file"""
        print(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if not self.use_imagenet and 'categories' in checkpoint:
            self.categories = checkpoint['categories']
    
    def save_model(self, model_path):
        """Save model weights to file"""
        print(f"Saving model to {model_path}")
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes,
            'use_imagenet': self.use_imagenet
        }
        if not self.use_imagenet:
            save_dict['categories'] = self.categories
        torch.save(save_dict, model_path)
    
    def preprocess_image(self, image_path):
        """
        Load and preprocess an image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed tensor ready for model input
        """
        image = Image.open(image_path).convert('RGB')
        return self.transform(image).unsqueeze(0)
    
    def classify(self, image_path, top_k=5, combine_methods=True, verbose=False):
        """
        Classify a single grocery item image using vision and OCR
        
        Args:
            image_path: Path to the image file
            top_k: Number of top predictions to return
            combine_methods: Combine visual and OCR results (default: True)
            verbose: Show detailed OCR and matching information (default: False)
            
        Returns:
            List of (item_name, confidence, source) tuples or (item_name, confidence) for backward compatibility
        """
        all_results = []
        
        # Method 1: OCR-based classification (try this first for labeled items)
        if self.enable_ocr and combine_methods:
            texts = self.extract_text_from_image(image_path, show_all_detections=verbose)
            if texts:
                # Show unique detected words
                unique_texts = sorted(set(t for t in texts if len(t) > 2))  # Filter out very short strings
                if unique_texts:
                    if verbose:
                        print(f"\n  Final text for matching: {', '.join(unique_texts)}")
                    else:
                        print(f"  Detected text: {', '.join(unique_texts[:10])}")  # Show first 10
                ocr_results = self.classify_from_text(texts, debug=verbose)
                for item_name, category, confidence in ocr_results:
                    all_results.append((f"{item_name} ({category})", confidence, "OCR"))
        
        # Method 2: Visual classification
        image_tensor = self.preprocess_image(image_path).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        top_probs, top_indices = torch.topk(probabilities, min(top_k * 2, self.num_classes))  # Get more results for matching
        
        for prob, idx in zip(top_probs[0], top_indices[0]):
            if self.use_imagenet:
                label = self.imagenet_labels[idx.item()]
                item_name = self._clean_label(label)
            else:
                item_name = self.categories[idx.item()]
            
            confidence = prob.item() * 100
            
            # Try to match to custom labels if available
            if self.custom_labels:
                matched_label, matched_conf, matched = self._match_to_custom_labels(item_name, confidence)
                if matched:
                    all_results.append((f"{matched_label} (custom)", matched_conf, "Vision+Match"))
                elif not combine_methods or not self.enable_ocr:
                    # Only show unmatched vision results if OCR is disabled or no custom labels matched
                    all_results.append((item_name, confidence, "Vision"))
            else:
                all_results.append((item_name, confidence, "Vision"))
        
        # Prioritize and combine results
        if combine_methods:
            # Separate results by type
            ocr_results = [r for r in all_results if r[2] == "OCR"]
            vision_matched = [r for r in all_results if r[2] == "Vision+Match"]
            vision_only = [r for r in all_results if r[2] == "Vision"]
            
            # Priority order: OCR > Vision+Match > Vision-only
            # If using custom labels, prefer matches
            if self.custom_labels:
                # Show OCR matches, then vision matches, then vision-only as fallback
                combined = (
                    ocr_results[:3] +  # Top 3 OCR results
                    vision_matched[:top_k-len(ocr_results[:3])]  # Fill with vision matches
                )
                
                # Only add unmatched vision if we don't have enough results
                if len(combined) < top_k:
                    combined.extend(vision_only[:top_k-len(combined)])
            else:
                # No custom labels, combine OCR and vision normally
                if ocr_results:
                    combined = ocr_results[:2] + vision_only[:top_k-2]
                else:
                    combined = vision_only[:top_k]
            
            # Return with source information
            return [(name, conf, source) for name, conf, source in combined[:top_k]]
        else:
            # Backward compatibility: return without source
            return [(name, conf) for name, conf, _ in all_results[:top_k]]
    
    def _clean_label(self, label):
        """Clean up ImageNet label for display"""
        # Remove leading ID if present (e.g., "n01234 ")
        if ' ' in label:
            parts = label.split(' ', 1)
            if parts[0].startswith('n'):
                label = parts[1]
        
        # Replace underscores with spaces
        label = label.replace('_', ' ')
        
        # If multiple names (comma-separated), take the first one
        if ',' in label:
            label = label.split(',')[0]
        
        # Capitalize properly
        label = label.title()
        
        return label
    
    def _match_to_custom_labels(self, vision_label, confidence):
        """
        Try to match a vision/ImageNet label to custom labels
        
        Args:
            vision_label: Label from ImageNet
            confidence: Original confidence score
            
        Returns:
            (matched_label, confidence, matched) tuple
        """
        if not self.custom_labels:
            return (vision_label, confidence, False)
        
        vision_lower = vision_label.lower()
        
        # Try exact match first
        if vision_lower in self.custom_labels_lower:
            return (self.custom_labels_lower[vision_lower], confidence * 0.95, True)
        
        # Try partial word matching
        vision_words = set(vision_lower.split())
        
        best_match = None
        best_score = 0
        
        for custom_label in self.custom_labels:
            custom_lower = custom_label.lower()
            custom_words = set(custom_lower.split())
            
            # Check for word overlap
            common_words = vision_words & custom_words
            if common_words:
                # Score based on overlap
                score = len(common_words) / max(len(vision_words), len(custom_words))
                if score > best_score:
                    best_score = score
                    best_match = custom_label
            
            # Try fuzzy matching for single-word labels
            if len(custom_words) == 1 and len(vision_words) == 1:
                vision_word = list(vision_words)[0]
                custom_word = list(custom_words)[0]
                
                # Use fuzzy match
                if self._fuzzy_match(vision_word, custom_word, max_distance=2):
                    dist = self._levenshtein_distance(vision_word, custom_word)
                    score = 1.0 - (dist / max(len(vision_word), len(custom_word)))
                    if score > best_score:
                        best_score = score
                        best_match = custom_label
        
        # Return match if confidence is high enough
        if best_match and best_score > 0.5:
            # Adjust confidence based on match quality
            adjusted_confidence = confidence * best_score * 0.9
            return (best_match, adjusted_confidence, True)
        
        return (vision_label, confidence, False)
    
    def classify_batch(self, image_paths):
        """
        Classify multiple images
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            Dictionary mapping image paths to classification results
        """
        results = {}
        for image_path in image_paths:
            try:
                results[image_path] = self.classify(image_path)
            except Exception as e:
                results[image_path] = f"Error: {str(e)}"
        
        return results


def main():
    """Main function for command-line usage"""
    parser = argparse.ArgumentParser(
        description='Classify specific grocery items from images using ImageNet'
    )
    parser.add_argument(
        'image',
        type=str,
        help='Path to the image file or directory of images'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to trained model weights (optional)'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of top predictions to show (default: 5)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Save results to JSON file (optional)'
    )
    parser.add_argument(
        '--category-mode',
        action='store_true',
        help='Use broad category mode (vegetables/fruits/spices/condiments) instead of specific items'
    )
    parser.add_argument(
        '--no-ocr',
        action='store_true',
        help='Disable OCR text recognition (visual only)'
    )
    parser.add_argument(
        '--labels',
        type=str,
        default=None,
        help='Path to custom labels file (JSON or text, one label per line)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Show detailed OCR detection and matching information'
    )
    
    args = parser.parse_args()
    
    # Initialize classifier
    print("Initializing Grocery Classifier...")
    use_imagenet = not args.category_mode
    enable_ocr = not args.no_ocr
    classifier = GroceryClassifier(
        model_path=args.model, 
        use_imagenet=use_imagenet, 
        enable_ocr=enable_ocr,
        labels_file=args.labels
    )
    
    if use_imagenet:
        print("Mode: Specific item recognition (ImageNet)")
        if classifier.custom_labels:
            print(f"Custom labels: {', '.join(classifier.custom_labels[:5])}" + 
                  (f" (+{len(classifier.custom_labels)-5} more)" if len(classifier.custom_labels) > 5 else ""))
    else:
        print(f"Mode: Category classification")
        print(f"Categories: {', '.join(classifier.categories)}")
    
    print(f"Device: {classifier.device}\n")
    
    # Check if input is a directory or single file
    input_path = Path(args.image)
    
    if input_path.is_dir():
        # Process all images in directory
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_paths = [
            str(f) for f in input_path.iterdir()
            if f.suffix.lower() in image_extensions
        ]
        
        if not image_paths:
            print(f"No images found in {input_path}")
            return
        
        print(f"Found {len(image_paths)} images. Classifying...\n")
        results = classifier.classify_batch(image_paths)
        
        # Display results
        for image_path, predictions in results.items():
            print(f"\n{os.path.basename(image_path)}:")
            if isinstance(predictions, str):
                print(f"  {predictions}")
            else:
                for item in predictions:
                    if len(item) == 3:
                        category, confidence, source = item
                        print(f"  {category}: {confidence:.2f}% [{source}]")
                    else:
                        category, confidence = item
                        print(f"  {category}: {confidence:.2f}%")
    
    else:
        # Process single image
        if not input_path.exists():
            print(f"Error: Image file not found: {input_path}")
            return
        
        print(f"Classifying: {input_path}\n")
        predictions = classifier.classify(str(input_path), top_k=args.top_k, verbose=args.verbose)
        
        results = {str(input_path): predictions}
        
        # Display results
        print("\nResults:")
        for item in predictions:
            if len(item) == 3:
                category, confidence, source = item
                print(f"  {category}: {confidence:.2f}% [{source}]")
            else:
                category, confidence = item
                print(f"  {category}: {confidence:.2f}%")
    
    # Save results to JSON if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()

