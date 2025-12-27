# Helper Module

This directory contains utility functions and shared logic used across the project to keep the main notebook clean.

## Files

### `helper.py`
Contains the core helper functions.

-   **`clip_loss`**: Calculates the contrastive loss between image and text embeddings. It computes the dot product similarity matrix and tries to maximize the diagonal (matching pairs) while minimizing off-diagonal elements (non-matching pairs).
-   **Visualization Tools**:
    -   `show_image`: Displays a tensor image.
    -   `plot_embedding`: Visualizes high-dimensional embeddings (typically after reduction or reshaping) to show learnt patterns.
-   **KNN Logic**:
    -   `topk_text_for_images`: Finds the best matching text captions for a given image.
    -   `topk_images_for_text`: Finds the best matching images for a given text query.

## Usage
Import these functions in the main notebook or other scripts to perform common tasks effectively.
