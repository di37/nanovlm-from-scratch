# Architecture Module

This directory contains the neural network definitions for the Vision-Language Model.

## Files

### `image_encoder.py`
Contains the `ImageEncoder` class.
-   **Purpose**: Extracts feature vectors from input images.
-   **Architecture**: A simple Convolutional Neural Network (CNN) consisting of:
    -   Convolutional layers involved in feature extraction.
    -   Global Average Pooling or Flattening.
    -   A projection head to map features to the shared embedding dimension.

### `text_encoder.py`
Contains the `TextEncoder` class.
-   **Purpose**: precise semantic understanding of text descriptions.
-   **Architecture**: A simplified Transformer-based or Embedding-based encoder.
    -   **Token Embeddings**: Converts word indices to dense vectors.
    -   **Positional Embeddings**: Encodes word order.
    -   **Attention Mechanism**: (If enabled) Self-attention to capture context.
    -   **Projection**: Maps the sequence representation to a single vector in the shared embedding dimension.

## Usage
These classes are instantiated in the main training loop and are optimized jointly to minimize the contrastive loss.
