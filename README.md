# Vision Language Model (VLM) from Scratch

This project implements **NanoVLM**—a simplified Vision-Language Model built from scratch. It is designed to **solidify your understanding of VLM basics**, serving as a transparent foundation for building **bigger and more complex projects**.

The model is pre-trained using a Contrastive Learning objective (similar to CLIP) and learns to align image embeddings with their corresponding text descriptions using a synthetic dataset.

## Project Goal

The primary goal is educational—helping you master the core components of a VLM:
1.  **Image Encoder**: Converts images into vector embeddings.
2.  **Text Encoder**: Converts text descriptions into vector embeddings.
3.  **Contrastive Loss**: Aligns the latent space of images and text so that matching pairs have high similarity (dot product).

## Directory Structure

The project is organized into modular components:

```
├── architecture/       # Neural network models (ImageEncoder, TextEncoder)
├── config/             # Configuration files (Model, Training, Data)
├── data/               # Dataset generation and loading logic
├── helper/             # Utility functions (Loss calculation, Visualization)
├── pretraining_vlm.ipynb # Main notebook for training and visualization
├── bin/                # (Ignored) Binary/Executables
└── README.md           # Project documentation
```

## Getting Started

### Prerequisites
-   Python 3.12
-   PyTorch
-   NumPy
-   Matplotlib
-   Pillow (PIL)

### Usage

1.  **Configuration**: Modify files in `config/` to adjust model size, training parameters, or dataset generation rules.
2.  **Training**: Open `pretraining_vlm.ipynb`. This notebook orchestrates the entire pipeline:
    -   Loads configurations.
    -   Initializes the `ShapesDataset`.
    -   Instantiates `ImageEncoder` and `TextEncoder`.
    -   Runs the training loop using `clip_loss`.
    -   Visualizes embeddings before and after training.

## Key Concepts

-   **Synthetic Dataset**: Generates images of shapes (Circle, Square, Triangle) with properties (Color, Position) and creates random text captions like "red circle right".
-   **Embedding alignment**: The model minimizes the distance between the image embedding of a "red square" and the text embedding of "red square", while maximizing the distance to non-matching texts.

## Credits

This project is inferred from the tutorial by **Vizuara channel** on YouTube.
-   **Instructor**: Dr. Sreedath Panat
-   **Video Tutorial**: [Build Vision transformer and NanoVLM from scratch](https://youtu.be/e8ZacU9FtDU)
