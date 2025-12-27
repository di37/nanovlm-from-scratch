# Configuration Module

This directory manages the hyperparameters and settings for the project using JSON files. This approach allows for easy tuning without modifying code.

## Files

### `model_config.json`
Defines the architectural hyperparameters.
-   `emb_dim`: Dimensionality of the shared embedding space.
-   `layers`: (Optional) Number of layers in encoders.
-   `vocab_size`: Size of the text vocabulary.
-   `context_window`: Maximum sequence length for text.

### `training_config.json`
Controls the training process.
-   `batch_size`: Number of samples per update step.
-   `learning_rate`: Step size for the optimizer.
-   `epochs`: Number of passes through the entire dataset.
-   `device`: Target device ('cuda', 'mps', or 'cpu').

### `data_config.json`
Specifies the vocabulary for synthetic data generation.
-   `colors`: List of available colors (e.g., "red", "blue").
-   `shapes`: List of geometric shapes (e.g., "circle", "square").
-   `positions`: List of spatial positions (e.g., "left", "center").

## Usage
These files are loaded at runtime using the `json` module to configure the Dataset and Model instances.
