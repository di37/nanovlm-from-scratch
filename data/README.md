# Data Module

This directory handles the creation and management of the dataset used for pre-training.

## Files

### `shapes_dataset.py`
Contains the `ShapesDataset` class.

-   **Type**: A PyTorch `Dataset` subclass.
-   **Functionality**:
    -   **On-the-fly Generation**: Unlike traditional datasets that read from disk, this class generates data dynamically in `__getitem__`.
    -   **`generate_image`**: A static method that draws random shapes using Pillow (PIL) based on configuration.
    -   **Text Generation**: Creates a matching caption for the generated image.
    -   **Configurable**: Loads available colors, shapes, and positions from `config/data_config.json`.

## Usage
The dataset is wrapped in a PyTorch `DataLoader` to provide batched tensors of (Image, Text) pairs during training.

```python
from data.shapes_dataset import ShapesDataset
dataset = ShapesDataset(...)
item = dataset[0] # Returns (image_tensor, matching_text_tensor)
```
