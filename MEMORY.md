# Nova Reality AM memory

The pinned BF16 Nova checkpoint is 5,844,770,640 bytes (5.44 GiB). This is the
combined transformer and text conditioner payload. The native loader also needs
the Anima text encoder and VAE, plus activations, workspaces and CUDA runtime
memory. The trainable adapter, bank, critic and optimizer add their own memory.

The first native run uses a single CUDA device. Measured generation and training
peaks are tracked in [the model inventory](docs/inventory.md).
