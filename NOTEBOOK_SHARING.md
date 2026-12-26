# Sharing a teaching notebook

Use this checklist when sharing a Jupyter notebook with learners. It assumes you have permission to share the data and a local environment for running trusted code. For a training run, link the relevant [experiment record](EXPERIMENTS.md).

## Copy this into the first Markdown cell

- Goal and expected result:
- Python, PyTorch and other package versions:
- Dataset source, license and setup steps:
- Hardware, expected runtime and random seed:
- Last full run and any skipped steps:
- Outputs kept for readers and why:

## Before publishing

- [ ] Say whether the reader should run the notebook or read the saved results. Record the Python and PyTorch versions, required hardware, expected runtime and data source.
- [ ] Review code, Markdown, outputs and metadata for private data, credentials and local paths. Confirm you can share any embedded data or images.
- [ ] Keep figures and short metrics that teach something. Trim repetitive training logs and redundant previews. For example, keep a loss curve with labeled axes and a final validation score instead of hundreds of progress bars.
- [ ] For a notebook you trust, restart the kernel and run it in order in a clean environment. Record any expected variation from random seeds or hardware. If you cannot run it, say which steps remain unverified.
- [ ] Open the saved file in the intended viewer. Check that essential explanations and figures are readable without hidden state or unavailable local files.

## Example: summarize training output

Keep the full training history with the experiment record. In the notebook, show a short summary next to a labeled loss curve. This example uses illustrative values from three epochs and requires only Python 3.

```python
validation_loss = [0.82, 0.47, 0.53]
best_epoch, loss = min(enumerate(validation_loss, start=1), key=lambda pair: pair[1])
print(f"Lowest validation loss: {loss:.2f} at epoch {best_epoch}")
```

Expected output: `Lowest validation loss: 0.47 at epoch 2`. The last epoch is not always the best one.

## Optional size check

With [Notebook Check](https://github.com/ag-1808/notebook-check) 0.3.0 installed, replace the filename lesson.ipynb with a local copy. Run each command separately.

    python -m notebook_check --skip-imports --json lesson.ipynb
    python -m notebook_check --skip-imports --max-output-bytes 500000 --json lesson.ipynb

An exit code of 1 indicates findings. Check the JSON summary for errors. Compare the cells flagged for output size. The higher threshold can hide noisy logs as well as useful plots. Review the content before removing anything. The scanner reads saved cells without executing them. It cannot verify reproducibility, privacy, correctness or whether the output is worth keeping.
