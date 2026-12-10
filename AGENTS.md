# AGENTS.md - Working with this Robot Learning Codebase

## Project Overview

The goal of this project is to learn robot policies that can place objects in a "stable orientation" ie. one that does not tip over when let go. We use a C++ library (sub-module `./resting-rigid-bodies`) to provide classifier based guidance for a diffusion policy. The simulation code is based on mujoco using the robosuite framework.

## Setup Commands

All dependencies for this project are managed with `uv` except for the `./resting-rigid-bodies` sub-module which is required. If this does not exist, please run `git submodule update --init --recursive` before continuing.

```bash
# Install dependencies (also compiles the C++ bindings)
uv sync

# Set up pre-commit hooks (first time setup only)
uv run pre-commit install

# Add a new dependency
uv add dltype # Adds the dltype package as an example

# Run a script
uv run script.py # runs the python file

# Time pi0.5 policy inference (TF32 + torch.compile on by default; --no-compile/--no-tf32 for eager baseline)
uv run python scripts/inference_benchmark.py --batch-file data/inference_batch.pt --iterations 50

# Run the tests
uv run pytest

# Force a rebuild of the C++ extension after editing cxx/ or the submodule
uv sync --reinstall-package resting-rigid-bodies-torch
```

## Code Patterns and Conventions

### Docstrings
When writing new functions or classes, make sure to add a docstring. When modifying an existing function make sure to update the docstring if necessary.

### Type Checking
You should use type hints wherever possible. For basic python types like `int`, `str` and `list[int]` make sure you include the proper pep style typing. For Tensors and numpy arrays see below for proper type & shape checking with `dltype` (see below).

### Shape & Type Checking with dltype

This codebase uses the `dltype` library for runtime type checking. Look for the `@dltyped()` decorator and `Annotated[torch.Tensor, FloatTensor[...]]` type hints:

```python
from dltype import FloatTensor, dltyped

@dltyped()
def forward(
    self, x: Annotated[torch.Tensor, FloatTensor["B C H W"]]
) -> Annotated[torch.Tensor, FloatTensor["B C_out H_out W_out"]]:
    # Function body
```

This provides runtime validation of tensor shapes.

### Plotting

Use the `ultraplot` library for creating plots. There is an MCP server available with documentation. If it's not already running you can run it with `uvx --from 'ultraplot[mcp]' ultraplot-mcp` in a background shell.

### Tools

Please use ripgrep `rg` instead of `grep` falling back only if `rg` isn't found.

