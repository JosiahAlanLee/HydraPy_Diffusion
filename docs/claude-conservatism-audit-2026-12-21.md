# Claude conservatism audit: HydraPy_Diffusion

Date: 2026-12-21

## Scope

Pattern-based review of selected Claude-touched device selection, render-plan parsing, resume state, and historical notes. This was not exhaustive. Recommendations only; no source files were changed.

## Findings

### Simplification candidate: use one device selector

[README.md](https://github.com/JosiahAlanLee/HydraPy_Diffusion/blob/4ecc9e5b38388859aacd82b0d37d5d374e05b58e/README.md) describes automatic device order as MPS, then CUDA, then CPU. [pipeline/hpd_device.py](https://github.com/JosiahAlanLee/HydraPy_Diffusion/blob/4ecc9e5b38388859aacd82b0d37d5d374e05b58e/pipeline/hpd_device.py) implements CUDA, then MPS, then CPU. [classic_core.py](https://github.com/JosiahAlanLee/HydraPy_Diffusion/blob/4ecc9e5b38388859aacd82b0d37d5d374e05b58e/classic_core.py), line 43, independently chooses CUDA else MPS, ignores `HPD_DEVICE`, and has no CPU path. Use one selector, correct the documentation, and fail explicitly when no requested device is available.

### Simplification candidate: reject invalid plans and resume state explicitly

- [pipeline/art_loop.py](https://github.com/JosiahAlanLee/HydraPy_Diffusion/blob/4ecc9e5b38388859aacd82b0d37d5d374e05b58e/pipeline/art_loop.py), lines 140-145, silently clamps or defaults plan numbers. Prefer explicit parse errors while preserving sandbox and PNG checks.
- [pipeline/seed_lab_resume.py](https://github.com/JosiahAlanLee/HydraPy_Diffusion/blob/4ecc9e5b38388859aacd82b0d37d5d374e05b58e/pipeline/seed_lab_resume.py) defaults missing state to empty history and records only the first 800 characters when review parsing fails. Validate resume state and review data explicitly rather than converting damaged state into a plausible new session.

### Intentional safeguard to keep

Historical test-limit notes in [CHANGES.md](https://github.com/JosiahAlanLee/HydraPy_Diffusion/blob/4ecc9e5b38388859aacd82b0d37d5d374e05b58e/CHANGES.md) are evidence about what was run at the time. Do not rewrite them as if later tests had occurred.

## Verification

Documentation-only report. No render, pipeline, or other test suite was run, and no source file was changed.
