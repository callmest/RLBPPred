# Fixed assets and offline setup

The current checkout installs pretrained assets from a single public S3 bundle,
[`rlbp.zip`](https://rlbppred.s3-accelerate.amazonaws.com/models/rlbp.zip).
No AWS account or CLI is required. The pretrained weights are unchanged. Cite
the MLP deposit using its [ScienceDB DOI](https://doi.org/10.57760/sciencedb.01c8a).
The training and paper analysis code is in
[callmest/RLBPPred-paper-code](https://github.com/callmest/RLBPPred-paper-code).

`rlbppred setup` verifies the ZIP and the files it installs against fixed
sizes and SHA-256 checksums. It reuses verified files from previous installations.
Use `--components model`, `--components encoder`, or `--components foldseek` to
install a subset. If a download is needed, it still uses the same ZIP.
Setup writes live progress to stderr; when redirected, it emits only stage
messages. The final JSON stays on stdout. Use `--no-progress` to suppress
progress without hiding errors.
Prediction never downloads weights; FASTA prediction retrieves structures from
AlphaFold DB, while local structure prediction needs no structure download.

| Asset | Bytes | SHA-256 |
|---|---:|---|
| `rlbp.zip` | 3,326,722,384 | `d3c13ff5c13e3715b3573653dea331c01381e6d8c7c44a3e28128735028a1e91` |
| SaProt_650M_AF2.pt | 2,606,464,143 | `bc110567bc75511c7f46eb3e7d109fd6e81051baad471e22c5306ed71653cd52` |
| model.safetensors | 949,122,160 | `e9f2db20805d6212606851a29e69b8d286ba443b8ae0e2f22872060e963ac3b5` |
| model.json | 1,012 | `82458d98d41b694861c24911a8554564e59a49adf471eb034a44d8da94d9c247` |
| foldseek-osx-universal.tar.gz | 17,021,264 | `6d8b07e188d443044f0c98db30aa3d4cca6750e97b50679372b54b45a664cae5` |
| foldseek-linux-avx2.tar.gz | 11,941,946 | `e6a3e3860e76b0b7b858736f627fe680d4d7f0fc7298301d8a92b9f711d74ac7` |

## Official encoder

The ZIP includes the original fair-esm SaProt checkpoint from
`westlake-repl/SaProt_650M_AF2`, revision
`1b8cddd7bad34f6f5627422b4908309840c78fef`. It is not interchangeable with the
Transformers weights. The prediction loader verifies the pinned size and
SHA-256 before restricted `weights_only=True` loading, including when the
checkpoint path is supplied through `--saprot-model`. See the
[upstream notices](../THIRD_PARTY_NOTICES.md) for citations and licenses.

## Foldseek

The setup command uses release **10-941cd33**, executable version
`941cd33ff0771cd2e3f144e3293e22a2b87e9fda`:

- macOS universal archive.
  Binary SHA-256 `1b446bbece6b01cf0a50b28419f353522204f44a10a5872462f8ad400d9aadab`.
- Linux x86-64 AVX2 archive.
  Binary SHA-256 `4db94a7825d409e416643772860ddf7cfe328d582679b47e6dffda7df4d41ea0`.

Only the checked regular executable is extracted; archive links and unsafe paths
are rejected. A search database and the Foldseek GPU build are not needed for
`structureto3didescriptor`. Other CPU architectures/platforms need a compatible
external executable supplied via `--foldseek`; they are not validated by this
release. An override records the actual version/hash and is not silently claimed
equivalent to the pinned configuration. Linux AVX2 CPU support is a prerequisite.

## Cache and offline use

On an online machine with the **same OS, architecture, and Python version** as
the offline machine, prepare the software wheels from the current checkout:

```bash
python -m pip wheel --find-links https://download.pytorch.org/whl/cpu/torch/ --wheel-dir wheelhouse '.[fasta]'
```

Download [`rlbp.zip`](https://rlbppred.s3-accelerate.amazonaws.com/models/rlbp.zip)
and copy it and `wheelhouse` to the offline machine. Install without using an index:

```bash
python -m pip install --no-index --find-links wheelhouse 'rlbppred[fasta]'
rlbppred setup --archive ./rlbp.zip
```

An automatic download is cached at `~/.cache/rlbppred/assets/rlbp.zip`.
`--archive` reads the supplied ZIP in place without copying it to the cache.
The encoder and Foldseek are installed under `~/.cache/rlbppred/assets`, and
the MLP under `~/.cache/rlbppred/strict-saprot-af2-mlp-v1`. Use `--assets-dir`,
`--model-dir`, `RLBPPRED_ASSETS_DIR`, or `RLBPPRED_MODEL_DIR` to change these
locations. Allow at least 8 GB for the cached ZIP and installed assets, in
addition to space for the software environment. Setup refuses corrupt cached
files and symlinks; move them aside before retrying.

For offline prediction, supply a local structure with
`rlbppred predict --pdb protein.pdb --output-dir results_pdb`. Specify
`--chain` if the structure contains several protein chains.
