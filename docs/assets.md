# Fixed assets and offline setup

Software v0.3.2 uses the same pretrained assets as v0.3.1, v0.3.0 and
v0.2.1. For the MLP, setup tries [ScienceDB V1](https://doi.org/10.57760/sciencedb.01c8a)
first and falls back to the [GitHub v0.2.0 model release](https://github.com/callmest/RLBPPred/releases/tag/v0.2.0).
The file contents, sizes and hashes are unchanged. Training and paper
reproduction are maintained separately in
[callmest/RLBPPred-paper-code](https://github.com/callmest/RLBPPred-paper-code).

`rlbppred setup` is the only automatic weight-download step. Prediction downloads
only AFDB structures for FASTA input. Local PDB prediction needs no structure download.
Weights are never trained or replaced automatically. The setup command checks
the following fixed sizes and SHA-256 values, including existing cached files.

| Asset | Bytes | SHA-256 |
|---|---:|---|
| SaProt_650M_AF2.pt | 2,606,464,143 | `bc110567bc75511c7f46eb3e7d109fd6e81051baad471e22c5306ed71653cd52` |
| model.safetensors | 949,122,160 | `e9f2db20805d6212606851a29e69b8d286ba443b8ae0e2f22872060e963ac3b5` |
| model.json | 1,012 | `82458d98d41b694861c24911a8554564e59a49adf471eb034a44d8da94d9c247` |
| Foldseek macOS archive | 17,021,264 | `6d8b07e188d443044f0c98db30aa3d4cca6750e97b50679372b54b45a664cae5` |
| Foldseek Linux AVX2 archive | 11,941,946 | `e6a3e3860e76b0b7b858736f627fe680d4d7f0fc7298301d8a92b9f711d74ac7` |

## Official encoder

The exact upstream version is `westlake-repl/SaProt_650M_AF2`, revision
`1b8cddd7bad34f6f5627422b4908309840c78fef`. Only the original fair-esm `.pt`
checkpoint is needed; do not also download the alternative transformers weights.

```bash
curl --fail --location \
  'https://huggingface.co/westlake-repl/SaProt_650M_AF2/resolve/1b8cddd7bad34f6f5627422b4908309840c78fef/SaProt_650M_AF2.pt' \
  --output SaProt_650M_AF2.pt
```

Verify SHA-256 (e.g. `sha256sum` on Linux or `shasum -a 256` on macOS), then pass
`--saprot-model SaProt_650M_AF2.pt`. The prediction loader independently checks
its pinned size/hash before restricted `weights_only=True` loading. No arbitrary
pickle fallback, alternative encoder, incomplete parameter loading or random
initialization of embedding layers is permitted. Only the unused contact
prediction head, absent from this official checkpoint, is explicitly disabled.

## MLP model

To fetch just the MLP files, run `rlbppred setup --components model`.
Setup verifies the size and SHA-256 of each file before installing it.
SaProt and Foldseek still come from their respective upstream sources.

For a manual installation, download **both** files into the same directory.
You can use either source for either file:

| File | ScienceDB (primary) | GitHub v0.2.0 (backup) |
|---|---|---|
| `model.json` | [Download](https://china.scidb.cn/download?fileId=ca4bd0fa92f2c0bfbc06923f8cdca96d) | [Download](https://github.com/callmest/RLBPPred/releases/download/v0.2.0/model.json) |
| `model.safetensors` | [Download](https://china.scidb.cn/download?fileId=1374c30fe92c9c9ce5952f68522f795e) | [Download](https://github.com/callmest/RLBPPred/releases/download/v0.2.0/model.safetensors) |

For example, to download from ScienceDB and verify and install the files:

```bash
mkdir strict-saprot-af2-mlp-v1
curl --fail --location \
  'https://china.scidb.cn/download?fileId=ca4bd0fa92f2c0bfbc06923f8cdca96d' \
  --output strict-saprot-af2-mlp-v1/model.json
curl --fail --location \
  'https://china.scidb.cn/download?fileId=1374c30fe92c9c9ce5952f68522f795e' \
  --output strict-saprot-af2-mlp-v1/model.safetensors
rlbppred model install --source strict-saprot-af2-mlp-v1
```

Use the [ScienceDB DOI](https://doi.org/10.57760/sciencedb.01c8a) to cite the
model deposit. A local code wheel does not include the model files.

## Foldseek

The setup command uses release **10-941cd33**, executable version
`941cd33ff0771cd2e3f144e3293e22a2b87e9fda`:

- [macOS universal archive](https://github.com/steineggerlab/foldseek/releases/download/10-941cd33/foldseek-osx-universal.tar.gz).
  Binary SHA-256 `1b446bbece6b01cf0a50b28419f353522204f44a10a5872462f8ad400d9aadab`.
- [Linux x86-64 AVX2 archive](https://github.com/steineggerlab/foldseek/releases/download/10-941cd33/foldseek-linux-avx2.tar.gz).
  Binary SHA-256 `4db94a7825d409e416643772860ddf7cfe328d582679b47e6dffda7df4d41ea0`.

Only the checked regular executable is extracted; archive links and unsafe paths
are rejected. A search database and the Foldseek GPU build are not needed for
`structureto3didescriptor`. Other CPU architectures/platforms need a compatible
external executable supplied via `--foldseek`; they are not validated by this
release. An override records the actual version/hash and is not silently claimed
equivalent to the pinned configuration. Linux AVX2 CPU support is a prerequisite.

## Cache and offline use

For an offline v0.3.2 installation, prepare a wheel directory on an online machine
with the **same OS, architecture and Python version** as the offline machine.
From the tagged checkout, run:

```bash
python -m pip wheel --find-links https://download.pytorch.org/whl/cpu/torch/ --wheel-dir wheelhouse '.[fasta]'
```

Copy `wheelhouse` to the offline machine, then install without using an index:

```bash
python -m pip install --no-index --find-links wheelhouse 'rlbppred[fasta]==0.3.2'
```

The wheels contain the software, not the model files. Copy the verified model
assets separately as described below.

Defaults are `~/.cache/rlbppred/assets` for encoder/Foldseek and
`~/.cache/rlbppred/strict-saprot-af2-mlp-v1` for the MLP. Use `--assets-dir`,
`--model-dir`, `RLBPPRED_ASSETS_DIR` or `RLBPPRED_MODEL_DIR` to move them.
Downloaded files are streamed and verified before atomic publication. An
existing corrupt file or symbolic link fails; move it aside deliberately before
retrying. Nothing is deleted or overwritten as an automatic repair.

To use an offline machine, install dependencies and copy the verified assets
plus a local structure there. Run
`rlbppred predict --pdb protein.pdb --output-dir results_pdb`; specify
`--chain` for a file with several protein chains. No FASTA is required.
For online FASTA runs, AFDB metadata and checksums are recorded; the live
service is not a frozen structural snapshot.
