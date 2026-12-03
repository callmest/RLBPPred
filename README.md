# RLBPPred

`RLBPPred` is a command-line tool for ranking proteins as candidate R-loop-binding proteins. 

It scores each protein with a pretrained [SaProt-650M-AF2](https://github.com/westlake-repl/Saprot) encoder and a 300-member MLP ensemble. Start with a UniProt FASTA file, a local protein structure, or precomputed SaProt embeddings.

## Installation

`RLBPPred` only support local installtion at current time point. Install the current source with Python 3.10–3.13:

```bash
conda create -n rlbppred python=3.10
conda activate rlbppred
git clone --depth 1 https://github.com/callmest/RLBPPred.git
cd RLBPPred
python -m pip install --find-links https://download.pytorch.org/whl/cpu/torch/ '.[fasta]'
rlbppred setup
```

For broader compatibility, `RLBPPred` imputation runs exclusively on the **CPU**.

Setup shows the download speed and ETA, followed by progress for verification and installation. Use `rlbppred setup --no-progress` to hide these updates.

## Usage
### Examples

#### 1. Use UniProt FASTA as input

Each FASTA header must include a UniProt accession. RLBPPred retrieves a full-length structure with a matching sequence from [AlphaFold DB](https://alphafold.ebi.ac.uk/); it does not fold arbitrary sequences.

```bash
rlbppred predict --fasta examples/P49917.fasta --output-dir results_lig4
```

#### 2. Use local structure as input

```bash
rlbppred predict --pdb examples/1UBQ.pdb --chain A --output-dir results_1ubq_pdb
```

To run the same example in mmCIF format, download the coordinates from the RCSB PDB first. If you already have a local mmCIF file, skip the download and use its path instead.

```bash
curl --fail --location https://files.rcsb.org/download/1UBQ.cif --output 1UBQ.cif
rlbppred predict --pdb 1UBQ.cif --chain A --output-dir results_1ubq_cif
```

Use a new output directory for each structure or FASTA run. For local structures, only the observed residues in the selected chain are scored. The model was trained on AlphaFold DB structures; experimental B-factors are not treated as pLDDT. Neither prediction accuracy nor the 0.98 screening cutoff has been validated on experimental structures.

#### 3. Use precomputed embeddings as input

To rescore the embeddings saved by the FASTA example without running Foldseek or SaProt again:

```bash
rlbppred predict --embeddings results_lig4/features.npz --output lig4_rescored.csv
```

### Full usage
```
usage: rlbppred predict [-h] (--fasta FASTA | --pdb PDB | --embeddings EMBEDDINGS) (--output-dir OUTPUT_DIR | --output OUTPUT) [--chain CHAIN]
                        [--structure-source {auto,af2,experimental}] [--assets-dir ASSETS_DIR] [--saprot-model SAPROT_MODEL] [--foldseek FOLDSEEK]
                        [--max-residues MAX_RESIDUES] [--model-dir MODEL_DIR] [--device DEVICE] [--batch-size BATCH_SIZE] [--threshold THRESHOLD]

options:
  -h, --help            show this help message and exit
  --fasta FASTA         UniProt FASTA; retrieve exact matching AF2 structures from AlphaFold DB
  --pdb PDB             Local AF2 or experimental PDB/mmCIF; score coordinates for one chain
  --embeddings EMBEDDINGS
                        NPZ with protein_id and raw float32 X (N x 1280)
  --output-dir OUTPUT_DIR
                        New run directory for --fasta or --pdb
  --output OUTPUT       New predictions CSV for --embeddings
  --chain CHAIN         Protein chain ID for --pdb (required if multiple protein chains)
  --structure-source {auto,af2,experimental}
                        For --pdb only; default: auto from metadata
  --assets-dir ASSETS_DIR
                        Override the default asset cache
  --saprot-model SAPROT_MODEL
                        Override the fixed encoder checkpoint location
  --foldseek FOLDSEEK   Override the Foldseek executable location
  --max-residues MAX_RESIDUES
                        Reject inputs beyond the limit rather than truncate
  --model-dir MODEL_DIR
  --device DEVICE
  --batch-size BATCH_SIZE
  --threshold THRESHOLD
                        Screening flag; not a guaranteed FPR/FDR
```

## Expected results
Open `results_lig4/predictions.csv`. With AlphaFold DB structure version 6, the example produced this row:

| protein_id | probability | classification_at_0_5 | above_screening_threshold |
| :---: | :---: | :---: | :---: |
| P49917 | 0.991215 | 1 | 1 |

The score is rounded here. `probability` is the mean ensemble score, not a calibrated probability of binding. The last two columns flag scores **≥0.5** and **≥0.98** (the default screening cutoff), respectively. A high score prioritizes a protein for follow-up; it does not establish binding.


## Known limitation
- `RLBPPred` is tested on human and mouse, the compatatbility to other species is unknown


## Documentation
- [Model card](MODEL_CARD.md) and [validation results](VALIDATION.md) — training data, screening cutoff, and checks against reference predictions.
- [Installation and offline setup](docs/assets.md) — S3 bundle, versions, checksums, and cache locations.
- [Example inputs](examples/README.md) — file sources and requirements for local structures.
- [RLBPPred-paper-code](https://github.com/callmest/RLBPPred-paper-code) — training and analysis code for reproducing the paper.
- [MIT license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).


## Acknowledgement
`RLBPPred` is dependent on the following libraries, we are grateful to all the developers/maintainers:
- [SaProt](https://github.com/westlake-repl/Saprot): Structure-aware protein language model
- [Pytorch](https://github.com/pytorch/pytorch): Model training
- [Safttensors](https://github.com/safetensors/safetensors): Model storage
- [BioPython](https://github.com/biopython/biopython): IO
- [Awscli](https://github.com/aws/aws-cli): File download


