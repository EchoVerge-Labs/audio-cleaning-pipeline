# Documentation

Start with the [project README](../README.md) for an overview. These pages hold the detail.

| Page | What it covers |
|---|---|
| [Setup](setup.md) | Installation, optional extras, GPU and CPU, Google and Hugging Face credentials, data versioning |
| [Pipeline](pipeline.md) | What each stage does, what it drops, what it records, and the rules they all follow |
| [Running](running.md) | One video end to end, the Streamlit app, Dagster batches, run times, single stages |
| [Publishing](publishing.md) | How work is taken from the tracking sheet and how clips and rows are written back |
| [WorldSpeech](worldspeech.md) | Importing, reviewing and publishing parliamentary speech |
| [Troubleshooting](troubleshooting.md) | Windows installs, missing modules, GPU memory, Google limits |

## Updating the diagrams

The diagrams are images, so they show in any viewer. Their sources are the Mermaid files in
[`assets/`](assets/). After editing one, render it again in both themes with
[mermaid-cli](https://github.com/mermaid-js/mermaid-cli):

```bash
npx -y @mermaid-js/mermaid-cli -i docs/assets/pipeline.mmd -o docs/assets/pipeline-light.png -s 2 -b white
npx -y @mermaid-js/mermaid-cli -i docs/assets/pipeline.mmd -o docs/assets/pipeline-dark.png -s 2 -t dark -b "#0d1117"
```

The design rules behind the code are in [CLAUDE.md](../CLAUDE.md).
