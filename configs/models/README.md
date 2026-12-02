Model configs are merged after a pipeline config, e.g.
`--config configs/full.yaml --config configs/models/qwen2.5-7b.yaml`.

Without a LoRA adapter, TFAMS needs a parameter subset to track, e.g.
`--set "tfams.param_pattern=layers\.(2[4-9]|3[01])\.mlp\.down_proj"`.
