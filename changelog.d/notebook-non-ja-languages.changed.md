- Notebook (`notebooks/finetune.ipynb`, #1007): fine-tune on `ja`, `en`, `zh`, `es`, `fr` or `pt`
  data without eSpeak NG. The setup cell fetches the training source at the fixed dev commit
  `dd37074e73ec38e473e8595f4f3502b98c86492c` (`git init` + `git fetch --depth 1 <sha>`, then a
  check of `HEAD`) instead of the `v2.0.0` tag, because no release tag contains the native G2P
  preprocessing of #1001 yet. The settings cell stops for other languages as before, including
  `sv`, which the pinned `zs-v1` base has neither as a language nor in its 173-symbol phoneme set.
  The dataset is aligned to the base with `scripts/prepare_single_speaker_finetune.py` from the
  pinned commit, which stops instead of remapping a phoneme or language the base lacks, in place of
  the older copy in the HF bundle's `examples/`. The notebook and the training guide say to pass the
  language at inference (`--language es`, #1006), because the fine-tuned model keeps the base's
  six-language `language_id_map` and Latin-script text is otherwise read with English rules.
