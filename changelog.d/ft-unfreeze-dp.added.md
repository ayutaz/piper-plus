- Training CLI (`--no-freeze-dp`, #1447): `--freeze-dp` is now a `--freeze-dp` / `--no-freeze-dp` pair.
  `--resume-from-multispeaker-checkpoint` still freezes the duration predictor by default; `--no-freeze-dp`
  trains it (and `prosody_proj`) there too, for a voice used only in the fine-tuning data's language
  (training it on one language shifts the other languages' durations). `--pause-loss` in a multispeaker
  fine-tune now needs `--no-freeze-dp`, as its error says. `--resume_from_checkpoint` keeps the resumed
  run's value when neither flag is given and refuses a contradicting flag while the checkpoint holds an
  optimizer state.
