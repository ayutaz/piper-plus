- Training preprocessing (`python -m piper_train.preprocess`): `--single-speaker`
  together with `--speaker-id` logged an error and finished with nothing
  written. **The exit status changes**: it is now a usage error and exits 2
  instead of 0. The `--dataset-format mycroft` reader now logs a warning for
  each missing or empty audio file it skips, as the `ljspeech` reader does,
  instead of skipping it silently. The dataset is read once instead of twice
  (once to count it, once to queue it): an audio file removed between the two
  reads made the run wait forever for a result that never came, and one added
  in between was queued without being counted; a file removed after the single
  read is now a failed utterance (`failed_utterances.txt`, exit 1), and the
  `ljspeech` warnings are no longer logged twice.
