- Training (multi-GPU DDP with NCCL): no longer stops on the first batch with
  `RuntimeError: No backend type associated with device type cpu`. The training
  metrics passed to `self.log(..., sync_dist=True)` (for example `kl_weight` and
  `non_finite_skip`) are now placed on the model's device instead of the CPU,
  without adding a GPU synchronization.
