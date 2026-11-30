# Prospective P9 E9.0 host-staged transport correction addendum

This append-only addendum invokes the source-defect rule in Section 18 of
`experiment-design-output.md` for failed Stampede3 job `3401011` (`e0c2`). It
does not modify the frozen E9.0/E9.L scientific protocol, workload, analysis, or
execution-order bytes.

All three registered E9.0 adapter lanes reached `post_init`; the JAX/XLA lane
then recorded `IBV_WC_LOC_PROT_ERR(4)` on `IBV_WC_SEND(0)` with
`vendor_err=81` through `mlx5_0`, while the FSDP2 and Megatron Core lanes
remained in their first live collective until their registered supervisors
expired. The submitted source forced `NCCL_IB_HCA='=mlx5_0'` but omitted the
same-platform accepted host-staging control. Job `3401011`, its scheduler
record, logs, heartbeats, and terminal retrieval record remain visible as a
`diagnostic_invalidated_source_attempt`; they are not capability results and no
lane from that attempt may be selected for publication.

One, and only one, full affected-group replacement is authorized in the fresh
operational namespace `e0c3` while retaining logical group `e0`. The replacement
must rerun FSDP2, Megatron Core, and JAX/XLA in the preregistered adapter order
with the complete E9.0 modes, steps, seeds, allocation schedule, and supervisor
and launcher deadlines unchanged. It must use transport
`ndr-mlx5_0-host-staged`, set `NCCL_IB_HCA='=mlx5_0'` and
`NCCL_NET_GDR_LEVEL=LOC`, and record `NCCL_DEBUG=INFO` plus
`NCCL_DEBUG_SUBSYS=INIT,NET` for diagnosis. The live and overhead protocol
digests remain unchanged; the corrected source digest must differ. Selective
lane replay, reuse of `e0`, `e0c1`, or `e0c2`, a timeout increase, and choosing
among multiple successful executions remain forbidden.

The truthful accepted capability state for this transport is
`success_with_required_changes`, not native success. A successful `e0c3`
result may authorize the eight production allocations only when its sealed
retrieval proves the exact host-staged environment and all three complete lane
outcomes. Any failure of the single corrected full-group attempt is retained as
data and closes the affected capability claim without another replacement.
