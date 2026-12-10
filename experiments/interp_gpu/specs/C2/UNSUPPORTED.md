# Family C2 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the C2 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

No C2 task is unsupported. `streamk_matmul` runs since #1395.
Its three launches run through an executor of the decoded `Reader.Program`
(`tests/interp/FamilyC2.lean`). Further schedules of `spinning_lock_reduction` are in
[schedules/](schedules/).
