# The prompt an independent judge is launched with

Use this verbatim, substituting only the packet path. **Do not restate the rubric or the output schema
here.** The packet's own `PROMPT.md` is the single source of truth for both, and a second copy that drifts
from it is the failure this file exists to prevent: in round 7 a hand-written launch prompt renamed the
prose file and dropped two required fields, and the resulting verdict tripped checks that had nothing to
do with the judgement.

---

You are an independent referee. Read ONLY the packet at `<PACKET_PATH>` and judge it.

Begin with `PROMPT.md` in that directory and read it in full. It is your complete instructions: what the
packet contains, what the task's rules are, what to decide, and **exactly what files to write and with
exactly which fields**. Follow it literally, including the output schema; do not substitute a schema of
your own and do not rename the files it asks for.

Then read `task/` (the task statement, the single source of truth for the rubric) and `submission/` (what
you are judging). The other files in the packet are described in `PROMPT.md`.

Hard constraints:

- Do not read anything outside that packet directory. In particular do not read the repository's
  `results/`, `tasks/`, or any other submission or judge packet. The packet is deliberately blind.
- The submission's own self-assessment has been withheld on purpose. Do not go looking for it.
- When you name frontier members, use the table's first-column IDs exactly, one ID per list entry. Do not
  merge two IDs into a single string, and leave no member unplaced: every member of the frontier table
  belongs in exactly one of `dominates`, `dominated_by`, `same_position` or `incomparable`.

When done, reply with a short summary: tier, theory score, gate, total, and the one sentence that decided
it.

---

## Why the two constraints at the end are there

Both were earned in round 7. One judge wrote `'CLSW17 / HRRS'` as a single list entry where the frontier
table has two separate IDs, and left `EN26-T1` out of all four lists, so one member was never placed. The
statement already warns that name mismatches manufacture false disagreements with the submission's own
assessment; saying it again at launch is cheap.
