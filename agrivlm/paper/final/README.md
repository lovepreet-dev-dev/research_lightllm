# Final paper files

| File | Use |
|---|---|
| `paper_anonymous_submission.pdf` | Upload for double-blind review (no authors, institution or acknowledgment). Built from `../submission.tex`. |
| `paper_camera_ready.pdf` | Named version (author block + NIT Jalandhar HPC acknowledgment). Built from `../main.tex`. |

Rebuild: `cd agrivlm/paper && tectonic -X compile submission.tex && tectonic -X compile main.tex`.
Both builds use the same source; `\anonymous` (set in `submission.tex`) switches the author block, the
HPC/institution mentions and the acknowledgment. Every number comes from `generated/`, produced by
`scripts/paper_numbers.py` from `outputs/`.

Before submitting: confirm the author list/affiliation in `main.tex`, and check the target venue's page
limit and template (currently IEEE conference format, 8 pages including references).
